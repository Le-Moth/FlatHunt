"""Function 35: compare Qwen 3.8 27B with alternative models (A1.2).

The same stratified sample (default 25 listings), the same prompt, the same
JSON Schema and the same Evidence Validator for every model. Measured:
field_extraction_accuracy, evidence_accuracy (quotes that really exist),
hallucination_rate, unknown_detection, json_validity, latency_sec and
cost_per_listing_usd.

Every model sees the same 25 listings, kept in evaluation/benchmark_sample_25.jsonl.

Usage (from the repository root; uses QWEN_BASE_URL / QWEN_API_KEY):
  python -m evaluation.run_model_benchmark --list-models
  python -m evaluation.run_model_benchmark --models qwen/qwen3.8-27b <open-weight model> <hosted model>
  python -m evaluation.run_model_benchmark --models ... --prices evaluation/prices.json
  python -m evaluation.run_model_benchmark --oracle      # self-check, no network

Pick one open-weight and one hosted alternative from --list-models (the spec
asks for 1 + 1). Costs are computed only from prices you pass in --prices:
  {"model-id": {"input_per_1m": 0.29, "output_per_1m": 0.59}, ...}
Without a price the cost is reported as n/a, never guessed.

Writes evaluation/results/model_benchmark.md, model_benchmark.csv and
model_benchmark_details.csv (every model x listing x field, for re-checking).
On the free tier add --pause 10 so the per-minute limits are not hit.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

from backend.config import get_settings, load_market_config
from backend.schemas import get_qwen_extraction_schema
from backend.services.evidence_validator import sanitize_and_validate_extraction
from backend.services.input_cleaner import normalize_listing_text
from backend.services.qwen_extractor import (
    MAX_OUTPUT_TOKENS,
    AIInvalidSchemaError,
    _parse_and_validate,
    build_extraction_prompt,
)
from evaluation.metrics import DATASET, aggregate, load_dataset, oracle_response, pct, score_listing, stratified_sample

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SAMPLE = Path(__file__).resolve().parent / "benchmark_sample_25.jsonl"
ORACLE = "oracle"


def _client() -> OpenAI:
    settings = get_settings()
    return OpenAI(
        api_key=settings.qwen_api_key,
        base_url=settings.qwen_base_url,
        timeout=settings.qwen_timeout_sec,
        max_retries=5,  # the SDK waits out 429s, honouring Retry-After
    )


def list_models() -> list[str]:
    return sorted(model.id for model in _client().models.list().data)


def _call(client: OpenAI | None, model: str, row: dict[str, Any], market: dict[str, Any]) -> dict[str, Any]:
    """One call. Returns raw JSON (or None if invalid), tokens, latency, error."""
    if model == ORACLE:
        return {"raw": oracle_response(row), "latency": 0.0, "in_tokens": 0, "out_tokens": 0, "error": None}
    messages = build_extraction_prompt(normalize_listing_text(row["text"])["cleaned_text"], market)
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        response_format={"type": "json_object"},
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    latency = time.perf_counter() - started
    usage = getattr(response, "usage", None)
    content = response.choices[0].message.content if response.choices else ""
    try:
        raw = _parse_and_validate(content or "", get_qwen_extraction_schema())
        error = None
    except AIInvalidSchemaError as exc:
        raw, error = None, str(exc)
    return {
        "raw": raw,
        "latency": latency,
        "in_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "out_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "error": error,
    }


def benchmark_models(
    dataset_path: str | Path,
    models: list[str],
    *,
    limit: int | None = None,
    prices: dict[str, dict[str, float]] | None = None,
    market_id: str = "tbilisi_ge",
    progress: bool = False,
    pause_sec: float = 0.0,
    sleep: Any = time.sleep,
) -> dict[str, Any]:
    """Run every model on the same listings; return per-model metrics and rows.

    dataset_path is used as given (by default the fixed 25-listing sample);
    limit takes a stratified subset of it.
    """
    rows = load_dataset(dataset_path)
    if limit:
        rows = stratified_sample(rows, limit)
    market = load_market_config(market_id)
    client = None if all(m == ORACLE for m in models) else _client()
    prices = prices or {}
    report: dict[str, Any] = {"sample_ids": [r["id"] for r in rows], "models": {}}

    for model in models:
        results, latencies, tokens_in, tokens_out, errors = [], [], 0, 0, []
        for index, row in enumerate(rows, start=1):
            try:
                call = _call(client, model, row, market)
            except Exception as exc:  # noqa: BLE001 - one failed call must not end the benchmark
                errors.append(f"{row['id']}: {type(exc).__name__}: {str(exc)[:160]}")
                results.append({**score_listing(row, None, None), "error": str(exc)[:200]})
                continue
            latencies.append(call["latency"])
            tokens_in += call["in_tokens"]
            tokens_out += call["out_tokens"]
            if call["raw"] is None:
                errors.append(f"{row['id']}: {call['error']}")
                results.append({**score_listing(row, None, None), "error": call["error"]})
                continue
            extraction = sanitize_and_validate_extraction(row["text"], call["raw"])
            results.append(score_listing(row, call["raw"], extraction))
            if progress:
                print(f"  {model} [{index}/{len(rows)}] {row['id']}", file=sys.stderr)
            if pause_sec and model != ORACLE:
                sleep(pause_sec)

        summary = aggregate(results)
        price = prices.get(model)
        cost = None
        if price and rows:
            cost = (tokens_in * price["input_per_1m"] + tokens_out * price["output_per_1m"]) / 1_000_000 / len(rows)
        report["models"][model] = {
            "field_extraction_accuracy": summary["financial_accuracy"],
            "contract_accuracy": summary["contract_accuracy"],
            "evidence_accuracy": summary["quote_accuracy"],
            "hallucination_rate": summary["hallucination_rate"],
            "unknown_detection": summary["unknown_handling"],
            "json_validity": summary["json_validity"],
            "contradiction_recall": summary["contradiction_recall"],
            "latency_sec": statistics.median(latencies) if latencies else None,
            "cost_per_listing_usd": cost,
            "tokens_per_listing": ((tokens_in + tokens_out) / len(rows)) if rows and model != ORACLE else None,
            "errors": errors,
            "results": results,
        }
    return report


COLUMNS = [
    ("field_extraction_accuracy", "Field accuracy", "pct"),
    ("evidence_accuracy", "Evidence accuracy", "pct"),
    ("hallucination_rate", "Hallucination rate", "pct"),
    ("unknown_detection", "Unknown detection", "pct"),
    ("json_validity", "Valid JSON", "pct"),
    ("contradiction_recall", "Contradictions found", "pct"),
    ("latency_sec", "Latency (median, s)", "sec"),
    ("cost_per_listing_usd", "Cost / listing (USD)", "usd"),
]


def _fmt(value: Any, kind: str) -> str:
    if value is None:
        return "n/a"
    if kind == "pct":
        return pct(value)
    if kind == "sec":
        return f"{value:.2f}"
    return f"{value:.5f}"


def write_outputs(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Oracle-only runs get their own file names so they never overwrite or
    # look like a real benchmark.
    suffix = "_oracle" if set(report["models"]) == {ORACLE} else ""
    csv_path = out_dir / f"model_benchmark{suffix}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model"] + [key for key, _, _ in COLUMNS] + ["errors"])
        for model, data in report["models"].items():
            writer.writerow([model] + [data[key] for key, _, _ in COLUMNS] + [len(data["errors"])])

    md = [
        "# FlatHunt model benchmark (A1.2)",
        "",
        f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Sample: {len(report['sample_ids'])} listings, stratified by category: {', '.join(report['sample_ids'])}",
        "- Listings: evaluation/benchmark_sample_25.jsonl (in the repository). Per-field results: model_benchmark_details.csv.",
        "- Same prompt, JSON Schema, temperature 0 and Evidence Validator for every model.",
        "- Evidence accuracy counts the model's raw quotes that really occur in the listing (before the validator drops the rest).",
        "",
        "| Model | " + " | ".join(label for _, label, _ in COLUMNS) + " |",
        "|---|" + "---|" * len(COLUMNS),
    ]
    for model, data in report["models"].items():
        md.append(f"| {model} | " + " | ".join(_fmt(data[key], kind) for key, _, kind in COLUMNS) + " |")
    if any(m == ORACLE for m in report["models"]):
        md += ["", "> The oracle row answers from the gold labels; it only proves the harness works."]
    for model, data in report["models"].items():
        if data["errors"]:
            md += ["", f"### Errors: {model}", ""] + [f"- {e}" for e in data["errors"][:20]]
    details_path = out_dir / f"model_benchmark_details{suffix}.csv"
    with details_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "id", "category", "json_valid", "field", "ok", "model_value", "gold_value",
                         "quotes_verified", "quotes_total", "error"])
        for model, data in report["models"].items():
            for r in data["results"]:
                verified, total = r.get("quotes") or ("", "")
                if not r.get("fields"):
                    writer.writerow([model, r["id"], r["category"], r["json_valid"], "", "", "", "", "", "", r.get("error", "")])
                for path, field in (r.get("fields") or {}).items():
                    writer.writerow([model, r["id"], r["category"], r["json_valid"], path, field["ok"],
                                     json.dumps(field["pred"], ensure_ascii=False),
                                     json.dumps(field["gold"], ensure_ascii=False), verified, total, ""])
    md_path = out_dir / f"model_benchmark{suffix}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return csv_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FlatHunt model benchmark (A1.2).")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Model ids. Default: QWEN_MODEL plus BENCHMARK_MODELS from .env (space-separated).")
    parser.add_argument("--limit", type=int, default=None, help="Optional stratified subset of the sample.")
    parser.add_argument("--pause", type=float, default=0.0, help="Seconds between calls (free tier: try 10).")
    parser.add_argument("--prices", default=None, help="JSON file with per-model prices per 1M tokens.")
    parser.add_argument("--dataset", default=str(SAMPLE), help="Default: the fixed 25-listing sample.")
    parser.add_argument("--list-models", action="store_true", help="Print the models your API key can use.")
    parser.add_argument("--oracle", action="store_true", help="Self-check with gold answers, no network.")
    parser.add_argument("--out", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)

    if args.oracle:
        models = [ORACLE]
    else:
        if not get_settings().qwen_api_key:
            print("QWEN_API_KEY is not set. Add it to .env, or run with --oracle.", file=sys.stderr)
            return 2
        if args.list_models:
            print("\n".join(list_models()))
            return 0
        models = args.models or [get_settings().qwen_model] + os.getenv("BENCHMARK_MODELS", "").split()
        if len(models) < 3:
            print("Note: the spec asks for Qwen plus 2 alternatives (1 open-weight + 1 hosted). "
                  "Use --list-models to see what is available.", file=sys.stderr)

    prices = json.loads(Path(args.prices).read_text(encoding="utf-8")) if args.prices else None
    report = benchmark_models(args.dataset, models, limit=args.limit, prices=prices, progress=True,
                              pause_sec=args.pause)
    csv_path, md_path = write_outputs(report, Path(args.out))
    for model, data in report["models"].items():
        print(f"{model:40s} fields {_fmt(data['field_extraction_accuracy'], 'pct'):>7s}  "
              f"evidence {_fmt(data['evidence_accuracy'], 'pct'):>7s}  "
              f"json {_fmt(data['json_validity'], 'pct'):>7s}  latency {_fmt(data['latency_sec'], 'sec')} s")
    print(f"Report: {md_path}\nCSV:    {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
