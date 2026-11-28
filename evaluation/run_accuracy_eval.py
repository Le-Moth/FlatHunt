"""Function 36: full-pipeline accuracy on the 100 labelled listings (A3.1).

Pipeline per listing: clean text -> Qwen 3.8 27B -> Evidence Validator ->
grounded RAG (with its rule fallback). Scores against the gold labels and
checks the spec targets: financial fields >= 95 %, quote accuracy >= 98 %,
unknown handling >= 95 %, JSON validity = 100 %.

Usage (from the repository root):
  python -m evaluation.run_accuracy_eval              # live: needs QWEN_API_KEY
  python -m evaluation.run_accuracy_eval --limit 20   # quicker live run
  python -m evaluation.run_accuracy_eval --oracle     # self-check of the harness, no network

Writes evaluation/results/accuracy_report.md and accuracy_results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from backend.config import get_settings, load_market_config
from backend.services.evidence_validator import sanitize_and_validate_extraction
from backend.services.input_cleaner import normalize_listing_text
from backend.services.market_rag import retrieve_relevant_nuances, verify_nuances_with_qwen_rag
from backend.services.qwen_extractor import (
    AIInvalidSchemaError,
    AIServiceUnavailableError,
    build_extraction_prompt,
    call_qwen_api,
)
from evaluation.metrics import (
    DATASET,
    TARGETS,
    aggregate,
    load_dataset,
    oracle_response,
    pct,
    score_listing,
    stratified_sample,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _live_model(row: dict[str, Any], market: dict[str, Any]) -> dict[str, Any]:
    settings = get_settings()
    cleaned = normalize_listing_text(row["text"])["cleaned_text"]
    return call_qwen_api(
        build_extraction_prompt(cleaned, market),
        timeout_sec=settings.qwen_timeout_sec,
        max_retries=settings.qwen_max_retries,
    )


def _oracle_model(row: dict[str, Any], _market: dict[str, Any]) -> dict[str, Any]:
    return oracle_response(row)


def evaluate_full_dataset(
    dataset_path: str | Path = DATASET,
    *,
    limit: int | None = None,
    use_rag: bool = True,
    model: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
    market_id: str = "tbilisi_ge",
    progress: bool = False,
) -> dict[str, Any]:
    """Run the pipeline on the dataset and return {"summary", "results"}.

    model(row, market_config) must return the raw model JSON; it defaults to
    the live Qwen call. Pass evaluation.metrics.oracle_response wrapped as a
    model to check the harness without the network.
    """
    rows = load_dataset(dataset_path)
    if limit:
        rows = stratified_sample(rows, limit)
    market = load_market_config(market_id)
    model = model or _live_model

    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    for index, row in enumerate(rows, start=1):
        started = time.perf_counter()
        try:
            raw = model(row, market)
        except AIInvalidSchemaError as exc:
            results.append({**score_listing(row, None, None), "error": str(exc)})
            continue
        except AIServiceUnavailableError:
            raise  # an outage says nothing about accuracy: stop and tell the user
        latencies.append(time.perf_counter() - started)
        extraction = sanitize_and_validate_extraction(row["text"], raw)
        nuances = None
        if use_rag:
            docs = retrieve_relevant_nuances(row["text"], extraction, market_id)
            nuances = verify_nuances_with_qwen_rag(row["text"], docs)
        results.append(score_listing(row, raw, extraction, nuances))
        if progress:
            print(f"  [{index}/{len(rows)}] {row['id']} {row['category']}", file=sys.stderr)

    summary = aggregate(results)
    summary["avg_latency_sec"] = (sum(latencies) / len(latencies)) if latencies else None
    return {"summary": summary, "results": results}


def render_report(report: dict[str, Any], mode: str) -> str:
    s = report["summary"]
    lines = [
        "# FlatHunt accuracy report (A3.1)",
        "",
        f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Mode: **{mode}**",
        f"- Listings: {s['listings']} (synthetic, labelled by construction; see evaluation/build_dataset.py)",
        "",
    ]
    if mode == "oracle":
        lines += [
            "> Oracle mode answers from the gold labels. It checks the evaluation code,",
            "> not the model: every model metric should be 100 %. Do not quote these numbers.",
            "",
        ]
    lines += ["## Targets", "", "| Metric | Target | Result | |", "|---|---|---|---|"]
    for name, info in s["targets"].items():
        mark = "✅" if info["passed"] else "❌"
        lines.append(f"| {name.replace('_', ' ')} | ≥ {pct(info['target'])} | {pct(info['value'])} | {mark} |")
    lines += [
        "",
        "## Other metrics",
        "",
        f"- Contract fields accuracy: {pct(s['contract_accuracy'])}",
        f"- Hallucination rate (a value given where the listing says nothing): {pct(s['hallucination_rate'])}",
        f"- Claims dropped by the Evidence Validator: {s['dropped_claims']}",
        f"- Contradiction recall: {pct(s['contradiction_recall'])}; false alarms on listings without one: {pct(s['contradiction_false_positive_rate'])}",
    ]
    if "rag_recall" in s:
        lines += [
            f"- RAG recall of expected local nuances: {pct(s['rag_recall'])}",
            f"- RAG unexpected confirmed nuances: {s['rag_unexpected_confirmed']} (on clean listings: {s['rag_false_positives_on_clean']})",
            f"- RAG advisory notes (needs clarification, e.g. meter readings): {s['rag_advisory_notes']}",
            "",
            "> RAG recall is optimistic: the synthetic listings use wording close to the",
            "> knowledge-base triggers. Real listings with other wording will score lower.",
        ]
    if s.get("avg_latency_sec") is not None and mode != "oracle":
        lines.append(f"- Average model latency: {s['avg_latency_sec']:.2f} s per listing")
    lines += ["", "## By category", "", "| Category | Listings | Financial | Unknown handling | Quotes |", "|---|---|---|---|---|"]
    for name, cat in s["by_category"].items():
        lines.append(
            f"| {name} | {cat['listings']} | {pct(cat['financial_accuracy'])} | {pct(cat['unknown_handling'])} | {pct(cat['quote_accuracy'])} |"
        )
    failures = [
        (r["id"], path, f["pred"], f["gold"])
        for r in report["results"]
        for path, f in r.get("fields", {}).items()
        if not f["ok"]
    ]
    lines += ["", f"## Field errors ({len(failures)})", ""]
    if failures:
        lines += ["| Listing | Field | Model | Gold |", "|---|---|---|---|"]
        lines += [f"| {i} | {p} | {json.dumps(pr, ensure_ascii=False)} | {json.dumps(g, ensure_ascii=False)} |" for i, p, pr, g in failures[:80]]
        if len(failures) > 80:
            lines.append(f"| … | {len(failures) - 80} more in accuracy_results.json | | |")
    else:
        lines.append("None.")
    invalid = [r for r in report["results"] if not r["json_valid"]]
    if invalid:
        lines += ["", "## Invalid JSON responses", ""] + [f"- {r['id']}: {r.get('error', '')}" for r in invalid]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FlatHunt full-pipeline accuracy evaluation (A3.1).")
    parser.add_argument("--dataset", default=str(DATASET))
    parser.add_argument("--limit", type=int, default=None, help="Stratified sample size (default: all 100).")
    parser.add_argument("--no-rag", action="store_true", help="Skip the RAG step.")
    parser.add_argument("--oracle", action="store_true", help="Self-check the harness with gold answers (no network).")
    parser.add_argument("--out", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)

    if not args.oracle and not get_settings().qwen_api_key:
        print("QWEN_API_KEY is not set. Add it to .env, or run with --oracle to check the harness.", file=sys.stderr)
        return 2

    mode = "oracle" if args.oracle else f"live ({get_settings().qwen_model})"
    if args.oracle:
        # No network in oracle mode: RAG uses its deterministic rule fallback.
        from backend.services import market_rag

        def _offline(*_a: Any, **_k: Any) -> dict[str, Any]:
            raise AIServiceUnavailableError("oracle mode: no model calls")

        market_rag.call_qwen_json = _offline
    try:
        report = evaluate_full_dataset(
            args.dataset,
            limit=args.limit,
            use_rag=not args.no_rag,
            model=_oracle_model if args.oracle else None,
            progress=True,
        )
    except AIServiceUnavailableError as exc:
        print(f"Stopped: the model is unavailable ({exc}). No partial accuracy is reported.", file=sys.stderr)
        return 3

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_oracle" if args.oracle else ""
    (out / f"accuracy_report{suffix}.md").write_text(render_report(report, "oracle" if args.oracle else mode), encoding="utf-8")
    (out / f"accuracy_results{suffix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = report["summary"]
    for name, info in summary["targets"].items():
        print(f"{name:20s} target {pct(info['target']):>7s}  result {pct(info['value']):>7s}  {'PASS' if info['passed'] else 'FAIL'}")
    print(f"Report: {out / f'accuracy_report{suffix}.md'}")
    return 0 if all(info["passed"] for info in summary["targets"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
