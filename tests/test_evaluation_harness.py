"""Stage 8: the evaluation code must reward good answers and punish bad ones."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from backend.services.evidence_validator import sanitize_and_validate_extraction
from evaluation import build_dataset, run_accuracy_eval, run_model_benchmark
from evaluation.metrics import aggregate, load_dataset, oracle_response, score_listing, stratified_sample

DATASET = load_dataset()


def _score(row, raw):
    return score_listing(row, raw, sanitize_and_validate_extraction(row["text"], raw))


def test_dataset_file_is_current_and_complete():
    assert build_dataset.main(["--check"]) == 0
    assert len(DATASET) == 100
    assert len({row["id"] for row in DATASET}) == 100
    categories = {row["category"] for row in DATASET}
    assert {"standard", "short", "informal", "multilingual", "contradiction", "realtor_trap", "clean"} <= categories
    assert {row["language"] for row in DATASET} == {"en", "ru", "mixed"}


def test_every_gold_quote_is_in_its_text():
    for row in DATASET:
        for quote in row["gold"]["evidence"].values():
            assert quote in row["text"], (row["id"], quote)


def test_oracle_scores_100_percent():
    summary = aggregate([_score(row, oracle_response(row)) for row in DATASET])
    for name in ("financial_accuracy", "contract_accuracy", "unknown_handling", "quote_accuracy",
                 "json_validity", "contradiction_recall"):
        assert summary[name] == 1.0, name
    assert summary["hallucination_rate"] == 0.0
    assert all(item["passed"] for item in summary["targets"].values())


def test_zero_instead_of_unknown_is_punished():
    row = next(r for r in DATASET if r["category"] == "short")
    raw = oracle_response(row)
    raw["utilities"] = {"status": "excluded", "amount": 0, "evidence": row["gold"]["evidence"]["rent"]}
    result = _score(row, raw)
    assert result["unknown"][0] < result["unknown"][1]
    assert result["hallucinated_fields"] >= 1


def test_invented_quote_lowers_quote_accuracy():
    row = DATASET[0]
    raw = oracle_response(row)
    raw["raw_risks"] = [{"type": "x", "severity": "low", "evidence": "pool on the roof", "explanation": "made up"}]
    verified, total = _score(row, raw)["quotes"]
    assert verified == total - 1


def test_wrong_amount_lowers_financial_accuracy():
    row = next(r for r in DATASET if r["category"] == "clean")
    raw = oracle_response(row)
    raw["rent"]["amount"] = raw["rent"]["amount"] + 100
    ok, total = _score(row, raw)["financial"]
    assert ok < total


def test_invalid_json_counts_against_validity():
    rows = DATASET[:4]
    results = [_score(r, oracle_response(r)) for r in rows[:3]] + [score_listing(rows[3], None, None)]
    summary = aggregate(results)
    assert summary["json_validity"] == 0.75
    assert summary["targets"]["json_validity"]["passed"] is False


def test_missed_contradiction_lowers_recall():
    rows = [r for r in DATASET if r["gold"]["contradiction_fields"]][:2]
    raws = [oracle_response(r) for r in rows]
    raws[0]["contradictions"] = []
    summary = aggregate([_score(r, raw) for r, raw in zip(rows, raws)])
    assert summary["contradiction_recall"] == 0.5


def test_stratified_sample_covers_categories():
    sample = stratified_sample(DATASET, 25)
    assert len(sample) == 25
    assert {r["category"] for r in sample} == {r["category"] for r in DATASET}
    assert stratified_sample(DATASET, 25) == sample  # deterministic


def test_accuracy_eval_oracle_end_to_end(tmp_path, monkeypatch):
    from backend.services import market_rag
    from backend.services.qwen_extractor import AIServiceUnavailableError

    monkeypatch.setattr(market_rag, "call_qwen_json",
                        lambda *_a, **_k: (_ for _ in ()).throw(AIServiceUnavailableError("offline")))
    code = run_accuracy_eval.main(["--oracle", "--limit", "16", "--out", str(tmp_path)])
    assert code == 0
    report = (tmp_path / "accuracy_report_oracle.md").read_text(encoding="utf-8")
    assert "Oracle mode answers from the gold labels" in report
    data = json.loads((tmp_path / "accuracy_results_oracle.json").read_text(encoding="utf-8"))
    assert data["summary"]["listings"] == 16
    assert data["summary"]["rag_false_positives_on_clean"] == 0


def test_accuracy_eval_refuses_without_key(monkeypatch, tmp_path):
    monkeypatch.setenv("QWEN_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    from backend.config import get_settings

    get_settings.cache_clear()
    assert run_accuracy_eval.main(["--out", str(tmp_path)]) == 2
    assert not list(tmp_path.iterdir())


def test_benchmark_oracle_writes_separate_files(tmp_path):
    assert run_model_benchmark.main(["--oracle", "--limit", "8", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "model_benchmark_oracle.md").exists()
    assert not (tmp_path / "model_benchmark.md").exists()
    assert "only proves the harness works" in (tmp_path / "model_benchmark_oracle.md").read_text(encoding="utf-8")


class FakeClient:
    """Mimics openai.OpenAI for the benchmark: fixed answers and token usage."""

    def __init__(self, broken_every=0):
        self.count = 0
        self.broken_every = broken_every
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.count += 1
        user = kwargs["messages"][1]["content"]
        row = next(r for r in DATASET if r["text"] in user)
        content = json.dumps(oracle_response(row), ensure_ascii=False)
        if self.broken_every and self.count % self.broken_every == 0:
            content = "Sorry, I cannot help with that."
        assert kwargs["temperature"] == 0.0
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500),
        )


def test_benchmark_metrics_and_cost(monkeypatch):
    clients = {"good": FakeClient(), "flaky": FakeClient(broken_every=4)}
    current = {"name": None}
    monkeypatch.setattr(run_model_benchmark, "_client", lambda: clients[current["name"]])

    def run(model):
        current["name"] = model
        return run_model_benchmark.benchmark_models(
            run_model_benchmark.DATASET, [model], limit=8,
            prices={"good": {"input_per_1m": 0.2, "output_per_1m": 0.6}},
        )["models"][model]

    good = run("good")
    assert good["json_validity"] == 1.0
    assert good["field_extraction_accuracy"] == 1.0
    # (1000 * 0.2 + 500 * 0.6) / 1e6 = 0.0005 USD per listing
    assert good["cost_per_listing_usd"] == pytest.approx(0.0005)
    assert good["tokens_per_listing"] == 1500

    flaky = run("flaky")
    assert flaky["json_validity"] == 0.75
    assert flaky["cost_per_listing_usd"] is None  # no price given: never guessed
    assert len(flaky["errors"]) == 2
