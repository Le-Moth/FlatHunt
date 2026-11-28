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


# ------------------------------------------- free-tier runs, files for reviewers


def test_benchmark_sample_file_is_the_committed_25():
    sample = load_dataset(run_model_benchmark.SAMPLE)
    by_id = {row["id"]: row for row in DATASET}
    assert len(sample) == 25
    assert all(row == by_id[row["id"]] for row in sample)  # same listings and labels as the 100
    assert sample == stratified_sample(DATASET, 25)
    assert {row["category"] for row in sample} == {row["category"] for row in DATASET}


def test_accuracy_waits_on_rate_limit_then_continues(tmp_path):
    from backend.services.qwen_extractor import AIServiceUnavailableError

    rows = stratified_sample(DATASET, 4)
    calls = {"n": 0}

    def flaky(row, _market):
        calls["n"] += 1
        if calls["n"] == 2:  # one 429-like failure on the second listing
            raise AIServiceUnavailableError("rate limited")
        return oracle_response(row)

    waits: list[float] = []
    report = run_accuracy_eval.evaluate_full_dataset(
        run_accuracy_eval.DATASET, limit=4, use_rag=False, model=flaky,
        wait_on_limit_sec=30, pause_sec=5, sleep=waits.append,
        checkpoint=tmp_path / "cp.jsonl",
    )
    assert report["summary"]["financial_accuracy"] == 1.0
    assert 30 in waits and waits.count(5) == len(rows) - 1
    assert len((tmp_path / "cp.jsonl").read_text(encoding="utf-8").splitlines()) == 4


def test_accuracy_stops_after_too_many_waits_and_resumes(tmp_path):
    from backend.services.qwen_extractor import AIServiceUnavailableError

    state = {"down_after": 2, "calls": 0}

    def model(row, _market):
        state["calls"] += 1
        if state["down_after"] is not None and state["calls"] > state["down_after"]:
            raise AIServiceUnavailableError("down")
        return oracle_response(row)

    checkpoint = tmp_path / "cp.jsonl"
    kwargs = dict(limit=5, use_rag=False, model=model, wait_on_limit_sec=1, max_waits=2,
                  sleep=lambda _s: None, checkpoint=checkpoint)
    with pytest.raises(AIServiceUnavailableError):
        run_accuracy_eval.evaluate_full_dataset(run_accuracy_eval.DATASET, **kwargs)
    assert len(checkpoint.read_text(encoding="utf-8").splitlines()) == 2  # finished listings kept

    state.update(down_after=None, calls=0)
    report = run_accuracy_eval.evaluate_full_dataset(run_accuracy_eval.DATASET, resume=True, **kwargs)
    assert state["calls"] == 3  # only the 3 unfinished listings were re-run
    assert report["summary"]["listings"] == 5
    assert report["summary"]["financial_accuracy"] == 1.0


def test_accuracy_detail_tables(tmp_path):
    report = run_accuracy_eval.evaluate_full_dataset(
        run_accuracy_eval.DATASET, limit=6, use_rag=False, model=lambda row, _m: oracle_response(row))
    listing_csv, field_csv = run_accuracy_eval.write_details(report, tmp_path)
    assert len(listing_csv.read_text(encoding="utf-8").splitlines()) == 7
    fields = field_csv.read_text(encoding="utf-8").splitlines()
    assert fields[0] == "id,category,field,ok,model_value,gold_value"
    assert len(fields) > 6 * 10


def test_benchmark_writes_details_and_pauses(tmp_path, monkeypatch):
    monkeypatch.setattr(run_model_benchmark, "_client", lambda: FakeClient())
    pauses: list[float] = []
    report = run_model_benchmark.benchmark_models(
        run_model_benchmark.SAMPLE, ["good"], limit=4, pause_sec=10, sleep=pauses.append)
    assert pauses == [10] * 4
    run_model_benchmark.write_outputs(report, tmp_path)
    details = (tmp_path / "model_benchmark_details.csv").read_text(encoding="utf-8").splitlines()
    assert details[0].startswith("model,id,category,json_valid,field,ok")
    assert all(line.startswith("good,") for line in details[1:])
    assert "benchmark_sample_25.jsonl" in (tmp_path / "model_benchmark.md").read_text(encoding="utf-8")
