"""Stage 3 tests: knowledge base (T3.1) and grounded RAG engine (T3.2)."""

from __future__ import annotations

import json

import pytest

from backend.services import market_rag
from backend.services.market_rag import (
    clear_knowledge_base_cache,
    load_knowledge_base,
    retrieve_relevant_nuances,
    verify_nuances_with_qwen_rag,
)
from backend.services.qwen_extractor import AIServiceUnavailableError

REQUIRED_CARDS = {
    "NUANCE_NO_CONTRACT_01",
    "NUANCE_LAST_MONTH_VS_DEPOSIT_02",
    "NUANCE_DOUBLE_DEPOSIT_03",
    "NUANCE_REALTOR_HIDDEN_FEE_04",
    "NUANCE_REALTOR_FAKE_OWNER_05",
    "NUANCE_INFO_AGENCY_SCAM_06",
    "NUANCE_CASH_ONLY_07",
    "NUANCE_UTILITIES_OLD_DEBT_08",
    "NUANCE_SEASONAL_PRICE_HIKE_09",
    "NUANCE_EARLY_EXIT_FORFEIT_10",
    "NUANCE_ADVANCE_3_6_MONTHS_11",
    "NUANCE_BAIT_AND_SWITCH_12",
}

# Spec acceptance phrase for T3.2: "payment for the first and last month, no contract".
SPEC_LISTING = (
    "Cozy 1-bedroom apartment for rent in Saburtalo, 900 GEL per month. "
    "Pay first and last month before moving in, no contract."
)

RISKY_LISTING = (
    "Cozy 1-bedroom apartment for rent in Saburtalo, 900 GEL per month. "
    "Pay first and last month before moving in, no contract. "
    "Utilities by meter, cash only."
)

# The spec's own acceptance phrase (T3.2) is in Russian, because many Tbilisi
# listings are. This sample checks multilingual retrieval, not UI language.
RISKY_LISTING_RU = (
    "Сдаётся квартира в Сабуртало, 900 GEL в месяц. "
    "Оплата за первый и последний месяц, без договора."
)

CLEAN_LISTING = (
    "Bright 2-bedroom apartment for rent in Vake, 1500 GEL per month. "
    "A written lease is signed with the landlord for 12 months. "
    "Utilities are included in the rent. Refundable deposit equal to one month, "
    "returned at move-out. Payment by bank transfer."
)


@pytest.fixture(autouse=True)
def _fresh_kb():
    clear_knowledge_base_cache()
    yield
    clear_knowledge_base_cache()


@pytest.fixture()
def qwen_down(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AIServiceUnavailableError("Qwen is unavailable after 3 attempts.")

    monkeypatch.setattr(market_rag, "call_qwen_json", boom)


def _fake_qwen(monkeypatch, matched_nuances):
    captured: dict = {}

    def fake(messages, schema, **kwargs):
        captured["messages"] = messages
        captured["schema"] = schema
        captured["kwargs"] = kwargs
        return {"matched_nuances": matched_nuances}

    monkeypatch.setattr(market_rag, "call_qwen_json", fake)
    return captured


# ---------------------------------------------------------------- T3.1: KB


def test_knowledge_base_has_all_required_cards():
    docs = load_knowledge_base("tbilisi_ge")
    ids = {doc["doc_id"] for doc in docs}

    assert len(docs) >= 12
    assert REQUIRED_CARDS <= ids


def test_knowledge_base_includes_global_cards():
    docs = load_knowledge_base("tbilisi_ge")
    assert any(doc["market_id"] == "global" for doc in docs)


def test_every_card_follows_the_spec_format():
    for doc in load_knowledge_base("tbilisi_ge"):
        for field in market_rag.REQUIRED_DOC_FIELDS:
            assert doc[field], (doc["doc_id"], field)
        assert doc["risk_severity"] in {"low", "medium", "high"}
        assert "not legal advice" in doc["disclaimer"].lower()


def test_cards_never_give_legal_verdicts():
    for doc in load_knowledge_base("tbilisi_ge"):
        text = " ".join(
            [doc["title"], doc["mentality_context"], doc["financial_or_life_impact"]]
        ).lower()
        assert "illegal" not in text
        assert "scammer" not in text


def test_unknown_market_raises():
    with pytest.raises(ValueError):
        load_knowledge_base("atlantis_xx")


def test_kb_rejects_duplicate_ids(monkeypatch, tmp_path):
    card = load_knowledge_base("tbilisi_ge")[0]
    path = tmp_path / "kb.json"
    path.write_text(json.dumps([card, card]), encoding="utf-8")
    monkeypatch.setattr(market_rag, "KB_PATH", path)
    clear_knowledge_base_cache()

    with pytest.raises(ValueError, match="unique"):
        load_knowledge_base("tbilisi_ge")


def test_kb_rejects_broken_json(monkeypatch, tmp_path):
    path = tmp_path / "kb.json"
    path.write_text("{oops", encoding="utf-8")
    monkeypatch.setattr(market_rag, "KB_PATH", path)
    clear_knowledge_base_cache()

    with pytest.raises(ValueError, match="invalid JSON"):
        load_knowledge_base("tbilisi_ge")


def test_load_returns_independent_copies():
    first = load_knowledge_base("tbilisi_ge")
    first[0]["title"] = "mutated"
    assert load_knowledge_base("tbilisi_ge")[0]["title"] != "mutated"


# ------------------------------------------------------- T3.2: retrieval


def test_first_last_month_and_no_contract_are_top_two():
    """Spec acceptance check for T3.2."""
    results = retrieve_relevant_nuances(SPEC_LISTING, None, "tbilisi_ge")
    top_two = {item["doc_id"] for item in results[:2]}

    assert top_two == {"NUANCE_NO_CONTRACT_01", "NUANCE_LAST_MONTH_VS_DEPOSIT_02"}


def test_severe_risks_outrank_minor_ones_in_busy_listing():
    """With several signals, high-severity cards beat a medium utilities card."""
    results = retrieve_relevant_nuances(RISKY_LISTING, None, "tbilisi_ge", top_k=10)
    order = [item["doc_id"] for item in results]

    assert order.index("NUANCE_NO_CONTRACT_01") < order.index("NUANCE_UTILITIES_OLD_DEBT_08")
    assert order.index("NUANCE_CASH_ONLY_07") < order.index("NUANCE_UTILITIES_OLD_DEBT_08")
    assert results[0]["doc_id"] == "NUANCE_LAST_MONTH_VS_DEPOSIT_02"


def test_spec_acceptance_phrase_in_russian_listing():
    results = retrieve_relevant_nuances(RISKY_LISTING_RU, None, "tbilisi_ge")
    top_two = {item["doc_id"] for item in results[:2]}

    assert top_two == {"NUANCE_NO_CONTRACT_01", "NUANCE_LAST_MONTH_VS_DEPOSIT_02"}


def test_clean_listing_has_no_false_positives():
    assert retrieve_relevant_nuances(CLEAN_LISTING, None, "tbilisi_ge") == []


def test_structural_signals_raise_cards_without_trigger_words():
    extracted = {
        "deposit": {"type": "last_month_payment"},
        "contract_terms": {"formal_contract": "no", "payment_method": "bank"},
        "realtor_signals": {"listed_by": "agent"},
        "agency_fee": {"status": "unknown"},
    }
    results = retrieve_relevant_nuances(CLEAN_LISTING, extracted, "tbilisi_ge")
    ids = {item["doc_id"] for item in results}

    assert "NUANCE_LAST_MONTH_VS_DEPOSIT_02" in ids
    assert "NUANCE_NO_CONTRACT_01" in ids
    assert "NUANCE_REALTOR_HIDDEN_FEE_04" in ids
    hidden_fee = next(i for i in results if i["doc_id"] == "NUANCE_REALTOR_HIDDEN_FEE_04")
    assert "agent with unstated fee" in hidden_fee["structural_signals"]


def test_retrieval_reports_scores_and_triggers():
    results = retrieve_relevant_nuances(RISKY_LISTING, None, "tbilisi_ge")

    for item in results:
        assert 0.25 <= item["retrieval_score"] <= 1.0
    no_contract = next(i for i in results if i["doc_id"] == "NUANCE_NO_CONTRACT_01")
    assert "no contract" in no_contract["matched_triggers"]


def test_retrieval_respects_top_k():
    assert len(retrieve_relevant_nuances(RISKY_LISTING, None, "tbilisi_ge", top_k=2)) == 2


def test_retrieval_is_deterministic():
    first = retrieve_relevant_nuances(RISKY_LISTING, None, "tbilisi_ge")
    second = retrieve_relevant_nuances(RISKY_LISTING, None, "tbilisi_ge")
    assert first == second


@pytest.mark.parametrize("text", ["", "   "])
def test_retrieval_rejects_empty_text(text):
    with pytest.raises(ValueError):
        retrieve_relevant_nuances(text, None, "tbilisi_ge")


def test_retrieval_rejects_bad_top_k():
    with pytest.raises(ValueError):
        retrieve_relevant_nuances(RISKY_LISTING, None, "tbilisi_ge", top_k=0)


# ------------------------------------------- T3.2: grounded Qwen verification


def test_qwen_confirmed_nuance_keeps_verified_quote(monkeypatch):
    docs = retrieve_relevant_nuances(RISKY_LISTING, None, "tbilisi_ge")
    captured = _fake_qwen(
        monkeypatch,
        [
            {
                "kb_doc_id": "NUANCE_NO_CONTRACT_01",
                "status": "confirmed",
                "evidence_quote": "no contract",
                "explanation": "The listing says there is no contract.",
                "confidence": 0.9,
            }
        ],
    )

    result = verify_nuances_with_qwen_rag(RISKY_LISTING, docs)

    assert len(result) == 1
    item = result[0]
    assert item["source"] == "qwen_rag"
    assert item["evidence_verified"] is True
    start, end = item["evidence_start_idx"], item["evidence_end_idx"]
    assert RISKY_LISTING[start:end] == item["evidence_quote"]
    assert item["questions_to_ask"]
    # Grounded RAG: only the listing and the retrieved cards go to the model.
    user = captured["messages"][1]["content"]
    assert "<<<LISTING_START>>>" in user
    assert "NUANCE_NO_CONTRACT_01" in user


def test_qwen_hallucinated_quote_is_dropped(monkeypatch):
    docs = retrieve_relevant_nuances(RISKY_LISTING, None, "tbilisi_ge")
    _fake_qwen(
        monkeypatch,
        [
            {
                "kb_doc_id": "NUANCE_CASH_ONLY_07",
                "status": "confirmed",
                "evidence_quote": "cash only, no receipts ever",
                "explanation": "Invented quote.",
                "confidence": 0.9,
            }
        ],
    )

    assert verify_nuances_with_qwen_rag(RISKY_LISTING, docs) == []


def test_qwen_cannot_invent_a_card(monkeypatch):
    docs = retrieve_relevant_nuances(RISKY_LISTING, None, "tbilisi_ge")
    _fake_qwen(
        monkeypatch,
        [
            {
                "kb_doc_id": "NUANCE_MADE_UP_99",
                "status": "confirmed",
                "evidence_quote": "no contract",
                "explanation": "Card that was never retrieved.",
                "confidence": 0.9,
            }
        ],
    )

    assert verify_nuances_with_qwen_rag(RISKY_LISTING, docs) == []


def test_confirmed_without_quote_is_dropped(monkeypatch):
    docs = retrieve_relevant_nuances(RISKY_LISTING, None, "tbilisi_ge")
    _fake_qwen(
        monkeypatch,
        [
            {
                "kb_doc_id": "NUANCE_NO_CONTRACT_01",
                "status": "confirmed",
                "evidence_quote": None,
                "explanation": "No evidence, no fact.",
                "confidence": 0.9,
            }
        ],
    )

    assert verify_nuances_with_qwen_rag(RISKY_LISTING, docs) == []


def test_needs_clarification_without_quote_is_kept(monkeypatch):
    extracted = {"realtor_signals": {"listed_by": "agent"}, "agency_fee": {"status": "unknown"}}
    text = "Studio for rent in Vake, 800 GEL per month. Contact our agency for viewing."
    docs = retrieve_relevant_nuances(text, extracted, "tbilisi_ge")
    _fake_qwen(
        monkeypatch,
        [
            {
                "kb_doc_id": "NUANCE_REALTOR_HIDDEN_FEE_04",
                "status": "needs_clarification",
                "evidence_quote": None,
                "explanation": "An agency is involved but the fee is not stated.",
                "confidence": 1.7,
            }
        ],
    )

    result = verify_nuances_with_qwen_rag(text, docs)

    assert len(result) == 1
    assert result[0]["status"] == "needs_clarification"
    assert result[0]["evidence_quote"] is None
    assert result[0]["confidence"] == 1.0  # clamped to [0, 1]


def test_fallback_when_qwen_is_down(qwen_down):
    docs = retrieve_relevant_nuances(RISKY_LISTING, None, "tbilisi_ge")
    result = verify_nuances_with_qwen_rag(RISKY_LISTING, docs)
    ids = {item["kb_doc_id"] for item in result}

    assert {"NUANCE_NO_CONTRACT_01", "NUANCE_LAST_MONTH_VS_DEPOSIT_02"} <= ids
    for item in result:
        assert item["source"] == "rag_rule_fallback"
        if item["evidence_quote"]:
            start, end = item["evidence_start_idx"], item["evidence_end_idx"]
            assert RISKY_LISTING[start:end] == item["evidence_quote"]


def test_fallback_on_clean_listing_is_empty(qwen_down):
    docs = retrieve_relevant_nuances(CLEAN_LISTING, None, "tbilisi_ge")
    assert verify_nuances_with_qwen_rag(CLEAN_LISTING, docs) == []


def test_no_retrieved_docs_skips_the_model(monkeypatch):
    def must_not_run(*_args, **_kwargs):
        raise AssertionError("Qwen must not be called without retrieved cards")

    monkeypatch.setattr(market_rag, "call_qwen_json", must_not_run)
    assert verify_nuances_with_qwen_rag(CLEAN_LISTING, []) == []
