"""Stage 5 tests: Red Flag Radar (T5.1)."""

from __future__ import annotations

import pytest

from backend.services.red_flag_radar import CATEGORIES, build_red_flag_radar, summarize_radar
from backend.services.true_cost_engine import calculate_true_cost

MARKET = {"currency": "GEL"}


def complex_fields() -> dict:
    """Conflicting utilities, last month instead of deposit, no lease, agent fee, cash."""
    return {
        "rent": {"amount": 900, "currency": "GEL", "period": "month", "status": "confirmed",
                 "evidence": "900 GEL per month", "quote_verified": True,
                 "quote_start_idx": 30, "quote_end_idx": 47},
        "deposit": {"amount": None, "multiplier_months": None, "type": "last_month_payment",
                    "status": "confirmed", "evidence": "Pay first and last month", "quote_verified": True},
        "utilities": {"status": "excluded", "amount": None, "evidence": "electricity and water are paid separately",
                      "quote_verified": True, "quote_start_idx": 80, "quote_end_idx": 121},
        "agency_fee": {"status": "excluded", "amount": None, "percent_of_rent": 100,
                       "evidence": "Agent fee 100%", "quote_verified": True},
        "advance_payment": {"months_required": 2, "amount": None, "status": "confirmed"},
        "contract_terms": {"min_term_months": 12, "formal_contract": "no", "payment_method": "cash_only",
                           "evidence": "No contract", "quote_verified": True},
        "amenities": {"area_sqm": None, "noise_info": None, "pets_allowed": False, "evidence_list": ["no pets"],
                      "quote_verified": True, "evidence": "no pets"},
        "contradictions": [
            {"field": "utilities", "quote_a": "all inclusive", "quote_b": "electricity and water are paid separately",
             "explanation": "Title and description disagree.", "quote_a_verified": True,
             "quote_a_start_idx": 5, "quote_a_end_idx": 18},
        ],
        "raw_risks": [
            {"type": "no_contract", "severity": "high", "evidence": "No contract",
             "explanation": "There is no written lease.", "quote_verified": True},
            {"type": "viewing_prepayment", "severity": "high", "evidence": "Pay for viewing: 20 GEL",
             "explanation": "Money is asked before a viewing.", "quote_verified": True},
        ],
    }


RAG = [
    {"kb_doc_id": "NUANCE_NO_CONTRACT_01", "title": "Refusal to sign a formal lease", "severity": "high",
     "evidence_quote": "No contract", "evidence_start_idx": 150, "evidence_end_idx": 161,
     "explanation": "No lease.", "impact": "Hard to prove payments.",
     "questions_to_ask": ["Will you sign a written lease?"], "confidence": 0.9, "status": "confirmed"},
    {"kb_doc_id": "NUANCE_CASH_ONLY_07", "title": "Cash-only payments without a receipt", "severity": "high",
     "evidence_quote": "cash only", "evidence_start_idx": 163, "evidence_end_idx": 172,
     "explanation": "Cash only.", "impact": "No payment trail.",
     "questions_to_ask": ["Can I pay by bank transfer?"], "confidence": 0.9, "status": "confirmed"},
]

COMMUTE_FAR = {"avg_one_way_minutes": 55.0, "monthly_commute_hours": 39.7,
               "monthly_transport_cost": 40.0, "route_confidence": "estimated_distance", "unknown_points": []}


def _radar(fields=None, rag=None, commute=None):
    fields = fields or complex_fields()
    commute = commute if commute is not None else COMMUTE_FAR
    cost = calculate_true_cost(fields, commute, 0)
    return build_red_flag_radar(fields, cost, RAG if rag is None else rag, MARKET, commute_metrics=commute)


def test_complex_listing_hits_at_least_three_categories_without_duplicates():
    """Spec check for T5.1."""
    flags = _radar()
    categories = {flag["category"] for flag in flags}

    assert len(categories) >= 3
    keys = [(f["category"], " ".join(str(f["evidence_quote"] or f["title"]).lower().split())) for f in flags]
    assert len(keys) == len(set(keys))
    assert len({f["id"] for f in flags}) == len(flags)


def test_all_categories_are_valid():
    assert {flag["category"] for flag in _radar()} <= set(CATEGORIES)


def test_high_move_in_cost_flag():
    flag = next(f for f in _radar() if f["title"] == "High move-in cost")

    # 900 first month + 900 last month + 900 agent fee = 2700 = 3.0x rent
    assert flag["category"] == "Financial"
    assert flag["severity"] == "high"
    assert "2,700 GEL" in flag["explanation"]
    assert "3.0×" in flag["explanation"]
    assert flag["evidence_quote"] == "900 GEL per month"


def test_agent_fee_of_a_full_month_is_high():
    flag = next(f for f in _radar() if f["title"] == "Non-refundable agent fee")
    assert flag["severity"] == "high"


def test_hidden_utilities_flag_keeps_quote_offsets():
    flag = next(f for f in _radar() if f["title"] == "Hidden monthly costs")
    assert (flag["evidence_start_idx"], flag["evidence_end_idx"]) == (80, 121)


def test_contradiction_becomes_information_flag():
    flag = next(f for f in _radar() if f["title"].startswith("Contradiction"))

    assert flag["category"] == "Information"
    assert flag["evidence_quote"] == "all inclusive"
    assert flag["questions_to_ask"]


def test_rag_flags_go_to_realtor_category_with_kb_ids():
    rag = [f for f in _radar() if f["source"] == "rag_mentality"]

    assert {f["kb_doc_id"] for f in rag} == {"NUANCE_NO_CONTRACT_01", "NUANCE_CASH_ONLY_07"}
    assert all(f["category"] == "Realtor & Mentality" for f in rag)
    assert all(f["questions_to_ask"] for f in rag)


def test_qwen_risk_with_same_quote_as_rag_is_merged():
    flags = _radar()
    no_contract = [f for f in flags if (f["evidence_quote"] or "").lower() == "no contract"]

    assert len(no_contract) == 1
    assert no_contract[0]["source"] == "rag_mentality"


def test_qwen_risk_is_routed_by_type():
    viewing = next(f for f in _radar() if f["source"] == "qwen")
    assert viewing["category"] == "Verification"
    assert viewing["evidence_quote"] == "Pay for viewing: 20 GEL"


def test_lifestyle_flags():
    titles = {f["title"] for f in _radar()}
    assert "Long commute" in titles
    assert "No pets allowed" in titles


def test_long_minimum_term_is_a_contract_flag():
    flag = next(f for f in _radar() if f["title"].startswith("Long minimum term"))
    assert flag["category"] == "Contract"


def test_unknown_address_is_a_verification_flag():
    unknown = {"avg_one_way_minutes": None, "monthly_commute_hours": None,
               "monthly_transport_cost": None, "route_confidence": "unknown", "unknown_points": []}
    flags = _radar(commute=unknown)

    assert any(f["title"] == "Exact address not given" and f["category"] == "Verification" for f in flags)
    assert any(f["rule_id"] == "unknown_transport" for f in flags)


def test_sorted_by_severity_first():
    order = {"high": 3, "medium": 2, "low": 1}
    severities = [order[f["severity"]] for f in _radar()]
    assert severities == sorted(severities, reverse=True)


def test_python_flags_keep_their_numbers_next_to_rag():
    """A RAG card about fees must not hide the concrete fee amount."""
    rag = RAG + [{"kb_doc_id": "NUANCE_REALTOR_HIDDEN_FEE_04", "title": "Hidden or double realtor commission",
                  "severity": "high", "evidence_quote": "Agent fee 100%", "explanation": "x", "impact": "y",
                  "questions_to_ask": ["Who pays the agent?"], "confidence": 0.9, "status": "confirmed"}]
    flags = _radar(rag=rag)
    titles = {f["title"] for f in flags}

    assert "Non-refundable agent fee" in titles
    assert "Hidden or double realtor commission" in titles
    assert "Hidden monthly costs" in titles


def test_lease_unclear_is_dropped_when_rag_confirms_no_contract():
    fields = complex_fields()
    fields["contract_terms"]["formal_contract"] = "unclear"
    assert "Lease terms not stated" not in {f["title"] for f in _radar(fields=fields)}


def test_clean_listing_has_no_red_flags():
    fields = {
        "rent": {"amount": 1500, "currency": "GEL", "period": "month", "status": "confirmed"},
        "deposit": {"amount": 1500, "multiplier_months": 1, "type": "refundable_deposit", "status": "confirmed"},
        "utilities": {"status": "included", "amount": None},
        "agency_fee": {"status": "none", "amount": None, "percent_of_rent": None},
        "advance_payment": {"months_required": None, "amount": None, "status": "unknown"},
        "contract_terms": {"min_term_months": 6, "formal_contract": "yes", "payment_method": "bank"},
        "amenities": {"area_sqm": 60, "noise_info": "quiet courtyard", "pets_allowed": True, "evidence_list": []},
        "contradictions": [],
        "raw_risks": [],
    }
    commute = {"avg_one_way_minutes": 20.0, "monthly_commute_hours": 14.4,
               "monthly_transport_cost": 40.0, "route_confidence": "estimated_distance", "unknown_points": []}

    assert _radar(fields=fields, rag=[], commute=commute) == []


def test_ids_are_stable():
    assert [f["id"] for f in _radar()] == [f["id"] for f in _radar()]


def test_summary_counts():
    summary = summarize_radar(_radar())

    assert summary["total"] == len(_radar())
    assert summary["max_severity"] == "high"
    assert set(summary["by_category"]) == set(CATEGORIES)


def test_rejects_non_dict():
    with pytest.raises(ValueError):
        build_red_flag_radar([], {}, [], MARKET)  # type: ignore[arg-type]


def test_works_with_missing_inputs():
    flags = build_red_flag_radar({}, None, None, None)
    assert isinstance(flags, list)
