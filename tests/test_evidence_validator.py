from __future__ import annotations

import copy

import pytest

from backend.services.evidence_validator import (
    sanitize_and_validate_extraction,
    verify_quote_in_text,
)
from conftest import VALID_LISTING, make_valid_extraction


def test_exact_quote_returns_original_indices():
    text = "Квартира 1200 GEL в месяц."
    result = verify_quote_in_text(text, "1200 GEL")

    assert result == {
        "verified": True,
        "start_idx": 9,
        "end_idx": 17,
        "match_type": "exact",
    }


def test_exact_quote_is_case_insensitive():
    result = verify_quote_in_text("Flat 1200 GEL per month", "1200 gel")

    assert result["verified"] is True
    assert result["match_type"] == "exact"
    assert result["start_idx"] == 5
    assert result["end_idx"] == 13


def test_quote_with_extra_whitespace_is_normalized():
    text = "1200  GEL\nв месяц"
    result = verify_quote_in_text(text, "1200 GEL в месяц")

    assert result["verified"] is True
    assert result["match_type"] == "normalized"
    assert result["start_idx"] == 0
    assert result["end_idx"] == len(text)


def test_quote_survives_html_tags():
    text = "Сдаётся <b>квартира</b> в Тбилиси"
    result = verify_quote_in_text(text, "Сдаётся квартира в Тбилиси")

    assert result["verified"] is True
    assert result["match_type"] == "normalized"
    assert result["start_idx"] == 0
    assert result["end_idx"] == len(text)


def test_hallucinated_quote_is_not_found():
    result = verify_quote_in_text("Квартира 1200 GEL", "999 USD с бассейном")

    assert result == {
        "verified": False,
        "start_idx": None,
        "end_idx": None,
        "match_type": "not_found",
    }


@pytest.mark.parametrize("quote", ["", "   ", None])
def test_empty_quote_is_not_found(quote):
    assert verify_quote_in_text("Квартира 1200 GEL", quote)["verified"] is False


def test_sanitize_keeps_fully_verified_extraction(valid_extraction):
    result = sanitize_and_validate_extraction(VALID_LISTING, valid_extraction)

    assert result["rent"]["amount"] == 1200
    assert result["rent"]["currency"] == "GEL"
    assert result["rent"]["quote_verified"] is True
    assert result["rent"]["quote_start_idx"] is not None
    assert result["deposit"]["quote_verified"] is True
    assert result["agency_fee"]["amount"] == 600
    assert result["contract_terms"]["formal_contract"] == "no"
    assert result["realtor_signals"]["hidden_agent_phrases"] == [
        "без договора",
        "только наличными",
    ]
    assert len(result["amenities"]["verified_evidence"]) == 2
    assert len(result["raw_risks"]) == 1
    assert result["warnings"] == []
    assert result["evidence_summary"]["checked_quotes"] == 11
    assert result["evidence_summary"]["verified_quotes"] == 11
    assert result["evidence_summary"]["dropped_claims"] == 0


def test_fake_rent_is_reset_to_unknown(valid_extraction):
    valid_extraction["rent"] = {
        "amount": 999,
        "currency": "USD",
        "period": "month",
        "status": "confirmed",
        "evidence": "999 USD в месяц",
    }

    result = sanitize_and_validate_extraction(VALID_LISTING, valid_extraction)

    assert result["rent"]["amount"] is None
    assert result["rent"]["currency"] is None
    assert result["rent"]["period"] is None
    assert result["rent"]["status"] == "unknown"
    assert result["rent"]["quote_verified"] is False
    assert result["rent"]["quote_match_type"] == "not_found"

    warning = next(item for item in result["warnings"] if item["field"] == "rent")
    assert warning["code"] == "unverified_ai_claim_dropped"
    assert warning["reason"] == "quote_not_found"


def test_zero_utilities_without_evidence_is_not_a_fact(valid_extraction):
    valid_extraction["utilities"] = {
        "status": "excluded",
        "amount": 0,
        "evidence": None,
    }

    result = sanitize_and_validate_extraction(VALID_LISTING, valid_extraction)

    assert result["utilities"]["amount"] is None
    assert result["utilities"]["status"] == "unknown"
    warning = next(item for item in result["warnings"] if item["field"] == "utilities")
    assert warning["reason"] == "missing_evidence"


def test_missing_contract_evidence_resets_terms(valid_extraction):
    valid_extraction["contract_terms"] = {
        "min_term_months": 12,
        "formal_contract": "no",
        "payment_method": "cash_only",
        "evidence": None,
    }

    result = sanitize_and_validate_extraction(VALID_LISTING, valid_extraction)

    assert result["contract_terms"]["min_term_months"] is None
    assert result["contract_terms"]["formal_contract"] == "unclear"
    assert result["contract_terms"]["payment_method"] == "unknown"
    assert result["contract_terms"]["quote_verified"] is False


def test_contradiction_requires_both_quotes(valid_extraction):
    valid_extraction["contradictions"] = [
        {
            "field": "utilities",
            "quote_a": "коммунальные платежи отдельно",
            "quote_b": "рядом метро",
            "explanation": "Проверочное противоречие с двумя реальными цитатами.",
        },
        {
            "field": "rent",
            "quote_a": "1200 GEL в месяц",
            "quote_b": "выдуманная цитата",
            "explanation": "Эта запись должна быть удалена.",
        },
    ]

    result = sanitize_and_validate_extraction(VALID_LISTING, valid_extraction)

    assert len(result["contradictions"]) == 1
    assert result["contradictions"][0]["quote_a_verified"] is True
    assert result["contradictions"][0]["quote_b_verified"] is True
    assert any(
        item["field"] == "contradictions[1]" for item in result["warnings"]
    )


def test_raw_risks_without_verified_quote_are_dropped(valid_extraction):
    valid_extraction["raw_risks"].append(
        {
            "type": "invented",
            "severity": "low",
            "evidence": "выдуманная цитата",
            "explanation": "Этого нет в объявлении.",
        }
    )

    result = sanitize_and_validate_extraction(VALID_LISTING, valid_extraction)

    assert len(result["raw_risks"]) == 1
    assert result["raw_risks"][0]["quote_verified"] is True
    assert any(item["field"] == "raw_risks[1]" for item in result["warnings"])


def test_amenities_keep_only_verified_quotes(valid_extraction):
    valid_extraction["amenities"] = {
        "area_sqm": 55,
        "noise_info": "тихо",
        "pets_allowed": True,
        "evidence_list": ["Есть балкон, интернет", "выдуманный балкон"],
    }

    result = sanitize_and_validate_extraction(VALID_LISTING, valid_extraction)

    assert result["amenities"]["evidence_list"] == ["Есть балкон, интернет"]
    assert len(result["amenities"]["verified_evidence"]) == 1
    assert result["amenities"]["area_sqm"] == 55
    assert result["amenities"]["quote_verified"] is True
    assert any(
        item["field"] == "amenities.evidence_list[1]"
        for item in result["warnings"]
    )


def test_amenities_without_any_verified_quote_are_reset(valid_extraction):
    valid_extraction["amenities"] = {
        "area_sqm": 55,
        "noise_info": "тихо",
        "pets_allowed": True,
        "evidence_list": ["выдуманный балкон"],
    }

    result = sanitize_and_validate_extraction(VALID_LISTING, valid_extraction)

    assert result["amenities"]["evidence_list"] == []
    assert result["amenities"]["area_sqm"] is None
    assert result["amenities"]["noise_info"] is None
    assert result["amenities"]["pets_allowed"] is None
    assert result["amenities"]["quote_verified"] is False
    assert any(item["field"] == "amenities" for item in result["warnings"])


def test_realtor_phrases_are_filtered(valid_extraction):
    valid_extraction["realtor_signals"]["hidden_agent_phrases"] = [
        "без договора",
        "выдуманная фраза",
    ]

    result = sanitize_and_validate_extraction(VALID_LISTING, valid_extraction)

    assert result["realtor_signals"]["hidden_agent_phrases"] == ["без договора"]
    assert len(result["realtor_signals"]["verified_phrases"]) == 1
    assert any(
        item["field"] == "realtor_signals.hidden_agent_phrases[1]"
        for item in result["warnings"]
    )


def test_sanitize_does_not_mutate_input(valid_extraction):
    original = copy.deepcopy(valid_extraction)
    sanitize_and_validate_extraction(VALID_LISTING, valid_extraction)

    assert valid_extraction == original


def test_sanitize_requires_dict():
    with pytest.raises(ValueError):
        sanitize_and_validate_extraction(VALID_LISTING, [])  # type: ignore[arg-type]


def test_sanitize_handles_missing_blocks():
    result = sanitize_and_validate_extraction(VALID_LISTING, {})

    assert result["rent"]["status"] == "unknown"
    assert result["deposit"]["type"] == "unknown"
    assert result["contract_terms"]["formal_contract"] == "unclear"
    assert result["realtor_signals"]["listed_by"] == "unclear"
    assert result["contradictions"] == []
    assert result["raw_risks"] == []
    assert result["evidence_summary"]["checked_quotes"] == 0
