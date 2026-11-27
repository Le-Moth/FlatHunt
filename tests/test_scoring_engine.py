"""Stage 5 tests: weights, Data Confidence, Deal Score, rank explanations (T5.2)."""

from __future__ import annotations

import pytest

from backend.services.scoring_engine import (
    calculate_data_confidence,
    calculate_deal_scores,
    generate_rank_change_explanation,
    normalize_weights,
)
from backend.services.true_cost_engine import calculate_true_cost

# ---------------------------------------------------------------- weights


@pytest.mark.parametrize(
    "weights",
    [
        {"price": 1, "commute": 1, "quietness": 1, "flexibility": 1, "space": 1},
        {"price": 33, "commute": 33, "quietness": 33, "flexibility": 0, "space": 0},
        {"price": 7, "commute": 3, "quietness": 1, "flexibility": 1, "space": 1},
        {"price": 0.1, "commute": 0.2, "quietness": 0.3, "flexibility": 0.4, "space": 0.5},
        {"price": 100},
    ],
)
def test_weights_always_sum_to_100(weights):
    result = normalize_weights(weights)

    assert set(result) == {"price", "commute", "quietness", "flexibility", "space"}
    assert sum(result.values()) == pytest.approx(100.0, abs=0.01)


def test_weights_are_proportional():
    result = normalize_weights({"price": 2, "commute": 1, "quietness": 1, "flexibility": 0, "space": 0})
    assert result == {"price": 50.0, "commute": 25.0, "quietness": 25.0, "flexibility": 0.0, "space": 0.0}


@pytest.mark.parametrize("weights", [{}, None, {"price": 0, "commute": 0}])
def test_all_zero_weights_become_equal(weights):
    assert normalize_weights(weights) == {k: 20.0 for k in ("price", "commute", "quietness", "flexibility", "space")}


@pytest.mark.parametrize("bad", [{"price": -1}, {"price": "a lot"}])
def test_weights_reject_bad_values(bad):
    with pytest.raises(ValueError):
        normalize_weights(bad)


# --------------------------------------------------------- Data Confidence


def complete_fields(**over) -> dict:
    base = {
        "rent": {"amount": 1200, "currency": "GEL", "period": "month", "status": "confirmed"},
        "deposit": {"amount": 1200, "multiplier_months": 1, "type": "refundable_deposit", "status": "confirmed"},
        "utilities": {"status": "excluded", "amount": 120},
        "agency_fee": {"status": "none", "amount": None, "percent_of_rent": None},
        "advance_payment": {"months_required": 1, "amount": None, "status": "confirmed"},
        "contract_terms": {"min_term_months": 6, "formal_contract": "yes", "payment_method": "bank"},
        "amenities": {"area_sqm": 55, "noise_info": None, "pets_allowed": None, "evidence_list": []},
        "contradictions": [],
        "raw_risks": [],
    }
    base.update(over)
    return base


EXACT = {"avg_one_way_minutes": 20.0, "monthly_commute_hours": 14.4, "monthly_transport_cost": 40.0,
         "route_confidence": "exact_api", "unknown_points": []}
ESTIMATED = dict(EXACT, route_confidence="estimated_distance")
UNKNOWN = {"avg_one_way_minutes": None, "monthly_commute_hours": None, "monthly_transport_cost": None,
           "route_confidence": "unknown", "unknown_points": []}


def test_complete_listing_scores_90_to_100():
    """Spec check: a complete listing = 90–100."""
    assert calculate_data_confidence(complete_fields(), EXACT)["score"] == 100
    assert 90 <= calculate_data_confidence(complete_fields(), ESTIMATED)["score"] <= 100


def test_missing_utilities_address_and_conflict_is_at_most_60():
    """Spec check: no utilities amount, no address, one conflict -> <= 60."""
    fields = complete_fields(
        utilities={"status": "excluded", "amount": None},
        contradictions=[{"field": "utilities", "quote_a": "all inclusive", "quote_b": "paid separately"}],
    )
    result = calculate_data_confidence(fields, UNKNOWN)

    assert result["score"] <= 60
    assert result["conflicts_count"] == 1
    assert {"utilities", "location"} <= set(result["missing_critical"])


def test_unknown_rent_costs_40():
    fields = complete_fields(rent={"amount": None, "currency": None, "period": None, "status": "unknown"})
    assert calculate_data_confidence(fields, EXACT)["score"] == 60


def test_each_penalty_matches_the_spec():
    cases = [
        (complete_fields(deposit={"type": "negotiable"}), 85),
        (complete_fields(agency_fee={"status": "unknown", "amount": None, "percent_of_rent": None}), 90),
        (complete_fields(contract_terms={"formal_contract": "unclear"}), 90),
    ]
    for fields, expected in cases:
        assert calculate_data_confidence(fields, EXACT)["score"] == expected


def test_user_verification_restores_points():
    unknown = complete_fields(utilities={"status": "unknown", "amount": None})
    confirmed = complete_fields(utilities={"status": "unknown", "amount": 90, "user_verified": True})

    assert calculate_data_confidence(unknown, EXACT)["score"] == 85
    assert calculate_data_confidence(confirmed, EXACT)["score"] == 100


def test_confirmed_field_resolves_its_contradiction():
    fields = complete_fields(
        utilities={"status": "excluded", "amount": 100, "user_verified": True},
        contradictions=[{"field": "utilities", "quote_a": "a", "quote_b": "b"}],
    )
    assert calculate_data_confidence(fields, EXACT)["conflicts_count"] == 0


def test_confidence_never_below_zero():
    fields = {"contradictions": [{"field": "rent"}] * 10}
    assert calculate_data_confidence(fields, UNKNOWN)["score"] == 0


def test_no_places_is_not_penalised():
    no_places = {"route_confidence": "no_destinations", "monthly_commute_hours": 0.0,
                 "monthly_transport_cost": 0.0, "avg_one_way_minutes": None, "unknown_points": []}
    assert calculate_data_confidence(complete_fields(), no_places)["score"] == 100


# --------------------------------------------------------------- Deal Score


def flat(listing_id: str, rent: float, minutes: float | None, **field_over) -> dict:
    fields = complete_fields(rent={"amount": rent, "currency": "GEL", "period": "month", "status": "confirmed"},
                             **field_over)
    commute = dict(ESTIMATED, avg_one_way_minutes=minutes,
                   monthly_commute_hours=None if minutes is None else minutes * 2 * 5 * 4.33 / 60)
    if minutes is None:
        commute = UNKNOWN
    return {
        "listing_id": listing_id,
        "title": f"Flat {listing_id}",
        "extracted_fields": fields,
        "cost_result": calculate_true_cost(fields, commute, 0),
        "commute_metrics": commute,
        "red_flags": [],
    }


EQUAL = {"price": 20, "commute": 20, "quietness": 20, "flexibility": 20, "space": 20}
COMMUTE_FIRST = {"price": 10, "commute": 70, "quietness": 10, "flexibility": 5, "space": 5}
PRICE_FIRST = {"price": 70, "commute": 10, "quietness": 10, "flexibility": 5, "space": 5}


def test_cheapest_flat_wins_on_price_priority():
    flats = [flat("A", 1000, 50), flat("B", 1300, 15)]
    ranking = calculate_deal_scores(flats, PRICE_FIRST, 1500)
    assert ranking[0]["listing_id"] == "A"


def test_closer_flat_wins_on_commute_priority():
    flats = [flat("A", 1000, 50), flat("B", 1300, 15)]
    ranking = calculate_deal_scores(flats, COMMUTE_FIRST, 1500)
    assert ranking[0]["listing_id"] == "B"


def test_deal_score_is_the_weighted_sum():
    ranking = calculate_deal_scores([flat("A", 1000, 15)], EQUAL, None)
    item = ranking[0]
    expected = sum(item["subscores"].values()) / 5

    assert item["deal_score"] == pytest.approx(expected, abs=0.05)
    assert item["subscores"]["price"] == 100.0       # only flat -> cheapest
    assert item["subscores"]["commute"] == 100.0     # 15 min is ideal


def test_over_budget_is_penalised():
    within = calculate_deal_scores([flat("A", 1000, 20)], PRICE_FIRST, 2000)[0]["subscores"]["price"]
    over = calculate_deal_scores([flat("A", 1000, 20)], PRICE_FIRST, 800)[0]["subscores"]["price"]
    assert over < within


def test_missing_data_is_neutral_and_marked():
    ranking = calculate_deal_scores([flat("A", 1000, None)], EQUAL, None)
    item = ranking[0]
    signs = {c["factor"]: c["sign"] for c in item["factor_contributions"]}

    assert item["subscores"]["commute"] == 50.0
    assert signs["commute"] == "?"
    assert signs["quietness"] == "?"
    assert any("noise" in c["text"] for c in item["factor_contributions"])


def test_no_contract_and_last_month_hurt_flexibility():
    risky = flat("R", 1000, 20, contract_terms={"formal_contract": "no", "min_term_months": 12},
                 deposit={"type": "last_month_payment"})
    item = calculate_deal_scores([risky], EQUAL, None)[0]
    minus = next(c for c in item["factor_contributions"] if c["factor"] == "flexibility")

    assert item["subscores"]["flexibility"] == 35.0  # 100 - 35 - 15 - 15
    assert minus["sign"] == "-"
    assert "no written lease" in minus["text"]


def test_ranking_is_deterministic():
    """Spec check: same input -> same order and numbers (R2.3)."""
    flats = [flat("A", 1000, 30), flat("B", 1100, 25), flat("C", 1200, 10)]
    first = calculate_deal_scores(flats, EQUAL, 1500)
    second = calculate_deal_scores(flats, EQUAL, 1500)

    assert first == second
    assert [r["rank"] for r in first] == [1, 2, 3]


def test_ties_break_by_confidence_then_id():
    twin_a = flat("A", 1000, 20)
    twin_b = flat("B", 1000, 20)
    ranking = calculate_deal_scores([twin_b, twin_a], EQUAL, None)
    assert [r["listing_id"] for r in ranking] == ["A", "B"]


def test_unknown_rent_gives_neutral_price():
    item = flat("U", 1000, 20)
    item["extracted_fields"]["rent"] = {"amount": None, "status": "unknown", "period": None, "currency": None}
    item["cost_result"] = calculate_true_cost(item["extracted_fields"], item["commute_metrics"], 0)
    ranked = calculate_deal_scores([item, flat("K", 1000, 20)], EQUAL, None)
    unknown = next(r for r in ranked if r["listing_id"] == "U")

    assert unknown["subscores"]["price"] == 50.0
    assert unknown["data_confidence"] < next(r for r in ranked if r["listing_id"] == "K")["data_confidence"]


def test_rejects_non_list():
    with pytest.raises(ValueError):
        calculate_deal_scores({}, EQUAL, None)  # type: ignore[arg-type]


# --------------------------------------------------------- rank explanation


def test_explanation_when_leader_changes():
    """Spec example: B leads after commute priority goes up; costs 70 more, 35 min shorter."""
    price_heavy = {"price": 85, "commute": 5, "quietness": 5, "flexibility": 3, "space": 2}
    flats = [flat("A", 1000, 50), flat("B", 1070, 15)]
    before = calculate_deal_scores(flats, price_heavy, 1500)
    after = calculate_deal_scores(flats, COMMUTE_FIRST, 1500)

    text = generate_rank_change_explanation(
        before, after, "commute", prev_weights=price_heavy, new_weights=COMMUTE_FIRST
    )

    assert before[0]["listing_id"] == "A" and after[0]["listing_id"] == "B"
    assert text.startswith("Flat B is now first because you raised the priority of commute time.")
    assert "70 GEL higher than Flat A" in text
    assert "35 minutes shorter each way" in text
    assert ", but " in text


def test_explanation_when_leader_stays():
    flats = [flat("A", 1000, 15), flat("B", 1300, 50)]
    before = calculate_deal_scores(flats, EQUAL, 1500)
    after = calculate_deal_scores(flats, PRICE_FIRST, 1500)

    text = generate_rank_change_explanation(before, after, "price", prev_weights=EQUAL, new_weights=PRICE_FIRST)

    assert text.startswith("Flat A is still first after you raised the priority of price.")
    assert "lead over Flat B" in text


def test_explanation_without_weights_says_changed():
    flats = [flat("A", 1000, 15)]
    ranking = calculate_deal_scores(flats, EQUAL, None)
    assert "changed the priority of space and amenities" in generate_rank_change_explanation(ranking, ranking, "space")


def test_explanation_with_empty_ranking():
    assert generate_rank_change_explanation([], [], "price") == "Add listings to see a ranking."
