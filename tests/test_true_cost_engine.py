"""Stage 4 tests: True Cost Engine maths checked against hand calculations (A4.1)."""

from __future__ import annotations

import copy

import pytest

from backend.services.true_cost_engine import calculate_true_cost, normalize_to_monthly


def fields(**overrides) -> dict:
    """A verified extraction: 650/month, refundable deposit 1 month, no agent."""
    base = {
        "rent": {"amount": 650, "currency": "EUR", "period": "month", "status": "confirmed"},
        "deposit": {"amount": 650, "multiplier_months": 1, "type": "refundable_deposit", "status": "confirmed"},
        "utilities": {"status": "excluded", "amount": 100},
        "agency_fee": {"status": "none", "amount": None, "percent_of_rent": None},
        "advance_payment": {"months_required": None, "amount": None, "status": "unknown"},
    }
    for key, value in overrides.items():
        base[key] = value
    return base


COMMUTE = {
    "avg_one_way_minutes": 28.0,
    "monthly_commute_hours": 37.3,
    "monthly_transport_cost": 40.0,
    "route_confidence": "estimated_distance",
    "per_point_breakdown": [],
    "unknown_points": [],
}

NO_PLACES = {
    "avg_one_way_minutes": None,
    "monthly_commute_hours": 0.0,
    "monthly_transport_cost": 0.0,
    "route_confidence": "no_destinations",
    "per_point_breakdown": [],
    "unknown_points": [],
}

UNKNOWN_ROUTE = {
    "avg_one_way_minutes": None,
    "monthly_commute_hours": None,
    "monthly_transport_cost": None,
    "route_confidence": "unknown",
    "per_point_breakdown": [],
    "unknown_points": [],
}


# ------------------------------------------------------- normalize_to_monthly


@pytest.mark.parametrize(
    ("amount", "period", "expected"),
    [
        (650, "month", 650.0),
        (150, "week", 649.5),  # 150 * 4.33
        (25, "day", 750.0),    # 25 * 30
        (0, "month", 0.0),
    ],
)
def test_normalize_to_monthly(amount, period, expected):
    assert normalize_to_monthly(amount, period) == pytest.approx(expected)


@pytest.mark.parametrize(("amount", "period"), [(None, "month"), (650, None), (650, "year")])
def test_normalize_unknown_is_none_not_zero(amount, period):
    assert normalize_to_monthly(amount, period) is None


def test_normalize_rejects_negative():
    with pytest.raises(ValueError):
        normalize_to_monthly(-1, "month")


# ------------------------------------------------------------------ C_monthly


def test_spec_example_monthly_time_and_economic():
    """Spec example: 650 rent + 100 utilities + 40 transport = 790; 37.3 h * 5 = 186.5."""
    result = calculate_true_cost(fields(), COMMUTE, 5.0)

    assert result["c_monthly"]["known_total"] == 790.0
    assert result["c_monthly"]["has_unknowns"] is False
    assert result["c_time"] == 186.5
    assert result["c_economic"] == 976.5
    assert result["currency"] == "EUR"


def test_unknown_utilities_are_not_zero():
    result = calculate_true_cost(
        fields(utilities={"status": "excluded", "amount": None}), COMMUTE, 0
    )

    monthly = result["c_monthly"]
    assert monthly["known_total"] == 690.0  # 650 + 40, utilities NOT counted as 0
    assert monthly["has_unknowns"] is True
    assert monthly["unknown_items"] == ["utilities"]
    assert monthly["breakdown"]["utilities"] is None


def test_included_utilities_count_as_zero_and_known():
    result = calculate_true_cost(fields(utilities={"status": "included", "amount": None}), COMMUTE, 0)

    assert result["c_monthly"]["known_total"] == 690.0
    assert result["c_monthly"]["has_unknowns"] is False
    assert result["c_monthly"]["utilities_basis"] == "included in rent"


def test_user_confirmed_utilities_are_used():
    result = calculate_true_cost(
        fields(utilities={"status": "unknown", "amount": 80, "user_verified": True}), NO_PLACES, 0
    )

    assert result["c_monthly"]["known_total"] == 730.0
    assert result["c_monthly"]["utilities_basis"] == "confirmed by you"


def test_weekly_rent_is_normalized():
    weekly = fields(rent={"amount": 150, "currency": "GEL", "period": "week", "status": "confirmed"},
                    deposit={"type": "none"}, utilities={"status": "included"})
    result = calculate_true_cost(weekly, NO_PLACES, 0)

    assert result["c_monthly"]["known_total"] == 649.5
    assert result["c_move"]["advance_rent"] == 649.5


def test_unknown_rent_is_flagged():
    result = calculate_true_cost(
        fields(rent={"amount": None, "currency": None, "period": None, "status": "unknown"}),
        NO_PLACES,
        0,
    )

    assert "rent" in result["c_monthly"]["unknown_items"]
    assert result["c_monthly"]["known_total"] == 100.0  # only utilities known


def test_conflicting_rent_is_unknown_with_note():
    result = calculate_true_cost(
        fields(rent={"amount": 650, "currency": "EUR", "period": "month", "status": "conflict"}),
        NO_PLACES,
        0,
    )

    assert "rent" in result["c_monthly"]["unknown_items"]
    assert any("contradictory" in note for note in result["notes"])


def test_unknown_route_makes_transport_unknown():
    result = calculate_true_cost(fields(), UNKNOWN_ROUTE, 10)

    assert "transport" in result["c_monthly"]["unknown_items"]
    assert result["c_monthly"]["known_total"] == 750.0
    assert result["c_time"] == 0.0
    assert "unknown" in result["c_time_note"]


def test_monthly_fees_are_added():
    result = calculate_true_cost(fields(), NO_PLACES, 0, other_monthly_fees=25)
    assert result["c_monthly"]["known_total"] == 775.0


# --------------------------------------------------------------------- C_move


def test_move_in_refundable_deposit_plus_first_month():
    result = calculate_true_cost(fields(), NO_PLACES, 0)
    move = result["c_move"]

    assert move["refundable_deposit"] == 650.0
    assert move["last_month_prepaid"] == 0.0
    assert move["advance_rent"] == 650.0
    assert move["non_refundable_upfront"] == 0.0
    assert move["total_cash_needed"] == 1300.0
    assert move["has_unknowns"] is False


def test_last_month_instead_of_deposit_is_kept_separate():
    result = calculate_true_cost(
        fields(deposit={"amount": None, "multiplier_months": None, "type": "last_month_payment"}),
        NO_PLACES,
        0,
    )
    move = result["c_move"]

    assert move["refundable_deposit"] == 0.0
    assert move["last_month_prepaid"] == 650.0
    assert move["total_cash_needed"] == 1300.0


def test_first_and_last_month_are_not_double_counted():
    """'Pay first and last month': advance=2 months, deposit=last month -> 1300, not 1950."""
    result = calculate_true_cost(
        fields(
            deposit={"amount": None, "multiplier_months": None, "type": "last_month_payment"},
            advance_payment={"months_required": 2, "amount": None, "status": "confirmed"},
        ),
        NO_PLACES,
        0,
    )

    assert result["c_move"]["advance_rent"] == 650.0
    assert result["c_move"]["last_month_prepaid"] == 650.0
    assert result["c_move"]["total_cash_needed"] == 1300.0
    assert result["notes"]


def test_deposit_from_multiplier():
    result = calculate_true_cost(
        fields(deposit={"amount": None, "multiplier_months": 2, "type": "refundable_deposit"}),
        NO_PLACES,
        0,
    )
    assert result["c_move"]["refundable_deposit"] == 1300.0


def test_agency_fee_from_percent_is_non_refundable():
    result = calculate_true_cost(
        fields(agency_fee={"status": "excluded", "amount": None, "percent_of_rent": 50}),
        NO_PLACES,
        0,
    )
    move = result["c_move"]

    assert move["agency_fee"] == 325.0
    assert move["non_refundable_upfront"] == 325.0
    assert move["total_cash_needed"] == 1625.0  # 650 deposit + 650 first month + 325


def test_unknown_agency_fee_is_not_zero():
    result = calculate_true_cost(
        fields(agency_fee={"status": "unknown", "amount": None, "percent_of_rent": None}),
        NO_PLACES,
        0,
    )
    move = result["c_move"]

    assert move["agency_fee"] is None
    assert "agency_fee" in move["unknown_items"]
    assert move["has_unknowns"] is True
    assert "agency_fee" in result["c_annual"]["unknown_items"]


def test_negotiable_deposit_is_unknown():
    result = calculate_true_cost(fields(deposit={"type": "negotiable"}), NO_PLACES, 0)

    assert "deposit" in result["c_move"]["unknown_items"]
    assert result["c_move"]["refundable_deposit"] == 0.0


def test_three_months_upfront():
    result = calculate_true_cost(
        fields(advance_payment={"months_required": 3, "amount": None, "status": "confirmed"}),
        NO_PLACES,
        0,
    )
    assert result["c_move"]["advance_rent"] == 1950.0
    assert result["c_move"]["total_cash_needed"] == 2600.0


def test_other_upfront_is_non_refundable():
    result = calculate_true_cost(fields(), NO_PLACES, 0, other_upfront=50)
    assert result["c_move"]["non_refundable_upfront"] == 50.0
    assert result["c_move"]["total_cash_needed"] == 1350.0


# ------------------------------------------------------------------- C_annual


def test_annual_excludes_refundable_deposit():
    """12 * 790 = 9480; the refundable 650 deposit is NOT an annual cost."""
    result = calculate_true_cost(fields(), COMMUTE, 0)

    assert result["c_annual"]["known_total"] == 9480.0
    assert result["c_annual"]["has_unknowns"] is False


def test_annual_includes_agent_fee_once():
    result = calculate_true_cost(
        fields(agency_fee={"status": "excluded", "amount": 300, "percent_of_rent": None}),
        COMMUTE,
        0,
    )
    assert result["c_annual"]["known_total"] == 9780.0  # 9480 + 300


def test_annual_does_not_add_prepaid_last_month_again():
    result = calculate_true_cost(
        fields(deposit={"amount": 650, "multiplier_months": 1, "type": "last_month_payment"}),
        COMMUTE,
        0,
    )
    assert result["c_annual"]["known_total"] == 9480.0


# ------------------------------------------------------------ C_time / C_econ


def test_zero_hour_value_means_no_time_cost():
    result = calculate_true_cost(fields(), COMMUTE, 0)

    assert result["c_time"] == 0.0
    assert result["c_economic"] == 790.0
    assert "0" in result["c_time_note"]


def test_no_places_means_zero_commute_not_unknown():
    result = calculate_true_cost(fields(), NO_PLACES, 10)

    assert result["c_monthly"]["known_total"] == 750.0
    assert result["c_monthly"]["has_unknowns"] is False
    assert result["c_time"] == 0.0


def test_missing_commute_metrics_are_unknown():
    result = calculate_true_cost(fields(), None, 10)
    assert "transport" in result["c_monthly"]["unknown_items"]


def test_unlocated_places_are_reported():
    commute = dict(COMMUTE, unknown_points=["Gym"])
    result = calculate_true_cost(fields(), commute, 0)
    assert any("Gym" in note for note in result["notes"])


# ----------------------------------------------------------- robustness / R2.3


def test_same_input_same_output():
    first = calculate_true_cost(fields(), COMMUTE, 7.5)
    second = calculate_true_cost(fields(), COMMUTE, 7.5)
    assert first == second


def test_input_is_not_mutated():
    data = fields()
    original = copy.deepcopy(data)
    calculate_true_cost(data, COMMUTE, 5)
    assert data == original


def test_works_on_sanitized_extraction(valid_extraction, listing_text):
    """End-to-end with the real Evidence Validator output (1200 GEL listing)."""
    from backend.services.evidence_validator import sanitize_and_validate_extraction

    extraction = sanitize_and_validate_extraction(listing_text, valid_extraction)
    result = calculate_true_cost(extraction, NO_PLACES, 0)

    assert result["currency"] == "GEL"
    assert result["c_monthly"]["unknown_items"] == ["utilities"]  # "paid separately", no amount
    assert result["c_move"]["refundable_deposit"] == 1200.0
    assert result["c_move"]["agency_fee"] == 600.0
    assert result["c_move"]["total_cash_needed"] == 3000.0  # 1200 + 1200 + 600


@pytest.mark.parametrize("bad", [-1, "5", None, True])
def test_rejects_bad_hour_value(bad):
    with pytest.raises(ValueError):
        calculate_true_cost(fields(), COMMUTE, bad)


def test_rejects_non_dict_fields():
    with pytest.raises(ValueError):
        calculate_true_cost([], COMMUTE, 0)  # type: ignore[arg-type]


def test_empty_extraction_is_all_unknown():
    result = calculate_true_cost({}, NO_PLACES, 0)

    assert set(result["c_monthly"]["unknown_items"]) == {"rent", "utilities"}
    assert {"deposit", "advance_rent", "agency_fee"} <= set(result["c_move"]["unknown_items"])
    assert result["c_monthly"]["known_total"] == 0.0
