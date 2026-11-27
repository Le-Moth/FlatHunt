"""Deterministic true-cost calculator (Stage 4, T4.2).

Formulas (spec T4.2):
  C_monthly  = Rent + Utilities + Fees_monthly + Transport
  C_move     = Deposit + AdvanceRent + AgencyFee + OtherUpfront
  C_annual   = 12 * C_monthly + OneTimeCosts      (non-refundable only)
  C_time     = H_commute * V_hour
  C_economic = C_monthly + C_time

Ground rules:
- Unknown is never 0. A missing amount goes to unknown_items, and known_total
  only sums what is actually known.
- Money that comes back (a refundable deposit) is kept apart from money that is
  spent (agent fee, one-off charges) and from rent paid early (the last month
  prepaid instead of a deposit). Only spent money counts as an annual cost.
- No LLM calls: the same input always gives the same numbers (R2.3).
"""

from __future__ import annotations

from typing import Any

WEEKS_PER_MONTH = 4.33
DAYS_PER_MONTH = 30

_PERIOD_FACTORS = {"month": 1.0, "week": WEEKS_PER_MONTH, "day": float(DAYS_PER_MONTH)}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _money(value: float | None) -> float | None:
    return None if value is None else round(float(value), 2)


def normalize_to_monthly(amount: float | None, period: str | None) -> float | None:
    """Convert an amount to a monthly figure (Function 16).

    week * 4.33, day * 30, month * 1. Returns None when the amount or the
    period is unknown: a price without a period is not a monthly price.
    """
    if amount is None or period is None:
        return None
    if not _is_number(amount):
        raise ValueError("amount must be a number or None.")
    if amount < 0:
        raise ValueError("amount cannot be negative.")
    factor = _PERIOD_FACTORS.get(str(period).lower())
    if factor is None:
        return None
    return float(amount) * factor


def _block(fields: dict[str, Any], name: str) -> dict[str, Any]:
    value = fields.get(name)
    return value if isinstance(value, dict) else {}


def _amount(block: dict[str, Any]) -> float | None:
    value = block.get("amount")
    if value is None:
        return None
    if not _is_number(value) or value < 0:
        return None
    return float(value)


def _months(block: dict[str, Any], key: str) -> float | None:
    value = block.get(key)
    if not _is_number(value) or value < 0:
        return None
    return float(value)


def _monthly_rent(rent: dict[str, Any]) -> float | None:
    if rent.get("status") in ("unknown", "conflict"):
        return None
    return normalize_to_monthly(_amount(rent), rent.get("period"))


def _utilities_monthly(utilities: dict[str, Any]) -> tuple[float | None, str]:
    """Return (amount, basis). amount=None means unknown."""
    status = utilities.get("status")
    amount = _amount(utilities)
    if status == "included":
        return 0.0, "included in rent"
    if amount is not None:
        # A verified quote or a value the user confirmed after calling.
        basis = "confirmed by you" if utilities.get("user_verified") else "stated in listing"
        return amount, basis
    return None, "not stated"


def _agency_fee(agency: dict[str, Any], rent_monthly: float | None) -> float | None:
    status = agency.get("status")
    if status in ("none", "included"):
        return 0.0
    amount = _amount(agency)
    if amount is not None:
        return amount
    percent = agency.get("percent_of_rent")
    if _is_number(percent) and percent >= 0 and rent_monthly is not None:
        return float(percent) / 100.0 * rent_monthly
    return None


def _months_or_amount(
    block: dict[str, Any],
    months_key: str,
    rent_monthly: float | None,
) -> float | None:
    amount = _amount(block)
    if amount is not None:
        return amount
    months = _months(block, months_key)
    if months is not None and rent_monthly is not None:
        return months * rent_monthly
    return None


def calculate_true_cost(
    extracted_fields: dict[str, Any],
    commute_metrics: dict[str, Any] | None,
    hour_value: float,
    *,
    currency: str | None = None,
    other_upfront: float = 0.0,
    other_monthly_fees: float = 0.0,
) -> dict[str, Any]:
    """Compute C_monthly, C_move, C_annual, C_time, C_economic (Function 17).

    extracted_fields is the output of the Evidence Validator, optionally with
    the user's manual corrections applied (blocks marked user_verified=True).
    """
    if not isinstance(extracted_fields, dict):
        raise ValueError("extracted_fields must be a dict.")
    if not _is_number(hour_value) or hour_value < 0:
        raise ValueError("hour_value must be a non-negative number.")
    for name, value in (("other_upfront", other_upfront), ("other_monthly_fees", other_monthly_fees)):
        if not _is_number(value) or value < 0:
            raise ValueError(f"{name} must be a non-negative number.")

    rent = _block(extracted_fields, "rent")
    deposit = _block(extracted_fields, "deposit")
    utilities = _block(extracted_fields, "utilities")
    agency = _block(extracted_fields, "agency_fee")
    advance = _block(extracted_fields, "advance_payment")
    commute = commute_metrics if isinstance(commute_metrics, dict) else {}
    notes: list[str] = []

    # ------------------------------------------------------------ C_monthly
    monthly_unknowns: list[str] = []
    rent_monthly = _monthly_rent(rent)
    if rent_monthly is None:
        monthly_unknowns.append("rent")
        if rent.get("status") == "conflict":
            notes.append("Rent is contradictory in the listing; confirm the real price.")

    utilities_monthly, utilities_basis = _utilities_monthly(utilities)
    if utilities_monthly is None:
        monthly_unknowns.append("utilities")

    route_confidence = commute.get("route_confidence")
    transport = commute.get("monthly_transport_cost")
    if route_confidence == "no_destinations":
        transport = 0.0
    elif not _is_number(transport):
        transport = None
        monthly_unknowns.append("transport")
        notes.append("Commute cost is unknown until the flat's location is known.")
    if commute.get("unknown_points"):
        notes.append(
            "Some of your places could not be located: "
            + ", ".join(commute["unknown_points"])
            + ". Their trips are not counted."
        )

    monthly_parts = {
        "rent": _money(rent_monthly),
        "utilities": _money(utilities_monthly),
        "fees_monthly": _money(other_monthly_fees),
        "transport": _money(transport),
    }
    monthly_known = sum(value for value in monthly_parts.values() if value is not None)

    # --------------------------------------------------------------- C_move
    move_unknowns: list[str] = []
    deposit_type = deposit.get("type") or "unknown"
    refundable = 0.0
    last_month = 0.0
    if deposit_type == "refundable_deposit":
        value = _months_or_amount(deposit, "multiplier_months", rent_monthly)
        if value is None:
            move_unknowns.append("deposit")
        else:
            refundable = value
    elif deposit_type == "last_month_payment":
        value = _amount(deposit)
        if value is None:
            months = _months(deposit, "multiplier_months") or 1.0
            value = months * rent_monthly if rent_monthly is not None else None
        if value is None:
            move_unknowns.append("deposit")
        else:
            last_month = value
    elif deposit_type == "none":
        pass
    else:  # negotiable / unknown
        move_unknowns.append("deposit")

    # Advance rent: months_required is the total rent paid upfront. Without it
    # the first month is due at move-in. When the last month is already
    # prepaid in place of a deposit, it is not counted twice.
    advance_amount = _amount(advance)
    advance_months = _months(advance, "months_required")
    if advance_amount is not None:
        advance_rent: float | None = advance_amount
    else:
        months = advance_months if advance_months is not None else 1.0
        if deposit_type == "last_month_payment" and advance_months is not None and advance_months >= 2:
            months -= 1.0
            notes.append(
                "The prepaid last month is counted once, as 'last month prepaid', "
                "not again inside the advance payment."
            )
        advance_rent = months * rent_monthly if rent_monthly is not None else None
    if advance_rent is None:
        move_unknowns.append("advance_rent")

    agency_fee = _agency_fee(agency, rent_monthly)
    if agency_fee is None:
        move_unknowns.append("agency_fee")

    non_refundable = (agency_fee or 0.0) + float(other_upfront)
    move_total = refundable + last_month + (advance_rent or 0.0) + non_refundable

    # ------------------------------------------------------------- C_annual
    annual_unknowns = sorted(set(monthly_unknowns) | ({"agency_fee"} & set(move_unknowns)))
    annual_known = 12 * monthly_known + non_refundable

    # ------------------------------------------------------- C_time / C_econ
    hours = commute.get("monthly_commute_hours")
    if route_confidence == "no_destinations":
        c_time = 0.0
        time_note = "No personal places added yet."
    elif not _is_number(hours):
        c_time = 0.0
        time_note = "Commute time is unknown, so the value of time is not counted."
    elif hour_value == 0:
        c_time = 0.0
        time_note = "Value of an hour is 0, so commute time is not priced."
    else:
        c_time = float(hours) * float(hour_value)
        time_note = None

    resolved_currency = currency or rent.get("currency")

    return {
        "c_monthly": {
            "known_total": _money(monthly_known),
            "has_unknowns": bool(monthly_unknowns),
            "unknown_items": monthly_unknowns,
            "breakdown": monthly_parts,
            "utilities_basis": utilities_basis,
        },
        "c_move": {
            "total_cash_needed": _money(move_total),
            "refundable_deposit": _money(refundable),
            "last_month_prepaid": _money(last_month),
            "advance_rent": _money(advance_rent),
            "non_refundable_upfront": _money(non_refundable),
            "agency_fee": _money(agency_fee),
            "has_unknowns": bool(move_unknowns),
            "unknown_items": move_unknowns,
        },
        "c_annual": {
            "known_total": _money(annual_known),
            "has_unknowns": bool(annual_unknowns),
            "unknown_items": annual_unknowns,
        },
        "c_time": _money(c_time),
        "c_time_note": time_note,
        "c_economic": _money(monthly_known + c_time),
        "currency": resolved_currency,
        "notes": notes,
    }
