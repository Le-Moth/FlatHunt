"""Deal Score, Data Confidence and ranking explanations (Stage 5, T5.2).

Two separate numbers, on purpose:
- Deal Score (0–100): how good the flat looks for *your* priorities.
- Data Confidence (0–100): how much of that is backed by confirmed data.
A cheap flat with half its costs unknown can score high on Deal Score and low
on Data Confidence; the UI shows both side by side.

Everything is deterministic Python, so slider moves recalculate instantly
without calling the model (R2.3).
"""

from __future__ import annotations

from typing import Any

WEIGHT_KEYS = ("price", "commute", "quietness", "flexibility", "space")

FACTOR_LABELS = {
    "price": "price",
    "commute": "commute time",
    "quietness": "quietness",
    "flexibility": "contract flexibility",
    "space": "space and amenities",
}

# Data Confidence penalties (spec T5.2).
PENALTIES = {
    "rent": 40,
    "utilities": 15,
    "deposit": 15,
    "agency_fee": 10,
    "location": 10,
    "contract_terms": 10,
    "contradiction": 15,
}

COMMUTE_IDEAL_MIN = 15.0
COMMUTE_LIMIT_MIN = 75.0  # 0 points; 45 min (the "acceptable" line) scores 50

QUIET_WORDS = ("quiet", "calm", "peaceful", "silent", "courtyard", "тих", "спокой", "მშვიდ")
NOISY_WORDS = ("noisy", "noise", "busy road", "busy street", "traffic", "nightclub", "bar below",
               "шум", "оживлён", "ხმაურ")


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


# ------------------------------------------------------------------ weights


def normalize_weights(weights: dict[str, Any] | None) -> dict[str, float]:
    """Scale the five priorities so they sum to exactly 100 (Function 19)."""
    raw: dict[str, float] = {}
    source = weights if isinstance(weights, dict) else {}
    for key in WEIGHT_KEYS:
        value = source.get(key, 0)
        number = _num(value) if value is not None else 0.0
        if number is None:
            raise ValueError(f"Weight '{key}' must be a number.")
        if number < 0:
            raise ValueError(f"Weight '{key}' cannot be negative.")
        raw[key] = number

    total = sum(raw.values())
    if total == 0:
        return {key: 20.0 for key in WEIGHT_KEYS}

    scaled = {key: round(raw[key] / total * 100, 2) for key in WEIGHT_KEYS}
    # Put the rounding remainder on the largest weight so the sum is exact.
    drift = round(100.0 - sum(scaled.values()), 2)
    if drift:
        largest = max(WEIGHT_KEYS, key=lambda key: (scaled[key], -WEIGHT_KEYS.index(key)))
        scaled[largest] = round(scaled[largest] + drift, 2)
    return scaled


# ----------------------------------------------------------- Data Confidence


def _verified(block: Any) -> bool:
    return isinstance(block, dict) and bool(block.get("user_verified"))


def calculate_data_confidence(
    extracted_fields: dict[str, Any],
    commute_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """How much of the listing is backed by confirmed data (Function 20).

    Starts at 100 and subtracts the spec's penalties. A field the user
    confirmed after calling the landlord (user_verified=True) is not penalised.
    """
    if not isinstance(extracted_fields, dict):
        raise ValueError("extracted_fields must be a dict.")
    commute = commute_metrics if isinstance(commute_metrics, dict) else {}

    missing: list[str] = []
    score = 100

    rent = extracted_fields.get("rent") or {}
    if not _verified(rent) and (
        rent.get("status") in (None, "unknown", "conflict") or _num(rent.get("amount")) is None
    ):
        score -= PENALTIES["rent"]
        missing.append("rent")

    utilities = extracted_fields.get("utilities") or {}
    if (
        not _verified(utilities)
        and utilities.get("status") != "included"
        and _num(utilities.get("amount")) is None
    ):
        score -= PENALTIES["utilities"]
        missing.append("utilities")

    deposit = extracted_fields.get("deposit") or {}
    deposit_type = deposit.get("type") or "unknown"
    deposit_known = deposit_type == "none" or (
        deposit_type in ("refundable_deposit", "last_month_payment")
        and (_num(deposit.get("amount")) is not None or _num(deposit.get("multiplier_months")) is not None
             or deposit_type == "last_month_payment")
    )
    if not _verified(deposit) and not deposit_known:
        score -= PENALTIES["deposit"]
        missing.append("deposit")

    agency = extracted_fields.get("agency_fee") or {}
    agency_known = agency.get("status") in ("none", "included") or (
        _num(agency.get("amount")) is not None or _num(agency.get("percent_of_rent")) is not None
    )
    if not _verified(agency) and not agency_known:
        score -= PENALTIES["agency_fee"]
        missing.append("agency_fee")

    route = commute.get("route_confidence")
    if route in ("unknown", "estimated_distance") or (commute and route is None):
        score -= PENALTIES["location"]
        missing.append("location" if route == "unknown" else "approximate_route")

    contract = extracted_fields.get("contract_terms") or {}
    if not _verified(contract) and contract.get("formal_contract") in (None, "unclear"):
        score -= PENALTIES["contract_terms"]
        missing.append("contract_terms")

    conflicts = 0
    for item in extracted_fields.get("contradictions") or []:
        if not isinstance(item, dict):
            continue
        field = item.get("field")
        if item.get("resolved") or _verified(extracted_fields.get(field)):
            continue
        conflicts += 1
        score -= PENALTIES["contradiction"]

    return {"score": int(_clamp(score)), "missing_critical": missing, "conflicts_count": conflicts}


# ---------------------------------------------------------------- subscores


def _economic_cost(item: dict[str, Any]) -> float | None:
    cost = item.get("cost_result") or {}
    monthly = cost.get("c_monthly") or {}
    if "rent" in (monthly.get("unknown_items") or []):
        return None
    return _num(cost.get("c_economic"))


def _price_subscore(econ: float | None, cheapest: float | None, budget: float | None) -> float | None:
    if econ is None or cheapest is None or econ <= 0:
        return None
    score = 100.0 * cheapest / econ
    if budget and econ > budget:
        over = (econ - budget) / budget
        score *= max(0.0, 1.0 - 2.0 * over)  # 50 % over budget -> 0
    return _clamp(score)


def _commute_subscore(commute: dict[str, Any]) -> float | None:
    minutes = _num(commute.get("avg_one_way_minutes"))
    if minutes is None:
        return None
    span = COMMUTE_LIMIT_MIN - COMMUTE_IDEAL_MIN
    return _clamp(100.0 * (COMMUTE_LIMIT_MIN - minutes) / span)


def _quietness_subscore(fields: dict[str, Any]) -> float | None:
    noise = str((fields.get("amenities") or {}).get("noise_info") or "").lower()
    risks = " ".join(str(risk.get("type", "")) + " " + str(risk.get("explanation", ""))
                     for risk in fields.get("raw_risks") or [] if isinstance(risk, dict)).lower()
    if any(word in noise for word in NOISY_WORDS) or "noise" in risks:
        return 30.0
    if any(word in noise for word in QUIET_WORDS):
        return 85.0
    return None


def _flexibility_subscore(item: dict[str, Any]) -> tuple[float, list[str]]:
    fields = item.get("extracted_fields") or {}
    cost = item.get("cost_result") or {}
    contract = fields.get("contract_terms") or {}
    deposit = fields.get("deposit") or {}
    advance = fields.get("advance_payment") or {}
    flags = item.get("red_flags") or []
    reasons: list[str] = []
    score = 100.0

    if contract.get("formal_contract") == "no":
        score -= 35
        reasons.append("no written lease")
    elif contract.get("formal_contract") == "unclear":
        score -= 10
        reasons.append("lease terms not stated")
    if deposit.get("type") == "last_month_payment":
        score -= 15
        reasons.append("last month instead of a refundable deposit")
    term = _num(contract.get("min_term_months"))
    if term is not None and term >= 12:
        score -= 15
        reasons.append(f"{term:.0f}-month minimum term")
    elif term is not None and term >= 6:
        score -= 5
    months = _num(advance.get("months_required"))
    if months is not None and months >= 3:
        score -= 15
        reasons.append(f"{months:.0f} months upfront")
    rent = _num(((cost.get("c_monthly") or {}).get("breakdown") or {}).get("rent"))
    move = _num((cost.get("c_move") or {}).get("total_cash_needed"))
    if rent and move is not None and move > 2.5 * rent:
        score -= 20
        reasons.append("high move-in cost")
    if any(isinstance(f, dict) and f.get("kb_doc_id") == "NUANCE_EARLY_EXIT_FORFEIT_10" for f in flags):
        score -= 15
        reasons.append("deposit lost on early exit")
    return _clamp(score), reasons


def _space_subscore(fields: dict[str, Any], largest_area: float | None) -> float | None:
    amenities = fields.get("amenities") or {}
    area = _num(amenities.get("area_sqm"))
    extras = len(amenities.get("evidence_list") or [])
    if area is None and not extras:
        return None
    base = 100.0 * area / largest_area if area and largest_area else 50.0
    return _clamp(base + min(15.0, 5.0 * extras))


# --------------------------------------------------------------- Deal Score


def calculate_deal_scores(
    listings_data: list[dict[str, Any]],
    weights: dict[str, Any],
    budget_monthly: float | None,
) -> list[dict[str, Any]]:
    """Rank flats by weighted subscores (Function 21).

    Each item: {listing_id, title?, extracted_fields, cost_result,
    commute_metrics, red_flags}. Missing data gives a neutral 50 marked "?",
    never a fake good or bad score. Sorted by (-deal_score, -data_confidence,
    listing_id) so ties are deterministic.
    """
    if not isinstance(listings_data, list):
        raise ValueError("listings_data must be a list.")
    normalized = normalize_weights(weights)
    budget = _num(budget_monthly)
    if budget is not None and budget <= 0:
        budget = None

    econs = [_economic_cost(item) for item in listings_data]
    known_econs = [value for value in econs if value is not None and value > 0]
    cheapest = min(known_econs) if known_econs else None
    areas = [
        _num(((item.get("extracted_fields") or {}).get("amenities") or {}).get("area_sqm"))
        for item in listings_data
    ]
    largest_area = max((a for a in areas if a), default=None)

    results: list[dict[str, Any]] = []
    for item, econ in zip(listings_data, econs):
        if not isinstance(item, dict):
            raise ValueError("Every listing must be an object.")
        fields = item.get("extracted_fields") or {}
        commute = item.get("commute_metrics") or {}
        confidence = calculate_data_confidence(fields, commute)

        flex, flex_reasons = _flexibility_subscore(item)
        raw = {
            "price": _price_subscore(econ, cheapest, budget),
            "commute": _commute_subscore(commute),
            "quietness": _quietness_subscore(fields),
            "flexibility": flex,
            "space": _space_subscore(fields, largest_area),
        }
        subscores = {key: round(value if value is not None else 50.0, 1) for key, value in raw.items()}
        deal = sum(subscores[key] * normalized[key] / 100.0 for key in WEIGHT_KEYS)

        contributions: list[dict[str, Any]] = []
        for key in WEIGHT_KEYS:
            label = FACTOR_LABELS[key]
            if raw[key] is None:
                reason = {
                    "price": "rent not confirmed",
                    "commute": "no commute data",
                    "quietness": "not enough noise data",
                    "space": "no area or amenities stated",
                }.get(key, "not enough data")
                contributions.append({"factor": key, "sign": "?", "text": f"{label}: {reason}"})
            elif subscores[key] >= 70:
                contributions.append({"factor": key, "sign": "+", "text": f"good {label}"})
            elif subscores[key] < 40:
                detail = f" ({', '.join(flex_reasons)})" if key == "flexibility" and flex_reasons else ""
                contributions.append({"factor": key, "sign": "-", "text": f"weak {label}{detail}"})

        cost = item.get("cost_result") or {}
        results.append(
            {
                "listing_id": item.get("listing_id"),
                "title": item.get("title") or f"Flat {item.get('listing_id')}",
                "deal_score": round(deal, 1),
                "data_confidence": confidence["score"],
                "missing_critical": confidence["missing_critical"],
                "subscores": subscores,
                "factor_contributions": contributions,
                "monthly_cost": _num((cost.get("c_monthly") or {}).get("known_total")),
                "c_economic": econ,
                "avg_one_way_minutes": _num(commute.get("avg_one_way_minutes")),
                "currency": cost.get("currency"),
            }
        )

    results.sort(key=lambda r: (-r["deal_score"], -r["data_confidence"], str(r["listing_id"])))
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank
    return results


# --------------------------------------------------------- rank explanation


def _fmt_amount(value: float, currency: str | None) -> str:
    text = f"{value:,.0f}"
    return f"{text} {currency}" if currency else text


def generate_rank_change_explanation(
    prev_ranking: list[dict[str, Any]],
    new_ranking: list[dict[str, Any]],
    changed_slider: str,
    *,
    prev_weights: dict[str, Any] | None = None,
    new_weights: dict[str, Any] | None = None,
) -> str:
    """Explain the new leader in one or two plain sentences (Function 22).

    A Python template, no LLM call, so the UI responds instantly.
    """
    if not new_ranking:
        return "Add listings to see a ranking."
    label = FACTOR_LABELS.get(changed_slider, str(changed_slider).replace("_", " "))
    action = "changed"
    if prev_weights and new_weights and changed_slider in WEIGHT_KEYS:
        before = normalize_weights(prev_weights)[changed_slider]
        after = normalize_weights(new_weights)[changed_slider]
        action = "raised" if after > before else "lowered" if after < before else "kept"

    leader = new_ranking[0]
    if not prev_ranking or prev_ranking[0].get("listing_id") == leader.get("listing_id"):
        tail = ""
        if len(new_ranking) > 1:
            gap = leader["deal_score"] - new_ranking[1]["deal_score"]
            tail = f" Its lead over {new_ranking[1]['title']} is now {gap:.1f} points."
        return f"{leader['title']} is still first after you {action} the priority of {label}.{tail}"

    old = next(
        (item for item in new_ranking if item.get("listing_id") == prev_ranking[0].get("listing_id")),
        prev_ranking[0],
    )
    sentence = f"{leader['title']} is now first because you {action} the priority of {label}."
    parts: list[str] = []
    currency = leader.get("currency") or old.get("currency")
    a_cost, b_cost = _num(leader.get("monthly_cost")), _num(old.get("monthly_cost"))
    if a_cost is not None and b_cost is not None and round(a_cost) != round(b_cost):
        diff = abs(a_cost - b_cost)
        word = "higher" if a_cost > b_cost else "lower"
        parts.append(f"its monthly cost is {_fmt_amount(diff, currency)} {word} than {old['title']}")
    a_min, b_min = _num(leader.get("avg_one_way_minutes")), _num(old.get("avg_one_way_minutes"))
    if a_min is not None and b_min is not None and round(a_min) != round(b_min):
        diff = abs(a_min - b_min)
        word = "shorter" if a_min < b_min else "longer"
        parts.append(f"the trip is {diff:.0f} minutes {word} each way")
    if parts:
        joiner = ", but " if len(parts) == 2 and ("higher" in parts[0]) == ("shorter" in parts[1]) else " and "
        body = joiner.join(parts)
        sentence += " " + body[0].upper() + body[1:] + "."
    return sentence
