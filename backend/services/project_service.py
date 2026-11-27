"""Project pipeline and persistence (Stage 6).

One place that owns the full flow for a comparison project:

  add listings  -> validate (R3.1), save only usable ones
  analyze       -> Qwen -> Evidence Validator -> Market RAG      (per listing, AI)
                   Commute -> True Cost -> Red Flag Radar -> Scoring (whole project, Python)
  edits         -> manual field corrections, places, slider weights
                   recompute the Python part only: no new model call

If Qwen fails (R3.2) the listings already analysed stay saved, the failed one
is marked with a retryable error, and nothing fake is stored.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import get_settings, load_market_config
from backend.models import CostSnapshot, ExtractedField, Listing, Project, RiskFlag, UserPoint
from backend.services.commute_service import calculate_commute_metrics, geocode_address
from backend.services.evidence_validator import sanitize_and_validate_extraction
from backend.services.input_cleaner import normalize_listing_text, validate_raw_listing
from backend.services.market_rag import retrieve_relevant_nuances, verify_nuances_with_qwen_rag
from backend.services.qwen_extractor import (
    AIServiceError,
    AIServiceUnavailableError,
    build_extraction_prompt,
    call_qwen_api,
)
from backend.services.red_flag_radar import build_red_flag_radar, summarize_radar
from backend.services.scoring_engine import (
    calculate_deal_scores,
    generate_rank_change_explanation,
    normalize_weights,
)
from backend.services.true_cost_engine import calculate_true_cost

logger = logging.getLogger(__name__)

MAX_LISTINGS = 6
MAX_POINTS = 10

# Blocks of the sanitized extraction, stored one row each in extracted_fields.
EXTRACTION_BLOCKS = (
    "rent",
    "deposit",
    "utilities",
    "agency_fee",
    "advance_payment",
    "contract_terms",
    "realtor_signals",
    "amenities",
    "contradictions",
    "raw_risks",
    "warnings",
    "evidence_summary",
)

# What a user may correct by hand, and the allowed value of each key.
_NUM = "number"
EDITABLE_FIELDS: dict[str, dict[str, Any]] = {
    "rent": {"amount": _NUM, "period": ("month", "week", "day"), "currency": "currency"},
    "deposit": {
        "amount": _NUM,
        "multiplier_months": _NUM,
        "type": ("refundable_deposit", "last_month_payment", "negotiable", "none", "unknown"),
    },
    "utilities": {"amount": _NUM, "status": ("included", "excluded", "partial", "unknown")},
    "agency_fee": {
        "amount": _NUM,
        "percent_of_rent": _NUM,
        "status": ("included", "excluded", "none", "unknown"),
    },
    "advance_payment": {"months_required": _NUM, "amount": _NUM},
    "contract_terms": {
        "min_term_months": _NUM,
        "formal_contract": ("yes", "no", "unclear"),
        "payment_method": ("cash_only", "bank", "any", "unknown"),
    },
    "amenities": {"area_sqm": _NUM, "noise_info": "text", "pets_allowed": "bool"},
}


class ProjectError(Exception):
    """A user-facing error with a stable code."""

    def __init__(self, error_code: str, message: str, suggestion: str | None = None, status: int = 422):
        super().__init__(message)
        self.error_code = error_code
        self.suggestion = suggestion
        self.status = status

    def to_dict(self) -> dict[str, Any]:
        return {"error_code": self.error_code, "error_message": str(self), "suggestion": self.suggestion}


# ------------------------------------------------------------------ helpers


def get_project(session: Session, project_id: int) -> Project:
    project = session.get(Project, project_id)
    if project is None:
        raise ProjectError("PROJECT_NOT_FOUND", f"Project {project_id} was not found.", status=404)
    return project


def _market(project: Project) -> dict[str, Any]:
    return load_market_config(project.market_id)


def _city_hint(market: dict[str, Any]) -> str:
    return market.get("city_hint") or market.get("city") or ""


def _extraction_of(listing: Listing) -> dict[str, Any]:
    return {row.field_name: copy.deepcopy(row.value_json) for row in listing.extracted_fields}


def _listing_coords(listing: Listing) -> dict[str, float] | None:
    if listing.lat is None or listing.lon is None:
        return None
    return {"lat": listing.lat, "lon": listing.lon}


def _points_payload(project: Project) -> list[dict[str, Any]]:
    return [
        {
            "label": point.label,
            "lat": point.lat,
            "lon": point.lon,
            "trips_per_week": point.trips_per_week,
            "transport_mode": point.transport_mode,
            "ticket_cost": point.ticket_cost,
        }
        for point in project.points
    ]


def _rag_nuances_of(listing: Listing) -> list[dict[str, Any]]:
    """Rebuild RAG nuances from stored flags so recomputes need no model call."""
    return [
        {
            "kb_doc_id": flag.kb_doc_id,
            "title": flag.title,
            "severity": flag.severity,
            "evidence_quote": flag.evidence_quote,
            "evidence_start_idx": flag.evidence_start_idx,
            "evidence_end_idx": flag.evidence_end_idx,
            "explanation": flag.explanation,
            "impact": flag.impact,
            "questions_to_ask": list(flag.questions_json or []),
            "confidence": flag.confidence,
            "status": flag.status,
        }
        for flag in listing.risk_flags
        if flag.source == "rag_mentality"
    ]


# ------------------------------------------------------------- create / input


def create_project(
    session: Session,
    *,
    market_id: str | None,
    budget_monthly: float,
    hour_value: float,
    weights: dict[str, Any] | None,
    name: str | None = None,
) -> Project:
    market_id = market_id or get_settings().default_market
    try:
        market = load_market_config(market_id)
    except ValueError as exc:
        raise ProjectError("MARKET_NOT_FOUND", str(exc), "Check market_id or add a market config.", 404) from exc
    try:
        normalized = normalize_weights(weights)
    except ValueError as exc:
        raise ProjectError("INVALID_WEIGHTS", str(exc)) from exc
    project = Project(
        name=name,
        market_id=market_id,
        currency=market["currency"],
        budget_monthly=float(budget_monthly or 0.0),
        hour_value=float(hour_value or 0.0),
        weights_json=normalized,
    )
    session.add(project)
    session.commit()
    return project


def update_project_settings(
    session: Session,
    project: Project,
    *,
    name: str | None = None,
    budget_monthly: float | None = None,
    hour_value: float | None = None,
) -> Project:
    """Change name, budget or value of an hour; recompute without the model."""
    if name is not None:
        project.name = name.strip()[:120] or None
    if budget_monthly is not None:
        project.budget_monthly = float(budget_monthly)
    if hour_value is not None:
        project.hour_value = float(hour_value)
    session.flush()
    recompute_project(session, project)
    session.commit()
    return project


def add_listings(
    session: Session,
    project: Project,
    items: list[dict[str, Any]],
    *,
    source_type: str = "text",
) -> list[dict[str, Any]]:
    """Save usable listings; report unusable ones without creating records (R3.1).

    Each item: {raw_text, title?, address?}. Returns one result per item, in
    order: {"index", "status": "saved" | "rejected", "listing_id"?, error...}.
    """
    market = _market(project)
    results: list[dict[str, Any]] = []
    slots = MAX_LISTINGS - len(project.listings)

    for index, item in enumerate(items):
        raw_text = item.get("raw_text")
        validation = validate_raw_listing(raw_text)
        if not validation["is_valid"]:
            results.append({"index": index, "status": "rejected", **{k: validation[k] for k in ("error_code", "error_message", "suggestion")}})
            continue
        if slots <= 0:
            results.append(
                {
                    "index": index,
                    "status": "rejected",
                    "error_code": "PROJECT_FULL",
                    "error_message": f"A project holds at most {MAX_LISTINGS} listings.",
                    "suggestion": "Remove a listing or start a new comparison.",
                }
            )
            continue

        normalized = normalize_listing_text(raw_text)
        listing = Listing(
            project=project,
            title=(item.get("title") or "").strip() or None,
            source_type=source_type,
            raw_text=raw_text,  # stored unchanged for the Evidence Validator
            language=normalized["detected_language"],
            status="pending",
        )
        address = (item.get("address") or "").strip()
        if address:
            _set_listing_address(listing, address, market)
        session.add(listing)
        session.flush()
        if not listing.title:
            used = {item.title for item in project.listings}
            listing.title = next(
                (f"Flat {letter}" for letter in "ABCDEFGHIJ" if f"Flat {letter}" not in used),
                f"Flat {listing.id}",
            )
        slots -= 1
        results.append({"index": index, "status": "saved", "listing_id": listing.id})

    session.commit()
    return results


def _set_listing_address(listing: Listing, address: str, market: dict[str, Any]) -> None:
    found = geocode_address(address, _city_hint(market))
    listing.address = address
    listing.lat, listing.lon = found["lat"], found["lon"]
    listing.geocode_status = found["status"]


def save_user_points(session: Session, project: Project, points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace the project's places, geocoding addresses that have no coordinates."""
    if len(points) > MAX_POINTS:
        raise ProjectError("TOO_MANY_POINTS", f"At most {MAX_POINTS} places are allowed.")
    market = _market(project)
    project.points.clear()
    session.flush()
    report: list[dict[str, Any]] = []
    for item in points:
        lat, lon, status = item.get("lat"), item.get("lon"), "provided"
        if (lat is None or lon is None) and item.get("address"):
            found = geocode_address(item["address"], _city_hint(market))
            lat, lon, status = found["lat"], found["lon"], found["status"]
        elif lat is None or lon is None:
            status = "not_found"
        ticket = item.get("ticket_cost")
        if ticket is None:
            ticket = market.get("public_transit_ticket_cost", 0.0) if item.get("transport_mode", "transit") == "transit" else 0.0
        project.points.append(
            UserPoint(
                label=item["label"],
                address=item.get("address") or "",
                lat=lat,
                lon=lon,
                trips_per_week=float(item.get("trips_per_week", 5)),
                transport_mode=item.get("transport_mode", "transit"),
                ticket_cost=float(ticket),
            )
        )
        report.append({"label": item["label"], "geocode_status": status, "lat": lat, "lon": lon})
    session.flush()
    recompute_project(session, project)
    session.commit()
    return report


# ----------------------------------------------------------------- analysis


def _store_extraction(session: Session, listing: Listing, extraction: dict[str, Any]) -> None:
    listing.extracted_fields.clear()
    session.flush()
    for name in EXTRACTION_BLOCKS:
        value = extraction.get(name)
        if value is None:
            continue
        row = ExtractedField(field_name=name, value_json=copy.deepcopy(value))
        if isinstance(value, dict):
            row.status = value.get("status") if value.get("status") in ("confirmed", "unknown", "conflict", "estimated") else "confirmed"
            row.evidence_quote = value.get("evidence")
            row.quote_start_idx = value.get("quote_start_idx")
            row.quote_end_idx = value.get("quote_end_idx")
            row.quote_verified = bool(value.get("quote_verified"))
            row.user_verified = bool(value.get("user_verified"))
        else:
            row.status = "confirmed"
        listing.extracted_fields.append(row)


def _analyze_one(session: Session, listing: Listing, market: dict[str, Any], market_id: str) -> None:
    """AI part for one listing. Raises AIServiceError on model failure."""
    settings = get_settings()
    normalized = normalize_listing_text(listing.raw_text)
    messages = build_extraction_prompt(normalized["cleaned_text"], market)
    raw = call_qwen_api(messages, timeout_sec=settings.qwen_timeout_sec, max_retries=settings.qwen_max_retries)
    extraction = sanitize_and_validate_extraction(listing.raw_text, raw)
    _store_extraction(session, listing, extraction)

    # Grounded RAG never raises on an AI outage: it falls back to rules.
    retrieved = retrieve_relevant_nuances(listing.raw_text, extraction, market_id, top_k=settings.rag_top_k)
    nuances = verify_nuances_with_qwen_rag(listing.raw_text, retrieved)
    for flag in [f for f in listing.risk_flags if f.source == "rag_mentality"]:
        listing.risk_flags.remove(flag)
    session.flush()
    for item in nuances:
        listing.risk_flags.append(
            RiskFlag(
                source="rag_mentality",
                category="Realtor & Mentality",
                title=item["title"],
                severity=item["severity"],
                evidence_quote=item.get("evidence_quote"),
                evidence_start_idx=item.get("evidence_start_idx"),
                evidence_end_idx=item.get("evidence_end_idx"),
                kb_doc_id=item.get("kb_doc_id"),
                explanation=item.get("explanation"),
                impact=item.get("impact"),
                questions_json=list(item.get("questions_to_ask") or []),
                confidence=float(item.get("confidence") or 0.0),
                status=item.get("status") or "confirmed",
            )
        )
    listing.status = "parsed"
    listing.error_code = None
    listing.error_message = None


def analyze_project(
    session: Session,
    project: Project,
    listing_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Run the AI part for every pending or failed listing, then recompute.

    listing_ids limits the run to some listings, so the UI can analyse them
    one at a time and show progress per listing.

    On a model outage the listings analysed so far stay saved, the failing one
    gets a retryable error, and the rest stay pending for the retry (R3.2).
    """
    market = _market(project)
    todo = [listing for listing in project.listings if listing.status in ("pending", "error")]
    if listing_ids is not None:
        wanted = set(listing_ids)
        unknown = wanted - {listing.id for listing in project.listings}
        if unknown:
            raise ProjectError(
                "LISTING_NOT_FOUND",
                f"Listings {sorted(unknown)} are not in project {project.id}.",
                status=404,
            )
        todo = [listing for listing in todo if listing.id in wanted]
    processed: list[int] = []
    failed: list[dict[str, Any]] = []
    outage: AIServiceUnavailableError | None = None

    for listing in todo:
        if outage is not None:
            break  # the service is down; do not burn retries on every listing
        try:
            _analyze_one(session, listing, market, project.market_id)
            session.commit()
            processed.append(listing.id)
        except AIServiceError as exc:
            session.rollback()
            listing = session.get(Listing, listing.id)
            listing.status = "error"
            listing.error_code = exc.error_code
            listing.error_message = str(exc)
            session.commit()
            failed.append({"listing_id": listing.id, **exc.to_dict()})
            if isinstance(exc, AIServiceUnavailableError):
                outage = exc

    session.refresh(project)
    recompute_project(session, project)
    session.commit()

    remaining = [listing.id for listing in project.listings if listing.status in ("pending", "error")]
    if not todo:
        status = "nothing_to_do"
    elif failed or remaining:
        status = "partial_error"
    else:
        status = "ok"
    return {
        "status": status,
        "processed_listing_ids": processed,
        "failed": failed,
        "pending_listing_ids": remaining,
        "retry_hint": (
            "Some listings were not analysed. Already analysed listings are saved; "
            "press 'Retry failed only' to continue."
            if remaining
            else None
        ),
    }


# ---------------------------------------------------------------- recompute


def recompute_project(session: Session, project: Project) -> list[dict[str, Any]]:
    """Python part only: commute, True Cost, radar, confidence, ranking.

    Safe to call after any edit; it never calls the model. Resolved flags keep
    their resolved state when the same flag comes back.
    """
    market = _market(project)
    points = _points_payload(project)
    parsed = [listing for listing in project.listings if listing.status == "parsed"]
    rank_input: list[dict[str, Any]] = []
    per_listing: dict[int, dict[str, Any]] = {}

    for listing in parsed:
        extraction = _extraction_of(listing)
        commute = calculate_commute_metrics(_listing_coords(listing), points, market)
        cost = calculate_true_cost(
            extraction,
            commute,
            project.hour_value,
            currency=(extraction.get("rent") or {}).get("currency") or project.currency,
        )
        flags = build_red_flag_radar(extraction, cost, _rag_nuances_of(listing), market, commute_metrics=commute)
        resolved_keys = {flag.flag_key for flag in listing.risk_flags if flag.is_resolved and flag.flag_key}

        # Replace stored flags with the fresh radar (RAG flags included).
        listing.risk_flags.clear()
        session.flush()
        for flag in flags:
            listing.risk_flags.append(
                RiskFlag(
                    source=flag["source"],
                    category=flag["category"],
                    title=flag["title"][:255],
                    severity=flag["severity"],
                    evidence_quote=flag["evidence_quote"],
                    evidence_start_idx=flag["evidence_start_idx"],
                    evidence_end_idx=flag["evidence_end_idx"],
                    flag_key=flag["id"],
                    rule_id=flag.get("rule_id"),
                    kb_doc_id=flag["kb_doc_id"],
                    explanation=flag["explanation"],
                    impact=flag["impact"],
                    questions_json=flag["questions_to_ask"],
                    confidence=flag["confidence"],
                    status=flag["status"],
                    is_resolved=flag["id"] in resolved_keys,
                )
            )
        per_listing[listing.id] = {"extraction": extraction, "commute": commute, "cost": cost, "flags": flags}
        rank_input.append(
            {
                "listing_id": str(listing.id),
                "title": listing.title,
                "extracted_fields": extraction,
                "cost_result": cost,
                "commute_metrics": commute,
                "red_flags": flags,
            }
        )

    ranking = calculate_deal_scores(rank_input, project.weights_json, project.budget_monthly)
    by_id = {int(item["listing_id"]): item for item in ranking}

    for listing in parsed:
        data = per_listing[listing.id]
        cost = data["cost"]
        rank = by_id[listing.id]
        monthly, move, annual = cost["c_monthly"], cost["c_move"], cost["c_annual"]
        snapshot = listing.cost_snapshot or CostSnapshot()
        snapshot.c_monthly_min = monthly["known_total"]
        snapshot.c_monthly_max = None if monthly["has_unknowns"] else monthly["known_total"]
        snapshot.c_move = move["total_cash_needed"]
        snapshot.deposit_separate = move["refundable_deposit"]
        snapshot.c_annual_min = annual["known_total"]
        snapshot.c_annual_max = None if annual["has_unknowns"] else annual["known_total"]
        snapshot.commute_hours_month = data["commute"].get("monthly_commute_hours")
        snapshot.c_time = cost["c_time"]
        snapshot.c_economic = cost["c_economic"]
        snapshot.unknown_count = len(set(monthly["unknown_items"]) | set(move["unknown_items"]))
        snapshot.deal_score = rank["deal_score"]
        snapshot.data_confidence = rank["data_confidence"]
        snapshot.breakdown_json = {"true_cost": cost, "commute": data["commute"], "ranking": rank}
        listing.cost_snapshot = snapshot

    session.flush()
    return ranking


# -------------------------------------------------------------------- edits


def _check_value(field: str, key: str, value: Any) -> Any:
    rule = EDITABLE_FIELDS[field].get(key)
    if rule is None:
        raise ProjectError("FIELD_NOT_EDITABLE", f"'{field}.{key}' cannot be edited.")
    if value is None:
        return None
    if rule == _NUM:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ProjectError("INVALID_FIELD_VALUE", f"'{field}.{key}' must be a non-negative number.")
        return float(value)
    if rule == "bool":
        if not isinstance(value, bool):
            raise ProjectError("INVALID_FIELD_VALUE", f"'{field}.{key}' must be true or false.")
        return value
    if rule == "text":
        return str(value)[:300]
    if rule == "currency":
        text = str(value).strip().upper()
        if len(text) != 3 or not text.isalpha():
            raise ProjectError("INVALID_FIELD_VALUE", "currency must be a three-letter code.")
        return text
    if value not in rule:
        raise ProjectError("INVALID_FIELD_VALUE", f"'{field}.{key}' must be one of: {', '.join(rule)}.")
    return value


def update_listing_field(session: Session, listing: Listing, field_name: str, value: dict[str, Any]) -> None:
    """Apply a manual correction (user_verified=True) and recompute the project."""
    project = listing.project
    if field_name == "address":
        address = str((value or {}).get("address") or "").strip()
        if not address:
            raise ProjectError("INVALID_FIELD_VALUE", "address must not be empty.")
        _set_listing_address(listing, address[:512], _market(project))
    else:
        if field_name not in EDITABLE_FIELDS:
            raise ProjectError(
                "FIELD_NOT_EDITABLE",
                f"'{field_name}' cannot be edited.",
                f"Editable fields: address, {', '.join(EDITABLE_FIELDS)}.",
            )
        if listing.status != "parsed":
            raise ProjectError("LISTING_NOT_ANALYZED", "Analyse the listing before correcting its fields.", status=409)
        if not isinstance(value, dict) or not value:
            raise ProjectError("INVALID_FIELD_VALUE", "value must be an object with at least one key.")
        clean = {key: _check_value(field_name, key, item) for key, item in value.items()}

        row = next((r for r in listing.extracted_fields if r.field_name == field_name), None)
        if row is None:
            row = ExtractedField(field_name=field_name, value_json={})
            listing.extracted_fields.append(row)
        block = copy.deepcopy(row.value_json) if isinstance(row.value_json, dict) else {}
        block.update(clean)
        block["user_verified"] = True
        if "status" in block and block.get("status") in ("unknown", "conflict") and field_name in ("rent", "deposit", "advance_payment"):
            block["status"] = "confirmed"
        if field_name == "rent" and block.get("period") is None:
            block["period"] = "month"
        row.value_json = block
        row.user_verified = True
        row.status = "confirmed" if field_name in ("rent", "deposit", "advance_payment") else row.status

        # A corrected field resolves its contradictions.
        contradictions = next((r for r in listing.extracted_fields if r.field_name == "contradictions"), None)
        if contradictions and isinstance(contradictions.value_json, list):
            items = copy.deepcopy(contradictions.value_json)
            for item in items:
                if isinstance(item, dict) and item.get("field") == field_name:
                    item["resolved"] = True
            contradictions.value_json = items

    session.flush()
    recompute_project(session, project)
    session.commit()


def toggle_risk(session: Session, flag: RiskFlag, is_resolved: bool | None) -> RiskFlag:
    flag.is_resolved = (not flag.is_resolved) if is_resolved is None else bool(is_resolved)
    session.commit()
    return flag


def recalculate_weights(
    session: Session,
    project: Project,
    weights: dict[str, Any],
    changed_slider: str | None,
) -> dict[str, Any]:
    """Slider move: new weights, new ranking, explanation. No model call."""
    try:
        new_weights = normalize_weights(weights)
    except ValueError as exc:
        raise ProjectError("INVALID_WEIGHTS", str(exc)) from exc
    previous_ranking = [
        listing.cost_snapshot.breakdown_json.get("ranking")
        for listing in project.listings
        if listing.status == "parsed" and listing.cost_snapshot and listing.cost_snapshot.breakdown_json.get("ranking")
    ]
    previous_ranking.sort(key=lambda item: item["rank"])
    previous_weights = dict(project.weights_json)

    project.weights_json = new_weights
    session.flush()
    ranking = recompute_project(session, project)
    session.commit()

    explanation = None
    if changed_slider and ranking:
        explanation = generate_rank_change_explanation(
            previous_ranking, ranking, changed_slider, prev_weights=previous_weights, new_weights=new_weights
        )
    return {"weights": new_weights, "ranking": ranking, "rank_change_explanation": explanation}


def delete_listing(session: Session, listing: Listing) -> None:
    project = listing.project
    session.delete(listing)
    session.flush()
    session.refresh(project)
    recompute_project(session, project)
    session.commit()


# -------------------------------------------------------------------- state


def project_state(session: Session, project: Project) -> dict[str, Any]:
    """Everything the UI needs to restore the page after a reload."""
    session.refresh(project)
    listings = []
    for listing in sorted(project.listings, key=lambda item: item.id):
        snapshot = listing.cost_snapshot
        breakdown = snapshot.breakdown_json if snapshot else {}
        flags = [
            {
                "id": flag.id,
                "key": flag.flag_key,
                "source": flag.source,
                "category": flag.category,
                "title": flag.title,
                "severity": flag.severity,
                "evidence_quote": flag.evidence_quote,
                "evidence_start_idx": flag.evidence_start_idx,
                "evidence_end_idx": flag.evidence_end_idx,
                "kb_doc_id": flag.kb_doc_id,
                "explanation": flag.explanation,
                "impact": flag.impact,
                "questions_to_ask": flag.questions_json or [],
                "confidence": flag.confidence,
                "status": flag.status,
                "is_resolved": flag.is_resolved,
            }
            for flag in listing.risk_flags
        ]
        listings.append(
            {
                "id": listing.id,
                "title": listing.title,
                "source_type": listing.source_type,
                "status": listing.status,
                "error_code": listing.error_code,
                "error_message": listing.error_message,
                "language": listing.language,
                "raw_text": listing.raw_text,
                "address": listing.address,
                "geocode_status": listing.geocode_status,
                "extraction": _extraction_of(listing) if listing.status == "parsed" else None,
                "true_cost": breakdown.get("true_cost"),
                "commute": breakdown.get("commute"),
                "ranking": breakdown.get("ranking"),
                "deal_score": snapshot.deal_score if snapshot else None,
                "data_confidence": snapshot.data_confidence if snapshot else None,
                "red_flags": flags,
                "radar_summary": summarize_radar(flags),
            }
        )
    ranked = sorted(
        (item for item in listings if item["ranking"]),
        key=lambda item: item["ranking"]["rank"],
    )
    return {
        "id": project.id,
        "name": project.name,
        "market_id": project.market_id,
        "currency": project.currency,
        "budget_monthly": project.budget_monthly,
        "hour_value": project.hour_value,
        "weights": project.weights_json,
        "created_at": project.created_at.isoformat() if project.created_at else None,
        "points": [
            {
                "id": point.id,
                "label": point.label,
                "address": point.address,
                "lat": point.lat,
                "lon": point.lon,
                "trips_per_week": point.trips_per_week,
                "transport_mode": point.transport_mode,
                "ticket_cost": point.ticket_cost,
                "located": point.lat is not None and point.lon is not None,
            }
            for point in project.points
        ],
        "listings": listings,
        "ranking": [item["id"] for item in ranked],
        "counts": {
            "total": len(listings),
            "parsed": sum(1 for item in listings if item["status"] == "parsed"),
            "pending": sum(1 for item in listings if item["status"] == "pending"),
            "error": sum(1 for item in listings if item["status"] == "error"),
        },
    }


def find_listing(session: Session, listing_id: int) -> Listing:
    listing = session.get(Listing, listing_id)
    if listing is None:
        raise ProjectError("LISTING_NOT_FOUND", f"Listing {listing_id} was not found.", status=404)
    return listing


def find_risk(session: Session, risk_id: int) -> RiskFlag:
    flag = session.execute(select(RiskFlag).where(RiskFlag.id == risk_id)).scalar_one_or_none()
    if flag is None:
        raise ProjectError("RISK_NOT_FOUND", f"Risk flag {risk_id} was not found.", status=404)
    return flag
