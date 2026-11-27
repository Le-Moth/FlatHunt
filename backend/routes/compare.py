"""Stage 5 API: Red Flag Radar, Data Confidence, Deal Score ranking.

Both endpoints are stateless and deterministic (no model calls), so they
answer instantly. Stage 6 adds project-based versions that read from SQLite.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.config import get_settings, load_market_config
from backend.database import get_db
from backend.schemas import RadarRequest, RadarResponse, RankRequest, RankResponse, RecalculateRequest
from backend.services import project_service as svc
from backend.services.red_flag_radar import build_red_flag_radar, summarize_radar
from backend.services.scoring_engine import (
    calculate_data_confidence,
    calculate_deal_scores,
    generate_rank_change_explanation,
    normalize_weights,
)

router = APIRouter(prefix="/api", tags=["compare"])


def _bad_input(exc: ValueError) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={
            "error_code": "INVALID_SCORING_INPUT",
            "error_message": str(exc),
            "suggestion": "Pass the outputs of /extract, /true-cost/calculate and /rag/check-nuances unchanged.",
        },
    )


@router.post("/radar/build", response_model=RadarResponse)
def build_radar(payload: RadarRequest) -> dict:
    """Red Flag Radar and Data Confidence for one listing (T5.1, T5.2)."""
    market_id = payload.market_id or get_settings().default_market
    try:
        market = load_market_config(market_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "MARKET_NOT_FOUND", "error_message": str(exc),
                    "suggestion": "Check market_id or add a market config."},
        ) from exc
    try:
        flags = build_red_flag_radar(
            payload.extracted_fields,
            payload.cost_result,
            payload.rag_nuances,
            market,
            commute_metrics=payload.commute_metrics,
        )
        confidence = calculate_data_confidence(payload.extracted_fields, payload.commute_metrics)
    except ValueError as exc:
        raise _bad_input(exc) from exc
    return {"red_flags": flags, "summary": summarize_radar(flags), "data_confidence": confidence}


@router.post("/compare/rank", response_model=RankResponse)
def rank_listings(payload: RankRequest) -> dict:
    """Deal Score ranking for 1–6 flats, plus an explanation after a slider move."""
    listings = [item.model_dump() for item in payload.listings]
    ids = [item["listing_id"] for item in listings]
    if len(ids) != len(set(ids)):
        raise HTTPException(
            status_code=422,
            detail={"error_code": "DUPLICATE_LISTING_ID", "error_message": "listing_id values must be unique.",
                    "suggestion": "Give every flat its own listing_id."},
        )
    weights = payload.weights.model_dump()
    try:
        ranking = calculate_deal_scores(listings, weights, payload.budget_monthly)
        explanation = None
        if payload.previous_weights is not None and payload.changed_slider:
            previous = calculate_deal_scores(listings, payload.previous_weights.model_dump(), payload.budget_monthly)
            explanation = generate_rank_change_explanation(
                previous,
                ranking,
                payload.changed_slider,
                prev_weights=payload.previous_weights.model_dump(),
                new_weights=weights,
            )
    except ValueError as exc:
        raise _bad_input(exc) from exc
    return {"weights": normalize_weights(weights), "ranking": ranking, "rank_change_explanation": explanation}


@router.post("/projects/{project_id}/recalculate")
def recalculate_with_weights(project_id: int, payload: RecalculateRequest, db: Session = Depends(get_db)) -> dict:
    """Slider move: save weights, re-rank, explain. No model call, instant."""
    project = svc.get_project(db, project_id)
    result = svc.recalculate_weights(db, project, payload.weights.model_dump(), payload.changed_slider)
    return {**result, "project": svc.project_state(db, project)}
