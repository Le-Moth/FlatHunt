"""Stateless True Cost demo endpoint (Stage 4).

Geocodes the flat and the user's places, computes commute metrics, then runs
the deterministic True Cost Engine. Nothing is stored: persistence and
per-project recalculation arrive in Stage 6.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from backend.config import get_settings, load_market_config
from backend.schemas import TrueCostRequest, TrueCostResponse
from backend.services.commute_service import calculate_commute_metrics, geocode_address
from backend.services.true_cost_engine import calculate_true_cost

router = APIRouter(prefix="/api/true-cost", tags=["true-cost"])


def _compute(payload: TrueCostRequest, market_id: str, market: dict) -> dict:
    city_hint = market.get("city_hint") or market.get("city") or ""

    if payload.listing_coords is not None:
        location = {**payload.listing_coords.model_dump(), "status": "provided"}
    elif payload.listing_address:
        location = geocode_address(payload.listing_address, city_hint)
    else:
        location = {"lat": None, "lon": None, "status": "not_provided"}

    points = []
    for point in payload.user_points:
        data = point.model_dump()
        if (data["lat"] is None or data["lon"] is None) and data["address"]:
            found = geocode_address(data["address"], city_hint)
            data["lat"], data["lon"] = found["lat"], found["lon"]
            data["geocode_status"] = found["status"]
        points.append(data)

    listing_coords = location if location.get("lat") is not None else None
    commute = calculate_commute_metrics(listing_coords, points, market)
    true_cost = calculate_true_cost(
        payload.extracted_fields,
        commute,
        payload.hour_value,
        currency=(payload.extracted_fields.get("rent") or {}).get("currency") or market["currency"],
    )
    return {
        "market_id": market_id,
        "currency": true_cost["currency"],
        "listing_location": location,
        "commute": commute,
        "true_cost": true_cost,
    }


@router.post("/calculate", response_model=TrueCostResponse)
async def calculate(payload: TrueCostRequest) -> dict:
    """Compute C_monthly, C_move, C_annual, C_time and C_economic for one flat."""
    market_id = payload.market_id or get_settings().default_market
    try:
        market = load_market_config(market_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={
                "error_code": "MARKET_NOT_FOUND",
                "error_message": str(exc),
                "suggestion": "Check market_id or add a market config.",
            },
        ) from exc

    try:
        return await run_in_threadpool(_compute, payload, market_id, market)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error_code": "INVALID_COST_INPUT",
                "error_message": str(exc),
                "suggestion": "Check the extraction fields and your places.",
            },
        ) from exc
