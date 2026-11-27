"""Standalone grounded-RAG endpoint for local rental nuances (T3.3)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.config import get_settings, load_market_config
from backend.schemas import RagCheckRequest, RagCheckResponse
from backend.services.input_cleaner import validate_raw_listing
from backend.services.market_rag import (
    retrieve_relevant_nuances,
    verify_nuances_with_qwen_rag,
)

router = APIRouter(prefix="/api/rag", tags=["rag"])

DISCLAIMER = (
    "This describes common market practices and everyday risks. "
    "It is not legal advice and does not replace a lawyer or a formal lease review."
)


@router.post("/check-nuances", response_model=RagCheckResponse)
def check_nuances(payload: RagCheckRequest) -> dict:
    """Retrieve and verify local rental nuances for a listing.

    The endpoint works with raw text alone or with an existing extraction JSON.
    Qwen confirms the retrieved cards; if it is unavailable, a deterministic
    rule-based fallback returns the same cards with source="rag_rule_fallback".
    """
    validation = validate_raw_listing(payload.raw_text)
    if not validation["is_valid"]:
        raise HTTPException(
            status_code=422,
            detail={
                "error_code": validation["error_code"],
                "error_message": validation["error_message"],
                "suggestion": validation["suggestion"],
            },
        )

    settings = get_settings()
    market_id = payload.market_id or settings.default_market

    try:
        load_market_config(market_id)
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
        retrieved = retrieve_relevant_nuances(
            payload.raw_text,
            payload.extracted_json,
            market_id,
            top_k=settings.rag_top_k,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=500,
            detail={
                "error_code": "RAG_KB_ERROR",
                "error_message": str(exc),
                "suggestion": "Check knowledge_base/kb_market_nuances.json.",
            },
        ) from exc

    matched = verify_nuances_with_qwen_rag(payload.raw_text, retrieved)

    checklist: list[str] = []
    seen: set[str] = set()
    for nuance in matched:
        for question in nuance.get("questions_to_ask", []):
            if question not in seen:
                seen.add(question)
                checklist.append(question)

    return {
        "market_id": market_id,
        "matched_nuances": matched,
        "questions_checklist": checklist,
        "disclaimer": DISCLAIMER,
    }
