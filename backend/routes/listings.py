"""Listing API.

Stateless demo endpoints (Stages 1-2): validate, extract-image, extract.
Project endpoints (Stage 6): add listings, analyze, correct fields, resolve risks.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from backend.config import get_settings, load_market_config
from backend.database import get_db
from backend.schemas import (
    AnalyzeRequest,
    ExtractListingRequest,
    FieldUpdateRequest,
    ListingsBatchRequest,
    RiskResolveRequest,
    ExtractListingResponse,
    ImageExtractionResponse,
    ValidateListingRequest,
    ValidateListingResponse,
)
from backend.services.evidence_validator import sanitize_and_validate_extraction
from backend.services.input_cleaner import (
    OCREngineUnavailableError,
    OCRExtractionError,
    UnsupportedFileError,
    extract_text_from_image_detailed,
    normalize_listing_text,
    validate_raw_listing,
)
from backend.services.qwen_extractor import (
    AIInvalidSchemaError,
    AIServiceUnavailableError,
    build_extraction_prompt,
    call_qwen_api,
)

from backend.services import project_service as svc

router = APIRouter(prefix="/api/listings", tags=["listings"])
project_router = APIRouter(tags=["projects"])


@router.post("/validate", response_model=ValidateListingResponse)
def validate_listing(payload: ValidateListingRequest) -> dict:
    """Validate and normalize a listing without writing to the database.

    Returns HTTP 200 for both valid and unusable text: the UI must show a
    per-card error without discarding the other listings (R3.1).
    """
    validation = validate_raw_listing(payload.raw_text)
    normalized = normalize_listing_text(payload.raw_text)
    return {**validation, "normalized": normalized}


@router.post("/extract-image", response_model=ImageExtractionResponse)
async def extract_image(file: UploadFile = File(...)) -> dict:
    """Read text from PNG/JPEG/WEBP with the vision model, then OCR fallback."""
    settings = get_settings()
    data = await file.read(settings.max_image_bytes + 1)
    content_type = file.content_type or ""

    try:
        result = await run_in_threadpool(
            extract_text_from_image_detailed, data, content_type
        )
    except UnsupportedFileError as exc:
        raise HTTPException(status_code=415, detail=exc.to_dict()) from exc
    except OCREngineUnavailableError as exc:
        raise HTTPException(status_code=503, detail=exc.to_dict()) from exc
    except OCRExtractionError as exc:
        raise HTTPException(status_code=422, detail=exc.to_dict()) from exc

    text = result["text"]
    validation = validate_raw_listing(text)
    normalized = normalize_listing_text(text)
    return {
        "text": text,
        "text_source": result["source"],
        "validation": validation,
        "normalized": normalized,
    }


@router.post("/extract", response_model=ExtractListingResponse)
def extract_listing(payload: ExtractListingRequest) -> dict:
    """Stage 2 pipeline: validate -> Qwen -> Evidence Validator.

    Stateless demo endpoint for the AI core. Persisting to projects/listings
    arrives in Stage 6, so nothing is written to the database here.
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

    normalized = normalize_listing_text(payload.raw_text)
    settings = get_settings()
    market_id = payload.market_id or settings.default_market

    try:
        market_config = load_market_config(market_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={
                "error_code": "MARKET_NOT_FOUND",
                "error_message": str(exc),
                "suggestion": "Check market_id or add a market config.",
            },
        ) from exc

    messages = build_extraction_prompt(normalized["cleaned_text"], market_config)

    try:
        raw_extraction = call_qwen_api(
            messages,
            timeout_sec=settings.qwen_timeout_sec,
            max_retries=settings.qwen_max_retries,
        )
    except AIServiceUnavailableError as exc:
        raise HTTPException(status_code=503, detail=exc.to_dict()) from exc
    except AIInvalidSchemaError as exc:
        raise HTTPException(status_code=502, detail=exc.to_dict()) from exc

    extraction = sanitize_and_validate_extraction(payload.raw_text, raw_extraction)

    return {
        "market_id": market_id,
        "model": settings.qwen_model,
        "validation": validation,
        "normalized": normalized,
        "extraction": extraction,
    }


# ------------------------------------------------------------------ Stage 6


@project_router.post("/api/projects/{project_id}/listings")
def add_listings_batch(project_id: int, payload: ListingsBatchRequest, db: Session = Depends(get_db)) -> dict:
    """Save usable listings (1-6). Unusable ones get a per-item error and no record (R3.1)."""
    project = svc.get_project(db, project_id)
    results = svc.add_listings(db, project, [item.model_dump() for item in payload.listings])
    return {"results": results, "project": svc.project_state(db, project)}


@project_router.post("/api/projects/{project_id}/listings/image")
async def add_listing_image(
    project_id: int,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    address: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> dict:
    """Add a listing from a photo: vision model first, OCR fallback."""
    project = svc.get_project(db, project_id)
    settings = get_settings()
    data = await file.read(settings.max_image_bytes + 1)
    try:
        result = await run_in_threadpool(extract_text_from_image_detailed, data, file.content_type or "")
    except UnsupportedFileError as exc:
        raise HTTPException(status_code=415, detail=exc.to_dict()) from exc
    except OCREngineUnavailableError as exc:
        raise HTTPException(status_code=503, detail=exc.to_dict()) from exc
    except OCRExtractionError as exc:
        raise HTTPException(status_code=422, detail=exc.to_dict()) from exc
    results = await run_in_threadpool(
        svc.add_listings,
        db,
        project,
        [{"raw_text": result["text"], "title": title, "address": address}],
        source_type="image",
    )
    return {"results": results, "text": result["text"], "text_source": result["source"],
            "project": svc.project_state(db, project)}


@project_router.post("/api/projects/{project_id}/analyze")
def analyze_project_listings(
    project_id: int,
    payload: AnalyzeRequest | None = None,
    db: Session = Depends(get_db),
) -> dict:
    """Qwen -> Evidence Validator -> RAG -> Commute -> True Cost -> Radar -> Scoring.

    On a model outage, already analysed listings stay saved and the response
    has status="partial_error" so the UI can offer "Retry failed only" (R3.2).
    """
    project = svc.get_project(db, project_id)
    report = svc.analyze_project(db, project, payload.listing_ids if payload else None)
    return {**report, "project": svc.project_state(db, project)}


@project_router.patch("/api/listings/{listing_id}/fields")
def update_listing_field_manual(listing_id: int, payload: FieldUpdateRequest, db: Session = Depends(get_db)) -> dict:
    """Save a correction (user_verified=True) and recompute cost, radar and scores."""
    listing = svc.find_listing(db, listing_id)
    svc.update_listing_field(db, listing, payload.field_name, payload.value)
    return svc.project_state(db, listing.project)


@project_router.delete("/api/listings/{listing_id}")
def delete_listing(listing_id: int, db: Session = Depends(get_db)) -> dict:
    """Remove a listing from its project and recompute the ranking."""
    listing = svc.find_listing(db, listing_id)
    project = listing.project
    svc.delete_listing(db, listing)
    return svc.project_state(db, project)


@project_router.patch("/api/risks/{risk_id}/resolve")
def toggle_risk_resolved(risk_id: int, payload: RiskResolveRequest | None = None, db: Session = Depends(get_db)) -> dict:
    """Mark a red flag as checked with the landlord (or undo it)."""
    flag = svc.toggle_risk(db, svc.find_risk(db, risk_id), payload.is_resolved if payload else None)
    return {"id": flag.id, "key": flag.flag_key, "is_resolved": flag.is_resolved}
