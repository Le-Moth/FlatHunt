"""Stage 1-2 API: input validation, photo reading, and evidence-checked extraction."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.config import get_settings, load_market_config
from backend.schemas import (
    ExtractListingRequest,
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

router = APIRouter(prefix="/api/listings", tags=["listings"])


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
