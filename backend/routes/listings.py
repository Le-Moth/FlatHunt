"""API этапа 1: проверка текста и извлечение текста с изображения."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.config import get_settings
from backend.schemas import (
    ImageExtractionResponse,
    ValidateListingRequest,
    ValidateListingResponse,
)
from backend.services.input_cleaner import (
    OCREngineUnavailableError,
    OCRExtractionError,
    UnsupportedFileError,
    extract_text_from_image,
    normalize_listing_text,
    validate_raw_listing,
)

router = APIRouter(prefix="/api/listings", tags=["listings"])


@router.post("/validate", response_model=ValidateListingResponse)
def validate_listing(payload: ValidateListingRequest) -> dict:
    """Проверяет и нормализует объявление, не создавая запись в БД.

    Возвращает HTTP 200 и для валидного, и для мусорного текста: UI должен
    показать ошибку конкретной карточки, не сбрасывая остальные (R3.1).
    """
    validation = validate_raw_listing(payload.raw_text)
    normalized = normalize_listing_text(payload.raw_text)
    return {**validation, "normalized": normalized}


@router.post("/extract-image", response_model=ImageExtractionResponse)
async def extract_image(file: UploadFile = File(...)) -> dict:
    """Распознаёт текст с PNG/JPEG/WEBP и сразу валидирует его."""
    settings = get_settings()
    data = await file.read(settings.max_image_bytes + 1)
    content_type = file.content_type or ""

    try:
        text = await run_in_threadpool(extract_text_from_image, data, content_type)
    except UnsupportedFileError as exc:
        raise HTTPException(status_code=415, detail=exc.to_dict()) from exc
    except OCREngineUnavailableError as exc:
        raise HTTPException(status_code=503, detail=exc.to_dict()) from exc
    except OCRExtractionError as exc:
        raise HTTPException(status_code=422, detail=exc.to_dict()) from exc

    validation = validate_raw_listing(text)
    normalized = normalize_listing_text(text)
    return {"text": text, "validation": validation, "normalized": normalized}
