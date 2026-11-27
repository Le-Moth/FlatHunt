"""Pydantic-схемы этапа 1.

Схема извлечения для Qwen появится на этапе 2; здесь только контракты
валидации ввода и загрузки изображений.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Language = Literal["ru", "en", "ka", "pl", "mixed"]


class ValidateListingRequest(BaseModel):
    raw_text: str = Field(
        ...,
        max_length=50_000,
        description="Текст объявления ровно в том виде, в котором его вставил пользователь.",
    )


class ListingValidationResult(BaseModel):
    is_valid: bool
    error_code: str | None = None
    error_message: str | None = None
    suggestion: str | None = None


class NormalizedListing(BaseModel):
    original_text: str
    cleaned_text: str
    detected_language: Language


class ValidateListingResponse(ListingValidationResult):
    normalized: NormalizedListing


class ImageExtractionResponse(BaseModel):
    text: str
    validation: ListingValidationResult
    normalized: NormalizedListing


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    stage: int
    version: str
    default_market: str
    database: Literal["ok", "error"]
    market: Literal["ok", "error"]
    market_error: str | None = None
    database_error: str | None = None
