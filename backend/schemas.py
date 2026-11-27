"""Pydantic contracts and JSON Schemas for Stages 1-3.

This module contains input validation, image extraction, the strict Qwen
extraction schema (T2.1), and the grounded RAG verification schema (T3.2).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Language = Literal["ru", "en", "ka", "pl", "mixed"]


class ValidateListingRequest(BaseModel):
    raw_text: str = Field(
        ...,
        max_length=50_000,
        description="Listing text exactly as the user pasted it.",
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
    text_source: Literal["vision_model", "ocr"]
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


class ExtractListingRequest(BaseModel):
    raw_text: str = Field(
        ...,
        max_length=50_000,
        description="Listing text exactly as the user pasted it.",
    )
    market_id: str | None = Field(
        default=None,
        max_length=64,
        description="Market ID; defaults to FLATHUNT_DEFAULT_MARKET.",
    )


class ExtractListingResponse(BaseModel):
    market_id: str
    model: str
    validation: ListingValidationResult
    normalized: NormalizedListing
    extraction: dict[str, Any]


class RagCheckRequest(BaseModel):
    raw_text: str = Field(
        ...,
        max_length=50_000,
        description="Original listing text.",
    )
    extracted_json: dict[str, Any] | None = Field(
        default=None,
        description="Optional output from /api/listings/extract.",
    )
    market_id: str | None = Field(
        default=None,
        max_length=64,
        description="Market ID; defaults to FLATHUNT_DEFAULT_MARKET.",
    )


class RagCheckResponse(BaseModel):
    market_id: str
    matched_nuances: list[dict[str, Any]]
    questions_checklist: list[str]
    disclaimer: str


def get_qwen_extraction_schema() -> dict[str, Any]:
    """Strict JSON Schema for the Qwen 3.8 27B response (T2.1).

    Every field is required even when its value is unknown: the model must
    return null/unknown rather than omit a field. additionalProperties=False
    prevents the model from adding convenient fields that have nowhere to be
    stored.
    """
    nullable_number = {"type": ["number", "null"], "minimum": 0}
    nullable_string = {"type": ["string", "null"]}
    evidence = {"type": ["string", "null"]}
    generic_status = {
        "type": "string",
        "enum": ["confirmed", "unknown", "conflict"],
    }

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": [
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
        ],
        "properties": {
            "rent": {
                "type": "object",
                "additionalProperties": False,
                "required": ["amount", "currency", "period", "status", "evidence"],
                "properties": {
                    "amount": nullable_number,
                    "currency": {
                        "type": ["string", "null"],
                        "minLength": 1,
                        "maxLength": 8,
                    },
                    "period": {
                        "type": ["string", "null"],
                        "enum": ["month", "week", "day", None],
                    },
                    "status": generic_status,
                    "evidence": evidence,
                },
            },
            "deposit": {
                "type": "object",
                "additionalProperties": False,
                "required": ["amount", "multiplier_months", "type", "status", "evidence"],
                "properties": {
                    "amount": nullable_number,
                    "multiplier_months": nullable_number,
                    "type": {
                        "type": "string",
                        "enum": [
                            "refundable_deposit",
                            "last_month_payment",
                            "negotiable",
                            "none",
                            "unknown",
                        ],
                    },
                    "status": generic_status,
                    "evidence": evidence,
                },
            },
            "utilities": {
                "type": "object",
                "additionalProperties": False,
                "required": ["status", "amount", "evidence"],
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["included", "excluded", "partial", "unknown"],
                    },
                    "amount": nullable_number,
                    "evidence": evidence,
                },
            },
            "agency_fee": {
                "type": "object",
                "additionalProperties": False,
                "required": ["status", "amount", "percent_of_rent", "evidence"],
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["included", "excluded", "none", "unknown"],
                    },
                    "amount": nullable_number,
                    "percent_of_rent": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "maximum": 200,
                    },
                    "evidence": evidence,
                },
            },
            "advance_payment": {
                "type": "object",
                "additionalProperties": False,
                "required": ["months_required", "amount", "status", "evidence"],
                "properties": {
                    "months_required": nullable_number,
                    "amount": nullable_number,
                    "status": generic_status,
                    "evidence": evidence,
                },
            },
            "contract_terms": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "min_term_months",
                    "formal_contract",
                    "payment_method",
                    "evidence",
                ],
                "properties": {
                    "min_term_months": nullable_number,
                    "formal_contract": {
                        "type": "string",
                        "enum": ["yes", "no", "unclear"],
                    },
                    "payment_method": {
                        "type": "string",
                        "enum": ["cash_only", "bank", "any", "unknown"],
                    },
                    "evidence": evidence,
                },
            },
            "realtor_signals": {
                "type": "object",
                "additionalProperties": False,
                "required": ["listed_by", "hidden_agent_phrases", "evidence"],
                "properties": {
                    "listed_by": {
                        "type": "string",
                        "enum": ["owner", "agent", "unclear"],
                    },
                    "hidden_agent_phrases": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "maxItems": 20,
                    },
                    "evidence": evidence,
                },
            },
            "amenities": {
                "type": "object",
                "additionalProperties": False,
                "required": ["area_sqm", "noise_info", "pets_allowed", "evidence_list"],
                "properties": {
                    "area_sqm": nullable_number,
                    "noise_info": nullable_string,
                    "pets_allowed": {"type": ["boolean", "null"]},
                    "evidence_list": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "maxItems": 20,
                    },
                },
            },
            "contradictions": {
                "type": "array",
                "maxItems": 20,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["field", "quote_a", "quote_b", "explanation"],
                    "properties": {
                        "field": {"type": "string", "minLength": 1},
                        "quote_a": {"type": "string", "minLength": 1},
                        "quote_b": {"type": "string", "minLength": 1},
                        "explanation": {"type": "string", "minLength": 1},
                    },
                },
            },
            "raw_risks": {
                "type": "array",
                "maxItems": 30,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["type", "severity", "evidence", "explanation"],
                    "properties": {
                        "type": {"type": "string", "minLength": 1},
                        "severity": {
                            "type": "string",
                            "enum": ["low", "medium", "high"],
                        },
                        "evidence": {"type": "string", "minLength": 1},
                        "explanation": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
    }


def get_rag_verification_schema() -> dict[str, Any]:
    """Strict JSON Schema for the grounded RAG verification response (T3.2)."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["matched_nuances"],
        "properties": {
            "matched_nuances": {
                "type": "array",
                "maxItems": 10,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "kb_doc_id",
                        "status",
                        "evidence_quote",
                        "explanation",
                        "confidence",
                    ],
                    "properties": {
                        "kb_doc_id": {"type": "string", "minLength": 1},
                        "status": {
                            "type": "string",
                            "enum": ["confirmed", "needs_clarification"],
                        },
                        "evidence_quote": {"type": ["string", "null"]},
                        "explanation": {"type": "string", "minLength": 1},
                        "confidence": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                    },
                },
            }
        },
    }


# ---------------------------------------------------------------- Stage 4


class Coordinates(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)


class UserPointInput(BaseModel):
    label: str = Field(..., min_length=1, max_length=80)
    address: str | None = Field(default=None, max_length=300)
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    trips_per_week: float = Field(default=5, ge=0, le=50)
    transport_mode: Literal["transit", "walk", "car", "bike"] = "transit"
    ticket_cost: float | None = Field(
        default=None,
        ge=0,
        description="Cost of one trip; defaults to the market's transit ticket.",
    )


class TrueCostRequest(BaseModel):
    extracted_fields: dict[str, Any] = Field(
        ...,
        description="The 'extraction' object from /api/listings/extract, optionally with user corrections.",
    )
    listing_address: str | None = Field(default=None, max_length=300)
    listing_coords: Coordinates | None = None
    user_points: list[UserPointInput] = Field(default_factory=list, max_length=10)
    hour_value: float = Field(default=0.0, ge=0, description="What one hour of your time is worth.")
    market_id: str | None = Field(default=None, max_length=64)


class TrueCostResponse(BaseModel):
    market_id: str
    currency: str | None
    listing_location: dict[str, Any]
    commute: dict[str, Any]
    true_cost: dict[str, Any]


# ---------------------------------------------------------------- Stage 5


class RadarRequest(BaseModel):
    extracted_fields: dict[str, Any] = Field(..., description="The 'extraction' object from /api/listings/extract.")
    cost_result: dict[str, Any] | None = Field(default=None, description="'true_cost' from /api/true-cost/calculate.")
    commute_metrics: dict[str, Any] | None = Field(default=None, description="'commute' from /api/true-cost/calculate.")
    rag_nuances: list[dict[str, Any]] = Field(default_factory=list, description="'matched_nuances' from /api/rag/check-nuances.")
    market_id: str | None = Field(default=None, max_length=64)


class RadarResponse(BaseModel):
    red_flags: list[dict[str, Any]]
    summary: dict[str, Any]
    data_confidence: dict[str, Any]


class PriorityWeights(BaseModel):
    price: float = Field(default=20, ge=0)
    commute: float = Field(default=20, ge=0)
    quietness: float = Field(default=20, ge=0)
    flexibility: float = Field(default=20, ge=0)
    space: float = Field(default=20, ge=0)


class RankListing(BaseModel):
    listing_id: str = Field(..., min_length=1, max_length=64)
    title: str | None = Field(default=None, max_length=120)
    extracted_fields: dict[str, Any]
    cost_result: dict[str, Any]
    commute_metrics: dict[str, Any] | None = None
    red_flags: list[dict[str, Any]] = Field(default_factory=list)


class RankRequest(BaseModel):
    listings: list[RankListing] = Field(..., min_length=1, max_length=6)
    weights: PriorityWeights = Field(default_factory=PriorityWeights)
    budget_monthly: float | None = Field(default=None, ge=0)
    previous_weights: PriorityWeights | None = None
    changed_slider: Literal["price", "commute", "quietness", "flexibility", "space"] | None = None


class RankResponse(BaseModel):
    weights: dict[str, float]
    ranking: list[dict[str, Any]]
    rank_change_explanation: str | None


# ---------------------------------------------------------------- Stage 6


class ProjectCreateRequest(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    market_id: str | None = Field(default=None, max_length=64)
    budget_monthly: float = Field(default=0.0, ge=0)
    hour_value: float = Field(default=0.0, ge=0, description="What one hour of your time is worth.")
    weights: PriorityWeights = Field(default_factory=PriorityWeights)


class PointsRequest(BaseModel):
    points: list[UserPointInput] = Field(default_factory=list, max_length=10)


class ListingInput(BaseModel):
    raw_text: str = Field(..., max_length=50_000)
    title: str | None = Field(default=None, max_length=120)
    address: str | None = Field(default=None, max_length=300)


class ListingsBatchRequest(BaseModel):
    listings: list[ListingInput] = Field(..., min_length=1, max_length=6)


class FieldUpdateRequest(BaseModel):
    field_name: str = Field(..., max_length=32, description="address, rent, deposit, utilities, agency_fee, advance_payment, contract_terms or amenities")
    value: dict[str, Any] = Field(..., description='For example {"amount": 90} for utilities, or {"address": "..."}')


class RiskResolveRequest(BaseModel):
    is_resolved: bool | None = Field(default=None, description="Omit to toggle.")


class RecalculateRequest(BaseModel):
    weights: PriorityWeights
    changed_slider: Literal["price", "commute", "quietness", "flexibility", "space"] | None = None


class AnalyzeRequest(BaseModel):
    listing_ids: list[int] | None = Field(
        default=None,
        max_length=6,
        description="Analyse only these listings (the UI sends one at a time to show progress). Omit for all.",
    )


class ProjectUpdateRequest(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    budget_monthly: float | None = Field(default=None, ge=0)
    hour_value: float | None = Field(default=None, ge=0)
