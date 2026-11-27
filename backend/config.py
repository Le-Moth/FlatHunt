"""FlatHunt configuration and selected-market parameters (T1.1).

The project intentionally supports exactly one explicitly selected market at a
time. If the market file is missing or malformed, we raise ValueError and never
silently substitute another city or currency.
"""

from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
MARKETS_DIR = KNOWLEDGE_BASE_DIR / "markets"
FRONTEND_DIR = BASE_DIR / "frontend"

load_dotenv(BASE_DIR / ".env")

# Market IDs may contain only safe characters to prevent path traversal such as
# "../../etc/passwd" through user input.
_MARKET_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")

REQUIRED_MARKET_KEYS = (
    "currency",
    "default_deposit_months",
    "typical_agency_fee_pct",
    "public_transit_ticket_cost",
    "monthly_pass_cost",
    "supported_languages",
)

_MARKET_CACHE: dict[str, dict[str, Any]] = {}


@dataclass(frozen=True, slots=True)
class Settings:
    default_market: str
    database_url: str
    cors_origins: tuple[str, ...]
    max_image_bytes: int
    ocr_languages: str
    ocr_timeout_sec: int
    qwen_api_key: str
    qwen_base_url: str
    qwen_model: str
    qwen_timeout_sec: int
    qwen_max_retries: int
    vision_enabled: bool
    vision_api_key: str
    vision_base_url: str
    vision_model: str
    vision_timeout_sec: int
    vision_max_retries: int
    rag_top_k: int
    rag_threshold: float
    geocoder_url: str
    geocoder_user_agent: str
    geocode_timeout_sec: int
    ors_api_key: str
    ors_base_url: str
    route_timeout_sec: int


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got: {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got: {value}")
    return value


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got: {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got: {value}")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got: {raw!r}")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Application settings from the environment (read once)."""
    default_market = os.getenv("FLATHUNT_DEFAULT_MARKET", "tbilisi_ge").strip()
    database_url = os.getenv(
        "FLATHUNT_DATABASE_URL",
        f"sqlite:///{(BASE_DIR / 'flathunt.db').as_posix()}",
    ).strip()
    raw_origins = os.getenv(
        "FLATHUNT_CORS_ORIGINS",
        "http://localhost:8000,http://127.0.0.1:8000",
    )
    origins = tuple(origin.strip() for origin in raw_origins.split(",") if origin.strip())

    qwen_api_key = (
        os.getenv("QWEN_API_KEY", "").strip()
        or os.getenv("GROQ_API_KEY", "").strip()
    )
    qwen_base_url = (
        os.getenv("QWEN_BASE_URL", "https://api.groq.com/openai/v1").strip()
        or "https://api.groq.com/openai/v1"
    ).rstrip("/")
    qwen_model = (
        os.getenv("QWEN_MODEL", "qwen/qwen3.8-27b").strip()
        or "qwen/qwen3.8-27b"
    )

    return Settings(
        default_market=default_market,
        database_url=database_url,
        cors_origins=origins,
        max_image_bytes=_env_int("FLATHUNT_MAX_IMAGE_BYTES", 10 * 1024 * 1024),
        ocr_languages=os.getenv("FLATHUNT_OCR_LANGS", "eng+rus").strip() or "eng+rus",
        ocr_timeout_sec=_env_int("FLATHUNT_OCR_TIMEOUT_SEC", 30),
        qwen_api_key=qwen_api_key,
        qwen_base_url=qwen_base_url,
        qwen_model=qwen_model,
        qwen_timeout_sec=_env_int("QWEN_TIMEOUT_SEC", 25),
        qwen_max_retries=_env_int("QWEN_MAX_RETRIES", 2, minimum=0),
        vision_enabled=_env_bool("FLATHUNT_VISION_ENABLED", True),
        vision_api_key=(
            os.getenv("VISION_API_KEY", "").strip()
            or os.getenv("QWEN_API_KEY", "").strip()
            or os.getenv("GROQ_API_KEY", "").strip()
        ),
        vision_base_url=(
            os.getenv("VISION_BASE_URL", "").strip()
            or qwen_base_url
        ).rstrip("/"),
        vision_model=(
            os.getenv("VISION_MODEL", "").strip()
            or qwen_model
        ),
        vision_timeout_sec=_env_int("VISION_TIMEOUT_SEC", 60),
        vision_max_retries=_env_int("VISION_MAX_RETRIES", 1, minimum=0),
        rag_top_k=_env_int("FLATHUNT_RAG_TOP_K", 5),
        rag_threshold=_env_float("FLATHUNT_RAG_THRESHOLD", 0.25),
        geocoder_url=(
            os.getenv("FLATHUNT_GEOCODER_URL", "").strip()
            or "https://nominatim.openstreetmap.org/search"
        ),
        geocoder_user_agent=(
            os.getenv("FLATHUNT_GEOCODER_USER_AGENT", "").strip()
            or "FlatHunt/0.4 (hackathon prototype)"
        ),
        geocode_timeout_sec=_env_int("FLATHUNT_GEOCODE_TIMEOUT_SEC", 5),
        ors_api_key=os.getenv("OPENROUTESERVICE_API_KEY", "").strip(),
        ors_base_url=(
            os.getenv("OPENROUTESERVICE_BASE_URL", "").strip()
            or "https://api.openrouteservice.org"
        ).rstrip("/"),
        route_timeout_sec=_env_int("FLATHUNT_ROUTE_TIMEOUT_SEC", 8),
    )


def _require_number(
    data: dict[str, Any],
    key: str,
    market_id: str,
    *,
    minimum: float = 0.0,
) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Market '{market_id}': field '{key}' must be a number.")
    if value < minimum:
        raise ValueError(
            f"Market '{market_id}': field '{key}' cannot be less than {minimum}."
        )
    return float(value)


def _validate_market_config(data: dict[str, Any], market_id: str) -> None:
    missing = [key for key in REQUIRED_MARKET_KEYS if key not in data]
    if missing:
        raise ValueError(
            f"Market '{market_id}': config is missing required fields: "
            f"{', '.join(missing)}."
        )

    declared_id = data.get("market_id")
    if declared_id is not None and declared_id != market_id:
        raise ValueError(
            f"Market '{market_id}': the file declares a different market_id "
            f"({declared_id!r}). This protects against mixed-up configs."
        )

    currency = data.get("currency")
    if not isinstance(currency, str) or not re.fullmatch(r"[A-Z]{3}", currency):
        raise ValueError(
            f"Market '{market_id}': currency must be a three-letter uppercase "
            f"code (for example GEL or EUR)."
        )

    _require_number(data, "default_deposit_months", market_id)
    _require_number(data, "typical_agency_fee_pct", market_id)
    _require_number(data, "public_transit_ticket_cost", market_id)
    _require_number(data, "monthly_pass_cost", market_id)

    if float(data["default_deposit_months"]) > 12:
        raise ValueError(
            f"Market '{market_id}': default_deposit_months looks invalid "
            f"(> 12 months)."
        )
    if float(data["typical_agency_fee_pct"]) > 200:
        raise ValueError(
            f"Market '{market_id}': typical_agency_fee_pct looks invalid "
            f"(> 200%)."
        )

    languages = data.get("supported_languages")
    if (
        not isinstance(languages, list)
        or not languages
        or not all(isinstance(lang, str) and re.fullmatch(r"[a-z]{2}", lang) for lang in languages)
    ):
        raise ValueError(
            f"Market '{market_id}': supported_languages must be a non-empty "
            f"list of two-letter codes (ru, en, ka, pl...)."
        )


def load_market_config(market_id: str) -> dict[str, Any]:
    """Load a market config from knowledge_base/markets/{market_id}.json.

    Returns an independent copy so callers cannot mutate the cache. Raises
    ValueError for an invalid ID, a missing file, or malformed JSON.
    """
    if not isinstance(market_id, str) or not _MARKET_ID_RE.fullmatch(market_id):
        raise ValueError(
            "Invalid market_id. Only lowercase Latin letters, digits, and "
            "underscores are allowed, for example 'tbilisi_ge'."
        )

    if market_id in _MARKET_CACHE:
        return copy.deepcopy(_MARKET_CACHE[market_id])

    path = MARKETS_DIR / f"{market_id}.json"
    if not path.is_file():
        raise ValueError(
            f"Market '{market_id}' was not found: missing file "
            f"knowledge_base/markets/{market_id}.json."
        )

    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Market '{market_id}': config file contains invalid JSON "
            f"(line {exc.lineno}, column {exc.colno})."
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(f"Market '{market_id}': config must be a JSON object.")

    _validate_market_config(data, market_id)
    _MARKET_CACHE[market_id] = copy.deepcopy(data)
    return copy.deepcopy(data)


def clear_market_config_cache() -> None:
    """Clear the market cache (used by tests)."""
    _MARKET_CACHE.clear()
