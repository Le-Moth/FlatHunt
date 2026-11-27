"""Конфигурация FlatHunt и параметры выбранного рынка (T1.1).

Этап 1 намеренно поддерживает ровно один явно выбранный рынок. Если файл
рынка отсутствует или повреждён, мы бросаем ValueError и никогда не
подставляем молча другой город/валюту.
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

# ID рынка — только безопасные символы, чтобы исключить path traversal
# вида "../../etc/passwd" через пользовательский ввод.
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


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} должен быть целым числом, получено: {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} должен быть >= {minimum}, получено: {value}")
    return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Настройки приложения из окружения (читаются один раз)."""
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
    return Settings(
        default_market=default_market,
        database_url=database_url,
        cors_origins=origins,
        max_image_bytes=_env_int("FLATHUNT_MAX_IMAGE_BYTES", 10 * 1024 * 1024),
        ocr_languages=os.getenv("FLATHUNT_OCR_LANGS", "eng+rus").strip() or "eng+rus",
        ocr_timeout_sec=_env_int("FLATHUNT_OCR_TIMEOUT_SEC", 30),
        qwen_api_key=(
            os.getenv("QWEN_API_KEY", "").strip()
            or os.getenv("GROQ_API_KEY", "").strip()
        ),
        qwen_base_url=(
            os.getenv("QWEN_BASE_URL", "https://api.groq.com/openai/v1").strip()
            or "https://api.groq.com/openai/v1"
        ).rstrip("/"),
        qwen_model=(
            os.getenv("QWEN_MODEL", "qwen/qwen3.8-27b").strip()
            or "qwen/qwen3.8-27b"
        ),
        qwen_timeout_sec=_env_int("QWEN_TIMEOUT_SEC", 25),
        qwen_max_retries=_env_int("QWEN_MAX_RETRIES", 2, minimum=0),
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
        raise ValueError(f"Рынок '{market_id}': поле '{key}' должно быть числом.")
    if value < minimum:
        raise ValueError(
            f"Рынок '{market_id}': поле '{key}' не может быть меньше {minimum}."
        )
    return float(value)


def _validate_market_config(data: dict[str, Any], market_id: str) -> None:
    missing = [key for key in REQUIRED_MARKET_KEYS if key not in data]
    if missing:
        raise ValueError(
            f"Рынок '{market_id}': в конфиге отсутствуют обязательные поля: "
            f"{', '.join(missing)}."
        )

    declared_id = data.get("market_id")
    if declared_id is not None and declared_id != market_id:
        raise ValueError(
            f"Рынок '{market_id}': внутри файла указан другой market_id "
            f"({declared_id!r}). Это защита от перепутанных конфигов."
        )

    currency = data.get("currency")
    if not isinstance(currency, str) or not re.fullmatch(r"[A-Z]{3}", currency):
        raise ValueError(
            f"Рынок '{market_id}': currency должен быть трёхбуквенным кодом "
            f"в верхнем регистре (например, GEL, EUR)."
        )

    _require_number(data, "default_deposit_months", market_id)
    _require_number(data, "typical_agency_fee_pct", market_id)
    _require_number(data, "public_transit_ticket_cost", market_id)
    _require_number(data, "monthly_pass_cost", market_id)

    if float(data["default_deposit_months"]) > 12:
        raise ValueError(
            f"Рынок '{market_id}': default_deposit_months выглядит некорректно "
            f"(> 12 месяцев)."
        )
    if float(data["typical_agency_fee_pct"]) > 200:
        raise ValueError(
            f"Рынок '{market_id}': typical_agency_fee_pct выглядит некорректно "
            f"(> 200%)."
        )

    languages = data.get("supported_languages")
    if (
        not isinstance(languages, list)
        or not languages
        or not all(isinstance(lang, str) and re.fullmatch(r"[a-z]{2}", lang) for lang in languages)
    ):
        raise ValueError(
            f"Рынок '{market_id}': supported_languages должен быть непустым "
            f"списком двухбуквенных кодов (ru, en, ka, pl...)."
        )


def load_market_config(market_id: str) -> dict[str, Any]:
    """Загружает конфиг рынка из knowledge_base/markets/{market_id}.json.

    Возвращает независимую копию, чтобы вызывающий код не мог испортить кэш.
    Бросает ValueError для невалидного ID, отсутствующего или битого файла.
    """
    if not isinstance(market_id, str) or not _MARKET_ID_RE.fullmatch(market_id):
        raise ValueError(
            "Некорректный market_id. Разрешены строчные латинские буквы, "
            "цифры и подчёркивание, например 'tbilisi_ge'."
        )

    if market_id in _MARKET_CACHE:
        return copy.deepcopy(_MARKET_CACHE[market_id])

    path = MARKETS_DIR / f"{market_id}.json"
    if not path.is_file():
        raise ValueError(
            f"Рынок '{market_id}' не найден: отсутствует файл "
            f"knowledge_base/markets/{market_id}.json."
        )

    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Рынок '{market_id}': файл конфигурации содержит некорректный JSON "
            f"(строка {exc.lineno}, колонка {exc.colno})."
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(f"Рынок '{market_id}': конфиг должен быть JSON-объектом.")

    _validate_market_config(data, market_id)
    _MARKET_CACHE[market_id] = copy.deepcopy(data)
    return copy.deepcopy(data)


def clear_market_config_cache() -> None:
    """Сброс кэша рынков (используется в тестах)."""
    _MARKET_CACHE.clear()
