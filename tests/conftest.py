from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import database
from backend.config import clear_market_config_cache, get_settings


@pytest.fixture(autouse=True)
def _reset_app_state():
    """Каждый тест стартует с чистым кэшем настроек и новым движком БД."""
    get_settings.cache_clear()
    clear_market_config_cache()
    database.reset_engine()
    yield
    get_settings.cache_clear()
    clear_market_config_cache()
    database.reset_engine()


VALID_LISTING = (
    "Сдаётся светлая 2-комнатная квартира в Тбилиси, район Ваке. "
    "1200 GEL в месяц, коммунальные платежи отдельно, залог 1 месяц. "
    "Есть балкон, интернет, рядом метро. Без договора, оплата только наличными. "
    "Комиссия агенту 50% от месячной аренды."
)


def make_valid_extraction() -> dict:
    """Эталонный ответ Qwen со всеми цитатами, которые есть в VALID_LISTING."""
    return {
        "rent": {
            "amount": 1200,
            "currency": "GEL",
            "period": "month",
            "status": "confirmed",
            "evidence": "1200 GEL в месяц",
        },
        "deposit": {
            "amount": 1200,
            "multiplier_months": 1,
            "type": "refundable_deposit",
            "status": "confirmed",
            "evidence": "залог 1 месяц",
        },
        "utilities": {
            "status": "excluded",
            "amount": None,
            "evidence": "коммунальные платежи отдельно",
        },
        "agency_fee": {
            "status": "excluded",
            "amount": 600,
            "percent_of_rent": 50,
            "evidence": "Комиссия агенту 50% от месячной аренды",
        },
        "advance_payment": {
            "months_required": None,
            "amount": None,
            "status": "unknown",
            "evidence": None,
        },
        "contract_terms": {
            "min_term_months": None,
            "formal_contract": "no",
            "payment_method": "cash_only",
            "evidence": "Без договора",
        },
        "realtor_signals": {
            "listed_by": "owner",
            "hidden_agent_phrases": ["без договора", "только наличными"],
            "evidence": "Без договора, оплата только наличными",
        },
        "amenities": {
            "area_sqm": None,
            "noise_info": None,
            "pets_allowed": None,
            "evidence_list": ["Есть балкон, интернет", "рядом метро"],
        },
        "contradictions": [],
        "raw_risks": [
            {
                "type": "no_contract",
                "severity": "high",
                "evidence": "Без договора",
                "explanation": "Нет письменного договора.",
            }
        ],
    }


@pytest.fixture()
def listing_text() -> str:
    return VALID_LISTING


@pytest.fixture()
def valid_extraction() -> dict:
    return make_valid_extraction()
