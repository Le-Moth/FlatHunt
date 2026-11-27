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
def _reset_app_state(monkeypatch):
    """Each test starts with a clean settings cache and a fresh DB engine.

    The vision model is off by default so tests never call a real API even
    when a developer's .env holds a live key. Vision tests turn it back on.
    """
    monkeypatch.setenv("FLATHUNT_VISION_ENABLED", "false")
    get_settings.cache_clear()
    clear_market_config_cache()
    database.reset_engine()
    yield
    get_settings.cache_clear()
    clear_market_config_cache()
    database.reset_engine()


VALID_LISTING = (
    "Bright 2-bedroom apartment for rent in Tbilisi, Vake district. "
    "1200 GEL per month, utilities paid separately, deposit 1 month. "
    "Balcony, internet, near the metro. No contract, cash only payment. "
    "Agent fee 50% of monthly rent."
)


def make_valid_extraction() -> dict:
    """Reference Qwen response whose quotes all exist in VALID_LISTING."""
    return {
        "rent": {
            "amount": 1200,
            "currency": "GEL",
            "period": "month",
            "status": "confirmed",
            "evidence": "1200 GEL per month",
        },
        "deposit": {
            "amount": 1200,
            "multiplier_months": 1,
            "type": "refundable_deposit",
            "status": "confirmed",
            "evidence": "deposit 1 month",
        },
        "utilities": {
            "status": "excluded",
            "amount": None,
            "evidence": "utilities paid separately",
        },
        "agency_fee": {
            "status": "excluded",
            "amount": 600,
            "percent_of_rent": 50,
            "evidence": "Agent fee 50% of monthly rent",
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
            "evidence": "No contract",
        },
        "realtor_signals": {
            "listed_by": "owner",
            "hidden_agent_phrases": ["no contract", "cash only"],
            "evidence": "No contract, cash only payment",
        },
        "amenities": {
            "area_sqm": None,
            "noise_info": None,
            "pets_allowed": None,
            "evidence_list": ["Balcony, internet", "near the metro"],
        },
        "contradictions": [],
        "raw_risks": [
            {
                "type": "no_contract",
                "severity": "high",
                "evidence": "No contract",
                "explanation": "There is no written lease.",
            }
        ],
    }


@pytest.fixture()
def listing_text() -> str:
    return VALID_LISTING


@pytest.fixture()
def valid_extraction() -> dict:
    return make_valid_extraction()
