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
