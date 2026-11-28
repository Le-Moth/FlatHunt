"""Fixtures for the Stage 8 reliability tests (R2.1–R2.4, R3.1–R3.2).

Offline (default): the real call_qwen_api runs end to end (JSON parsing,
schema validation, retries); only the HTTP response is replaced by the
oracle's answer for that listing. RAG uses its rule fallback.

Live: set FLATHUNT_LIVE_EVAL=1 and QWEN_API_KEY to send the same tests to the
real model. Outages (R3.2) are always simulated: a real outage cannot be
ordered on demand.
"""

from __future__ import annotations

import json
import os

import pytest
from fastapi.testclient import TestClient

from backend import database
from backend.config import get_settings
from backend.services import commute_service, market_rag, qwen_extractor, vision_extractor
from backend.services.qwen_extractor import AIServiceUnavailableError
from evaluation.metrics import load_dataset, oracle_response

LIVE = os.getenv("FLATHUNT_LIVE_EVAL") == "1"


class OracleBackend:
    """Stands in for the HTTP call; answers from gold labels by listing text."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.calls = 0
        self.fail_with: Exception | None = None

    def add(self, row):
        self.rows.append(row)

    def __call__(self, _settings, messages, _timeout):
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        user = messages[1]["content"]
        for row in self.rows:
            if row["text"] in user:
                return json.dumps(oracle_response(row), ensure_ascii=False)
        raise AssertionError("No oracle answer for this listing")


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture()
def model(monkeypatch, dataset):
    """Offline oracle backend, or None in live mode."""
    monkeypatch.setattr(qwen_extractor.time, "sleep", lambda _s: None)
    if LIVE:
        if not get_settings().qwen_api_key:
            pytest.skip("FLATHUNT_LIVE_EVAL=1 needs QWEN_API_KEY")
        return None
    monkeypatch.setenv("QWEN_API_KEY", "offline-oracle")
    get_settings.cache_clear()
    backend = OracleBackend(dataset)
    monkeypatch.setattr(qwen_extractor, "_request_completion", backend)

    def rag_offline(*_a, **_k):
        raise AIServiceUnavailableError("offline: rule fallback")

    monkeypatch.setattr(market_rag, "call_qwen_json", rag_offline)
    return backend


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FLATHUNT_DATABASE_URL", f"sqlite:///{(tmp_path / 'eval.db').as_posix()}")
    monkeypatch.setenv("FLATHUNT_VISION_ENABLED", "false")
    monkeypatch.setenv("OPENROUTESERVICE_API_KEY", "")
    get_settings.cache_clear()
    database.reset_engine()
    commute_service.clear_geocode_cache()
    monkeypatch.setattr(commute_service, "_request_geocode", lambda _q: [])
    monkeypatch.setattr(vision_extractor, "_request_vision", lambda *_a: pytest.fail("no vision calls here"))
    from backend.app import app

    with TestClient(app) as test_client:
        yield test_client
    get_settings.cache_clear()
