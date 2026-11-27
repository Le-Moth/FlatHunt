"""Stage 3 tests: standalone REST API POST /api/rag/check-nuances (T3.3)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend import database
from backend.config import get_settings
from backend.services import market_rag
from backend.services.qwen_extractor import AIServiceUnavailableError

RISKY_LISTING = (
    "Cozy 1-bedroom apartment for rent in Saburtalo, 900 GEL per month. "
    "Pay first and last month before moving in, no contract. "
    "Utilities by meter, cash only."
)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_path = tmp_path / "rag-api-test.db"
    monkeypatch.setenv("FLATHUNT_DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    database.reset_engine()
    market_rag.clear_knowledge_base_cache()

    from backend.app import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def qwen_down(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AIServiceUnavailableError("Qwen is unavailable after 3 attempts.")

    monkeypatch.setattr(market_rag, "call_qwen_json", boom)


def test_check_nuances_returns_kb_ids_quotes_and_checklist(client, monkeypatch):
    def fake(_messages, _schema, **_kwargs):
        return {
            "matched_nuances": [
                {
                    "kb_doc_id": "NUANCE_NO_CONTRACT_01",
                    "status": "confirmed",
                    "evidence_quote": "no contract",
                    "explanation": "The listing explicitly says there is no contract.",
                    "confidence": 0.92,
                },
                {
                    "kb_doc_id": "NUANCE_LAST_MONTH_VS_DEPOSIT_02",
                    "status": "confirmed",
                    "evidence_quote": "Pay first and last month",
                    "explanation": "The last month is prepaid instead of a deposit.",
                    "confidence": 0.88,
                },
            ]
        }

    monkeypatch.setattr(market_rag, "call_qwen_json", fake)

    response = client.post("/api/rag/check-nuances", json={"raw_text": RISKY_LISTING})

    assert response.status_code == 200
    body = response.json()
    assert body["market_id"] == "tbilisi_ge"
    ids = [item["kb_doc_id"] for item in body["matched_nuances"]]
    assert ids == ["NUANCE_NO_CONTRACT_01", "NUANCE_LAST_MONTH_VS_DEPOSIT_02"]
    assert all(item["evidence_verified"] for item in body["matched_nuances"])
    assert body["questions_checklist"]
    assert len(body["questions_checklist"]) == len(set(body["questions_checklist"]))
    assert "not legal advice" in body["disclaimer"]


def test_check_nuances_falls_back_when_qwen_is_down(client, qwen_down):
    response = client.post("/api/rag/check-nuances", json={"raw_text": RISKY_LISTING})

    assert response.status_code == 200
    nuances = response.json()["matched_nuances"]
    assert nuances
    assert {item["source"] for item in nuances} == {"rag_rule_fallback"}


def test_check_nuances_accepts_extracted_json(client, qwen_down):
    payload = {
        "raw_text": "Studio for rent in Vake, 800 GEL per month. Contact our agency.",
        "extracted_json": {
            "realtor_signals": {"listed_by": "agent"},
            "agency_fee": {"status": "unknown"},
        },
    }

    response = client.post("/api/rag/check-nuances", json=payload)

    assert response.status_code == 200
    ids = {item["kb_doc_id"] for item in response.json()["matched_nuances"]}
    assert "NUANCE_REALTOR_HIDDEN_FEE_04" in ids


def test_check_nuances_rejects_garbage(client):
    response = client.post(
        "/api/rag/check-nuances", json={"raw_text": "asdfghjkl 12345 !!!"}
    )

    assert response.status_code == 422
    assert response.json()["detail"]["error_code"] == "UNUSABLE_CONTENT"


def test_check_nuances_unknown_market(client):
    response = client.post(
        "/api/rag/check-nuances",
        json={"raw_text": RISKY_LISTING, "market_id": "atlantis_xx"},
    )

    assert response.status_code == 404
    assert response.json()["detail"]["error_code"] == "MARKET_NOT_FOUND"


def test_rag_endpoint_is_listed_in_swagger(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/rag/check-nuances" in paths
