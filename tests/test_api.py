from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import database
from backend.config import get_settings
from backend.services.qwen_extractor import (
    AIInvalidSchemaError,
    AIServiceUnavailableError,
)
from conftest import VALID_LISTING, make_valid_extraction

VALID_EN = (
    "Bright 2-bedroom apartment for rent in Tbilisi, Vake district. "
    "1200 GEL per month, utilities paid separately, deposit 1 month. "
    "Balcony, internet, near the metro."
)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_path = tmp_path / "api-test.db"
    monkeypatch.setenv("FLATHUNT_DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    database.reset_engine()

    from backend.app import app

    with TestClient(app) as test_client:
        yield test_client


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (12, 12), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_reports_ok(client: TestClient):
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["stage"] == 4
    assert body["database"] == "ok"
    assert body["market"] == "ok"
    assert body["default_market"] == "tbilisi_ge"
    assert body["market_error"] is None


def test_market_config_endpoint(client: TestClient):
    response = client.get("/api/markets/tbilisi_ge")
    assert response.status_code == 200
    assert response.json()["currency"] == "GEL"

    missing = client.get("/api/markets/atlantis_xx")
    assert missing.status_code == 404


def test_validate_valid_listing(client: TestClient):
    response = client.post("/api/listings/validate", json={"raw_text": VALID_EN})

    assert response.status_code == 200
    body = response.json()
    assert body["is_valid"] is True
    assert body["error_code"] is None
    assert body["normalized"]["original_text"] == VALID_EN
    assert body["normalized"]["detected_language"] == "en"
    assert "1200 GEL" in body["normalized"]["cleaned_text"]


def test_validate_garbage_returns_structured_error(client: TestClient):
    response = client.post(
        "/api/listings/validate", json={"raw_text": "asdfghjkl 12345 !!!"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["is_valid"] is False
    assert body["error_code"] == "UNUSABLE_CONTENT"
    assert body["error_message"]
    assert body["suggestion"]


def test_validate_empty_text_returns_structured_error(client: TestClient):
    response = client.post("/api/listings/validate", json={"raw_text": ""})

    assert response.status_code == 200
    assert response.json()["error_code"] == "EMPTY_TEXT"


def test_validate_rejects_too_long_text(client: TestClient):
    response = client.post("/api/listings/validate", json={"raw_text": "a" * 50_001})
    assert response.status_code == 422


def test_extract_image_rejects_text_file(client: TestClient):
    response = client.post(
        "/api/listings/extract-image",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )

    assert response.status_code == 415
    assert response.json()["detail"]["error_code"] == "UNSUPPORTED_MIME"


def test_extract_image_rejects_disguised_zip(client: TestClient):
    response = client.post(
        "/api/listings/extract-image",
        files={"file": ("fake.png", b"PK\x03\x04" + b"0" * 100, "image/png")},
    )

    assert response.status_code == 415
    assert response.json()["detail"]["error_code"] == "MIME_MISMATCH"


def test_extract_image_success(client: TestClient, monkeypatch):
    monkeypatch.setattr(
        "backend.services.input_cleaner._run_ocr",
        lambda _data, _mime: VALID_EN,
    )

    response = client.post(
        "/api/listings/extract-image",
        files={"file": ("listing.png", _png_bytes(), "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == VALID_EN
    assert body["text_source"] == "ocr"
    assert body["validation"]["is_valid"] is True
    assert body["normalized"]["detected_language"] == "en"


def test_extract_runs_qwen_and_evidence_validator(client: TestClient, monkeypatch):
    monkeypatch.setattr(
        "backend.routes.listings.call_qwen_api",
        lambda _messages, **_kwargs: make_valid_extraction(),
    )

    response = client.post("/api/listings/extract", json={"raw_text": VALID_LISTING})

    assert response.status_code == 200
    body = response.json()
    assert body["market_id"] == "tbilisi_ge"
    assert body["model"] == "qwen/qwen3.8-27b"
    assert body["validation"]["is_valid"] is True
    assert body["extraction"]["rent"]["amount"] == 1200
    assert body["extraction"]["rent"]["quote_verified"] is True
    assert body["extraction"]["warnings"] == []


def test_extract_drops_hallucinated_amount(client: TestClient, monkeypatch):
    extraction = make_valid_extraction()
    extraction["rent"] = {
        "amount": 999,
        "currency": "USD",
        "period": "month",
        "status": "confirmed",
        "evidence": "999 USD per month",
    }
    monkeypatch.setattr(
        "backend.routes.listings.call_qwen_api", lambda _messages, **_kwargs: extraction
    )

    response = client.post("/api/listings/extract", json={"raw_text": VALID_LISTING})

    assert response.status_code == 200
    rent = response.json()["extraction"]["rent"]
    assert rent["amount"] is None
    assert rent["status"] == "unknown"
    assert rent["quote_verified"] is False


def test_extract_rejects_garbage_before_calling_ai(client: TestClient, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(
        "backend.routes.listings.call_qwen_api",
        lambda _messages, **_kwargs: calls.append(1) or make_valid_extraction(),
    )

    response = client.post(
        "/api/listings/extract", json={"raw_text": "asdfghjkl 12345 !!!"}
    )

    assert response.status_code == 422
    assert response.json()["detail"]["error_code"] == "UNUSABLE_CONTENT"
    assert calls == []


def test_extract_returns_404_for_unknown_market(client: TestClient):
    response = client.post(
        "/api/listings/extract",
        json={"raw_text": VALID_LISTING, "market_id": "atlantis_xx"},
    )

    assert response.status_code == 404
    assert response.json()["detail"]["error_code"] == "MARKET_NOT_FOUND"


def test_extract_returns_503_when_ai_is_unavailable(client: TestClient, monkeypatch):
    def boom(_messages, **_kwargs):
        raise AIServiceUnavailableError("Qwen is unavailable after 3 attempts.")

    monkeypatch.setattr("backend.routes.listings.call_qwen_api", boom)

    response = client.post("/api/listings/extract", json={"raw_text": VALID_LISTING})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["error_code"] == "AI_SERVICE_UNAVAILABLE"
    assert detail["retryable"] is True


def test_extract_returns_502_on_schema_violation(client: TestClient, monkeypatch):
    def boom(_messages, **_kwargs):
        raise AIInvalidSchemaError("Qwen response does not match the JSON Schema.")

    monkeypatch.setattr("backend.routes.listings.call_qwen_api", boom)

    response = client.post("/api/listings/extract", json={"raw_text": VALID_LISTING})

    assert response.status_code == 502
    assert response.json()["detail"]["error_code"] == "AI_INVALID_SCHEMA"


def test_frontend_is_served(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert "FlatHunt" in response.text


def test_swagger_is_available(client: TestClient):
    assert client.get("/docs").status_code == 200
