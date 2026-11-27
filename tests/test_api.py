from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import database
from backend.config import get_settings

VALID_RU = (
    "Сдаётся светлая 2-комнатная квартира в Тбилиси, район Ваке. "
    "1200 GEL в месяц, коммунальные платежи отдельно, залог 1 месяц. "
    "Есть балкон, интернет, рядом метро."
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
    assert body["stage"] == 1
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
    response = client.post("/api/listings/validate", json={"raw_text": VALID_RU})

    assert response.status_code == 200
    body = response.json()
    assert body["is_valid"] is True
    assert body["error_code"] is None
    assert body["normalized"]["original_text"] == VALID_RU
    assert body["normalized"]["detected_language"] == "ru"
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
    response = client.post("/api/listings/validate", json={"raw_text": "а" * 50_001})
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
        lambda _data, _mime: VALID_RU,
    )

    response = client.post(
        "/api/listings/extract-image",
        files={"file": ("listing.png", _png_bytes(), "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == VALID_RU
    assert body["validation"]["is_valid"] is True
    assert body["normalized"]["detected_language"] == "ru"


def test_frontend_is_served(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert "FlatHunt" in response.text


def test_swagger_is_available(client: TestClient):
    assert client.get("/docs").status_code == 200
