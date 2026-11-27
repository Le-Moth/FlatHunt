"""Stage 4 tests: POST /api/true-cost/calculate."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend import database
from backend.config import get_settings
from backend.services import commute_service

EXTRACTION = {
    "rent": {"amount": 1200, "currency": "GEL", "period": "month", "status": "confirmed"},
    "deposit": {"amount": 1200, "multiplier_months": 1, "type": "refundable_deposit", "status": "confirmed"},
    "utilities": {"status": "excluded", "amount": None},
    "agency_fee": {"status": "excluded", "amount": 600, "percent_of_rent": 50},
    "advance_payment": {"months_required": None, "amount": None, "status": "unknown"},
}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_path = tmp_path / "cost-api.db"
    monkeypatch.setenv("FLATHUNT_DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("OPENROUTESERVICE_API_KEY", "")
    get_settings.cache_clear()
    database.reset_engine()
    commute_service.clear_geocode_cache()
    monkeypatch.setattr(
        commute_service, "_request_geocode", lambda _q: pytest.fail("geocoder must be mocked")
    )

    from backend.app import app

    with TestClient(app) as test_client:
        yield test_client


def test_true_cost_without_places(client):
    response = client.post("/api/true-cost/calculate", json={"extracted_fields": EXTRACTION})

    assert response.status_code == 200
    body = response.json()
    assert body["currency"] == "GEL"
    assert body["commute"]["route_confidence"] == "no_destinations"
    cost = body["true_cost"]
    assert cost["c_monthly"]["known_total"] == 1200.0
    assert cost["c_monthly"]["unknown_items"] == ["utilities"]
    assert cost["c_move"]["total_cash_needed"] == 3000.0
    assert cost["c_annual"]["known_total"] == 15000.0  # 12*1200 + 600 fee


def test_true_cost_with_coordinates_and_places(client):
    payload = {
        "extracted_fields": EXTRACTION,
        "listing_coords": {"lat": 41.7151, "lon": 44.8271},
        "user_points": [
            # 9 km north: 30 min by transit at 18 km/h
            {"label": "University", "lat": 41.7151 + 9 / 111.195, "lon": 44.8271,
             "trips_per_week": 5, "transport_mode": "transit"},
        ],
        "hour_value": 10,
    }

    body = client.post("/api/true-cost/calculate", json=payload).json()

    commute = body["commute"]
    assert commute["avg_one_way_minutes"] == pytest.approx(30.0, abs=0.1)
    assert commute["monthly_commute_hours"] == pytest.approx(21.65, abs=0.05)  # 30*2*5*4.33/60
    assert commute["monthly_transport_cost"] == 40.0  # 43.30 capped by the pass
    cost = body["true_cost"]
    assert cost["c_monthly"]["known_total"] == 1240.0
    assert cost["c_time"] == pytest.approx(216.5, abs=0.5)


def test_true_cost_geocodes_addresses(client, monkeypatch):
    answers = {
        "Vake Park, Tbilisi, Georgia": [{"lat": "41.7151", "lon": "44.8271"}],
        "Free University, Tbilisi, Georgia": [{"lat": "41.7960", "lon": "44.8271"}],
    }
    monkeypatch.setattr(commute_service, "_request_geocode", lambda q: answers.get(q, []))

    payload = {
        "extracted_fields": EXTRACTION,
        "listing_address": "Vake Park",
        "user_points": [{"label": "Uni", "address": "Free University", "trips_per_week": 5}],
    }
    body = client.post("/api/true-cost/calculate", json=payload).json()

    assert body["listing_location"]["status"] == "ok"
    assert body["commute"]["route_confidence"] == "estimated_distance"
    assert body["commute"]["avg_one_way_minutes"] > 0


def test_unknown_flat_address_keeps_transport_unknown(client, monkeypatch):
    monkeypatch.setattr(commute_service, "_request_geocode", lambda _q: [])
    payload = {
        "extracted_fields": EXTRACTION,
        "listing_address": "Unknown street 999",
        "user_points": [{"label": "Uni", "lat": 41.79, "lon": 44.82, "trips_per_week": 5}],
        "hour_value": 10,
    }
    body = client.post("/api/true-cost/calculate", json=payload).json()

    assert body["listing_location"]["status"] == "not_found"
    assert body["commute"]["route_confidence"] == "unknown"
    assert "transport" in body["true_cost"]["c_monthly"]["unknown_items"]
    assert body["true_cost"]["c_time"] == 0.0


def test_rejects_negative_hour_value(client):
    response = client.post(
        "/api/true-cost/calculate", json={"extracted_fields": EXTRACTION, "hour_value": -5}
    )
    assert response.status_code == 422


def test_rejects_unknown_transport_mode(client):
    payload = {
        "extracted_fields": EXTRACTION,
        "user_points": [{"label": "X", "lat": 1, "lon": 1, "transport_mode": "teleport"}],
    }
    assert client.post("/api/true-cost/calculate", json=payload).status_code == 422


def test_unknown_market(client):
    response = client.post(
        "/api/true-cost/calculate",
        json={"extracted_fields": EXTRACTION, "market_id": "atlantis_xx"},
    )
    assert response.status_code == 404
    assert response.json()["detail"]["error_code"] == "MARKET_NOT_FOUND"


def test_endpoint_in_swagger(client):
    assert "/api/true-cost/calculate" in client.get("/openapi.json").json()["paths"]
