"""Stage 5 tests: POST /api/radar/build and POST /api/compare/rank."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend import database
from backend.config import get_settings
from backend.services.true_cost_engine import calculate_true_cost


def fields(rent: float, **over) -> dict:
    base = {
        "rent": {"amount": rent, "currency": "GEL", "period": "month", "status": "confirmed",
                 "evidence": f"{rent:.0f} GEL per month", "quote_verified": True},
        "deposit": {"amount": rent, "multiplier_months": 1, "type": "refundable_deposit", "status": "confirmed"},
        "utilities": {"status": "excluded", "amount": None, "evidence": "utilities separate", "quote_verified": True},
        "agency_fee": {"status": "none", "amount": None, "percent_of_rent": None},
        "advance_payment": {"months_required": None, "amount": None, "status": "unknown"},
        "contract_terms": {"min_term_months": None, "formal_contract": "yes", "payment_method": "bank"},
        "amenities": {"area_sqm": 50, "noise_info": None, "pets_allowed": None, "evidence_list": []},
        "contradictions": [],
        "raw_risks": [],
    }
    base.update(over)
    return base


def commute(minutes: float) -> dict:
    return {"avg_one_way_minutes": minutes, "monthly_commute_hours": round(minutes * 2 * 5 * 4.33 / 60, 2),
            "monthly_transport_cost": 40.0, "route_confidence": "estimated_distance",
            "per_point_breakdown": [], "unknown_points": []}


def listing(listing_id: str, rent: float, minutes: float) -> dict:
    f = fields(rent)
    c = commute(minutes)
    return {"listing_id": listing_id, "title": f"Flat {listing_id}", "extracted_fields": f,
            "cost_result": calculate_true_cost(f, c, 0), "commute_metrics": c, "red_flags": []}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FLATHUNT_DATABASE_URL", f"sqlite:///{(tmp_path / 'cmp.db').as_posix()}")
    get_settings.cache_clear()
    database.reset_engine()
    from backend.app import app

    with TestClient(app) as test_client:
        yield test_client


def test_radar_endpoint(client):
    f = fields(1000, contract_terms={"formal_contract": "unclear"})
    c = commute(55)
    payload = {
        "extracted_fields": f,
        "cost_result": calculate_true_cost(f, c, 0),
        "commute_metrics": c,
        "rag_nuances": [{"kb_doc_id": "NUANCE_CASH_ONLY_07", "title": "Cash-only payments", "severity": "high",
                         "evidence_quote": "cash only", "explanation": "x", "impact": "y",
                         "questions_to_ask": ["Bank transfer?"], "confidence": 0.9, "status": "confirmed"}],
    }

    response = client.post("/api/radar/build", json=payload)

    assert response.status_code == 200
    body = response.json()
    titles = {flag["title"] for flag in body["red_flags"]}
    assert {"Hidden monthly costs", "Long commute", "Lease terms not stated", "Cash-only payments"} <= titles
    assert body["summary"]["max_severity"] == "high"
    # utilities -15, approximate route -10, lease unclear -10
    assert body["data_confidence"]["score"] == 65


def test_radar_unknown_market(client):
    response = client.post("/api/radar/build", json={"extracted_fields": {}, "market_id": "atlantis_xx"})
    assert response.status_code == 404


def test_rank_endpoint_with_explanation(client):
    payload = {
        "listings": [listing("A", 1000, 50), listing("B", 1070, 15)],
        "weights": {"price": 10, "commute": 70, "quietness": 10, "flexibility": 5, "space": 5},
        "previous_weights": {"price": 85, "commute": 5, "quietness": 5, "flexibility": 3, "space": 2},
        "changed_slider": "commute",
        "budget_monthly": 1500,
    }

    response = client.post("/api/compare/rank", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert [r["listing_id"] for r in body["ranking"]] == ["B", "A"]
    assert sum(body["weights"].values()) == pytest.approx(100.0, abs=0.01)
    assert body["rank_change_explanation"].startswith("Flat B is now first because you raised")


def test_rank_without_previous_has_no_explanation(client):
    body = client.post("/api/compare/rank", json={"listings": [listing("A", 1000, 20)]}).json()
    assert body["rank_change_explanation"] is None
    assert body["ranking"][0]["rank"] == 1


def test_rank_rejects_duplicate_ids(client):
    response = client.post("/api/compare/rank", json={"listings": [listing("A", 1000, 20), listing("A", 900, 30)]})
    assert response.status_code == 422
    assert response.json()["detail"]["error_code"] == "DUPLICATE_LISTING_ID"


def test_rank_rejects_more_than_six(client):
    flats = [listing(str(i), 1000 + i, 20) for i in range(7)]
    assert client.post("/api/compare/rank", json={"listings": flats}).status_code == 422


def test_rank_rejects_negative_weight(client):
    payload = {"listings": [listing("A", 1000, 20)], "weights": {"price": -5}}
    assert client.post("/api/compare/rank", json=payload).status_code == 422


def test_endpoints_in_swagger(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/radar/build" in paths
    assert "/api/compare/rank" in paths
