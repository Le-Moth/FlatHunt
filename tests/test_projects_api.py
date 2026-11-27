"""Stage 6 tests: saved projects and the full pipeline (incl. R3.1 / R3.2 / R2.3)."""

from __future__ import annotations

import copy
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import database
from backend.config import get_settings
from backend.services import commute_service, market_rag, project_service, vision_extractor
from backend.services.qwen_extractor import AIInvalidSchemaError, AIServiceUnavailableError
from conftest import VALID_LISTING, make_valid_extraction

STUDIO = (
    "Quiet studio for rent in Saburtalo, 900 GEL per month. Utilities included in the rent. "
    "Refundable deposit 900 GEL. Written lease for 12 months, payment by bank transfer. Area 38 m2."
)


def studio_extraction() -> dict:
    return {
        "rent": {"amount": 900, "currency": "GEL", "period": "month", "status": "confirmed",
                 "evidence": "900 GEL per month"},
        "deposit": {"amount": 900, "multiplier_months": 1, "type": "refundable_deposit", "status": "confirmed",
                    "evidence": "Refundable deposit 900 GEL"},
        "utilities": {"status": "included", "amount": None, "evidence": "Utilities included in the rent"},
        "agency_fee": {"status": "unknown", "amount": None, "percent_of_rent": None, "evidence": None},
        "advance_payment": {"months_required": None, "amount": None, "status": "unknown", "evidence": None},
        "contract_terms": {"min_term_months": 12, "formal_contract": "yes", "payment_method": "bank",
                           "evidence": "Written lease for 12 months, payment by bank transfer"},
        "realtor_signals": {"listed_by": "owner", "hidden_agent_phrases": [], "evidence": None},
        "amenities": {"area_sqm": 38, "noise_info": "Quiet", "pets_allowed": None,
                      "evidence_list": ["Area 38 m2"]},
        "contradictions": [],
        "raw_risks": [],
    }


class FakeQwen:
    """Answers per listing text; can be told to fail for some texts."""

    def __init__(self):
        self.calls: list[str] = []
        self.fail: dict[str, Exception] = {}

    def __call__(self, messages, **_kwargs):
        user = messages[1]["content"]
        key = "studio" if "Saburtalo" in user else "valid"
        self.calls.append(key)
        if key in self.fail:
            raise self.fail[key]
        return copy.deepcopy(studio_extraction() if key == "studio" else make_valid_extraction())


@pytest.fixture()
def qwen(monkeypatch):
    fake = FakeQwen()
    monkeypatch.setattr(project_service, "call_qwen_api", fake)

    def rag_down(*_a, **_k):
        raise AIServiceUnavailableError("offline in tests")

    monkeypatch.setattr(market_rag, "call_qwen_json", rag_down)  # deterministic rule fallback
    return fake


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FLATHUNT_DATABASE_URL", f"sqlite:///{(tmp_path / 'p.db').as_posix()}")
    monkeypatch.setenv("OPENROUTESERVICE_API_KEY", "")
    get_settings.cache_clear()
    database.reset_engine()
    commute_service.clear_geocode_cache()
    monkeypatch.setattr(
        commute_service, "_request_geocode",
        lambda q: [{"lat": "41.7090", "lon": "44.7600"}] if "Vake" in q else [],
    )
    from backend.app import app

    with TestClient(app) as test_client:
        yield test_client


def new_project(client, **over) -> dict:
    body = {"budget_monthly": 1500, "hour_value": 10, **over}
    response = client.post("/api/projects", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def add(client, pid, *texts) -> dict:
    payload = {"listings": [{"raw_text": t} for t in texts]}
    response = client.post(f"/api/projects/{pid}/listings", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def analyzed_project(client, qwen) -> dict:
    project = new_project(client)
    add(client, project["id"], VALID_LISTING, STUDIO)
    return client.post(f"/api/projects/{project['id']}/analyze").json()


# ---------------------------------------------------------------- projects


def test_create_and_restore_project(client):
    project = new_project(client, name="Tbilisi, January")

    restored = client.get(f"/api/projects/{project['id']}").json()
    assert restored["name"] == "Tbilisi, January"
    assert restored["currency"] == "GEL"
    assert sum(restored["weights"].values()) == pytest.approx(100.0)
    assert restored["listings"] == []


def test_unknown_project_and_market(client):
    assert client.get("/api/projects/999").status_code == 404
    response = client.post("/api/projects", json={"market_id": "atlantis_xx"})
    assert response.status_code == 404
    assert response.json()["detail"]["error_code"] == "MARKET_NOT_FOUND"


# ----------------------------------------------------- R3.1 corrupted inputs


def test_r3_1_bad_listings_are_rejected_and_good_ones_kept(client):
    pid = new_project(client)["id"]
    body = add(client, pid, VALID_LISTING, "asdfghjkl 12345 !!!", "", STUDIO)

    statuses = [r["status"] for r in body["results"]]
    assert statuses == ["saved", "rejected", "rejected", "saved"]
    assert body["results"][1]["error_code"] == "UNUSABLE_CONTENT"
    assert body["results"][2]["error_code"] == "EMPTY_TEXT"
    assert body["results"][1]["suggestion"]
    # No fake flat was created for the bad inputs.
    assert [item["title"] for item in body["project"]["listings"]] == ["Flat A", "Flat B"]


def test_project_holds_at_most_six(client):
    pid = new_project(client)["id"]
    add(client, pid, *([STUDIO] * 6))
    body = add(client, pid, STUDIO)

    assert body["results"][0]["error_code"] == "PROJECT_FULL"
    assert body["project"]["counts"]["total"] == 6


def test_unsupported_photo_is_rejected(client):
    pid = new_project(client)["id"]
    response = client.post(f"/api/projects/{pid}/listings/image",
                           files={"file": ("x.zip", b"PK\x03\x04" + b"0" * 50, "image/png")})
    assert response.status_code == 415
    assert client.get(f"/api/projects/{pid}").json()["listings"] == []


def test_photo_listing_goes_through_vision_model(client, monkeypatch):
    monkeypatch.setenv("FLATHUNT_VISION_ENABLED", "true")
    monkeypatch.setenv("VISION_API_KEY", "test")
    get_settings.cache_clear()
    monkeypatch.setattr(vision_extractor, "_request_vision", lambda *_a: STUDIO)
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
    pid = new_project(client)["id"]

    body = client.post(f"/api/projects/{pid}/listings/image",
                       files={"file": ("l.png", buffer.getvalue(), "image/png")}, data={"title": "From photo"}).json()

    assert body["text_source"] == "vision_model"
    assert body["project"]["listings"][0]["source_type"] == "image"
    assert body["project"]["listings"][0]["title"] == "From photo"


# --------------------------------------------------------------- analysis


def test_full_pipeline(client, qwen):
    body = analyzed_project(client, qwen)

    assert body["status"] == "ok"
    project = body["project"]
    assert project["counts"] == {"total": 2, "parsed": 2, "pending": 0, "error": 0}
    flat_a, flat_b = project["listings"]
    assert flat_a["extraction"]["rent"]["quote_verified"] is True
    assert flat_a["true_cost"]["c_move"]["total_cash_needed"] == 3000.0
    assert flat_b["true_cost"]["c_monthly"]["known_total"] == 900.0
    assert {f["category"] for f in flat_a["red_flags"]} >= {"Financial", "Realtor & Mentality"}
    assert any(f["kb_doc_id"] == "NUANCE_NO_CONTRACT_01" for f in flat_a["red_flags"])
    assert all(f["evidence_start_idx"] is not None for f in flat_a["red_flags"] if f["evidence_quote"])
    assert flat_a["data_confidence"] is not None and flat_a["deal_score"] is not None
    assert sorted(project["ranking"]) == sorted([flat_a["id"], flat_b["id"]])


def test_analyze_twice_does_not_call_the_model_again(client, qwen):
    body = analyzed_project(client, qwen)
    calls = len(qwen.calls)
    again = client.post(f"/api/projects/{body['project']['id']}/analyze").json()

    assert again["status"] == "nothing_to_do"
    assert len(qwen.calls) == calls


def test_r3_2_outage_keeps_processed_listings_and_retry_works(client, qwen):
    """Spec R3.2: retry, keep processed flats, clear error, no fake data, retry succeeds."""
    pid = new_project(client)["id"]
    add(client, pid, VALID_LISTING, STUDIO)
    qwen.fail["studio"] = AIServiceUnavailableError("Qwen is unavailable after 3 attempts.")

    first = client.post(f"/api/projects/{pid}/analyze").json()

    assert first["status"] == "partial_error"
    assert first["retry_hint"]
    assert first["failed"][0]["error_code"] == "AI_SERVICE_UNAVAILABLE"
    assert first["failed"][0]["retryable"] is True
    flat_a, flat_b = first["project"]["listings"]
    assert flat_a["status"] == "parsed" and flat_a["true_cost"] is not None
    assert flat_b["status"] == "error" and flat_b["extraction"] is None and flat_b["true_cost"] is None

    del qwen.fail["studio"]
    calls_before = list(qwen.calls)
    second = client.post(f"/api/projects/{pid}/analyze").json()

    assert second["status"] == "ok"
    assert qwen.calls[len(calls_before):] == ["studio"]  # only the failed one is retried
    assert second["project"]["counts"]["parsed"] == 2


def test_outage_stops_early_instead_of_hammering_the_api(client, qwen):
    pid = new_project(client)["id"]
    add(client, pid, STUDIO, VALID_LISTING)
    qwen.fail["studio"] = AIServiceUnavailableError("down")

    body = client.post(f"/api/projects/{pid}/analyze").json()

    assert qwen.calls == ["studio"]
    assert [l["status"] for l in body["project"]["listings"]] == ["error", "pending"]


def test_schema_error_on_one_listing_does_not_stop_others(client, qwen):
    pid = new_project(client)["id"]
    add(client, pid, STUDIO, VALID_LISTING)
    qwen.fail["studio"] = AIInvalidSchemaError("bad JSON")

    body = client.post(f"/api/projects/{pid}/analyze").json()

    assert body["status"] == "partial_error"
    assert [l["status"] for l in body["project"]["listings"]] == ["error", "parsed"]


def test_r2_3_repeatable_results(client, qwen):
    one = analyzed_project(client, qwen)["project"]["listings"]
    two = analyzed_project(client, qwen)["project"]["listings"]

    for a, b in zip(one, two):
        assert a["extraction"] == b["extraction"]
        assert a["true_cost"] == b["true_cost"]
        assert a["deal_score"] == b["deal_score"]
        assert [f["key"] for f in a["red_flags"]] == [f["key"] for f in b["red_flags"]]


# ------------------------------------------------------------ manual edits


def test_manual_field_correction_recomputes_without_model(client, qwen):
    project = analyzed_project(client, qwen)["project"]
    flat_a = project["listings"][0]
    calls = len(qwen.calls)

    response = client.patch(f"/api/listings/{flat_a['id']}/fields",
                            json={"field_name": "utilities", "value": {"amount": 120}})

    assert response.status_code == 200
    updated = response.json()["listings"][0]
    assert updated["extraction"]["utilities"]["user_verified"] is True
    assert updated["true_cost"]["c_monthly"]["has_unknowns"] is False
    assert updated["data_confidence"] == flat_a["data_confidence"] + 15
    assert len(qwen.calls) == calls


def test_correction_resolves_contradiction(client, qwen, monkeypatch):
    conflicted = make_valid_extraction()
    conflicted["contradictions"] = [{"field": "utilities", "quote_a": "utilities paid separately",
                                     "quote_b": "near the metro", "explanation": "test"}]
    monkeypatch.setattr(project_service, "call_qwen_api", lambda *_a, **_k: copy.deepcopy(conflicted))
    pid = new_project(client)["id"]
    add(client, pid, VALID_LISTING)
    before = client.post(f"/api/projects/{pid}/analyze").json()["project"]["listings"][0]

    after = client.patch(f"/api/listings/{before['id']}/fields",
                         json={"field_name": "utilities", "value": {"amount": 100}}).json()["listings"][0]

    assert after["data_confidence"] == before["data_confidence"] + 30  # utilities +15, contradiction +15


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({"field_name": "utilities", "value": {"amount": -5}}, "INVALID_FIELD_VALUE"),
        ({"field_name": "utilities", "value": {"colour": "red"}}, "FIELD_NOT_EDITABLE"),
        ({"field_name": "raw_text", "value": {"x": 1}}, "FIELD_NOT_EDITABLE"),
        ({"field_name": "deposit", "value": {"type": "maybe"}}, "INVALID_FIELD_VALUE"),
    ],
)
def test_bad_corrections_are_rejected(client, qwen, payload, code):
    flat_a = analyzed_project(client, qwen)["project"]["listings"][0]
    response = client.patch(f"/api/listings/{flat_a['id']}/fields", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"]["error_code"] == code


def test_correction_before_analysis_is_refused(client):
    pid = new_project(client)["id"]
    listing_id = add(client, pid, STUDIO)["project"]["listings"][0]["id"]
    response = client.patch(f"/api/listings/{listing_id}/fields",
                            json={"field_name": "rent", "value": {"amount": 800}})
    assert response.status_code == 409


def test_address_and_places_give_a_commute(client, qwen):
    project = analyzed_project(client, qwen)["project"]
    pid, flat_a = project["id"], project["listings"][0]

    points = client.post(f"/api/projects/{pid}/points", json={"points": [
        {"label": "University", "lat": 41.7960, "lon": 44.7800, "trips_per_week": 5, "transport_mode": "transit"},
    ]}).json()
    assert points["points"][0]["geocode_status"] == "provided"

    state = client.patch(f"/api/listings/{flat_a['id']}/fields",
                         json={"field_name": "address", "value": {"address": "Vake, Chavchavadze Ave 37"}}).json()
    updated = state["listings"][0]

    assert updated["geocode_status"] == "ok"
    assert updated["commute"]["route_confidence"] == "estimated_distance"
    assert updated["commute"]["avg_one_way_minutes"] > 0
    assert updated["true_cost"]["c_time"] > 0  # hour_value = 10


def test_unlocated_place_is_reported(client):
    pid = new_project(client)["id"]
    body = client.post(f"/api/projects/{pid}/points", json={"points": [
        {"label": "Gym", "address": "Nowhere 999", "trips_per_week": 3},
    ]}).json()
    assert body["points"][0]["geocode_status"] == "not_found"
    assert body["project"]["points"][0]["located"] is False


# ----------------------------------------------------------- risks, sliders


def test_resolved_flag_survives_recompute(client, qwen):
    flat_a = analyzed_project(client, qwen)["project"]["listings"][0]
    flag = next(f for f in flat_a["red_flags"] if f["kb_doc_id"] == "NUANCE_NO_CONTRACT_01")

    toggled = client.patch(f"/api/risks/{flag['id']}/resolve", json={}).json()
    assert toggled["is_resolved"] is True

    state = client.patch(f"/api/listings/{flat_a['id']}/fields",
                         json={"field_name": "utilities", "value": {"amount": 90}}).json()
    again = next(f for f in state["listings"][0]["red_flags"] if f["key"] == flag["key"])
    assert again["is_resolved"] is True


def test_unknown_risk_is_404(client):
    assert client.patch("/api/risks/999/resolve", json={}).status_code == 404


def test_recalculate_reranks_and_explains_without_model(client, qwen):
    project = analyzed_project(client, qwen)["project"]
    calls = len(qwen.calls)

    cheap_first = client.post(f"/api/projects/{project['id']}/recalculate", json={
        "weights": {"price": 90, "commute": 0, "quietness": 0, "flexibility": 5, "space": 5},
        "changed_slider": "price",
    }).json()
    flexible_first = client.post(f"/api/projects/{project['id']}/recalculate", json={
        "weights": {"price": 5, "commute": 0, "quietness": 5, "flexibility": 90, "space": 0},
        "changed_slider": "flexibility",
    }).json()

    assert len(qwen.calls) == calls
    assert sum(flexible_first["weights"].values()) == pytest.approx(100.0)
    assert flexible_first["ranking"][0]["title"] == "Flat B"  # written lease, bank transfer
    assert "raised the priority of contract flexibility" in flexible_first["rank_change_explanation"]
    assert flexible_first["project"]["weights"]["flexibility"] == 90.0
    assert cheap_first["ranking"][0]["rank"] == 1


def test_delete_listing(client, qwen):
    project = analyzed_project(client, qwen)["project"]
    state = client.delete(f"/api/listings/{project['listings'][1]['id']}").json()

    assert state["counts"]["total"] == 1
    assert state["listings"][0]["ranking"]["rank"] == 1


def test_analyze_one_listing_at_a_time(client, qwen):
    pid = new_project(client)["id"]
    ids = [item["id"] for item in add(client, pid, VALID_LISTING, STUDIO)["project"]["listings"]]

    first = client.post(f"/api/projects/{pid}/analyze", json={"listing_ids": [ids[0]]}).json()
    assert [l["status"] for l in first["project"]["listings"]] == ["parsed", "pending"]
    assert first["status"] == "partial_error"  # one still pending
    assert qwen.calls == ["valid"]

    second = client.post(f"/api/projects/{pid}/analyze", json={"listing_ids": [ids[1]]}).json()
    assert second["status"] == "ok"
    assert qwen.calls == ["valid", "studio"]


def test_analyze_rejects_foreign_listing(client, qwen):
    pid = new_project(client)["id"]
    response = client.post(f"/api/projects/{pid}/analyze", json={"listing_ids": [999]})
    assert response.status_code == 404


def test_update_budget_and_hour_value_recomputes(client, qwen):
    project = analyzed_project(client, qwen)["project"]
    client.post(f"/api/projects/{project['id']}/points", json={"points": [
        {"label": "Uni", "lat": 41.7960, "lon": 44.7800, "trips_per_week": 5}]})
    client.patch(f"/api/listings/{project['listings'][0]['id']}/fields",
                 json={"field_name": "address", "value": {"address": "Vake"}})
    calls = len(qwen.calls)

    state = client.patch(f"/api/projects/{project['id']}", json={"hour_value": 20, "budget_monthly": 900}).json()

    assert state["hour_value"] == 20 and state["budget_monthly"] == 900
    flat_a = state["listings"][0]
    hours = flat_a["commute"]["monthly_commute_hours"]
    assert flat_a["true_cost"]["c_time"] == pytest.approx(hours * 20, abs=0.05)
    assert len(qwen.calls) == calls


def test_update_rejects_negative_budget(client):
    pid = new_project(client)["id"]
    assert client.patch(f"/api/projects/{pid}", json={"budget_monthly": -1}).status_code == 422
