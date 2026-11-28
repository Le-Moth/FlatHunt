"""Functions 37–42: reliability scenarios R2.1–R2.4 and R3.1–R3.2.

Run offline (default):   pytest evaluation
Run against real Qwen:   FLATHUNT_LIVE_EVAL=1 pytest evaluation   (needs QWEN_API_KEY)

Every scenario goes through the website's real REST API (projects, listings,
analyze), so it tests what a user would see.
"""

from __future__ import annotations

import copy

import httpx
import pytest
from openai import APIStatusError, APITimeoutError

from backend.services import commute_service, qwen_extractor
from evaluation.conftest import LIVE, OracleBackend

# R2.4: two languages, a price conflict, the last month instead of a deposit,
# no contract, an agency with no stated fee.
COMPLEX = {
    "id": "R24",
    "category": "complex",
    "language": "mixed",
    "text": (
        "ЦЕНА 900 GEL в месяц! Cozy 1-bedroom in Vera, renovated. "
        "Price: 950 GEL per month, utilities paid separately. "
        "Pay first and last month instead of a deposit. Без договора. "
        "Contact our agency for a viewing."
    ),
    "gold": {
        "rent": {"amount": None, "currency": None, "period": None, "status": "conflict"},
        "deposit": {"type": "last_month_payment", "amount": None, "multiplier_months": None},
        "utilities": {"status": "excluded", "amount": None},
        "agency_fee": {"status": "unknown", "amount": None, "percent_of_rent": None},
        "advance_payment": {"months_required": None},
        "contract_terms": {"formal_contract": "no", "payment_method": "unknown", "min_term_months": None},
        "realtor_signals": {"listed_by": "agent", "hidden_agent_phrases": ["Contact our agency"]},
        "contradiction_fields": ["rent"],
        "expected_nuances": ["NUANCE_NO_CONTRACT_01", "NUANCE_LAST_MONTH_VS_DEPOSIT_02", "NUANCE_REALTOR_HIDDEN_FEE_04"],
        "evidence": {
            "utilities": "utilities paid separately",
            "deposit": "Pay first and last month instead of a deposit",
            "contract_terms": "Без договора",
            "realtor_signals": "Contact our agency",
            "contradiction_a": "ЦЕНА 900 GEL в месяц",
            "contradiction_b": "Price: 950 GEL per month",
        },
        "skip": [],
    },
}


def rows_where(dataset, predicate, count):
    picked = [row for row in dataset if predicate(row)][:count]
    assert len(picked) == count
    return picked


def new_project(client, **body):
    response = client.post("/api/projects", json={"budget_monthly": 1500, "hour_value": 0, **body})
    assert response.status_code == 201
    return response.json()["id"]


def add_and_analyze(client, pid, rows, addresses=None):
    listings = [
        {"raw_text": row["text"], "title": row["id"], "address": (addresses or {}).get(row["id"])}
        for row in rows
    ]
    added = client.post(f"/api/projects/{pid}/listings", json={"listings": listings}).json()
    assert all(item["status"] == "saved" for item in added["results"]), added["results"]
    return client.post(f"/api/projects/{pid}/analyze").json()


def by_title(project, title):
    return next(item for item in project["listings"] if item["title"] == title)


# ---------------------------------------------------------------- Function 37


def test_r2_1_standard_set_a(client, model, dataset):
    """Three ordinary listings with clear prices, deposits and utilities."""
    rows = rows_where(dataset, lambda r: r["category"] == "clean", 3)
    result = add_and_analyze(client, new_project(client), rows)

    assert result["status"] == "ok"
    project = result["project"]
    assert len(project["ranking"]) == 3
    for row in rows:
        flat = by_title(project, row["id"])
        gold = row["gold"]
        assert flat["extraction"]["rent"]["amount"] == gold["rent"]["amount"]
        assert flat["extraction"]["utilities"]["status"] == "included"
        assert flat["true_cost"]["c_move"]["refundable_deposit"] == gold["deposit"]["amount"]
        assert flat["true_cost"]["c_monthly"]["has_unknowns"] is False
        assert flat["data_confidence"] >= 90
        assert not any(f["severity"] == "high" for f in flat["red_flags"])


# ---------------------------------------------------------------- Function 38


def test_r2_2_standard_set_b(client, model, dataset, monkeypatch):
    """Other periods and currency (week, day, USD), a fee, and two destinations."""
    week = rows_where(dataset, lambda r: r["gold"]["rent"]["period"] == "week", 1)[0]
    day = rows_where(dataset, lambda r: r["gold"]["rent"]["period"] == "day", 1)[0]
    usd = rows_where(dataset, lambda r: r["gold"]["rent"]["currency"] == "USD", 1)[0]
    fee = rows_where(dataset, lambda r: r["gold"]["agency_fee"]["percent_of_rent"] == 50
                     and r["language"] == "en", 1)[0]
    places = {"Vake flat": (41.7090, 44.7600), "Saburtalo flat": (41.7240, 44.7660)}
    monkeypatch.setattr(commute_service, "_request_geocode",
                        lambda q: [{"lat": str(v[0]), "lon": str(v[1])} for k, v in places.items() if k in q][:1])

    pid = new_project(client, hour_value=8)
    client.post(f"/api/projects/{pid}/points", json={"points": [
        {"label": "University", "lat": 41.8050, "lon": 44.7700, "trips_per_week": 5, "transport_mode": "transit"},
        {"label": "Gym", "lat": 41.7100, "lon": 44.7650, "trips_per_week": 3, "transport_mode": "walk"},
    ]})
    addresses = {week["id"]: "Vake flat", fee["id"]: "Saburtalo flat"}
    project = add_and_analyze(client, pid, [week, day, usd, fee], addresses)["project"]

    weekly = by_title(project, week["id"])
    assert weekly["true_cost"]["c_monthly"]["breakdown"]["rent"] == pytest.approx(week["gold"]["rent"]["amount"] * 4.33, abs=0.01)
    daily = by_title(project, day["id"])
    assert daily["true_cost"]["c_monthly"]["breakdown"]["rent"] == pytest.approx(day["gold"]["rent"]["amount"] * 30, abs=0.01)
    assert by_title(project, usd["id"])["true_cost"]["currency"] == "USD"
    with_fee = by_title(project, fee["id"])
    assert with_fee["true_cost"]["c_move"]["agency_fee"] == pytest.approx(fee["gold"]["rent"]["amount"] * 0.5)
    assert weekly["commute"]["route_confidence"] == "estimated_distance"
    assert len(weekly["commute"]["per_point_breakdown"]) == 2
    assert weekly["true_cost"]["c_time"] > 0
    assert by_title(project, day["id"])["commute"]["route_confidence"] == "unknown"  # no address: no invented minutes


# ---------------------------------------------------------------- Function 39


def test_r2_3_repeatability(client, model, dataset):
    """Three runs of the same listings: identical verified fields, costs and order."""
    rows = rows_where(dataset, lambda r: r["category"] == "realtor_trap", 3)
    runs = []
    for _ in range(3):
        project = add_and_analyze(client, new_project(client), rows)["project"]
        runs.append({
            "order": [by_title(project, r["id"])["ranking"]["rank"] for r in rows],
            "flats": [
                (
                    {k: v for k, v in by_title(project, r["id"])["extraction"].items() if k not in ("warnings", "evidence_summary")},
                    by_title(project, r["id"])["true_cost"],
                    by_title(project, r["id"])["deal_score"],
                    sorted(f["key"] for f in by_title(project, r["id"])["red_flags"]),
                )
                for r in rows
            ],
        })
    assert runs[0] == runs[1] == runs[2]


# ---------------------------------------------------------------- Function 40


def test_r2_4_complex_listing(client, model):
    """Conflict, deposit in words, no contract, hidden fee, two languages."""
    if model is not None:
        model.add(COMPLEX)
    project = add_and_analyze(client, new_project(client), [COMPLEX])["project"]
    flat = project["listings"][0]

    assert flat["language"] == "mixed"
    titles = {f["title"] for f in flat["red_flags"]}
    assert any(t.startswith("Contradiction about rent") for t in titles) or flat["extraction"]["rent"]["status"] == "conflict"
    assert "rent" in flat["true_cost"]["c_monthly"]["unknown_items"]          # conflicting price is not guessed
    assert "agency_fee" in flat["true_cost"]["c_move"]["unknown_items"]       # unknown != 0
    assert flat["extraction"]["deposit"]["type"] == "last_month_payment"
    kb = {f["kb_doc_id"] for f in flat["red_flags"] if f["kb_doc_id"]}
    assert {"NUANCE_NO_CONTRACT_01", "NUANCE_LAST_MONTH_VS_DEPOSIT_02"} <= kb
    assert "NUANCE_REALTOR_HIDDEN_FEE_04" in kb
    assert flat["data_confidence"] <= 60


# ---------------------------------------------------------------- Function 41


def test_r3_1_corrupted_inputs(client, model, dataset):
    """Empty text, random characters, truncated text, unsupported file."""
    good = rows_where(dataset, lambda r: r["category"] == "clean", 1)[0]
    pid = new_project(client)
    body = client.post(f"/api/projects/{pid}/listings", json={"listings": [
        {"raw_text": ""},
        {"raw_text": "asdfghjkl 12345 !!!"},
        {"raw_text": good["text"]},
        {"raw_text": "Apartment for rent near the metro in the centre"},
    ]}).json()

    assert [r["status"] for r in body["results"]] == ["rejected", "rejected", "saved", "rejected"]
    assert [r.get("error_code") for r in body["results"]] == ["EMPTY_TEXT", "UNUSABLE_CONTENT", None, "TRUNCATED_TEXT"]
    assert all(r.get("suggestion") for r in body["results"] if r["status"] == "rejected")

    upload = client.post(f"/api/projects/{pid}/listings/image",
                         files={"file": ("listing.zip", b"PK\x03\x04" + b"0" * 64, "image/png")})
    assert upload.status_code == 415
    assert upload.json()["detail"]["error_code"] in ("MIME_MISMATCH", "UNSUPPORTED_MIME", "CORRUPTED_IMAGE")

    project = client.get(f"/api/projects/{pid}").json()
    assert [item["raw_text"] for item in project["listings"]] == [good["text"]]  # no fake flat
    analyzed = client.post(f"/api/projects/{pid}/analyze").json()
    assert analyzed["status"] == "ok"


# ---------------------------------------------------------------- Function 42


@pytest.mark.parametrize(
    "failure",
    [
        APIStatusError("Service Unavailable", response=httpx.Response(503, request=httpx.Request("POST", "https://api.groq.com")), body=None),
        APITimeoutError(request=httpx.Request("POST", "https://api.groq.com")),
    ],
    ids=["http_503", "timeout"],
)
def test_r3_2_qwen_api_outage(client, dataset, monkeypatch, failure):
    """Outage: retries with backoff, processed flats kept, clear error, no fake data, recovery works.

    Always simulated (also in live mode): an outage cannot be ordered on demand.
    """
    rows = rows_where(dataset, lambda r: r["category"] == "clean", 2)
    backend = OracleBackend(dataset)
    sleeps: list[float] = []
    monkeypatch.setenv("QWEN_API_KEY", "offline-oracle")
    from backend.config import get_settings
    from backend.services import market_rag
    from backend.services.qwen_extractor import AIServiceUnavailableError

    get_settings.cache_clear()
    monkeypatch.setattr(qwen_extractor, "_request_completion", backend)
    monkeypatch.setattr(qwen_extractor.time, "sleep", sleeps.append)
    monkeypatch.setattr(market_rag, "call_qwen_json",
                        lambda *_a, **_k: (_ for _ in ()).throw(AIServiceUnavailableError("offline")))

    pid = new_project(client)
    ids = [item["listing_id"] for item in client.post(f"/api/projects/{pid}/listings", json={
        "listings": [{"raw_text": r["text"], "title": r["id"]} for r in rows]}).json()["results"]]

    first = client.post(f"/api/projects/{pid}/analyze", json={"listing_ids": [ids[0]]}).json()
    assert by_title(first["project"], rows[0]["id"])["status"] == "parsed"
    snapshot = copy.deepcopy(by_title(first["project"], rows[0]["id"])["true_cost"])

    backend.fail_with = failure
    calls_before = backend.calls
    down = client.post(f"/api/projects/{pid}/analyze").json()

    retries = get_settings().qwen_max_retries
    assert backend.calls - calls_before == retries + 1              # retried
    assert sleeps[-retries:] == [2 ** i for i in range(retries)]     # 1 s, 2 s backoff
    assert down["status"] == "partial_error"
    assert down["failed"][0]["error_code"] == "AI_SERVICE_UNAVAILABLE"
    assert down["failed"][0]["retryable"] is True
    assert "unavailable" in down["failed"][0]["error_message"].lower()
    kept = by_title(down["project"], rows[0]["id"])
    assert kept["status"] == "parsed" and kept["true_cost"] == snapshot  # processed flat kept as is
    failed = by_title(down["project"], rows[1]["id"])
    assert failed["status"] == "error"
    assert failed["extraction"] is None and failed["true_cost"] is None and failed["red_flags"] == []  # no fake data

    backend.fail_with = None
    recovered = client.post(f"/api/projects/{pid}/analyze").json()
    assert recovered["status"] == "ok"
    assert by_title(recovered["project"], rows[1]["id"])["status"] == "parsed"
    assert by_title(recovered["project"], rows[0]["id"])["true_cost"] == snapshot


def test_live_mode_flag_is_reported():
    """Makes the mode visible in the pytest output."""
    print("FLATHUNT_LIVE_EVAL:", "live model" if LIVE else "offline oracle")
