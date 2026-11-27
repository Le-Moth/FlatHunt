"""Stage 4 tests: geocoding and commute metrics (T4.1)."""

from __future__ import annotations

import httpx
import pytest

from backend.services import commute_service
from backend.services.commute_service import (
    calculate_commute_metrics,
    clear_geocode_cache,
    geocode_address,
    haversine_km,
)

MARKET = {
    "currency": "GEL",
    "public_transit_ticket_cost": 1.0,
    "monthly_pass_cost": 40.0,
    "commute_speeds_kmh": {"transit": 18.0, "walk": 4.5, "car": 25.0},
}

FLAT = {"lat": 41.7151, "lon": 44.8271}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    clear_geocode_cache()
    monkeypatch.setenv("OPENROUTESERVICE_API_KEY", "")
    commute_service.get_settings.cache_clear()
    yield
    clear_geocode_cache()


def _fixed_minutes(table):
    """Replace routing with fixed one-way minutes per destination latitude."""

    def fake(_origin, destination, _mode, _market):
        return table[destination[0]], "estimated_distance", 1.0

    return fake


# ------------------------------------------------------------------ geocoding


def test_geocode_success_and_cache(monkeypatch):
    calls: list[str] = []

    def fake(query):
        calls.append(query)
        return [{"lat": "41.6934", "lon": "44.8015"}]

    monkeypatch.setattr(commute_service, "_request_geocode", fake)

    first = geocode_address("Rustaveli Avenue 12", "Tbilisi, Georgia")
    second = geocode_address("  rustaveli   avenue 12 ", "Tbilisi, Georgia")

    assert first == {"lat": 41.6934, "lon": 44.8015, "status": "ok"}
    assert second == first
    assert calls == ["Rustaveli Avenue 12, Tbilisi, Georgia"]  # second call came from cache


def test_geocode_not_found(monkeypatch):
    monkeypatch.setattr(commute_service, "_request_geocode", lambda _q: [])
    assert geocode_address("Nowhere street 999", "Tbilisi")["status"] == "not_found"


@pytest.mark.parametrize("address", ["", "   ", None])
def test_geocode_empty_address_skips_network(monkeypatch, address):
    monkeypatch.setattr(
        commute_service, "_request_geocode", lambda _q: pytest.fail("must not call the API")
    )
    assert geocode_address(address, "Tbilisi") == {"lat": None, "lon": None, "status": "not_found"}


def test_geocode_api_error_is_not_cached(monkeypatch):
    calls: list[int] = []

    def boom(_query):
        calls.append(1)
        raise httpx.ConnectTimeout("timeout")

    monkeypatch.setattr(commute_service, "_request_geocode", boom)

    assert geocode_address("Vake Park", "Tbilisi")["status"] == "api_error"
    assert geocode_address("Vake Park", "Tbilisi")["status"] == "api_error"
    assert len(calls) == 2


def test_geocode_rejects_garbage_coordinates(monkeypatch):
    monkeypatch.setattr(commute_service, "_request_geocode", lambda _q: [{"lat": "999", "lon": "x"}])
    assert geocode_address("Somewhere", "Tbilisi")["status"] == "not_found"


# -------------------------------------------------------------------- distance


def test_haversine_one_degree_latitude():
    assert haversine_km((41.0, 44.0), (42.0, 44.0)) == pytest.approx(111.19, abs=0.05)


def test_distance_fallback_uses_market_speed():
    # 9 km north at 18 km/h transit = 30 minutes one way.
    destination = {"lat": FLAT["lat"] + 9 / 111.195, "lon": FLAT["lon"], "trips_per_week": 1}
    result = calculate_commute_metrics(FLAT, [destination], MARKET)

    assert result["avg_one_way_minutes"] == pytest.approx(30.0, abs=0.1)
    assert result["route_confidence"] == "estimated_distance"


def test_walking_uses_walking_speed():
    destination = {"lat": FLAT["lat"] + 1.5 / 111.195, "lon": FLAT["lon"],
                   "trips_per_week": 1, "transport_mode": "walk"}
    result = calculate_commute_metrics(FLAT, [destination], MARKET)

    assert result["avg_one_way_minutes"] == pytest.approx(20.0, abs=0.1)  # 1.5 km at 4.5 km/h
    assert result["monthly_transport_cost"] == 0.0


# ------------------------------------------------------------- spec formulas


def test_spec_formula_university_and_gym(monkeypatch):
    """University 5x/week by transit (20 min) + gym 3x/week on foot (12 min).

    Hours: 20*2*5*4.33/60 = 14.4333 ; 12*2*3*4.33/60 = 5.196 -> 19.63 h
    Cost:  5*2*4.33*1 = 43.30 GEL, capped by the 40 GEL monthly pass; walking = 0
    Avg:   (20*5 + 12*3) / 8 = 17.0 min
    """
    monkeypatch.setattr(commute_service, "_one_way_minutes", _fixed_minutes({1.0: 20.0, 2.0: 12.0}))
    points = [
        {"label": "University", "lat": 1.0, "lon": 1.0, "trips_per_week": 5, "transport_mode": "transit"},
        {"label": "Gym", "lat": 2.0, "lon": 1.0, "trips_per_week": 3, "transport_mode": "walk"},
    ]

    result = calculate_commute_metrics(FLAT, points, MARKET)

    assert result["monthly_commute_hours"] == 19.63
    assert result["monthly_transport_cost"] == 40.0
    assert result["monthly_pass_applied"] is True
    assert result["avg_one_way_minutes"] == 17.0
    uni = result["per_point_breakdown"][0]
    assert uni["monthly_hours"] == 14.43
    assert uni["monthly_cost"] == 43.3


def test_cheap_month_stays_below_pass(monkeypatch):
    monkeypatch.setattr(commute_service, "_one_way_minutes", _fixed_minutes({1.0: 15.0}))
    points = [{"lat": 1.0, "lon": 1.0, "trips_per_week": 2, "transport_mode": "transit"}]

    result = calculate_commute_metrics(FLAT, points, MARKET)

    assert result["monthly_transport_cost"] == 17.32  # 2*2*4.33*1
    assert result["monthly_pass_applied"] is False


def test_car_costs_are_not_capped_by_transit_pass(monkeypatch):
    monkeypatch.setattr(commute_service, "_one_way_minutes", _fixed_minutes({1.0: 15.0}))
    points = [{"lat": 1.0, "lon": 1.0, "trips_per_week": 5, "transport_mode": "car", "ticket_cost": 3.0}]

    result = calculate_commute_metrics(FLAT, points, MARKET)

    assert result["monthly_transport_cost"] == 129.9  # 5*2*4.33*3


def test_default_ticket_comes_from_market(monkeypatch):
    monkeypatch.setattr(commute_service, "_one_way_minutes", _fixed_minutes({1.0: 15.0}))
    points = [{"lat": 1.0, "lon": 1.0, "trips_per_week": 1}]

    result = calculate_commute_metrics(FLAT, points, MARKET)

    assert result["monthly_transport_cost"] == 8.66  # 1*2*4.33*1.0


# --------------------------------------------------------------- unknowns


def test_unknown_flat_location_never_invents_minutes():
    points = [{"label": "Work", "lat": 41.7, "lon": 44.8, "trips_per_week": 5}]
    result = calculate_commute_metrics(None, points, MARKET)

    assert result["route_confidence"] == "unknown"
    assert result["avg_one_way_minutes"] is None
    assert result["monthly_commute_hours"] is None
    assert result["monthly_transport_cost"] is None


def test_no_places_is_zero_not_unknown():
    result = calculate_commute_metrics(FLAT, [], MARKET)

    assert result["route_confidence"] == "no_destinations"
    assert result["monthly_commute_hours"] == 0.0
    assert result["monthly_transport_cost"] == 0.0


def test_unlocated_place_is_listed_and_skipped(monkeypatch):
    monkeypatch.setattr(commute_service, "_one_way_minutes", _fixed_minutes({1.0: 20.0}))
    points = [
        {"label": "University", "lat": 1.0, "lon": 1.0, "trips_per_week": 5},
        {"label": "Gym", "lat": None, "lon": None, "trips_per_week": 3},
    ]

    result = calculate_commute_metrics(FLAT, points, MARKET)

    assert result["unknown_points"] == ["Gym"]
    assert result["monthly_commute_hours"] == 14.43


def test_all_places_unlocated_is_unknown():
    points = [{"label": "Gym", "trips_per_week": 3}]
    result = calculate_commute_metrics(FLAT, points, MARKET)

    assert result["route_confidence"] == "unknown"
    assert result["monthly_commute_hours"] is None


# ------------------------------------------------------------------ routing API


def test_routing_api_used_when_key_present(monkeypatch):
    monkeypatch.setenv("OPENROUTESERVICE_API_KEY", "test-ors")
    commute_service.get_settings.cache_clear()
    monkeypatch.setattr(commute_service, "_request_route_minutes", lambda *_a: 14.0)
    point = {"lat": 41.7, "lon": 44.8, "trips_per_week": 5, "transport_mode": "walk"}

    result = calculate_commute_metrics(FLAT, [point], MARKET)

    assert result["route_confidence"] == "exact_api"
    assert result["avg_one_way_minutes"] == 14.0


def test_transit_never_calls_routing_api(monkeypatch):
    monkeypatch.setenv("OPENROUTESERVICE_API_KEY", "test-ors")
    commute_service.get_settings.cache_clear()
    monkeypatch.setattr(
        commute_service, "_request_route_minutes", lambda *_a: pytest.fail("no transit API")
    )
    point = {"lat": 41.7, "lon": 44.8, "trips_per_week": 5, "transport_mode": "transit"}

    assert calculate_commute_metrics(FLAT, [point], MARKET)["route_confidence"] == "estimated_distance"


def test_routing_api_failure_falls_back_to_distance(monkeypatch):
    monkeypatch.setenv("OPENROUTESERVICE_API_KEY", "test-ors")
    commute_service.get_settings.cache_clear()

    def boom(*_args):
        raise httpx.ConnectTimeout("timeout")

    monkeypatch.setattr(commute_service, "_request_route_minutes", boom)
    point = {"lat": 41.7, "lon": 44.8, "trips_per_week": 5, "transport_mode": "car"}

    result = calculate_commute_metrics(FLAT, [point], MARKET)

    assert result["route_confidence"] == "estimated_distance"
    assert result["avg_one_way_minutes"] is not None


# ------------------------------------------------------------------ validation


def test_rejects_bad_transport_mode():
    with pytest.raises(ValueError, match="transport_mode"):
        calculate_commute_metrics(FLAT, [{"lat": 1, "lon": 1, "transport_mode": "teleport"}], MARKET)


def test_rejects_negative_trips():
    with pytest.raises(ValueError, match="trips_per_week"):
        calculate_commute_metrics(FLAT, [{"lat": 1, "lon": 1, "trips_per_week": -1}], MARKET)


def test_is_deterministic(monkeypatch):
    points = [{"lat": 41.73, "lon": 44.77, "trips_per_week": 5}]
    assert calculate_commute_metrics(FLAT, points, MARKET) == calculate_commute_metrics(FLAT, points, MARKET)
