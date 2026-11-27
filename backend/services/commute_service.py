"""Commute time and cost to the user's personal places (Stage 4, T4.1).

Everything here is deterministic Python. Network calls (geocoding and routing)
are isolated in two small functions so tests never touch the network.

Accuracy is always labelled:
- "exact_api"           every route came from a routing API;
- "estimated_distance"  at least one route is a straight-line (Haversine)
                         estimate at the market's average city speed;
- "unknown"             the flat has no usable location, so no minutes are
                         invented;
- "no_destinations"     the user has not added any places yet (commute is
                         genuinely zero, not unknown).

Public transport has no free routing API, so transit is always estimated
from distance at the market's transit speed (18 km/h for Tbilisi).
"""

from __future__ import annotations

import logging
import math
from typing import Any

import httpx

from backend.config import get_settings

logger = logging.getLogger(__name__)

WEEKS_PER_MONTH = 4.33
EARTH_RADIUS_KM = 6371.0088

DEFAULT_SPEEDS_KMH = {"transit": 18.0, "walk": 4.5, "car": 25.0, "bike": 12.0}

# Routing API profiles. Transit is deliberately absent: no free API covers it.
_ORS_PROFILES = {"walk": "foot-walking", "car": "driving-car", "bike": "cycling-regular"}

TRANSPORT_MODES = frozenset({"transit", "walk", "car", "bike"})

_GEOCODE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


# --------------------------------------------------------------- geocoding


def clear_geocode_cache() -> None:
    """Clear the in-memory geocoding cache (used by tests)."""
    _GEOCODE_CACHE.clear()


def _request_geocode(query: str) -> list[dict[str, Any]]:
    """One geocoder request. Extracted so tests never touch the network."""
    settings = get_settings()
    response = httpx.get(
        settings.geocoder_url,
        params={"q": query, "format": "jsonv2", "limit": 1},
        headers={"User-Agent": settings.geocoder_user_agent},
        timeout=settings.geocode_timeout_sec,
    )
    response.raise_for_status()
    data = response.json()
    return data if isinstance(data, list) else []


def geocode_address(address: str, city_hint: str) -> dict[str, Any]:
    """Turn an address into coordinates (Function 14).

    Returns {"lat", "lon", "status"} where status is "ok", "not_found", or
    "api_error". Successful and not-found answers are cached; API errors are
    not, so a later retry can succeed.
    """
    if not isinstance(address, str) or not address.strip():
        return {"lat": None, "lon": None, "status": "not_found"}

    city = (city_hint or "").strip()
    key = (" ".join(address.lower().split()), city.lower())
    if key in _GEOCODE_CACHE:
        return dict(_GEOCODE_CACHE[key])

    query = address.strip()
    if city and city.lower() not in query.lower():
        query = f"{query}, {city}"

    try:
        results = _request_geocode(query)
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Geocoding failed for %r: %s", query, type(exc).__name__)
        return {"lat": None, "lon": None, "status": "api_error"}

    result: dict[str, Any] = {"lat": None, "lon": None, "status": "not_found"}
    if results:
        try:
            lat = float(results[0]["lat"])
            lon = float(results[0]["lon"])
        except (KeyError, TypeError, ValueError):
            lat = lon = None
        if lat is not None and _valid_coords(lat, lon):
            result = {"lat": lat, "lon": lon, "status": "ok"}

    _GEOCODE_CACHE[key] = dict(result)
    return result


# ----------------------------------------------------------------- routing


def _valid_coords(lat: Any, lon: Any) -> bool:
    return (
        isinstance(lat, (int, float))
        and isinstance(lon, (int, float))
        and not isinstance(lat, bool)
        and not isinstance(lon, bool)
        and -90.0 <= float(lat) <= 90.0
        and -180.0 <= float(lon) <= 180.0
    )


def _coords_of(item: dict[str, Any] | None) -> tuple[float, float] | None:
    if not isinstance(item, dict):
        return None
    lat, lon = item.get("lat"), item.get("lon")
    if not _valid_coords(lat, lon):
        return None
    return float(lat), float(lon)


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in kilometres."""
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def _request_route_minutes(
    origin: tuple[float, float],
    destination: tuple[float, float],
    profile: str,
) -> float:
    """One OpenRouteService directions request. Returns one-way minutes."""
    settings = get_settings()
    response = httpx.post(
        f"{settings.ors_base_url}/v2/directions/{profile}",
        json={"coordinates": [[origin[1], origin[0]], [destination[1], destination[0]]]},
        headers={"Authorization": settings.ors_api_key},
        timeout=settings.route_timeout_sec,
    )
    response.raise_for_status()
    seconds = response.json()["routes"][0]["summary"]["duration"]
    return float(seconds) / 60.0


def _speed_for(mode: str, market_config: dict[str, Any]) -> float:
    speeds = market_config.get("commute_speeds_kmh") or {}
    value = speeds.get(mode, DEFAULT_SPEEDS_KMH.get(mode, DEFAULT_SPEEDS_KMH["transit"]))
    try:
        speed = float(value)
    except (TypeError, ValueError):
        speed = DEFAULT_SPEEDS_KMH["transit"]
    return speed if speed > 0 else DEFAULT_SPEEDS_KMH["transit"]


def _one_way_minutes(
    origin: tuple[float, float],
    destination: tuple[float, float],
    mode: str,
    market_config: dict[str, Any],
) -> tuple[float, str, float]:
    """Return (minutes, confidence, straight-line km) for one leg."""
    distance_km = haversine_km(origin, destination)
    profile = _ORS_PROFILES.get(mode)
    if profile and get_settings().ors_api_key:
        try:
            return _request_route_minutes(origin, destination, profile), "exact_api", distance_km
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning("Routing API failed, using distance estimate: %s", type(exc).__name__)

    minutes = distance_km / _speed_for(mode, market_config) * 60.0
    return minutes, "estimated_distance", distance_km


# ------------------------------------------------------------- commute maths


def _non_negative(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    if value < 0:
        raise ValueError(f"{name} cannot be negative.")
    return float(value)


def calculate_commute_metrics(
    listing_coords: dict[str, Any] | None,
    user_points: list[dict[str, Any]],
    market_config: dict[str, Any],
) -> dict[str, Any]:
    """Monthly commute time and transport cost for one flat (Function 15).

    Formulas (spec T4.1):
      H_commute = sum(minutes_one_way * 2 * trips_per_week * 4.33 / 60)
      transit   = min(sum(trips_per_week * 2 * 4.33 * ticket_cost), monthly_pass_cost)

    The monthly-pass cap applies only to transit trips. Walking costs nothing.
    Car and bike trips add their per-trip cost without a cap.
    avg_one_way_minutes is weighted by trips per week, so a daily commute
    matters more than a weekly one.
    """
    if not isinstance(user_points, list):
        raise ValueError("user_points must be a list.")
    if not isinstance(market_config, dict):
        raise ValueError("market_config must be a dict.")

    origin = _coords_of(listing_coords)

    if not user_points:
        return {
            "avg_one_way_minutes": None,
            "monthly_commute_hours": 0.0,
            "monthly_transport_cost": 0.0,
            "route_confidence": "no_destinations",
            "per_point_breakdown": [],
            "unknown_points": [],
        }

    if origin is None:
        # Unknown address: never invent minutes (spec T4.1, step 4).
        return {
            "avg_one_way_minutes": None,
            "monthly_commute_hours": None,
            "monthly_transport_cost": None,
            "route_confidence": "unknown",
            "per_point_breakdown": [
                {
                    "label": str(point.get("label") or f"Place {index + 1}"),
                    "status": "listing_location_unknown",
                }
                for index, point in enumerate(user_points)
            ],
            "unknown_points": [],
        }

    default_ticket = float(market_config.get("public_transit_ticket_cost") or 0.0)
    pass_cost = market_config.get("monthly_pass_cost")

    breakdown: list[dict[str, Any]] = []
    unknown_points: list[str] = []
    confidences: set[str] = set()
    total_hours = 0.0
    transit_cost = 0.0
    other_cost = 0.0
    weighted_minutes = 0.0
    total_trips = 0.0

    for index, point in enumerate(user_points):
        if not isinstance(point, dict):
            raise ValueError(f"user_points[{index}] must be an object.")
        label = str(point.get("label") or f"Place {index + 1}")
        mode = str(point.get("transport_mode") or "transit").lower()
        if mode not in TRANSPORT_MODES:
            raise ValueError(
                f"user_points[{index}].transport_mode must be one of "
                f"{', '.join(sorted(TRANSPORT_MODES))}."
            )
        trips = _non_negative(point.get("trips_per_week", 0), f"user_points[{index}].trips_per_week")

        ticket_raw = point.get("ticket_cost")
        if ticket_raw is None:
            ticket = default_ticket if mode == "transit" else 0.0
        else:
            ticket = _non_negative(ticket_raw, f"user_points[{index}].ticket_cost")
        if mode == "walk":
            ticket = 0.0

        destination = _coords_of(point)
        if destination is None:
            unknown_points.append(label)
            breakdown.append({"label": label, "transport_mode": mode, "status": "location_unknown"})
            continue

        minutes, confidence, distance_km = _one_way_minutes(origin, destination, mode, market_config)
        confidences.add(confidence)

        trips_per_month = trips * 2 * WEEKS_PER_MONTH
        hours = minutes * 2 * trips * WEEKS_PER_MONTH / 60.0
        cost = trips_per_month * ticket
        total_hours += hours
        if mode == "transit":
            transit_cost += cost
        else:
            other_cost += cost
        weighted_minutes += minutes * trips
        total_trips += trips

        breakdown.append(
            {
                "label": label,
                "transport_mode": mode,
                "trips_per_week": trips,
                "distance_km": round(distance_km, 2),
                "one_way_minutes": round(minutes, 1),
                "monthly_hours": round(hours, 2),
                "monthly_cost": round(cost, 2),
                "route_confidence": confidence,
                "status": "ok",
            }
        )

    if not confidences:
        # Places exist but none could be located.
        return {
            "avg_one_way_minutes": None,
            "monthly_commute_hours": None,
            "monthly_transport_cost": None,
            "route_confidence": "unknown",
            "per_point_breakdown": breakdown,
            "unknown_points": unknown_points,
        }

    pass_capped = False
    if isinstance(pass_cost, (int, float)) and not isinstance(pass_cost, bool) and pass_cost > 0:
        if transit_cost > pass_cost:
            transit_cost = float(pass_cost)
            pass_capped = True

    if total_trips > 0:
        avg_minutes = weighted_minutes / total_trips
    else:
        located = [item["one_way_minutes"] for item in breakdown if item.get("status") == "ok"]
        avg_minutes = sum(located) / len(located)

    return {
        "avg_one_way_minutes": round(avg_minutes, 1),
        "monthly_commute_hours": round(total_hours, 2),
        "monthly_transport_cost": round(transit_cost + other_cost, 2),
        "route_confidence": "exact_api" if confidences == {"exact_api"} else "estimated_distance",
        "per_point_breakdown": breakdown,
        "unknown_points": unknown_points,
        "monthly_pass_applied": pass_capped,
    }
