from __future__ import annotations

import json

import pytest

from backend.config import load_market_config

REQUIRED_KEYS = (
    "currency",
    "default_deposit_months",
    "typical_agency_fee_pct",
    "public_transit_ticket_cost",
    "monthly_pass_cost",
    "supported_languages",
)


def test_load_valid_market_config():
    config = load_market_config("tbilisi_ge")

    assert config["market_id"] == "tbilisi_ge"
    assert config["currency"] == "GEL"
    assert config["default_deposit_months"] == 1
    assert "ru" in config["supported_languages"]
    for key in REQUIRED_KEYS:
        assert key in config


def test_missing_market_raises_value_error():
    with pytest.raises(ValueError, match="не найден"):
        load_market_config("warsaw_pl")


@pytest.mark.parametrize(
    "market_id",
    ["", "../tbilisi_ge", "Tbilisi_ge", "tbilisi-ge", "a", "tbilisi_ge/../../etc"],
)
def test_invalid_market_id_is_rejected(market_id: str):
    with pytest.raises(ValueError, match="Некорректный market_id"):
        load_market_config(market_id)


def test_broken_json_raises_value_error(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.config.MARKETS_DIR", tmp_path)
    (tmp_path / "broken.json").write_text("{oops", encoding="utf-8")

    with pytest.raises(ValueError, match="некорректный JSON"):
        load_market_config("broken")


def test_missing_required_key_raises_value_error(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.config.MARKETS_DIR", tmp_path)
    data = {
        "market_id": "partial",
        "currency": "GEL",
        "default_deposit_months": 1,
        "typical_agency_fee_pct": 50,
        "public_transit_ticket_cost": 1,
        "monthly_pass_cost": 40,
    }
    (tmp_path / "partial.json").write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="supported_languages"):
        load_market_config("partial")


def test_declared_market_id_must_match(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.config.MARKETS_DIR", tmp_path)
    data = {
        "market_id": "another_city",
        "currency": "GEL",
        "default_deposit_months": 1,
        "typical_agency_fee_pct": 50,
        "public_transit_ticket_cost": 1,
        "monthly_pass_cost": 40,
        "supported_languages": ["ru"],
    }
    (tmp_path / "copy_paste.json").write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="другой market_id"):
        load_market_config("copy_paste")


def test_cache_returns_independent_copy():
    first = load_market_config("tbilisi_ge")
    first["currency"] = "XXX"
    first["supported_languages"].append("xx")

    second = load_market_config("tbilisi_ge")
    assert second["currency"] == "GEL"
    assert "xx" not in second["supported_languages"]
