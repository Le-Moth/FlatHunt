from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APITimeoutError, InternalServerError

from backend.services import qwen_extractor
from backend.services.qwen_extractor import (
    AIInvalidJSONError,
    AIInvalidSchemaError,
    AIServiceUnavailableError,
    build_extraction_prompt,
    call_qwen_api,
)
from conftest import make_valid_extraction

MARKET_CONFIG = {
    "market_id": "tbilisi_ge",
    "city": "Тбилиси",
    "currency": "GEL",
    "default_deposit_months": 1,
    "typical_agency_fee_pct": 50,
    "public_transit_ticket_cost": 1.0,
    "monthly_pass_cost": 30,
    "supported_languages": ["ru", "en", "ka"],
}


@pytest.fixture(autouse=True)
def _fake_api_key(monkeypatch):
    monkeypatch.setenv("QWEN_API_KEY", "test-key")
    monkeypatch.setenv("QWEN_MODEL", "qwen/qwen3.8-27b")
    qwen_extractor.get_settings.cache_clear()


def _completion(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def test_build_extraction_prompt_has_system_and_user_messages():
    messages = build_extraction_prompt("Квартира 1200 GEL в месяц", MARKET_CONFIG)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_system_prompt_contains_all_hard_rules():
    system = build_extraction_prompt("Квартира 1200 GEL", MARKET_CONFIG)[0]["content"]

    for phrase in (
        "Evidence-first",
        "No evidence, no fact",
        "Unknown != 0",
        "status=\"conflict\"",
        "Никаких юридических вердиктов",
        "без договора",
        "только наличные",
        "комиссия агента",
        "показы по предоплате",
    ):
        assert phrase in system


def test_user_prompt_contains_market_and_listing():
    messages = build_extraction_prompt("Уникальный текст объявления", MARKET_CONFIG)
    user = messages[1]["content"]

    assert "tbilisi_ge" in user
    assert "GEL" in user
    assert "50% от месячной аренды" in user
    assert "Уникальный текст объявления" in user
    assert "<<<LISTING_START>>>" in user
    assert "JSON Schema" in user


@pytest.mark.parametrize("text", ["", "   ", None])
def test_build_extraction_prompt_rejects_empty_text(text):
    with pytest.raises(ValueError):
        build_extraction_prompt(text, MARKET_CONFIG)


def test_build_extraction_prompt_rejects_non_dict_config():
    with pytest.raises(ValueError):
        build_extraction_prompt("Квартира", [])  # type: ignore[arg-type]


def test_call_qwen_api_uses_temperature_zero_and_json_mode(monkeypatch):
    captured: dict = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _completion(json.dumps(make_valid_extraction(), ensure_ascii=False))

    class FakeClient:
        def __init__(self, **kwargs):
            captured["client"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(qwen_extractor, "OpenAI", FakeClient)

    result = call_qwen_api([{"role": "user", "content": "test"}])

    assert result["rent"]["amount"] == 1200
    assert captured["temperature"] == 0.0
    assert captured["response_format"] == {"type": "json_object"}
    assert captured["model"] == "qwen/qwen3.8-27b"
    assert captured["client"]["max_retries"] == 0


def test_call_qwen_api_strips_markdown_fence(monkeypatch):
    payload = "```json\n" + json.dumps(make_valid_extraction(), ensure_ascii=False) + "\n```"
    monkeypatch.setattr(
        qwen_extractor, "_request_completion", lambda *_args, **_kwargs: payload
    )

    assert call_qwen_api([{"role": "user", "content": "test"}])["rent"]["amount"] == 1200


def test_call_qwen_api_extracts_json_from_chatter(monkeypatch):
    payload = "Вот результат:\n" + json.dumps(make_valid_extraction(), ensure_ascii=False)
    monkeypatch.setattr(
        qwen_extractor, "_request_completion", lambda *_args, **_kwargs: payload
    )

    assert call_qwen_api([{"role": "user", "content": "test"}])["rent"]["amount"] == 1200


def test_call_qwen_api_rejects_invalid_json(monkeypatch):
    monkeypatch.setattr(
        qwen_extractor, "_request_completion", lambda *_args, **_kwargs: "не json"
    )

    with pytest.raises(AIInvalidJSONError):
        call_qwen_api([{"role": "user", "content": "test"}])


def test_call_qwen_api_rejects_schema_violation(monkeypatch):
    broken = make_valid_extraction()
    del broken["rent"]["evidence"]
    monkeypatch.setattr(
        qwen_extractor,
        "_request_completion",
        lambda *_args, **_kwargs: json.dumps(broken, ensure_ascii=False),
    )

    with pytest.raises(AIInvalidSchemaError) as exc_info:
        call_qwen_api([{"role": "user", "content": "test"}])

    assert exc_info.value.details["path"].startswith("rent")


def _http_error(status_code: int) -> InternalServerError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return InternalServerError("boom", response=response, body=None)


def test_call_qwen_api_retries_on_503_with_backoff(monkeypatch):
    attempts: list[int] = []
    sleeps: list[int] = []

    def fake_request(*_args, **_kwargs):
        attempts.append(1)
        raise _http_error(503)

    monkeypatch.setattr(qwen_extractor, "_request_completion", fake_request)
    monkeypatch.setattr(qwen_extractor.time, "sleep", sleeps.append)

    with pytest.raises(AIServiceUnavailableError) as exc_info:
        call_qwen_api([{"role": "user", "content": "test"}], max_retries=2)

    assert len(attempts) == 3
    assert sleeps == [1, 2]
    assert exc_info.value.retryable is True
    assert exc_info.value.details["attempts"] == 3


def test_call_qwen_api_recovers_after_timeout(monkeypatch):
    calls: list[int] = []

    def fake_request(*_args, **_kwargs):
        calls.append(1)
        if len(calls) == 1:
            request = httpx.Request("POST", "https://api.groq.com")
            raise APITimeoutError(request=request)
        return json.dumps(make_valid_extraction(), ensure_ascii=False)

    monkeypatch.setattr(qwen_extractor, "_request_completion", fake_request)
    monkeypatch.setattr(qwen_extractor.time, "sleep", lambda _seconds: None)

    result = call_qwen_api([{"role": "user", "content": "test"}], max_retries=2)

    assert result["rent"]["amount"] == 1200
    assert len(calls) == 2


def test_call_qwen_api_does_not_retry_auth_error(monkeypatch):
    calls: list[int] = []

    def fake_request(*_args, **_kwargs):
        calls.append(1)
        request = httpx.Request("POST", "https://api.groq.com")
        response = httpx.Response(401, request=request)
        raise qwen_extractor.APIStatusError("unauthorized", response=response, body=None)

    monkeypatch.setattr(qwen_extractor, "_request_completion", fake_request)

    with pytest.raises(AIServiceUnavailableError):
        call_qwen_api([{"role": "user", "content": "test"}], max_retries=3)

    assert len(calls) == 1


def test_call_qwen_api_requires_key(monkeypatch):
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    qwen_extractor.get_settings.cache_clear()

    with pytest.raises(AIServiceUnavailableError) as exc_info:
        call_qwen_api([{"role": "user", "content": "test"}])

    assert exc_info.value.details["env_var"] == "QWEN_API_KEY"


def test_call_qwen_api_rejects_empty_messages():
    with pytest.raises(ValueError):
        call_qwen_api([])


def test_call_qwen_api_rejects_non_positive_timeout():
    with pytest.raises(ValueError):
        call_qwen_api([{"role": "user", "content": "test"}], timeout_sec=0)
