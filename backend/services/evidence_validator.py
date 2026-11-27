"""Независимый Evidence Validator (T2.3).

Главный принцип: **No evidence, no fact**. Python, а не модель, решает,
подтверждена ли цитата исходным текстом. Всё, что не подтверждено, сбрасывается
в null/unknown и попадает в список предупреждений.
"""

from __future__ import annotations

import copy
import re
from typing import Any

_WHITESPACE_SEPARATOR = r"(?:\s|&nbsp;|&#160;|<[^>]*>)+"


def _not_found() -> dict[str, Any]:
    return {
        "verified": False,
        "start_idx": None,
        "end_idx": None,
        "match_type": "not_found",
    }


def _found(start_idx: int, end_idx: int, match_type: str) -> dict[str, Any]:
    return {
        "verified": True,
        "start_idx": start_idx,
        "end_idx": end_idx,
        "match_type": match_type,
    }


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Схлопывает пробелы и запоминает индекс каждого символа в оригинале."""
    chars: list[str] = []
    index_map: list[int] = []
    pending_space_idx: int | None = None

    for idx, char in enumerate(text):
        if char.isspace():
            if chars and pending_space_idx is None:
                pending_space_idx = idx
            continue
        if pending_space_idx is not None:
            chars.append(" ")
            index_map.append(pending_space_idx)
            pending_space_idx = None
        chars.append(char)
        index_map.append(idx)

    return "".join(chars), index_map


def verify_quote_in_text(raw_text: str, quote: str) -> dict[str, Any]:
    """Проверяет, что цитата действительно есть в исходном тексте.

    Возвращает verified, start_idx, end_idx (end — exclusive) и match_type:
    exact | normalized | not_found. Сначала ищет точное вхождение без учёта
    регистра, затем — с нормализацией пробелов/переносов, затем — с допуском
    HTML-тегов между словами (текст мог быть очищен перед отправкой в Qwen).
    """
    if not isinstance(raw_text, str) or not isinstance(quote, str):
        return _not_found()

    candidate = quote.strip()
    if not candidate:
        return _not_found()

    exact_match = re.search(re.escape(candidate), raw_text, re.IGNORECASE)
    if exact_match:
        return _found(exact_match.start(), exact_match.end(), "exact")

    normalized_text, index_map = _normalize_with_map(raw_text)
    normalized_quote = " ".join(candidate.split())
    if normalized_quote and normalized_text:
        normalized_match = re.search(
            re.escape(normalized_quote), normalized_text, re.IGNORECASE
        )
        if normalized_match:
            start = index_map[normalized_match.start()]
            end = index_map[normalized_match.end() - 1] + 1
            return _found(start, end, "normalized")

    # Последний шанс: между словами цитаты могли остаться HTML-теги.
    tokens = candidate.split()
    if tokens:
        pattern = _WHITESPACE_SEPARATOR.join(re.escape(token) for token in tokens)
        tag_match = re.search(pattern, raw_text, re.IGNORECASE)
        if tag_match:
            return _found(tag_match.start(), tag_match.end(), "normalized")

    return _not_found()


def _warning(field: str, reason: str, quote: str | None = None) -> dict[str, Any]:
    return {
        "code": "unverified_ai_claim_dropped",
        "field": field,
        "reason": reason,
        "quote": quote,
    }


def _is_verified(result: dict[str, Any] | None) -> bool:
    return bool(result and result.get("verified"))


def _apply_verification(
    block: dict[str, Any],
    result: dict[str, Any] | None,
    *,
    prefix: str = "quote",
) -> None:
    block[f"{prefix}_verified"] = _is_verified(result)
    block[f"{prefix}_start_idx"] = result["start_idx"] if _is_verified(result) else None
    block[f"{prefix}_end_idx"] = result["end_idx"] if _is_verified(result) else None
    block[f"{prefix}_match_type"] = (
        result["match_type"] if result is not None else "not_found"
    )


def sanitize_and_validate_extraction(
    raw_text: str,
    qwen_json: dict[str, Any],
) -> dict[str, Any]:
    """Проверяет каждую цитату и обнуляет недоказанные утверждения модели.

    Вход должен быть уже провалидирован по JSON Schema в call_qwen_api(), но
    функция защищается от отсутствующих блоков и мусорных типов, чтобы один
    странный ответ не ронял весь пайплайн.
    """
    if not isinstance(qwen_json, dict):
        raise ValueError("qwen_json должен быть JSON-объектом")

    source = copy.deepcopy(qwen_json)
    warnings: list[dict[str, Any]] = []
    match_counts = {"exact": 0, "normalized": 0, "not_found": 0}
    checked_quotes = 0
    verified_quotes = 0

    def check(quote: Any, _field: str) -> dict[str, Any] | None:
        nonlocal checked_quotes, verified_quotes
        if not isinstance(quote, str) or not quote.strip():
            return None
        result = verify_quote_in_text(raw_text, quote)
        checked_quotes += 1
        match_counts[result["match_type"]] += 1
        if result["verified"]:
            verified_quotes += 1
        return result

    def simple_field(
        name: str,
        defaults: dict[str, Any],
        *,
        normalize_currency: bool = False,
    ) -> dict[str, Any]:
        block = source.get(name)
        if not isinstance(block, dict):
            block = {}
            source[name] = block

        evidence = block.get("evidence")
        result = check(evidence, name)
        had_claim = any(block.get(key) != value for key, value in defaults.items())

        _apply_verification(block, result)

        if not _is_verified(result):
            for key, value in defaults.items():
                block[key] = value
            if had_claim:
                warnings.append(
                    _warning(
                        name,
                        "missing_evidence" if result is None else "quote_not_found",
                        evidence if isinstance(evidence, str) else None,
                    )
                )
        elif normalize_currency and isinstance(block.get("currency"), str):
            block["currency"] = block["currency"].strip().upper() or None

        return block

    simple_field(
        "rent",
        {
            "amount": None,
            "currency": None,
            "period": None,
            "status": "unknown",
        },
        normalize_currency=True,
    )
    simple_field(
        "deposit",
        {
            "amount": None,
            "multiplier_months": None,
            "type": "unknown",
            "status": "unknown",
        },
    )
    simple_field(
        "utilities",
        {
            "status": "unknown",
            "amount": None,
        },
    )
    simple_field(
        "agency_fee",
        {
            "status": "unknown",
            "amount": None,
            "percent_of_rent": None,
        },
    )
    simple_field(
        "advance_payment",
        {
            "months_required": None,
            "amount": None,
            "status": "unknown",
        },
    )
    simple_field(
        "contract_terms",
        {
            "min_term_months": None,
            "formal_contract": "unclear",
            "payment_method": "unknown",
        },
    )

    # --- realtor_signals: основная цитата + отдельная проверка каждой фразы ---
    realtor = source.get("realtor_signals")
    if not isinstance(realtor, dict):
        realtor = {}
        source["realtor_signals"] = realtor

    realtor_result = check(realtor.get("evidence"), "realtor_signals")
    _apply_verification(realtor, realtor_result)
    if not _is_verified(realtor_result):
        if realtor.get("listed_by") not in (None, "unclear"):
            warnings.append(
                _warning(
                    "realtor_signals",
                    "missing_evidence" if realtor_result is None else "quote_not_found",
                    realtor.get("evidence") if isinstance(realtor.get("evidence"), str) else None,
                )
            )
        realtor["listed_by"] = "unclear"

    raw_phrases = realtor.get("hidden_agent_phrases")
    if not isinstance(raw_phrases, list):
        raw_phrases = []
    verified_phrases: list[str] = []
    phrase_details: list[dict[str, Any]] = []
    for idx, phrase in enumerate(raw_phrases):
        phrase_result = check(phrase, f"realtor_signals.hidden_agent_phrases[{idx}]")
        if _is_verified(phrase_result):
            verified_phrases.append(phrase.strip())
            phrase_details.append({"phrase": phrase.strip(), **phrase_result})
        elif isinstance(phrase, str) and phrase.strip():
            warnings.append(
                _warning(
                    f"realtor_signals.hidden_agent_phrases[{idx}]",
                    "phrase_not_found",
                    phrase.strip(),
                )
            )
    realtor["hidden_agent_phrases"] = verified_phrases
    realtor["verified_phrases"] = phrase_details

    # --- amenities: проверяем каждый фрагмент evidence_list ---
    amenities = source.get("amenities")
    if not isinstance(amenities, dict):
        amenities = {}
        source["amenities"] = amenities

    raw_evidence_list = amenities.get("evidence_list")
    if not isinstance(raw_evidence_list, list):
        raw_evidence_list = []
    verified_evidence: list[dict[str, Any]] = []
    for idx, quote in enumerate(raw_evidence_list):
        evidence_result = check(quote, f"amenities.evidence_list[{idx}]")
        if _is_verified(evidence_result):
            verified_evidence.append({"quote": quote.strip(), **evidence_result})
        elif isinstance(quote, str) and quote.strip():
            warnings.append(
                _warning(
                    f"amenities.evidence_list[{idx}]",
                    "quote_not_found",
                    quote.strip(),
                )
            )

    had_amenity_claim = (
        amenities.get("area_sqm") is not None
        or amenities.get("noise_info") is not None
        or amenities.get("pets_allowed") is not None
        or bool(raw_evidence_list)
    )
    amenities["evidence_list"] = [item["quote"] for item in verified_evidence]
    amenities["verified_evidence"] = verified_evidence
    if verified_evidence:
        first = verified_evidence[0]
        amenities["quote_verified"] = True
        amenities["quote_start_idx"] = first["start_idx"]
        amenities["quote_end_idx"] = first["end_idx"]
        amenities["quote_match_type"] = first["match_type"]
    else:
        amenities["quote_verified"] = False
        amenities["quote_start_idx"] = None
        amenities["quote_end_idx"] = None
        amenities["quote_match_type"] = "not_found"
        amenities["area_sqm"] = None
        amenities["noise_info"] = None
        amenities["pets_allowed"] = None
        if had_amenity_claim:
            warnings.append(
                _warning(
                    "amenities",
                    "missing_or_unverified_evidence",
                    None,
                )
            )

    # --- contradictions: обе цитаты обязаны существовать ---
    raw_contradictions = source.get("contradictions")
    if not isinstance(raw_contradictions, list):
        raw_contradictions = []
    contradictions: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_contradictions):
        if not isinstance(item, dict):
            continue
        quote_a = item.get("quote_a")
        quote_b = item.get("quote_b")
        result_a = check(quote_a, f"contradictions[{idx}].quote_a")
        result_b = check(quote_b, f"contradictions[{idx}].quote_b")
        if _is_verified(result_a) and _is_verified(result_b):
            enriched = dict(item)
            _apply_verification(enriched, result_a, prefix="quote_a")
            _apply_verification(enriched, result_b, prefix="quote_b")
            contradictions.append(enriched)
        else:
            warnings.append(
                _warning(
                    f"contradictions[{idx}]",
                    "contradiction_dropped",
                    quote_a if isinstance(quote_a, str) else None,
                )
            )
    source["contradictions"] = contradictions

    # --- raw_risks: без цитаты риск не существует ---
    raw_risks = source.get("raw_risks")
    if not isinstance(raw_risks, list):
        raw_risks = []
    risks: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_risks):
        if not isinstance(item, dict):
            continue
        risk_result = check(item.get("evidence"), f"raw_risks[{idx}]")
        if _is_verified(risk_result):
            enriched = dict(item)
            _apply_verification(enriched, risk_result)
            risks.append(enriched)
        else:
            warnings.append(
                _warning(
                    f"raw_risks[{idx}]",
                    "risk_dropped",
                    item.get("evidence") if isinstance(item.get("evidence"), str) else None,
                )
            )
    source["raw_risks"] = risks

    source["warnings"] = warnings
    source["evidence_summary"] = {
        "checked_quotes": checked_quotes,
        "verified_quotes": verified_quotes,
        "dropped_claims": len(warnings),
        "match_types": match_counts,
    }
    return source
