"""Scoring for the Stage 8 evaluation (A1.2, A3.1).

Shared by run_accuracy_eval.py, run_model_benchmark.py and the R2/R3 tests.
Also holds the "oracle": a stand-in model that answers exactly from the gold
labels. Running the harness with it must give 100 %; if not, the bug is in the
measurement code, not in the model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.services.evidence_validator import verify_quote_in_text

DATASET = Path(__file__).resolve().parent / "dataset_100_labeled.jsonl"

# Paths scored against gold. "financial" feeds the >= 95 % target.
FINANCIAL_PATHS = (
    "rent.amount",
    "rent.currency",
    "rent.period",
    "rent.status",
    "deposit.type",
    "deposit.amount",
    "deposit.multiplier_months",
    "utilities.status",
    "utilities.amount",
    "agency_fee.status",
    "agency_fee.percent_of_rent",
    "agency_fee.amount",
)
CONTRACT_PATHS = (
    "contract_terms.formal_contract",
    "contract_terms.payment_method",
    "contract_terms.min_term_months",
    "advance_payment.months_required",
)
UNKNOWN_WORDS = {"unknown", "unclear"}

TARGETS = {
    "financial_accuracy": 0.95,
    "quote_accuracy": 0.98,
    "unknown_handling": 0.95,
    "json_validity": 1.00,
}


def load_dataset(path: str | Path = DATASET) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def stratified_sample(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Deterministic sample that keeps every category represented."""
    if limit >= len(rows):
        return list(rows)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cat.setdefault(row["category"], []).append(row)
    picked: list[dict[str, Any]] = []
    while len(picked) < limit:
        for items in by_cat.values():
            if items and len(picked) < limit:
                picked.append(items.pop(0))
    return sorted(picked, key=lambda r: r["id"])


# --------------------------------------------------------------- comparing


def _get(data: dict[str, Any], path: str) -> Any:
    block, key = path.split(".")
    value = (data.get(block) or {}).get(key)
    return value


def _gold_value(gold: dict[str, Any], path: str) -> Any:
    block, key = path.split(".")
    value = (gold.get(block) or {}).get(key)
    # For a fee stated as a percent, any amount the model works out is fine.
    if path == "agency_fee.amount" and gold["agency_fee"].get("percent_of_rent") is not None:
        return "__any__"
    # "No fee" may be written as amount 0 or left empty.
    if path == "agency_fee.amount" and gold["agency_fee"].get("status") == "none":
        return [None, 0]
    if path == "agency_fee.percent_of_rent" and gold["agency_fee"].get("status") == "none":
        return [None, 0]
    return value


def _same(pred: Any, gold: Any) -> bool:
    if gold == "__any__":
        return True
    if isinstance(gold, list):
        return any(_same(pred, option) for option in gold)
    if gold is None:
        return pred is None
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        return isinstance(pred, (int, float)) and not isinstance(pred, bool) and abs(float(pred) - float(gold)) < 0.01
    if isinstance(gold, str) and isinstance(pred, str):
        return pred.strip().lower() == gold.strip().lower()
    return pred == gold


def _is_unknown_gold(gold: Any) -> bool:
    """A field the listing does not state at all (only 'not known' is right)."""
    options = gold if isinstance(gold, list) else [gold]
    return all(option is None or option in UNKNOWN_WORDS for option in options) and gold != "__any__"


def _is_concrete(pred: Any) -> bool:
    return pred is not None and pred not in UNKNOWN_WORDS and pred != "none"


def raw_quotes(raw: dict[str, Any]) -> list[str]:
    """Every quote the model returned (before the Evidence Validator)."""
    quotes: list[str] = []
    for block in ("rent", "deposit", "utilities", "agency_fee", "advance_payment", "contract_terms", "realtor_signals"):
        value = (raw.get(block) or {}).get("evidence")
        if isinstance(value, str) and value.strip():
            quotes.append(value)
    quotes += [q for q in (raw.get("realtor_signals") or {}).get("hidden_agent_phrases") or [] if isinstance(q, str) and q.strip()]
    quotes += [q for q in (raw.get("amenities") or {}).get("evidence_list") or [] if isinstance(q, str) and q.strip()]
    for item in raw.get("contradictions") or []:
        quotes += [item.get(k) for k in ("quote_a", "quote_b") if isinstance(item.get(k), str) and item.get(k).strip()]
    for item in raw.get("raw_risks") or []:
        if isinstance(item.get("evidence"), str) and item["evidence"].strip():
            quotes.append(item["evidence"])
    return quotes


def score_listing(
    row: dict[str, Any],
    raw: dict[str, Any] | None,
    extraction: dict[str, Any] | None,
    nuances: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score one listing. raw=None means the response was not valid JSON/schema."""
    gold = row["gold"]
    result: dict[str, Any] = {
        "id": row["id"],
        "category": row["category"],
        "json_valid": raw is not None,
        "fields": {},
    }
    if raw is None or extraction is None:
        return result

    skip = set(gold.get("skip") or [])
    fin_ok = fin_total = con_ok = con_total = unk_ok = unk_total = halluc = 0
    for path in FINANCIAL_PATHS + CONTRACT_PATHS:
        if path in skip:
            continue
        expected = _gold_value(gold, path)
        predicted = _get(extraction, path)
        ok = _same(predicted, expected)
        result["fields"][path] = {"ok": ok, "pred": predicted, "gold": expected}
        if path in FINANCIAL_PATHS:
            fin_total += 1
            fin_ok += ok
        else:
            con_total += 1
            con_ok += ok
        if _is_unknown_gold(expected):
            unk_total += 1
            unk_ok += ok
            if _is_concrete(predicted):
                halluc += 1

    quotes = raw_quotes(raw)
    verified = sum(1 for q in quotes if verify_quote_in_text(row["text"], q)["verified"])

    expected_conflicts = set(gold.get("contradiction_fields") or [])
    found_conflicts = {str(c.get("field")) for c in extraction.get("contradictions") or []}
    if (extraction.get("rent") or {}).get("status") == "conflict":
        found_conflicts.add("rent")
    conflict_hit = bool(expected_conflicts & found_conflicts) if expected_conflicts else None
    conflict_false = bool(found_conflicts) and not expected_conflicts

    result.update(
        {
            "financial": (fin_ok, fin_total),
            "contract": (con_ok, con_total),
            "unknown": (unk_ok, unk_total),
            "hallucinated_fields": halluc,
            "quotes": (verified, len(quotes)),
            "dropped_claims": len(extraction.get("warnings") or []),
            "conflict_hit": conflict_hit,
            "conflict_false_positive": conflict_false,
        }
    )
    if nuances is not None:
        expected = set(gold.get("expected_nuances") or [])
        found = {n.get("kb_doc_id") for n in nuances}
        status = {n.get("kb_doc_id"): n.get("status") for n in nuances}
        extra = found - expected
        result["rag"] = {
            "expected": sorted(expected),
            "found": sorted(found),
            "hits": len(expected & found),
            "missed": sorted(expected - found),
            # "needs_clarification" = advice to check something (e.g. meter
            # readings when utilities are separate), not a confirmed risk.
            "extra": sorted(d for d in extra if status.get(d) != "needs_clarification"),
            "advisory": sorted(d for d in extra if status.get(d) == "needs_clarification"),
        }
    return result


def _ratio(pairs: list[tuple[int, int]]) -> float | None:
    ok = sum(p[0] for p in pairs)
    total = sum(p[1] for p in pairs)
    return None if total == 0 else ok / total


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in results if r["json_valid"]]
    scored = [r for r in valid if "financial" in r]
    unk_total = sum(r["unknown"][1] for r in scored)
    summary: dict[str, Any] = {
        "listings": len(results),
        "json_validity": (len(valid) / len(results)) if results else None,
        "financial_accuracy": _ratio([r["financial"] for r in scored]),
        "contract_accuracy": _ratio([r["contract"] for r in scored]),
        "unknown_handling": _ratio([r["unknown"] for r in scored]),
        "hallucination_rate": (sum(r["hallucinated_fields"] for r in scored) / unk_total) if unk_total else None,
        "quote_accuracy": _ratio([r["quotes"] for r in scored]),
        "dropped_claims": sum(r["dropped_claims"] for r in scored),
    }
    conflicts = [r["conflict_hit"] for r in scored if r["conflict_hit"] is not None]
    summary["contradiction_recall"] = (sum(conflicts) / len(conflicts)) if conflicts else None
    no_conflict = [r for r in scored if r["conflict_hit"] is None]
    summary["contradiction_false_positive_rate"] = (
        sum(r["conflict_false_positive"] for r in no_conflict) / len(no_conflict) if no_conflict else None
    )
    rag = [r["rag"] for r in scored if "rag" in r]
    if rag:
        expected = sum(len(item["expected"]) for item in rag)
        summary["rag_recall"] = (sum(item["hits"] for item in rag) / expected) if expected else None
        clean = [r for r in scored if r["category"] == "clean" and "rag" in r]
        summary["rag_false_positives_on_clean"] = sum(len(r["rag"]["extra"]) for r in clean)
        summary["rag_unexpected_confirmed"] = sum(len(item["extra"]) for item in rag)
        summary["rag_advisory_notes"] = sum(len(item["advisory"]) for item in rag)
    by_category: dict[str, Any] = {}
    for category in sorted({r["category"] for r in results}):
        items = [r for r in scored if r["category"] == category]
        by_category[category] = {
            "listings": sum(1 for r in results if r["category"] == category),
            "financial_accuracy": _ratio([r["financial"] for r in items]),
            "unknown_handling": _ratio([r["unknown"] for r in items]),
            "quote_accuracy": _ratio([r["quotes"] for r in items]),
        }
    summary["by_category"] = by_category
    summary["targets"] = {
        name: {"target": target, "value": summary.get(name), "passed": summary.get(name) is not None and summary[name] >= target}
        for name, target in TARGETS.items()
    }
    return summary


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


# ------------------------------------------------------------------ oracle


def _first(value: Any) -> Any:
    if isinstance(value, list):
        concrete = [v for v in value if v is not None]
        return concrete[0] if concrete else None
    return value


def oracle_response(row: dict[str, Any]) -> dict[str, Any]:
    """A perfect, schema-valid model answer built from the gold labels."""
    gold = row["gold"]
    ev = gold.get("evidence", {})

    def pick(block: str, key: str, default: Any = None) -> Any:
        value = _first((gold.get(block) or {}).get(key, default))
        return default if value is None and default is not None else value

    rent_status = pick("rent", "status", "unknown")
    if rent_status == "conflict":
        rent_status = "unknown"
    response = {
        "rent": {
            "amount": pick("rent", "amount") if rent_status == "confirmed" else None,
            "currency": pick("rent", "currency") if rent_status == "confirmed" else None,
            "period": pick("rent", "period") if rent_status == "confirmed" else None,
            "status": rent_status,
            "evidence": ev.get("rent") if rent_status == "confirmed" else None,
        },
        "deposit": {
            "amount": pick("deposit", "amount"),
            "multiplier_months": pick("deposit", "multiplier_months"),
            "type": pick("deposit", "type", "unknown"),
            "status": "confirmed" if ev.get("deposit") else "unknown",
            "evidence": ev.get("deposit"),
        },
        "utilities": {
            "status": pick("utilities", "status", "unknown"),
            "amount": pick("utilities", "amount"),
            "evidence": ev.get("utilities"),
        },
        "agency_fee": {
            "status": (gold["agency_fee"]["status"][0] if isinstance(gold["agency_fee"]["status"], list) else gold["agency_fee"]["status"]),
            "amount": pick("agency_fee", "amount"),
            "percent_of_rent": pick("agency_fee", "percent_of_rent"),
            "evidence": ev.get("agency_fee"),
        },
        "advance_payment": {
            "months_required": pick("advance_payment", "months_required"),
            "amount": None,
            "status": "confirmed" if pick("advance_payment", "months_required") is not None and ev.get("trap") else "unknown",
            "evidence": ev.get("trap") if pick("advance_payment", "months_required") is not None and ev.get("trap") else None,
        },
        "contract_terms": {
            "min_term_months": pick("contract_terms", "min_term_months"),
            "formal_contract": pick("contract_terms", "formal_contract", "unclear"),
            "payment_method": pick("contract_terms", "payment_method", "unknown"),
            "evidence": ev.get("contract_terms"),
        },
        "realtor_signals": {
            "listed_by": (gold.get("realtor_signals") or {}).get("listed_by", "unclear"),
            "hidden_agent_phrases": list((gold.get("realtor_signals") or {}).get("hidden_agent_phrases", [])),
            "evidence": ev.get("realtor_signals"),
        },
        "amenities": {"area_sqm": None, "noise_info": None, "pets_allowed": None, "evidence_list": []},
        "contradictions": [],
        "raw_risks": [],
    }
    # Values without a quote cannot survive the Evidence Validator: leave them out.
    if not ev.get("deposit"):
        response["deposit"].update({"amount": None, "multiplier_months": None, "type": "unknown"})
    if response["deposit"]["type"] == "last_month_payment":
        response["advance_payment"].update({"months_required": None, "status": "unknown", "evidence": None})
    if not ev.get("utilities"):
        response["utilities"].update({"status": "unknown", "amount": None})
    if not ev.get("agency_fee"):
        response["agency_fee"].update({"status": "unknown", "amount": None, "percent_of_rent": None})
    if not ev.get("contract_terms"):
        response["contract_terms"].update({"min_term_months": None, "formal_contract": "unclear", "payment_method": "unknown"})
    for field in gold.get("contradiction_fields") or []:
        response["contradictions"].append(
            {"field": field, "quote_a": ev["contradiction_a"], "quote_b": ev["contradiction_b"],
             "explanation": "The listing says two different things."}
        )
    return response
