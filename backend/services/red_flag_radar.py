"""Red Flag Radar: one deduplicated list of risks (Stage 5, T5.1).

Three sources feed it:
- python_rule    deterministic checks on verified fields and True Cost results;
- qwen           raw_risks from the extraction that survived the Evidence Validator;
- rag_mentality  confirmed nuances from the grounded RAG module.

Categories: Financial, Contract, Information, Lifestyle, Verification,
"Realtor & Mentality". Every flag keeps its evidence quote and offsets (when
there is one) so the UI can highlight it in the original text.
"""

from __future__ import annotations

import hashlib
from typing import Any

CATEGORIES = (
    "Financial",
    "Contract",
    "Information",
    "Lifestyle",
    "Verification",
    "Realtor & Mentality",
)

SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1}

HIGH_MOVE_IN_RATIO = 2.5
LONG_COMMUTE_MINUTES = 45

_UNKNOWN_LABELS = {
    "rent": ("Rent is not confirmed", "high"),
    "utilities": ("Utilities amount is not stated", "medium"),
    "deposit": ("Deposit amount or type is unclear", "medium"),
    "agency_fee": ("Agent fee is not stated", "medium"),
    "advance_rent": ("Advance payment is unclear", "low"),
    "transport": ("Commute cost unknown: flat address not stated", "low"),
}

# Keyword routing for Qwen raw_risks, checked in order.
_RISK_ROUTES = (
    (("scam", "prepay", "viewing", "fake", "verify", "photo", "bait"), "Verification"),
    (("agent", "realtor", "realtor", "broker", "commission", "mentality"), "Realtor & Mentality"),
    (("contract", "lease", "term", "exit", "evict", "registration"), "Contract"),
    (("deposit", "fee", "cost", "price", "payment", "cash", "utilit", "advance"), "Financial"),
    (("noise", "noisy", "pet", "smok", "repair", "light", "heating"), "Lifestyle"),
)


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _money(value: float, currency: str | None) -> str:
    text = f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"
    return f"{text} {currency}" if currency else text


def _normalize_quote(quote: Any) -> str:
    return " ".join(str(quote or "").lower().split())


def _evidence(block: dict[str, Any], key: str = "evidence", prefix: str = "quote") -> dict[str, Any]:
    if not isinstance(block, dict) or not block.get(f"{prefix}_verified", False):
        return {"evidence_quote": None, "evidence_start_idx": None, "evidence_end_idx": None}
    return {
        "evidence_quote": block.get(key),
        "evidence_start_idx": block.get(f"{prefix}_start_idx"),
        "evidence_end_idx": block.get(f"{prefix}_end_idx"),
    }


def _flag(
    *,
    source: str,
    category: str,
    title: str,
    severity: str,
    explanation: str,
    impact: str = "",
    questions: list[str] | None = None,
    evidence: dict[str, Any] | None = None,
    kb_doc_id: str | None = None,
    confidence: float = 1.0,
    status: str = "confirmed",
    rule_id: str | None = None,
) -> dict[str, Any]:
    evidence = evidence or {"evidence_quote": None, "evidence_start_idx": None, "evidence_end_idx": None}
    flag = {
        "source": source,
        "category": category,
        "title": title,
        "severity": severity,
        **evidence,
        "kb_doc_id": kb_doc_id,
        "explanation": explanation,
        "impact": impact,
        "questions_to_ask": list(questions or []),
        "confidence": round(float(confidence), 2),
        "status": status,
        "is_resolved": False,
        "rule_id": rule_id,
    }
    digest = hashlib.sha1(
        "|".join([source, category, title, _normalize_quote(flag["evidence_quote"])]).encode("utf-8")
    ).hexdigest()[:12]
    flag["id"] = f"flag_{digest}"
    return flag


def _route_risk(risk_type: str, explanation: str) -> str:
    text = f"{risk_type} {explanation}".lower()
    for keywords, category in _RISK_ROUTES:
        if any(word in text for word in keywords):
            return category
    return "Information"


def build_red_flag_radar(
    extracted_fields: dict[str, Any],
    cost_result: dict[str, Any] | None,
    rag_nuances: list[dict[str, Any]] | None,
    market_config: dict[str, Any] | None,
    *,
    commute_metrics: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build the deduplicated Red Flag Radar for one listing (Function 18)."""
    if not isinstance(extracted_fields, dict):
        raise ValueError("extracted_fields must be a dict.")
    cost = cost_result if isinstance(cost_result, dict) else {}
    nuances = [item for item in (rag_nuances or []) if isinstance(item, dict)]
    market = market_config if isinstance(market_config, dict) else {}
    commute = commute_metrics if isinstance(commute_metrics, dict) else {}
    currency = cost.get("currency") or market.get("currency")

    rag_doc_ids = {item.get("kb_doc_id") for item in nuances}
    flags: list[dict[str, Any]] = []

    rent = extracted_fields.get("rent") or {}
    utilities = extracted_fields.get("utilities") or {}
    agency = extracted_fields.get("agency_fee") or {}
    contract = extracted_fields.get("contract_terms") or {}
    amenities = extracted_fields.get("amenities") or {}
    monthly = cost.get("c_monthly") or {}
    move = cost.get("c_move") or {}
    rent_monthly = _num((monthly.get("breakdown") or {}).get("rent"))

    # ---------------------------------------------------------- Financial
    move_total = _num(move.get("total_cash_needed"))
    if rent_monthly and move_total is not None and move_total > HIGH_MOVE_IN_RATIO * rent_monthly:
        ratio = move_total / rent_monthly
        refundable = _num(move.get("refundable_deposit")) or 0.0
        flags.append(
            _flag(
                source="python_rule",
                category="Financial",
                title="High move-in cost",
                severity="high",
                explanation=(
                    f"You need {_money(move_total, currency)} to move in, "
                    f"{ratio:.1f}× the monthly rent."
                ),
                impact=(
                    f"Only {_money(refundable, currency)} of it is a refundable deposit; "
                    "the rest is rent paid early or fees you will not get back."
                ),
                questions=["Can part of the upfront payment be split over the first months?"],
                evidence=_evidence(rent),
                rule_id="high_move_in",
            )
        )

    if (
        utilities.get("status") in ("excluded", "partial", "unknown")
        and _num(utilities.get("amount")) is None
    ):
        flags.append(
            _flag(
                source="python_rule",
                category="Financial",
                title="Hidden monthly costs",
                severity="medium",
                explanation="Utilities are paid separately, but the listing gives no amount.",
                impact="Your real monthly cost is higher than the rent by an unknown amount.",
                questions=["What were the average utility bills last winter and last summer?"],
                evidence=_evidence(utilities),
                rule_id="hidden_utilities",
            )
        )

    agency_fee = _num(move.get("agency_fee"))
    if agency_fee and agency_fee > 0:
        severe = bool(rent_monthly) and agency_fee >= rent_monthly
        flags.append(
            _flag(
                source="python_rule",
                category="Financial",
                title="Non-refundable agent fee",
                severity="high" if severe else "medium",
                explanation=f"An agent fee of {_money(agency_fee, currency)} is due at move-in.",
                impact="This money does not come back when you move out.",
                questions=["Who does the agent represent, and is the fee negotiable?"],
                evidence=_evidence(agency),
                rule_id="agency_fee_known",
            )
        )

    # -------------------------------------------------------- Information
    for index, item in enumerate(extracted_fields.get("contradictions") or []):
        if not isinstance(item, dict):
            continue
        field = str(item.get("field") or "listing")
        flags.append(
            _flag(
                source="python_rule",
                category="Information",
                title=f"Contradiction about {field.replace('_', ' ')}",
                severity="high" if field in ("rent", "deposit") else "medium",
                explanation=(
                    f"“{item.get('quote_a')}” vs “{item.get('quote_b')}”. "
                    + str(item.get("explanation") or "")
                ).strip(),
                impact="One of these statements is wrong; the cost depends on which.",
                questions=[f"The listing says two different things about {field.replace('_', ' ')}. Which is correct?"],
                evidence={
                    "evidence_quote": item.get("quote_a"),
                    "evidence_start_idx": item.get("quote_a_start_idx"),
                    "evidence_end_idx": item.get("quote_a_end_idx"),
                },
                rule_id=f"contradiction_{index}",
            )
        )

    unknowns = list(dict.fromkeys(list(monthly.get("unknown_items") or []) + list(move.get("unknown_items") or [])))
    for item in unknowns:
        if item == "utilities" and any(f["rule_id"] == "hidden_utilities" for f in flags):
            continue  # already explained, with its quote, as "Hidden monthly costs"
        title, severity = _UNKNOWN_LABELS.get(item, (f"{item.replace('_', ' ').capitalize()} is unknown", "low"))
        flags.append(
            _flag(
                source="python_rule",
                category="Information",
                title=title,
                severity=severity,
                explanation="The listing does not say this, so it is left out of the totals rather than counted as 0.",
                impact="The true cost may be higher than shown.",
                questions=[f"Can you confirm the {item.replace('_', ' ')}?"],
                status="needs_clarification",
                rule_id=f"unknown_{item}",
            )
        )

    # ----------------------------------------------------------- Contract
    # Skip when RAG already confirmed "no contract": the two would contradict.
    if contract.get("formal_contract") == "unclear" and "NUANCE_NO_CONTRACT_01" not in rag_doc_ids:
        flags.append(
            _flag(
                source="python_rule",
                category="Contract",
                title="Lease terms not stated",
                severity="low",
                explanation="The listing does not say whether a written lease is signed.",
                questions=["Is there a written lease, and can I read it before paying anything?"],
                status="needs_clarification",
                rule_id="lease_unclear",
            )
        )
    min_term = _num(contract.get("min_term_months"))
    if min_term is not None and min_term >= 12:
        flags.append(
            _flag(
                source="python_rule",
                category="Contract",
                title=f"Long minimum term ({min_term:.0f} months)",
                severity="low",
                explanation="Leaving earlier may cost you the deposit or extra rent.",
                questions=["What happens if I need to leave before the minimum term ends?"],
                # No quote: contract_terms.evidence usually quotes the lease
                # itself ("No contract"), not the term, and would wrongly merge.
                rule_id="long_min_term",
            )
        )

    # ---------------------------------------------------------- Lifestyle
    minutes = _num(commute.get("avg_one_way_minutes"))
    if minutes is not None and minutes > LONG_COMMUTE_MINUTES:
        flags.append(
            _flag(
                source="python_rule",
                category="Lifestyle",
                title="Long commute",
                severity="medium",
                explanation=f"About {minutes:.0f} minutes each way to your places.",
                impact=f"That is {commute.get('monthly_commute_hours')} hours a month on the road.",
                rule_id="long_commute",
            )
        )
    if amenities.get("pets_allowed") is False:
        flags.append(
            _flag(
                source="python_rule",
                category="Lifestyle",
                title="No pets allowed",
                severity="low",
                explanation="The listing does not allow pets.",
                evidence=_evidence(amenities),
                rule_id="no_pets",
            )
        )

    # ------------------------------------------------------- Verification
    if commute.get("route_confidence") == "unknown":
        flags.append(
            _flag(
                source="python_rule",
                category="Verification",
                title="Exact address not given",
                severity="low",
                explanation="Without the address the commute cannot be checked, and the flat is harder to verify.",
                questions=["What is the exact address, and can I see the flat before paying?"],
                status="needs_clarification",
                rule_id="address_unknown",
            )
        )

    # --------------------------------------------------- Qwen raw_risks
    for risk in extracted_fields.get("raw_risks") or []:
        if not isinstance(risk, dict) or not risk.get("quote_verified", True):
            continue
        risk_type = str(risk.get("type") or "risk")
        explanation = str(risk.get("explanation") or "").strip()
        flags.append(
            _flag(
                source="qwen",
                category=_route_risk(risk_type, explanation),
                title=risk_type.replace("_", " ").capitalize(),
                severity=risk.get("severity") if risk.get("severity") in SEVERITY_RANK else "low",
                explanation=explanation,
                evidence=_evidence(risk),
                confidence=0.8,
            )
        )

    # -------------------------------------------------------- RAG nuances
    for item in nuances:
        flags.append(
            _flag(
                source="rag_mentality",
                category="Realtor & Mentality",
                title=str(item.get("title") or item.get("kb_doc_id") or "Local practice"),
                severity=item.get("severity") if item.get("severity") in SEVERITY_RANK else "medium",
                explanation=str(item.get("explanation") or ""),
                impact=str(item.get("impact") or ""),
                questions=list(item.get("questions_to_ask") or []),
                evidence={
                    "evidence_quote": item.get("evidence_quote"),
                    "evidence_start_idx": item.get("evidence_start_idx"),
                    "evidence_end_idx": item.get("evidence_end_idx"),
                },
                kb_doc_id=item.get("kb_doc_id"),
                confidence=_num(item.get("confidence")) or 0.5,
                status=item.get("status") or "confirmed",
            )
        )

    return _dedupe_and_sort(flags)


def _dedupe_and_sort(flags: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Dedupe by (category, evidence_quote); keep the most severe, richest flag.

    A Qwen risk and a RAG nuance often quote the same words ("No contract").
    When the quote matches across categories too, the RAG flag wins because it
    carries the knowledge-base context and questions.
    """
    source_rank = {"rag_mentality": 3, "python_rule": 2, "qwen": 1}

    def strength(flag: dict[str, Any]) -> tuple[int, int, int]:
        return (
            SEVERITY_RANK.get(flag["severity"], 0),
            source_rank.get(flag["source"], 0),
            len(flag["questions_to_ask"]),
        )

    kept: dict[tuple[str, str], dict[str, Any]] = {}
    for flag in flags:
        quote = _normalize_quote(flag["evidence_quote"])
        key = (flag["category"], quote or flag["title"].lower())
        current = kept.get(key)
        if current is None:
            kept[key] = flag
            continue
        # A RAG card always survives a merge (it carries kb_doc_id and the
        # questions, and is stored for later recomputes); it takes the higher
        # severity of the two.
        rag = next((f for f in (current, flag) if f["source"] == "rag_mentality"), None)
        if rag is not None:
            other = flag if rag is current else current
            if SEVERITY_RANK.get(other["severity"], 0) > SEVERITY_RANK.get(rag["severity"], 0):
                rag = {**rag, "severity": other["severity"]}
            kept[key] = rag
        elif strength(flag) > strength(current):
            kept[key] = flag

    # Cross-category: a Qwen risk quoting exactly what a RAG nuance quotes.
    rag_quotes = {
        _normalize_quote(flag["evidence_quote"])
        for flag in kept.values()
        if flag["source"] == "rag_mentality" and flag["evidence_quote"]
    }
    result = [
        flag
        for flag in kept.values()
        if not (flag["source"] == "qwen" and _normalize_quote(flag["evidence_quote"]) in rag_quotes)
    ]

    category_order = {name: index for index, name in enumerate(CATEGORIES)}
    result.sort(
        key=lambda flag: (
            -SEVERITY_RANK.get(flag["severity"], 0),
            category_order.get(flag["category"], 99),
            flag["title"],
            flag["id"],
        )
    )
    return result


def summarize_radar(flags: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts per category and the highest severity, for charts and badges."""
    by_category = {name: 0 for name in CATEGORIES}
    for flag in flags:
        by_category[flag["category"]] = by_category.get(flag["category"], 0) + 1
    open_flags = [flag for flag in flags if not flag.get("is_resolved")]
    highest = max((SEVERITY_RANK.get(flag["severity"], 0) for flag in open_flags), default=0)
    return {
        "total": len(flags),
        "by_category": by_category,
        "max_severity": {3: "high", 2: "medium", 1: "low"}.get(highest),
    }
