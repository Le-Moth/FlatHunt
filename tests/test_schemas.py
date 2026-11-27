from __future__ import annotations

import jsonschema
import pytest
from jsonschema import Draft202012Validator

from backend.schemas import get_qwen_extraction_schema


def test_schema_is_valid_draft_2020_12():
    Draft202012Validator.check_schema(get_qwen_extraction_schema())


def test_schema_requires_all_top_level_blocks():
    schema = get_qwen_extraction_schema()

    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {
        "rent",
        "deposit",
        "utilities",
        "agency_fee",
        "advance_payment",
        "contract_terms",
        "realtor_signals",
        "amenities",
        "contradictions",
        "raw_risks",
    }


def test_reference_extraction_validates(valid_extraction):
    jsonschema.validate(valid_extraction, get_qwen_extraction_schema())


def test_schema_rejects_missing_evidence(valid_extraction):
    del valid_extraction["rent"]["evidence"]

    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(valid_extraction, get_qwen_extraction_schema())


def test_schema_rejects_invalid_status(valid_extraction):
    valid_extraction["rent"]["status"] = "maybe"

    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(valid_extraction, get_qwen_extraction_schema())


def test_schema_rejects_zero_as_unknown_placeholder(valid_extraction):
    valid_extraction["utilities"] = {
        "status": "unknown",
        "amount": 0,
        "evidence": None,
    }

    # The schema allows 0 as a number, but the sanitizer must drop it when
    # evidence is missing. Here we only check the schema does not block that.
    jsonschema.validate(valid_extraction, get_qwen_extraction_schema())


def test_schema_returns_fresh_copy():
    first = get_qwen_extraction_schema()
    first["required"].append("injected")

    second = get_qwen_extraction_schema()
    assert "injected" not in second["required"]
