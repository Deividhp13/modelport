from __future__ import annotations

import pytest

from modelport.core.capability import Capability


@pytest.fixture()
def sample_capability() -> Capability:
    input_schema = {
        "type": "object",
        "properties": {
            "amount": {"type": "number"},
            "country": {"type": "string"},
        },
        "required": ["amount", "country"],
        "additionalProperties": False,
    }
    output_schema = {
        "type": "object",
        "properties": {
            "prediction": {"type": "integer"},
            "confidence": {"type": "number"},
        },
        "required": ["prediction"],
        "additionalProperties": True,
    }

    return Capability(
        id="fraud-detector",
        purpose="Detect potentially fraudulent card transactions.",
        input_schema=input_schema,
        output_schema=output_schema,
        when_to_use=("Use during payment authorization.",),
        when_not_to_use=("Do not use as sole source for legal actions.",),
        owner="ml-platform",
        tags=("risk", "payments"),
    )
