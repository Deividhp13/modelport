"""Input contract for capability declaration."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class FieldDescription(BaseModel):
    """Semantic description for an input field."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    required: bool = True


class InputContract(BaseModel):
    """Input data contract combining schema and field descriptions."""

    model_config = ConfigDict(frozen=True)

    json_schema: dict[str, Any]
    field_descriptions: tuple[FieldDescription, ...] = ()
