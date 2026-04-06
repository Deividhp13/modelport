from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class IntentOfUse(BaseModel):
    """Purpose and usage guidance for a capability."""

    model_config = ConfigDict(frozen=True)

    purpose: str = Field(min_length=1)
    when_to_use: tuple[str, ...] = ()
    when_not_to_use: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
