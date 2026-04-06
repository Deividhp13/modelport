"""Minimal governance metadata."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class GovernancePolicy(BaseModel):
    """Minimal governance metadata for a capability."""

    model_config = ConfigDict(frozen=True)

    owner: str = "unknown"
    deprecated: bool = False
