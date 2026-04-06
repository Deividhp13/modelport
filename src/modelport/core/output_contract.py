"""Output contract for capability declaration."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from modelport.core.types import PredictionType


class OutputContract(BaseModel):
    """Output data contract combining schema and prediction type."""

    model_config = ConfigDict(frozen=True)

    prediction_type: PredictionType = PredictionType.LABEL
    json_schema: dict[str, Any]
