from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from modelport.core.types import Modality, TaskType


class Identity(BaseModel):
    """Stable identifier and classification metadata for a capability."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    name: str = Field(min_length=1)
    version: str = Field(
        pattern=r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:[-+][0-9A-Za-z.-]+)?$"
    )
    task_type: TaskType = TaskType.BINARY_CLASSIFICATION
    modality: Modality = Modality.TABULAR
    tags: tuple[str, ...] = ()
