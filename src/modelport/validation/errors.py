from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class FieldError(BaseModel):
    """Agent-friendly structured field validation error."""

    model_config = ConfigDict(frozen=True)

    field_path: str
    message: str
    suggestion: str | None = None


class ValidationResult(BaseModel):
    """Result container for schema and contract validation."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    errors: tuple[FieldError, ...] = ()


class CapabilityValidationError(ValueError):
    """Raised when runtime input/output validation fails."""

    def __init__(self, result: ValidationResult):
        self.result = result
        super().__init__(f"Validation failed with {len(result.errors)} error(s)")
