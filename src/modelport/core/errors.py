"""Structured error types for capability execution and MCP communication."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict


class ErrorCode(StrEnum):
    """Standard error codes for capability execution."""

    VALIDATION_ERROR = "VALIDATION_ERROR"
    BACKEND_ERROR = "BACKEND_ERROR"
    RATE_LIMITED = "RATE_LIMITED"
    TIMEOUT = "TIMEOUT"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ErrorRecoverability(StrEnum):
    """Whether an error can be recovered from with a retry."""

    RECOVERABLE = "recoverable"
    FATAL = "fatal"
    UNKNOWN = "unknown"


class CapabilityError(BaseModel):
    """Structured error information for MCP clients."""

    model_config = ConfigDict(frozen=True)

    code: ErrorCode
    message: str
    recoverable: ErrorRecoverability
    retry_after_seconds: float | None = None
    details: dict[str, Any] = {}

    def to_mcp_response(self) -> dict[str, Any]:
        """Format error for MCP client response."""
        response: dict[str, Any] = {
            "error": {
                "code": self.code.value,
                "message": self.message,
                "recoverable": self.recoverable.value,
            }
        }

        if self.retry_after_seconds is not None:
            response["error"]["retry_after_seconds"] = self.retry_after_seconds

        if self.details:
            response["error"]["details"] = self.details

        return response

    @staticmethod
    def from_validation_error(
        message: str, errors: list[Any] | tuple[Any, ...]
    ) -> CapabilityError:
        """Create a validation error from validation results."""
        return CapabilityError(
            code=ErrorCode.VALIDATION_ERROR,
            message=message,
            recoverable=ErrorRecoverability.RECOVERABLE,
            details={
                "validation_errors": [
                    e.model_dump(mode="json") if hasattr(e, "model_dump") else str(e)
                    for e in errors
                ]
            },
        )

    @staticmethod
    def from_rate_limit(retry_after: float | None = None) -> CapabilityError:
        """Create a rate limit error."""
        return CapabilityError(
            code=ErrorCode.RATE_LIMITED,
            message="Rate limit exceeded. Please try again later.",
            recoverable=ErrorRecoverability.RECOVERABLE,
            retry_after_seconds=retry_after,
        )

    @staticmethod
    def from_timeout(operation: str = "prediction") -> CapabilityError:
        """Create a timeout error."""
        return CapabilityError(
            code=ErrorCode.TIMEOUT,
            message=f"{operation} exceeded timeout limit",
            recoverable=ErrorRecoverability.RECOVERABLE,
            retry_after_seconds=5.0,
        )

    @staticmethod
    def from_backend_error(error: Exception) -> CapabilityError:
        """Create a backend error from an exception."""
        return CapabilityError(
            code=ErrorCode.BACKEND_ERROR,
            message=f"Prediction backend failed: {type(error).__name__}",
            recoverable=ErrorRecoverability.UNKNOWN,
            details={"error_type": type(error).__name__, "error_message": str(error)},
        )

    @staticmethod
    def internal(
        message: str, details: dict[str, Any] | None = None
    ) -> CapabilityError:
        """Create an internal error."""
        return CapabilityError(
            code=ErrorCode.INTERNAL_ERROR,
            message=message,
            recoverable=ErrorRecoverability.FATAL,
            details=details or {},
        )
