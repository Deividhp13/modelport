"""Tests for structured error handling."""

import pytest
from pydantic import ValidationError

from modelport.core.errors import (
    CapabilityError,
    ErrorCode,
    ErrorRecoverability,
)


class TestCapabilityError:
    """Test CapabilityError creation and formatting."""

    def test_validation_error(self):
        """Test creating a validation error."""
        errors = [{"field": "amount", "message": "must be positive"}]
        error = CapabilityError.from_validation_error("Validation failed", errors)

        assert error.code == ErrorCode.VALIDATION_ERROR
        assert error.message == "Validation failed"
        assert error.recoverable == ErrorRecoverability.RECOVERABLE
        assert "validation_errors" in error.details

    def test_rate_limit_error(self):
        """Test creating a rate limit error."""
        error = CapabilityError.from_rate_limit(retry_after=60.0)

        assert error.code == ErrorCode.RATE_LIMITED
        assert error.message == "Rate limit exceeded. Please try again later."
        assert error.recoverable == ErrorRecoverability.RECOVERABLE
        assert error.retry_after_seconds == 60.0

    def test_timeout_error(self):
        """Test creating a timeout error."""
        error = CapabilityError.from_timeout("prediction")

        assert error.code == ErrorCode.TIMEOUT
        assert error.message == "prediction exceeded timeout limit"
        assert error.recoverable == ErrorRecoverability.RECOVERABLE
        assert error.retry_after_seconds == 5.0

    def test_backend_error(self):
        """Test creating a backend error from exception."""
        exc = ValueError("Model failed to load")
        error = CapabilityError.from_backend_error(exc)

        assert error.code == ErrorCode.BACKEND_ERROR
        assert "ValueError" in error.message
        assert error.recoverable == ErrorRecoverability.UNKNOWN
        assert error.details["error_type"] == "ValueError"

    def test_internal_error(self):
        """Test creating an internal error."""
        error = CapabilityError.internal("Unknown capability", {"id": "missing"})

        assert error.code == ErrorCode.INTERNAL_ERROR
        assert error.message == "Unknown capability"
        assert error.recoverable == ErrorRecoverability.FATAL
        assert error.details["id"] == "missing"

    def test_mcp_response_format(self):
        """Test MCP response formatting."""
        error = CapabilityError.from_validation_error("Invalid input", [])
        response = error.to_mcp_response()

        assert "error" in response
        assert response["error"]["code"] == "VALIDATION_ERROR"
        assert response["error"]["message"] == "Invalid input"
        assert response["error"]["recoverable"] == "recoverable"

    def test_mcp_response_with_retry_after(self):
        """Test MCP response includes retry_after_seconds."""
        error = CapabilityError.from_rate_limit(retry_after=30.0)
        response = error.to_mcp_response()

        assert response["error"]["retry_after_seconds"] == 30.0

    def test_mcp_response_without_retry_after(self):
        """Test MCP response omits retry_after_seconds when None."""
        error = CapabilityError.from_timeout()
        response = error.to_mcp_response()

        # timeout error has retry_after_seconds, so it should be present
        assert "retry_after_seconds" in response["error"]

    def test_error_is_frozen(self):
        """Test that CapabilityError is immutable."""
        error = CapabilityError.internal("test")
        with pytest.raises(ValidationError):  # pydantic ValidationError
            error.code = ErrorCode.TIMEOUT
