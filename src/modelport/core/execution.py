"""Minimal execution semantics for capability invocation."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RetryPolicy(BaseModel):
    """Retry configuration for transient failures."""

    model_config = ConfigDict(frozen=True)

    max_attempts: int = Field(default=1, ge=1)
    backoff_seconds: float = Field(default=0.0, ge=0)


class RateLimitPolicy(BaseModel):
    """Rate limiting configuration for capability invocation."""

    model_config = ConfigDict(frozen=True)

    max_requests: int = Field(default=0, ge=0)
    per_seconds: float = Field(default=0.0, ge=0)


class ExecutionSemantics(BaseModel):
    """Runtime execution configuration for a capability."""

    model_config = ConfigDict(frozen=True)

    timeout_seconds: float = 30.0
    retry: RetryPolicy = RetryPolicy()
    rate_limit: RateLimitPolicy | None = None
