import pytest
from pydantic import ValidationError

from modelport.core.execution import ExecutionSemantics, RateLimitPolicy, RetryPolicy


def test_retry_policy_defaults() -> None:
    policy = RetryPolicy()
    assert policy.max_attempts == 1
    assert policy.backoff_seconds == 0.0


def test_retry_policy_requires_positive_attempts() -> None:
    with pytest.raises(ValidationError):
        RetryPolicy(max_attempts=0)


def test_rate_limit_policy_defaults() -> None:
    policy = RateLimitPolicy()
    assert policy.max_requests == 0
    assert policy.per_seconds == 0.0


def test_execution_semantics_defaults() -> None:
    semantics = ExecutionSemantics()
    assert semantics.timeout_seconds == 30.0
    assert semantics.retry == RetryPolicy()
    assert semantics.rate_limit is None


def test_execution_semantics_is_frozen() -> None:
    semantics = ExecutionSemantics()
    with pytest.raises(ValidationError):
        semantics.timeout_seconds = 10.0
