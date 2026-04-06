import asyncio
import time
from typing import Any

import pytest

from modelport.core.execution import ExecutionSemantics, RateLimitPolicy, RetryPolicy
from modelport.runtime.adapters.base import ModelBackend
from modelport.runtime.adapters.callable import CallableBackend
from modelport.validation.errors import CapabilityValidationError


class FlakyBackend(ModelBackend):
    def __init__(self, failures_before_success: int):
        self.failures_before_success = failures_before_success
        self.calls = 0

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        if self.calls <= self.failures_before_success:
            raise RuntimeError("transient")
        return {"prediction": 1, "confidence": 0.9}


class SlowBackend(ModelBackend):
    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.05)
        return {"prediction": 1, "confidence": 0.9}


def test_invoke_happy_path(sample_capability) -> None:
    sample_capability.attach_backend(
        CallableBackend(lambda _: {"prediction": 1, "confidence": 0.9})
    )

    result = sample_capability.invoke({"amount": 10.0, "country": "ES"})
    assert result["prediction"] == 1


def test_invoke_input_validation_error(sample_capability) -> None:
    sample_capability.attach_backend(
        CallableBackend(lambda _: {"prediction": 1, "confidence": 0.9})
    )

    with pytest.raises(CapabilityValidationError):
        sample_capability.invoke({"amount": 10.0})


def test_invoke_output_validation_error(sample_capability) -> None:
    sample_capability.attach_backend(CallableBackend(lambda _: {"unexpected": True}))

    with pytest.raises(CapabilityValidationError):
        sample_capability.invoke({"amount": 10.0, "country": "ES"})


def test_invoke_rate_limit_exceeded(sample_capability) -> None:
    capped = sample_capability.model_copy(
        update={
            "execution": ExecutionSemantics(
                rate_limit=RateLimitPolicy(max_requests=1, per_seconds=30.0)
            )
        }
    )
    capped.attach_backend(
        CallableBackend(lambda _: {"prediction": 1, "confidence": 0.9})
    )

    capped.invoke({"amount": 10.0, "country": "ES"})
    with pytest.raises(RuntimeError, match="Rate limit exceeded"):
        capped.invoke({"amount": 10.0, "country": "ES"})


def test_invoke_retry_on_failure(sample_capability) -> None:
    retried = sample_capability.model_copy(
        update={"execution": ExecutionSemantics(retry=RetryPolicy(max_attempts=3))}
    )
    backend = FlakyBackend(failures_before_success=2)
    retried.attach_backend(backend)

    result = retried.invoke({"amount": 10.0, "country": "ES"})
    assert result["prediction"] == 1
    assert backend.calls == 3


def test_invoke_timeout(sample_capability) -> None:
    short = sample_capability.model_copy(
        update={"execution": ExecutionSemantics(timeout_seconds=0.01)}
    )
    short.attach_backend(SlowBackend())

    with pytest.raises(TimeoutError):
        short.invoke({"amount": 10.0, "country": "ES"})


def test_invoke_async_happy_path(sample_capability) -> None:
    sample_capability.attach_backend(
        CallableBackend(lambda _: {"prediction": 1, "confidence": 0.9})
    )

    result = asyncio.run(
        sample_capability.invoke_async({"amount": 10.0, "country": "ES"})
    )
    assert result["prediction"] == 1


def test_invoke_batch_happy_path(sample_capability) -> None:
    sample_capability.attach_backend(
        CallableBackend(lambda payload: {"prediction": int(payload["amount"] > 5)})
    )

    result = sample_capability.invoke_batch(
        [
            {"amount": 2.0, "country": "ES"},
            {"amount": 10.0, "country": "ES"},
        ]
    )
    assert result == [{"prediction": 0}, {"prediction": 1}]


def test_invoke_batch_rate_limit_per_item(sample_capability) -> None:
    capped = sample_capability.model_copy(
        update={
            "execution": ExecutionSemantics(
                rate_limit=RateLimitPolicy(max_requests=1, per_seconds=30.0)
            )
        }
    )
    capped.attach_backend(CallableBackend(lambda _: {"prediction": 1}))

    with pytest.raises(RuntimeError, match="Rate limit exceeded"):
        capped.invoke_batch(
            [
                {"amount": 2.0, "country": "ES"},
                {"amount": 10.0, "country": "ES"},
            ]
        )


def test_invoke_batch_async_happy_path(sample_capability) -> None:
    sample_capability.attach_backend(
        CallableBackend(lambda payload: {"prediction": int(payload["amount"] > 5)})
    )

    result = asyncio.run(
        sample_capability.invoke_batch_async(
            [
                {"amount": 2.0, "country": "ES"},
                {"amount": 10.0, "country": "ES"},
            ]
        )
    )
    assert result == [{"prediction": 0}, {"prediction": 1}]


def test_invoke_without_backend_raises(sample_capability) -> None:
    with pytest.raises(RuntimeError, match="No backend attached"):
        sample_capability.invoke({"amount": 10.0, "country": "ES"})
