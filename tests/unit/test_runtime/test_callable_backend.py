import asyncio

import pytest

from modelport.runtime.adapters.callable import CallableBackend


def test_callable_backend_predict() -> None:
    backend = CallableBackend(
        lambda payload: {"prediction": int(payload["amount"] > 5)}
    )
    assert backend.predict({"amount": 10})["prediction"] == 1


def test_callable_backend_reraises_exceptions() -> None:
    def failing(_: dict[str, object]) -> dict[str, object]:
        raise RuntimeError("boom")

    backend = CallableBackend(failing)

    with pytest.raises(RuntimeError, match="boom"):
        backend.predict({"amount": 10})


def test_callable_backend_predict_batch() -> None:
    backend = CallableBackend(
        lambda payload: {"prediction": int(payload["amount"] > 5)}
    )
    result = backend.predict_batch([{"amount": 1}, {"amount": 10}])
    assert result == [{"prediction": 0}, {"prediction": 1}]


def test_callable_backend_predict_async() -> None:
    backend = CallableBackend(
        lambda payload: {"prediction": int(payload["amount"] > 5)}
    )
    result = asyncio.run(backend.predict_async({"amount": 10}))
    assert result == {"prediction": 1}
