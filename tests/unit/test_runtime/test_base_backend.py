import asyncio
from typing import Any

from modelport.runtime.adapters.base import ModelBackend


class DummyBackend(ModelBackend):
    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"prediction": payload["value"]}


def test_predict_batch_default() -> None:
    backend = DummyBackend()
    result = backend.predict_batch([{"value": 1}, {"value": 2}])
    assert result == [{"prediction": 1}, {"prediction": 2}]


def test_predict_async_default() -> None:
    backend = DummyBackend()
    result = asyncio.run(backend.predict_async({"value": 3}))
    assert result == {"prediction": 3}


def test_predict_batch_async_default() -> None:
    backend = DummyBackend()
    result = asyncio.run(backend.predict_batch_async([{"value": 4}, {"value": 5}]))
    assert result == [{"prediction": 4}, {"prediction": 5}]
