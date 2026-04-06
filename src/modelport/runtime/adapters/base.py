from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any


class ModelBackend(ABC):
    """Abstract runtime backend for executing model predictions."""

    @abstractmethod
    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run a single prediction synchronously."""

    def predict_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run a batch prediction synchronously."""

        return [self.predict(payload) for payload in payloads]

    async def predict_async(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run a single prediction in a worker thread by default."""

        return await asyncio.to_thread(self.predict, payload)

    async def predict_batch_async(
        self, payloads: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Run batch predictions in parallel using worker threads."""

        tasks = [asyncio.to_thread(self.predict, payload) for payload in payloads]
        return await asyncio.gather(*tasks)
