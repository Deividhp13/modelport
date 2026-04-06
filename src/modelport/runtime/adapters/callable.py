from __future__ import annotations

from collections.abc import Callable
from typing import Any

from loguru import logger

from modelport.runtime.adapters.base import ModelBackend


class CallableBackend(ModelBackend):
    """Backend adapter for Python callables with `dict -> dict` contract."""

    def __init__(self, func: Callable[[dict[str, Any]], dict[str, Any]]):
        self._func = func
        self._logger = logger.bind(backend="callable")

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._func(payload)
        except Exception:
            self._logger.exception("callable backend failed")
            raise
