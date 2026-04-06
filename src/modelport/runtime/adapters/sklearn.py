"""Backend adapter for scikit-learn estimators."""

from __future__ import annotations

from typing import Any

import pandas as pd
from loguru import logger

from modelport.runtime.adapters.base import ModelBackend
from modelport.utils import normalize_feature_name


class SklearnBackend(ModelBackend):
    """Backend adapter for scikit-learn estimators."""

    def __init__(self, model: Any, feature_order: list[str] | None = None):
        self._model = model
        self._raw_feature_order = feature_order or list(
            getattr(model, "feature_names_in_", [])
        )
        self._feature_order = [
            normalize_feature_name(f) for f in self._raw_feature_order
        ]
        self._logger = logger.bind(backend="sklearn")

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._feature_order:
            missing = [name for name in self._feature_order if name not in payload]
            if missing:
                raise ValueError(f"Missing required features: {missing}")
            values = [payload[name] for name in self._feature_order]
            frame = pd.DataFrame([values], columns=self._raw_feature_order)
        else:
            frame = pd.DataFrame([payload])

        prediction = self._model.predict(frame)[0]
        result: dict[str, Any] = {"prediction": self._to_scalar(prediction)}

        if hasattr(self._model, "predict_proba"):
            proba = self._model.predict_proba(frame)[0]
            classes = getattr(self._model, "classes_", list(range(len(proba))))
            probabilities = {
                str(self._to_scalar(label)): float(conf)
                for label, conf in zip(classes, proba, strict=False)
            }
            result["probabilities"] = probabilities
            result["confidence"] = (
                max(probabilities.values()) if probabilities else None
            )

        self._logger.debug("sklearn prediction completed")
        return result

    def _to_scalar(self, value: Any) -> Any:
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                return value
        return value
