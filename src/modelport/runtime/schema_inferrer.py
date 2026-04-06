"""Schema inference and backend resolution for supported runtime model types."""

from __future__ import annotations

from typing import Any, Protocol

from loguru import logger

from modelport.core.types import PredictionType, TaskType
from modelport.runtime.adapters.base import ModelBackend
from modelport.utils import normalize_feature_name


def _infer_json_type_from_pandas_dtype(dtype: Any) -> str:
    """Infer JSON schema type from a pandas dtype."""
    dtype_str = str(dtype).lower()

    # Integer types
    if "int" in dtype_str:
        return "integer"

    # Float types
    if "float" in dtype_str:
        return "number"

    # Boolean types
    if "bool" in dtype_str:
        return "boolean"

    # String/object types
    if "object" in dtype_str or "string" in dtype_str:
        return "string"

    # Default to number for numeric-like types
    if "number" in dtype_str:
        return "number"

    # Default fallback
    return "number"


def _infer_feature_types(model: Any, feature_names: list[str]) -> dict[str, str]:
    """Try to infer feature types from model's training data metadata."""
    feature_types: dict[str, str] = {}

    # Try to get dtypes from sklearn's feature types (sklearn >= 1.2)
    if hasattr(model, "_sklearn_auto_wrap_output_keys"):
        # This is a newer sklearn model
        pass

    # Try to get feature types from n_features_in_ and other metadata
    # For now, default to number for all features
    for name in feature_names:
        feature_types[name] = "number"

    return feature_types


class RuntimeSchemaInferrer(Protocol):
    """Interface for model schema inference backends."""

    def can_handle(self, model: Any) -> bool: ...

    def infer(
        self,
        model: Any,
        *,
        feature_names: list[str] | None,
        field_descriptions: dict[str, str],
    ) -> dict[str, Any]: ...


class SklearnSchemaInferrer:
    """Infer capability schemas from sklearn-like models."""

    def can_handle(self, model: Any) -> bool:
        if not hasattr(model, "predict"):
            return False
        sklearn_indicators = (
            "predict_proba",
            "feature_names_in_",
            "n_features_in_",
            "classes_",
        )
        return any(hasattr(model, attr) for attr in sklearn_indicators)

    def infer(
        self,
        model: Any,
        *,
        feature_names: list[str] | None,
        field_descriptions: dict[str, str],
    ) -> dict[str, Any]:
        names = list(feature_names or [])
        if not names:
            if hasattr(model, "feature_names_in_"):
                names = [str(n) for n in model.feature_names_in_]
            elif hasattr(model, "n_features_in_"):
                names = [f"feature_{i}" for i in range(int(model.n_features_in_))]
                logger.warning(
                    "Auto-generated feature names for model `{}`. "
                    "Pass `feature_names=[...]` to improve MCP usability.",
                    id(model),
                )
            else:
                raise ValueError(
                    "Could not infer feature names. Pass feature_names=[...]."
                )

        normalized_names = [normalize_feature_name(n) for n in names]
        feature_types = _infer_feature_types(model, names)

        input_schema = {
            "type": "object",
            "properties": {
                safe_name: {
                    "type": feature_types.get(name, "number"),
                    "description": field_descriptions.get(
                        name, f"Input feature {name}"
                    ),
                }
                for name, safe_name in zip(names, normalized_names, strict=True)
            },
            "required": normalized_names,
            "additionalProperties": False,
        }

        if hasattr(model, "predict_proba"):
            classes = [str(c) for c in getattr(model, "classes_", ())]
            task_type = (
                TaskType.BINARY_CLASSIFICATION
                if len(classes) == 2
                else TaskType.MULTICLASS_CLASSIFICATION
            )
            output_schema = {
                "type": "object",
                "properties": {
                    "prediction": {
                        "description": "Predicted class label",
                        "type": ["string", "number", "integer", "boolean"],
                    },
                    "probabilities": {
                        "type": "object",
                        "description": "Per-class probabilities",
                        "additionalProperties": {"type": "number"},
                        "properties": {label: {"type": "number"} for label in classes},
                    },
                    "confidence": {
                        "type": "number",
                        "description": "Highest class probability",
                    },
                },
                "required": ["prediction"],
                "additionalProperties": False,
            }
            prediction_type = PredictionType.PROBABILITIES
        else:
            task_type = TaskType.REGRESSION
            output_schema = {
                "type": "object",
                "properties": {
                    "prediction": {
                        "type": "number",
                        "description": "Predicted numeric value",
                    }
                },
                "required": ["prediction"],
                "additionalProperties": False,
            }
            prediction_type = PredictionType.SCORE

        return {
            "task_type": task_type,
            "prediction_type": prediction_type,
            "input_schema": input_schema,
            "output_schema": output_schema,
            "feature_order": names,
        }


def _model_module_startswith(model: Any, prefix: str) -> bool:
    module = getattr(model.__class__, "__module__", "")
    return isinstance(module, str) and module.startswith(prefix)


class XGBoostSchemaInferrer(SklearnSchemaInferrer):
    """Infer capability schemas from xgboost sklearn-style models."""

    def can_handle(self, model: Any) -> bool:
        return _model_module_startswith(model, "xgboost") and super().can_handle(model)


class LightGBMSchemaInferrer(SklearnSchemaInferrer):
    """Infer capability schemas from lightgbm sklearn-style models."""

    def can_handle(self, model: Any) -> bool:
        return _model_module_startswith(model, "lightgbm") and super().can_handle(model)


def resolve_backend(
    model: Any, *, feature_order: list[str] | None = None
) -> ModelBackend:
    """Resolve an appropriate backend for the given model."""

    if _model_module_startswith(model, "xgboost"):
        from modelport.runtime.adapters.xgboost import XGBoostBackend

        return XGBoostBackend(model=model, feature_order=feature_order)

    if _model_module_startswith(model, "lightgbm"):
        from modelport.runtime.adapters.lightgbm import LightGBMBackend

        return LightGBMBackend(model=model, feature_order=feature_order)

    # Default: sklearn backend
    from modelport.runtime.adapters.sklearn import SklearnBackend

    return SklearnBackend(model=model, feature_order=feature_order)


def infer_schema_bundle(
    model: Any,
    *,
    feature_names: list[str] | None,
    field_descriptions: dict[str, str],
) -> dict[str, Any]:
    """Infer capability schemas from a model using built-in inferrers."""

    # Try XGBoost first
    xgboost_inferrer = XGBoostSchemaInferrer()
    if xgboost_inferrer.can_handle(model):
        return xgboost_inferrer.infer(
            model,
            feature_names=feature_names,
            field_descriptions=field_descriptions,
        )

    # Try LightGBM second
    lightgbm_inferrer = LightGBMSchemaInferrer()
    if lightgbm_inferrer.can_handle(model):
        return lightgbm_inferrer.infer(
            model,
            feature_names=feature_names,
            field_descriptions=field_descriptions,
        )

    # Default: sklearn
    sklearn_inferrer = SklearnSchemaInferrer()
    if sklearn_inferrer.can_handle(model):
        return sklearn_inferrer.infer(
            model,
            feature_names=feature_names,
            field_descriptions=field_descriptions,
        )

    raise NotImplementedError(
        "Unsupported model type for from_model(). "
        "Current support: sklearn/xgboost/lightgbm-like models with .predict()."
    )
