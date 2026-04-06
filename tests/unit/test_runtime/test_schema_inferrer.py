"""Tests for schema inference and backend resolution."""

import pytest
from lightgbm import LGBMClassifier  # type: ignore[import-untyped]
from sklearn.datasets import load_iris  # type: ignore[import-untyped]
from sklearn.linear_model import (  # type: ignore[import-untyped]
    LinearRegression,
    LogisticRegression,
)
from xgboost import XGBClassifier  # type: ignore[import-untyped]

from modelport.runtime.schema_inferrer import (
    LightGBMSchemaInferrer,
    SklearnSchemaInferrer,
    XGBoostSchemaInferrer,
    infer_schema_bundle,
    resolve_backend,
)


class FakeSklearnClassifier:
    """Minimal sklearn-like classifier with required attributes."""

    classes_ = [0, 1]

    def predict(self, X):
        return [0] * len(X)

    def predict_proba(self, X):
        return [[0.8, 0.2]] * len(X)


class FakeSklearnRegression:
    """Minimal sklearn-like regressor."""

    n_features_in_ = 2

    def predict(self, X):
        return [0.0] * len(X)


class FakePytorchLike:
    """Object with .predict() but no sklearn attributes."""

    def predict(self, X):
        return X


@pytest.mark.slow
def test_sklearn_inferrer_can_handle_classifier() -> None:
    iris = load_iris(as_frame=True)
    model = LogisticRegression(max_iter=200).fit(iris.data, iris.target)
    inferrer = SklearnSchemaInferrer()
    assert inferrer.can_handle(model) is True


def test_sklearn_inferrer_can_handle_rejects_non_sklearn() -> None:
    inferrer = SklearnSchemaInferrer()
    assert inferrer.can_handle(FakePytorchLike()) is False
    assert inferrer.can_handle(42) is False


def test_sklearn_inferrer_can_handle_requires_predict() -> None:
    inferrer = SklearnSchemaInferrer()

    class NoPredict:
        pass

    assert inferrer.can_handle(NoPredict()) is False


@pytest.mark.slow
def test_sklearn_inferrer_infer_binary_classification() -> None:
    iris = load_iris(as_frame=True)
    x = iris.data
    y = (iris.target == 0).astype(int)
    model = LogisticRegression(max_iter=200).fit(x, y)

    inferrer = SklearnSchemaInferrer()
    bundle = inferrer.infer(model, feature_names=list(x.columns), field_descriptions={})

    assert bundle["task_type"].value == "binary_classification"
    assert bundle["prediction_type"].value == "probabilities"
    assert "probabilities" in bundle["output_schema"]["properties"]
    assert "confidence" in bundle["output_schema"]["properties"]


@pytest.mark.slow
def test_sklearn_inferrer_infer_multiclass_classification() -> None:
    iris = load_iris(as_frame=True)
    x = iris.data
    y = iris.target
    model = LogisticRegression(max_iter=200).fit(x, y)

    inferrer = SklearnSchemaInferrer()
    bundle = inferrer.infer(model, feature_names=list(x.columns), field_descriptions={})

    assert bundle["task_type"].value == "multiclass_classification"
    assert bundle["prediction_type"].value == "probabilities"
    assert len(bundle["input_schema"]["properties"]) == 4


@pytest.mark.slow
def test_sklearn_inferrer_infer_regression() -> None:
    iris = load_iris(as_frame=True)
    x = iris.data
    y = iris.target.astype(float)
    model = LinearRegression().fit(x, y)

    inferrer = SklearnSchemaInferrer()
    bundle = inferrer.infer(model, feature_names=list(x.columns), field_descriptions={})

    assert bundle["task_type"].value == "regression"
    assert bundle["prediction_type"].value == "score"
    assert "probabilities" not in bundle["output_schema"]["properties"]


def test_sklearn_inferrer_with_explicit_feature_names() -> None:
    model = FakeSklearnClassifier()
    inferrer = SklearnSchemaInferrer()
    bundle = inferrer.infer(
        model,
        feature_names=["feat_a", "feat_b"],
        field_descriptions={"feat_a": "First feature"},
    )

    assert "feat_a" in bundle["input_schema"]["properties"]
    assert "feat_b" in bundle["input_schema"]["properties"]
    props = bundle["input_schema"]["properties"]
    assert props["feat_a"]["description"] == "First feature"
    assert props["feat_b"]["description"] == "Input feature feat_b"


def test_sklearn_inferrer_with_n_features_in_only() -> None:
    model = FakeSklearnRegression()
    inferrer = SklearnSchemaInferrer()
    bundle = inferrer.infer(model, feature_names=None, field_descriptions={})

    assert "feature_0" in bundle["input_schema"]["properties"]
    assert "feature_1" in bundle["input_schema"]["properties"]
    assert bundle["feature_order"] == ["feature_0", "feature_1"]


def test_sklearn_inferrer_cannot_infer_features() -> None:
    class NoFeatureInfo:
        def predict(self, X):
            return X

        def predict_proba(self, X):
            return [[0.5, 0.5]] * len(X)

    inferrer = SklearnSchemaInferrer()
    with pytest.raises(ValueError, match="Could not infer feature names"):
        inferrer.infer(NoFeatureInfo(), feature_names=None, field_descriptions={})


def test_sklearn_inferrer_with_field_descriptions() -> None:
    model = FakeSklearnClassifier()
    inferrer = SklearnSchemaInferrer()
    bundle = inferrer.infer(
        model,
        feature_names=["x1", "x2"],
        field_descriptions={"x1": "Feature one", "x2": "Feature two"},
    )

    props = bundle["input_schema"]["properties"]
    assert props["x1"]["description"] == "Feature one"
    assert props["x2"]["description"] == "Feature two"


def test_infer_schema_bundle_unsupported_model() -> None:
    with pytest.raises(NotImplementedError, match="Unsupported model type"):
        infer_schema_bundle("not-a-model", feature_names=None, field_descriptions={})


def test_resolve_backend_defaults_to_sklearn() -> None:
    model = FakeSklearnClassifier()
    backend = resolve_backend(model, feature_order=None)
    assert backend.__class__.__name__ == "SklearnBackend"


@pytest.mark.slow
def test_xgboost_inferrer_can_handle_classifier() -> None:
    iris = load_iris(as_frame=True)
    model = XGBClassifier(
        n_estimators=10,
        max_depth=2,
        learning_rate=0.2,
        eval_metric="mlogloss",
    ).fit(iris.data, iris.target)
    inferrer = XGBoostSchemaInferrer()
    assert inferrer.can_handle(model) is True


@pytest.mark.slow
def test_lightgbm_inferrer_can_handle_classifier() -> None:
    iris = load_iris(as_frame=True)
    model = LGBMClassifier(
        n_estimators=10,
        max_depth=2,
        learning_rate=0.2,
        verbose=-1,
    ).fit(iris.data, iris.target)
    inferrer = LightGBMSchemaInferrer()
    assert inferrer.can_handle(model) is True


@pytest.mark.slow
def test_resolve_backend_uses_xgboost() -> None:
    iris = load_iris(as_frame=True)
    model = XGBClassifier(
        n_estimators=10,
        max_depth=2,
        learning_rate=0.2,
        eval_metric="mlogloss",
    ).fit(iris.data, iris.target)

    backend = resolve_backend(model, feature_order=list(iris.data.columns))
    assert backend.__class__.__name__ == "XGBoostBackend"


@pytest.mark.slow
def test_resolve_backend_uses_lightgbm() -> None:
    iris = load_iris(as_frame=True)
    model = LGBMClassifier(
        n_estimators=10,
        max_depth=2,
        learning_rate=0.2,
        verbose=-1,
    ).fit(iris.data, iris.target)

    backend = resolve_backend(model, feature_order=list(iris.data.columns))
    assert backend.__class__.__name__ == "LightGBMBackend"
