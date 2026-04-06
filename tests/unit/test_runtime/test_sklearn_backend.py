import pytest
from sklearn.datasets import load_iris  # type: ignore[import-untyped]
from sklearn.linear_model import (
    LinearRegression,  # type: ignore[import-untyped]
    LogisticRegression,  # type: ignore[import-untyped]
)

from modelport.runtime.adapters.sklearn import SklearnBackend
from modelport.utils import normalize_feature_name


@pytest.mark.slow
def test_sklearn_backend_predict() -> None:
    iris = load_iris(as_frame=True)
    x = iris.data
    y = iris.target
    model = LogisticRegression(max_iter=200).fit(x, y)
    backend = SklearnBackend(model, feature_order=list(x.columns))
    raw_payload = x.iloc[0].to_dict()
    payload = {normalize_feature_name(k): v for k, v in raw_payload.items()}
    result = backend.predict(payload)
    assert "prediction" in result
    assert "probabilities" in result


@pytest.mark.slow
def test_sklearn_backend_missing_feature_raises() -> None:
    iris = load_iris(as_frame=True)
    x = iris.data
    y = iris.target
    model = LogisticRegression(max_iter=200).fit(x, y)
    backend = SklearnBackend(model, feature_order=list(x.columns))

    with pytest.raises(ValueError, match="Missing required features"):
        backend.predict({"sepal_length_cm": 5.1})


@pytest.mark.slow
def test_sklearn_backend_regression_output() -> None:
    iris = load_iris(as_frame=True)
    x = iris.data
    y = iris.target.astype(float)
    model = LinearRegression().fit(x, y)
    backend = SklearnBackend(model, feature_order=list(x.columns))
    raw_payload = x.iloc[0].to_dict()
    payload = {normalize_feature_name(k): v for k, v in raw_payload.items()}

    result = backend.predict(payload)
    assert "prediction" in result
    assert "probabilities" not in result
    assert "confidence" not in result


def test_sklearn_backend_to_scalar_handles_bad_item() -> None:
    class BadItem:
        def item(self) -> object:
            raise ValueError("nope")

    backend = SklearnBackend(model=object(), feature_order=[])
    value = BadItem()
    assert backend._to_scalar(value) is value


@pytest.mark.slow
def test_sklearn_backend_feature_order_from_model_attribute() -> None:
    iris = load_iris(as_frame=True)
    x = iris.data
    y = iris.target
    model = LogisticRegression(max_iter=200).fit(x, y)
    backend = SklearnBackend(model)
    raw_payload = x.iloc[0].to_dict()
    payload = {normalize_feature_name(k): v for k, v in raw_payload.items()}

    result = backend.predict(payload)
    assert "prediction" in result
