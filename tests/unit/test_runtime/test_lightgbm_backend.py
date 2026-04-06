import pytest
from lightgbm import LGBMClassifier  # type: ignore[import-untyped]
from sklearn.datasets import load_iris  # type: ignore[import-untyped]

from modelport.runtime.adapters.lightgbm import LightGBMBackend
from modelport.utils import normalize_feature_name


@pytest.mark.slow
def test_lightgbm_backend_predict() -> None:
    iris = load_iris(as_frame=True)
    x = iris.data
    y = iris.target
    model = LGBMClassifier(
        n_estimators=20,
        max_depth=3,
        learning_rate=0.2,
        verbose=-1,
    )
    model.fit(x, y)

    backend = LightGBMBackend(model, feature_order=list(x.columns))
    raw_payload = x.iloc[0].to_dict()
    payload = {normalize_feature_name(k): v for k, v in raw_payload.items()}

    result = backend.predict(payload)
    assert "prediction" in result
    assert "probabilities" in result
    assert "confidence" in result


@pytest.mark.slow
def test_lightgbm_backend_missing_feature_raises() -> None:
    iris = load_iris(as_frame=True)
    x = iris.data
    y = iris.target
    model = LGBMClassifier(
        n_estimators=10,
        max_depth=2,
        learning_rate=0.2,
        verbose=-1,
    )
    model.fit(x, y)
    backend = LightGBMBackend(model, feature_order=list(x.columns))

    with pytest.raises(ValueError, match="Missing required features"):
        backend.predict({"sepal_length_cm": 5.1})
