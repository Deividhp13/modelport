"""Runtime adapters for model backends."""

from modelport.runtime.adapters.base import ModelBackend
from modelport.runtime.adapters.callable import CallableBackend

__all__ = [
    "CallableBackend",
    "ModelBackend",
]

try:
    from modelport.runtime.adapters import sklearn as _sklearn

    SklearnBackend = _sklearn.SklearnBackend
    __all__.append("SklearnBackend")
except ImportError:
    pass

try:
    from modelport.runtime.adapters import xgboost as _xgboost

    XGBoostBackend = _xgboost.XGBoostBackend
    __all__.append("XGBoostBackend")
except ImportError:
    pass

try:
    from modelport.runtime.adapters import lightgbm as _lightgbm

    LightGBMBackend = _lightgbm.LightGBMBackend
    __all__.append("LightGBMBackend")
except ImportError:
    pass
