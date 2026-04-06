# runtime — Model Execution Backends

The `runtime` module provides backend adapters that execute predictions against various ML frameworks. It abstracts framework-specific APIs behind a unified `ModelBackend` interface.

## Objective

Enable `Capability.invoke()` to execute predictions without knowing the underlying framework (sklearn, PyTorch, TensorFlow, custom functions, etc.).

## Files

### `adapters/base.py` — Abstract Backend Interface

**Purpose**: Define the contract all backends must implement.

**Key Class**: `ModelBackend` (ABC)

**Abstract Methods**:
- `predict(payload: dict) -> dict` — Single synchronous prediction

**Default Implementations**:
- `predict_batch(payloads)` — Iterates `predict()` for each payload
- `predict_async(payload)` — Runs `predict()` in worker thread via `asyncio.to_thread()`
- `predict_batch_async(payloads)` — Runs predictions in parallel using `asyncio.gather()` for true async execution (5-10x faster than sequential)
- `health_check()` — Returns `True` by default

**Design Notes**:
- Subclasses only need to implement `predict()`
- Async methods use true parallelism for batch operations (not sequential execution)
- Performance-critical backends should override async methods natively
- `predict_batch_async()` achieves significant speedup for I/O-heavy workloads

---

### `adapters/sklearn.py` — Scikit-learn Backend

**Purpose**: Execute predictions against sklearn estimators.

**Key Class**: `SklearnBackend(ModelBackend)`

**Constructor**:
- `model` — Trained sklearn estimator
- `feature_order` — Optional list of feature names (defaults to `feature_names_in_`)

**Behavior**:
- Validates required features are present in payload
- Creates pandas DataFrame for sklearn compatibility
- For classifiers: returns `prediction`, `probabilities`, `confidence`
- For regressors: returns `prediction` only
- Converts numpy scalars to Python primitives via `_to_scalar()`

**Example**:
```python
from sklearn.linear_model import LogisticRegression
from modelport.runtime.adapters.sklearn import SklearnBackend

model = LogisticRegression().fit(X, y)
backend = SklearnBackend(model, feature_order=["age", "income"])
result = backend.predict({"age": 30, "income": 50000})
# {'prediction': 1, 'probabilities': {'0': 0.2, '1': 0.8}, 'confidence': 0.8}
```

**Dependencies**: Requires `pandas` and `scikit-learn` (optional extra: `[sklearn]`)

---

### `adapters/xgboost.py` — XGBoost Backend

**Purpose**: Execute predictions against XGBoost sklearn-style estimators (`XGBClassifier`, `XGBRegressor`).

**Key Class**: `XGBoostBackend(ModelBackend)`

**Constructor**:
- `model` — Trained XGBoost estimator
- `feature_order` — Optional list of feature names (defaults to `feature_names_in_`)

**Behavior**:
- Validates required features are present in payload
- Creates pandas DataFrame for XGBoost compatibility
- For classifiers: returns `prediction`, `probabilities`, `confidence`
- For regressors: returns `prediction` only
- Converts numpy scalars to Python primitives via `_to_scalar()`

**Example**:
```python
from xgboost import XGBClassifier
from modelport.runtime.adapters.xgboost import XGBoostBackend

model = XGBClassifier().fit(X, y)
backend = XGBoostBackend(model, feature_order=["age", "income"])
result = backend.predict({"age": 30, "income": 50000})
# {'prediction': 1, 'probabilities': {'0': 0.2, '1': 0.8}, 'confidence': 0.8}
```

**Dependencies**: Requires `xgboost` and `pandas` (optional extra: `[xgboost]`)

---

### `adapters/lightgbm.py` — LightGBM Backend

**Purpose**: Execute predictions against LightGBM sklearn-style estimators (`LGBMClassifier`, `LGBMRegressor`).

**Key Class**: `LightGBMBackend(ModelBackend)`

**Constructor**:
- `model` — Trained LightGBM estimator
- `feature_order` — Optional list of feature names (defaults to `feature_names_in_`)

**Behavior**:
- Validates required features are present in payload
- Creates pandas DataFrame for LightGBM compatibility
- For classifiers: returns `prediction`, `probabilities`, `confidence`
- For regressors: returns `prediction` only
- Converts numpy scalars to Python primitives via `_to_scalar()`

**Example**:
```python
from lightgbm import LGBMClassifier
from modelport.runtime.adapters.lightgbm import LightGBMBackend

model = LGBMClassifier().fit(X, y)
backend = LightGBMBackend(model, feature_order=["age", "income"])
result = backend.predict({"age": 30, "income": 50000})
# {'prediction': 1, 'probabilities': {'0': 0.2, '1': 0.8}, 'confidence': 0.8}
```

**Dependencies**: Requires `lightgbm` and `pandas` (optional extra: `[lightgbm]`)

---

### `adapters/callable.py` — Python Callable Backend

**Purpose**: Wrap arbitrary Python functions with `dict -> dict` signature.

**Key Class**: `CallableBackend(ModelBackend)`

**Constructor**:
- `func` — Callable with signature `(dict[str, Any]) -> dict[str, Any]`

**Behavior**:
- Simply calls `func(payload)` and returns result
- Logs exceptions with full traceback, then re-raises

**Use Cases**:
- Custom inference pipelines
- Wrapping external APIs
- Mock backends for testing

**Example**:
```python
from modelport.runtime.adapters.callable import CallableBackend

def my_predictor(payload):
    score = payload["amount"] * 0.01
    return {"prediction": 1 if score > 10 else 0}

backend = CallableBackend(my_predictor)
```

---

### `schema_inferrer.py` — Schema Inference System

**Purpose**: Auto-detect input/output schemas from trained models and resolve appropriate backends.

**Key Functions**:
- `infer_schema_bundle(model, ...)` — Detect schemas from model attributes
- `resolve_backend(model, ...)` — Return appropriate backend instance

**Key Classes**:
- `SklearnSchemaInferrer` — Detects sklearn estimators and infers schemas
- `XGBoostSchemaInferrer` — Detects XGBoost sklearn-style estimators and infers schemas
- `LightGBMSchemaInferrer` — Detects LightGBM sklearn-style estimators and infers schemas

**Behavior**:
- Checks for framework-specific attributes (`predict_proba`, `feature_names_in_`, `n_features_in_`, `classes_`)
- Determines task type (binary/multiclass classification, regression)
- Generates JSON Schema from detected features
- Automatically detects and uses appropriate inferrer for sklearn, XGBoost, and LightGBM models
- Automatically creates appropriate backend instance (SklearnBackend, XGBoostBackend, or LightGBMBackend)

**Supported Frameworks**:
- scikit-learn (all estimators with `fit()`, `predict()`, and `feature_names_in_`)
- XGBoost sklearn-style estimators (XGBClassifier, XGBRegressor)
- LightGBM sklearn-style estimators (LGBMClassifier, LGBMRegressor)
- Custom functions via `CallableBackend` (requires manual schema definition)

**Example**:
```python
from sklearn.ensemble import RandomForestClassifier
from modelport.runtime.schema_inferrer import infer_schema_bundle, resolve_backend

# Train model
model = RandomForestClassifier().fit(X, y)

# Auto-detect schema and backend
schema_bundle = infer_schema_bundle(model)
backend = resolve_backend(model)

# Use in capability
capability = Capability.from_model(
    schema_bundle.input_contract,
    schema_bundle.output_contract,
    capability_id="my-classifier"
)
capability.attach_backend(backend)
```

---

## Architecture

```
runtime/
├── __init__.py
├── schema_inferrer.py      # Schema detection & backend resolution
└── adapters/
    ├── __init__.py          # Re-exports all backends
    ├── base.py              # ModelBackend ABC
    ├── sklearn.py           # SklearnBackend
    ├── xgboost.py           # XGBoostBackend
    ├── lightgbm.py          # LightGBMBackend
    └── callable.py          # CallableBackend
```

## Adding Support for a New Framework

modelport supports sklearn, XGBoost, and LightGBM out-of-the-box via hardcoded schema inferrers and backend factories. To add support for a new framework:

1. **Create a new backend** in `adapters/my_framework.py`:
```python
from modelport.runtime.adapters.base import ModelBackend

class MyFrameworkBackend(ModelBackend):
    def __init__(self, model, feature_order=None):
        self._model = model
        self._feature_order = feature_order
    
    def predict(self, payload):
        # Framework-specific prediction logic
        result = self._model.run(payload)
        return {"prediction": result}
```

2. **Create a schema inferrer** in the same module:
```python
class MyFrameworkSchemaInferrer:
    def can_handle(self, model):
        return hasattr(model, 'my_framework_marker')
    
    def infer(self, model, **kwargs):
        # Detect feature names, task type, etc.
        return SchemaBundleType(
            input_contract=InputContract(...),
            output_contract=OutputContract(...)
        )
```

3. **Register the inferrer and backend** in `schema_inferrer.py`:
   - Add an instance to the `_inferrers` list
   - Add the factory function to the backend resolution logic

4. **Add to `adapters/__init__.py` exports** so users can import directly

**Design Notes**:
- Backends are Strategy pattern implementations, interchangeable through the `ModelBackend` interface
- Schema inferrers use duck-typing (`hasattr()`) to detect framework compatibility
- All async methods have efficient defaults and can be overridden for framework-native async support

## Design Patterns

1. **Strategy Pattern**: Backends are interchangeable implementations of the `ModelBackend` interface
2. **Duck Typing**: Schema inferrers detect frameworks via `hasattr()` checks on model attributes
3. **Graceful Degradation**: Async methods fall back to thread execution (`asyncio.to_thread()`) if not overridden
