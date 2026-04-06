# Complete Module Reference

This document provides a comprehensive guide to every file in the modelport codebase, explaining its purpose, key classes/functions, and design role.

**Summary**: modelport consists of **22 source files** across **6 packages**. The public API exports **5 symbols** (`Capability`, `CallableBackend`, `IntentOfUse`, `CapabilityError`, `CapabilityValidationError`), while all domain types remain accessible via submodule imports for advanced usage.

## Package Structure

```
modelport/
├── __init__.py                      # Public API exports
├── utils.py                         # Shared utilities
├── logging.py                       # Logging configuration
├── core/                            # Domain models and contracts
│   ├── __init__.py
│   ├── capability.py                # Capability: main interface for ML models
│   ├── errors.py                    # Structured error types
│   ├── execution.py                 # Execution semantics (timeouts, retries, rate limiting)
│   ├── governance.py                # Ownership and governance metadata
│   ├── identity.py                  # Capability identification
│   ├── input_contract.py            # Input schema and field descriptions
│   ├── intent.py                    # Usage guidance and documentation
│   ├── output_contract.py           # Output schema and field descriptions
│   └── types.py                     # Enums: TaskType, Modality, PredictionType
├── runtime/                         # Backend execution and schema inference
│   ├── __init__.py
│   ├── schema_inferrer.py           # Auto-detect schemas and resolve backends
│   └── adapters/
│       ├── __init__.py              # Re-exports all backend adapters
│       ├── base.py                  # ModelBackend abstract base class
│       ├── sklearn.py               # scikit-learn backend
│       ├── xgboost.py               # XGBoost backend
│       ├── lightgbm.py              # LightGBM backend
│       └── callable.py              # Custom Python function backend
├── validation/                      # Input/output validation
│   ├── __init__.py
│   ├── errors.py                    # Validation error types
│   └── schema_validator.py          # Core schema validation logic
└── server/                          # MCP serving
    ├── __init__.py
    └── mcp_server.py                # MCPCapabilityServer for exposing tools
```

---

## Core Module (`core/`)

The core module defines all domain models, contracts, and execution semantics. These are the foundational abstractions that describe what a capability is and how it behaves.

### `capability.py` — Capability (Main Interface)

**What it is**: The primary user-facing interface. A `Capability` represents an ML model wrapped with metadata and execution semantics.

**Key Class**: `Capability`

**Primary Methods**:
- `from_model(model, capability_id, purpose, ...)` — Create capability from a model
- `attach_backend(backend)` — Attach a ModelBackend for execution
- `invoke(payload)` — Execute the model with input validation and output validation
- `validate_input(payload)` — Validate input without invoking
- `validate_output(payload)` — Validate output without invoking

**Key Properties**:
- `identity` — Capability metadata (name, version, task_type, modality)
- `intent` — Usage guidance (purpose, when to use, when not to use, limitations)
- `input_contract` — Input schema and field descriptions
- `output_contract` — Output schema and field descriptions
- `execution_semantics` — Execution parameters (timeouts, retries, rate limiting)
- `governance` — Ownership and governance metadata

**Responsibility**:
- Orchestrate input validation → backend execution → output validation
- Raise `CapabilityValidationError` if validation fails
- Raise `CapabilityError` if execution fails
- Maintain thread safety through immutable contracts

**Example**:
```python
from modelport import Capability, CallableBackend

def predict(payload):
    return {"score": payload["amount"] * 0.01}

capability = Capability.from_model(
    model=predict,
    capability_id="calculator",
    purpose="Calculate scoring metric",
    when_to_use=["when amount is high"]
)
capability.attach_backend(CallableBackend(predict))

result = capability.invoke({"amount": 1000})
```

---

### `identity.py` — Identity (Capability Identification)

**What it is**: A data class representing the unique identity of a capability.

**Key Class**: `Identity`

**Fields**:
- `name: str` — Capability identifier (e.g., "fraud-detector")
- `version: str` — Semantic version (e.g., "1.0.0")
- `task_type: TaskType` — Kind of ML task (classification, regression, etc.)
- `modality: Modality` — Data modality (tabular, text, image, etc.)

**Responsibility**:
- Immutably store capability identification metadata
- Used in MCP tool annotations and logging

**Example**:
```python
from modelport import Identity, TaskType, Modality

identity = Identity(
    name="fraud-detector",
    version="1.0.0",
    task_type=TaskType.BINARY_CLASSIFICATION,
    modality=Modality.TABULAR
)
```

---

### `input_contract.py` — InputContract (Input Schema)

**What it is**: A data class defining the expected input structure.

**Key Class**: `InputContract`

**Fields**:
- `json_schema: dict` — JSON Schema Draft 2020-12 defining input structure
- `field_descriptions: tuple[FieldDescription, ...]` — Human-readable descriptions

**Key Class**: `FieldDescription`

**Fields**:
- `name: str` — Field name
- `description: str` — Human-readable description (for MCP tool documentation)
- `required: bool` — Whether field is required

**Responsibility**:
- Immutably store input schema specification
- Provide readable field descriptions for MCP tools and documentation

**Example**:
```python
from modelport import InputContract, FieldDescription

contract = InputContract(
    json_schema={
        "type": "object",
        "properties": {"amount": {"type": "number"}},
        "required": ["amount"]
    },
    field_descriptions=(
        FieldDescription(name="amount", description="USD amount", required=True),
    )
)
```

---

### `output_contract.py` — OutputContract (Output Schema)

**What it is**: A data class defining the expected output structure.

**Key Class**: `OutputContract`

**Fields**:
- `json_schema: dict` — JSON Schema Draft 2020-12 defining output structure
- `field_descriptions: tuple[FieldDescription, ...]` — Human-readable descriptions

**Responsibility**:
- Immutably store output schema specification
- Provide readable field descriptions for documentation

---

### `intent.py` — IntentOfUse (Usage Guidance)

**What it is**: A data class documenting the intended use of a capability.

**Key Class**: `IntentOfUse`

**Fields**:
- `purpose: str` — Clear statement of what the capability does
- `when_to_use: tuple[str, ...] | None` — When this capability is appropriate
- `when_not_to_use: tuple[str, ...] | None` — When NOT to use this capability
- `limitations: tuple[str, ...] | None` — Known limitations or gotchas

**Responsibility**:
- Immutably store usage guidance
- Enable LLM-friendly tool descriptions for MCP
- Help users understand when to invoke the capability

**Example**:
```python
from modelport import IntentOfUse

intent = IntentOfUse(
    purpose="Detect fraudulent transactions",
    when_to_use=["high-value transactions", "international payments"],
    when_not_to_use=["internal transfers"],
    limitations=["Only trained on US transactions", "May have bias toward certain card types"]
)
```

---

### `execution.py` — Execution Semantics

**What it is**: Data classes defining execution parameters for a capability.

**Key Classes**:

#### `RetryPolicy`
- `max_attempts: int` — Maximum number of retry attempts
- `initial_delay_ms: float` — Initial delay in milliseconds
- `max_delay_ms: float` — Maximum delay in milliseconds
- `exponential_base: float` — Exponential backoff base

#### `RateLimitPolicy`
- `max_requests_per_window: int` — Max requests in time window
- `window_size_ms: int` — Time window in milliseconds

#### `ExecutionSemantics`
- `timeout_ms: int | None` — Execution timeout in milliseconds
- `retry_policy: RetryPolicy | None` — Retry configuration
- `rate_limit_policy: RateLimitPolicy | None` — Rate limiting configuration

**Responsibility**:
- Immutably store execution parameters
- Enable production-ready semantics (timeouts, retries, rate limiting)
- Note: These are currently stored but not enforced; enforcement would be a future feature

**Example**:
```python
from modelport import ExecutionSemantics, RetryPolicy

semantics = ExecutionSemantics(
    timeout_ms=5000,
    retry_policy=RetryPolicy(
        max_attempts=3,
        initial_delay_ms=100,
        max_delay_ms=1000,
        exponential_base=2.0
    )
)
```

---

### `governance.py` — GovernancePolicy (Ownership Metadata)

**What it is**: A data class storing ownership and governance information.

**Key Class**: `GovernancePolicy`

**Fields**:
- `owner: str | None` — Who owns/maintains this capability
- `owner_contact: str | None` — Contact information (email, etc.)
- `data_classification: str | None` — Data sensitivity level
- `approved_for_production: bool` — Whether approved for production use
- `requires_approval: bool` — Whether changes require approval

**Responsibility**:
- Immutably store governance metadata
- Enable tracking of capability ownership and compliance

---

### `types.py` — Enums

**What it is**: Enumeration types for classifying capabilities.

**Key Enums**:

#### `TaskType`
- `BINARY_CLASSIFICATION` — Binary classification
- `MULTICLASS_CLASSIFICATION` — Multi-class classification
- `REGRESSION` — Numerical regression
- `RANKING` — Ranking/sorting
- `CLUSTERING` — Unsupervised clustering
- `FORECASTING` — Time series forecasting

#### `Modality`
- `TABULAR` — Structured/tabular data
- `TEXT` — Text/NLP data
- `IMAGE` — Computer vision data
- `AUDIO` — Audio/speech data
- `MULTIMODAL` — Multiple modalities

#### `PredictionType`
- `CLASS` — Discrete class label
- `PROBABILITY` — Probability distribution
- `SCORE` — Numerical score
- `RANKING` — Ranked items
- `CLUSTER` — Cluster assignment
- `FORECAST` — Time series forecast

**Responsibility**:
- Provide type-safe classification of capabilities
- Enable filtering and discovery of capabilities by task/modality

---

### `errors.py` — Structured Error Types

**What it is**: Error classes for capability execution failures.

**Key Classes**:

#### `ErrorCode` (Enum)
- `VALIDATION_ERROR` — Input validation failed
- `BACKEND_ERROR` — Backend execution failed
- `TIMEOUT_ERROR` — Execution timed out
- `RATE_LIMIT_ERROR` — Rate limit exceeded
- `INTERNAL_ERROR` — Unexpected internal error

#### `ErrorRecoverability` (Enum)
- `FATAL` — Error is not recoverable
- `RECOVERABLE_TIMEOUT` — Retry after timeout
- `RECOVERABLE_RATE_LIMIT` — Retry after rate limit period

#### `CapabilityError`
- `code: ErrorCode` — Error type
- `message: str` — Human-readable message
- `recoverable: ErrorRecoverability` — Is the error recoverable?
- `details: dict` — Additional error context

**Methods**:
- `to_mcp_response() -> dict` — Convert to MCP-compatible error response
- `from_validation_error(msg, errors)` — Create from validation failure
- `from_backend_error(exc)` — Create from backend exception
- `from_timeout(operation)` — Create from timeout

**Responsibility**:
- Provide structured, type-safe error handling
- Enable agent-friendly error messages with recovery guidance

---

## Runtime Module (`runtime/`)

The runtime module handles model execution through backend adapters and schema inference. It abstracts away framework-specific details.

### `adapters/base.py` — ModelBackend (Abstract Base)

**What it is**: Abstract base class defining the interface all model backends must implement.

**Key Class**: `ModelBackend` (ABC)

**Abstract Methods**:
- `predict(payload: dict) -> dict` — Single synchronous prediction

**Provided Default Methods**:
- `predict_batch(payloads: list) -> list[dict]` — Call `predict()` for each payload
- `predict_async(payload: dict) -> dict` — Run `predict()` in thread executor
- `predict_batch_async(payloads: list) -> list[dict]` — Run predictions in parallel via `asyncio.gather()`
- `health_check() -> bool` — Return `True` by default

**Responsibility**:
- Define the unified interface for all backends
- Provide efficient batch and async execution defaults
- Allow framework-specific overrides for performance

**Design Notes**:
- Subclasses only need to implement `predict()`
- Async methods enable parallel execution for batch operations
- Design supports framework-native async if needed

---

### `adapters/sklearn.py` — SklearnBackend

**What it is**: Backend adapter for scikit-learn estimators.

**Key Class**: `SklearnBackend(ModelBackend)`

**Constructor**:
- `model` — Trained sklearn estimator
- `feature_order: list[str] | None` — Feature names (defaults to `model.feature_names_in_`)

**Behavior**:
- Validates required features present in payload
- Converts payload dict to pandas DataFrame
- For classifiers: returns `prediction`, `probabilities`, `confidence`
- For regressors: returns `prediction` only
- Uses `_to_scalar()` to convert numpy types to Python primitives

**Example**:
```python
from sklearn.ensemble import RandomForestClassifier
from modelport.runtime.adapters.sklearn import SklearnBackend

model = RandomForestClassifier().fit(X, y)
backend = SklearnBackend(model, feature_order=["age", "income"])
result = backend.predict({"age": 30, "income": 50000})
# {'prediction': 1, 'probabilities': {'0': 0.2, '1': 0.8}, 'confidence': 0.8}
```

---

### `adapters/xgboost.py` — XGBoostBackend

**What it is**: Backend adapter for XGBoost sklearn-style estimators.

**Key Class**: `XGBoostBackend(ModelBackend)`

**Behavior**: Same as SklearnBackend but for XGBoost models.

---

### `adapters/lightgbm.py` — LightGBMBackend

**What it is**: Backend adapter for LightGBM sklearn-style estimators.

**Key Class**: `LightGBMBackend(ModelBackend)`

**Behavior**: Same as SklearnBackend but for LightGBM models.

---

### `adapters/callable.py` — CallableBackend

**What it is**: Backend adapter for arbitrary Python functions.

**Key Class**: `CallableBackend(ModelBackend)`

**Constructor**:
- `func: Callable[[dict], dict]` — Function with signature `(dict) -> dict`

**Behavior**:
- Calls `func(payload)` and returns result
- Logs exceptions with traceback, then re-raises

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
result = backend.predict({"amount": 5000})
```

---

### `schema_inferrer.py` — Schema Inference and Backend Resolution

**What it is**: Centralized system for detecting model types and creating appropriate backends.

**Key Functions**:
- `infer_schema_bundle(model, **kwargs) -> SchemaBundleType` — Detect input/output schemas
- `resolve_backend(model, feature_order=None, **kwargs) -> ModelBackend` — Create appropriate backend

**Key Classes**:

#### `SklearnSchemaInferrer`
Detects sklearn estimators (via `predict_proba`, `feature_names_in_`, `n_features_in_`, `classes_` attributes) and infers schemas.

#### `XGBoostSchemaInferrer`
Detects XGBoost sklearn-style estimators and infers schemas.

#### `LightGBMSchemaInferrer`
Detects LightGBM sklearn-style estimators and infers schemas.

**Supported Frameworks** (hardcoded, no plugin system):
- scikit-learn (all estimators with `fit()`, `predict()`, `feature_names_in_`)
- XGBoost sklearn-style (`XGBClassifier`, `XGBRegressor`)
- LightGBM sklearn-style (`LGBMClassifier`, `LGBMRegressor`)

**Responsibility**:
- Auto-detect model framework via duck-typing
- Generate JSON Schema from model attributes
- Resolve correct backend adapter
- Provide single entry point for schema + backend detection

**Example**:
```python
from sklearn.ensemble import RandomForestClassifier
from modelport.runtime.schema_inferrer import infer_schema_bundle, resolve_backend

model = RandomForestClassifier().fit(X, y)

schema_bundle = infer_schema_bundle(model)
backend = resolve_backend(model)

capability = Capability.from_model(
    schema_bundle.input_contract,
    schema_bundle.output_contract,
    capability_id="classifier"
)
capability.attach_backend(backend)
```

---

## Validation Module (`validation/`)

The validation module enforces runtime schema validation with agent-friendly error messages.

### `errors.py` — Error Types

**What it is**: Data classes for structured validation errors.

**Key Classes**:

#### `FieldError`
- `field_path: str` — Dot-notation path to invalid field (e.g., "user.age")
- `message: str` — JSON Schema validation message
- `suggestion: str` — Contextual guidance for fixing the error

#### `ValidationResult`
- `valid: bool` — Whether validation passed
- `errors: tuple[FieldError, ...]` — All errors found

#### `CapabilityValidationError(ValueError)`
- `result: ValidationResult` — The validation result

**Responsibility**:
- Provide structured, immutable error representations
- Enable agent-friendly error handling with suggestions

---

### `schema_validator.py` — SchemaValidator (Core Validation Logic)

**What it is**: Core JSON Schema validation with agent-friendly suggestions.

**Key Class**: `SchemaValidator`

**Constructor**:
- `contract: InputContract | OutputContract` — Schema to validate against
- `validator_type: Literal["input", "output"]` — Controls suggestion messages

**Methods**:
- `validate(payload: dict) -> ValidationResult` — Validate and return result

**Behavior**:
- Uses `jsonschema.Draft202012Validator`
- Collects all errors (not just first)
- Sorts errors deterministically by field path
- Generates contextual suggestions:
  - For "input" validator:
    - `"required"` → "Provide required field near `{path}`."
    - `"type"` → "Use the expected JSON type for `{path}`."
  - For "output" validator:
    - `"required"` → "Include required output field near `{path}`."
    - `"type"` → "Return expected JSON type for `{path}`."

**Responsibility**:
- Provide unified validation for both input and output
- Generate LLM-friendly error suggestions
- Maintain deterministic error ordering

---

## Server Module (`server/`)

The server module exposes capabilities as MCP tools for LLM clients.

### `mcp_server.py` — MCPCapabilityServer

**What it is**: Main class for exposing capabilities as MCP tools.

**Key Class**: `MCPCapabilityServer`

**Constructor**:
- `*capabilities: Capability` — One or more capabilities to expose

**Methods**:
- `tools_list() -> list[dict]` — Return MCP tool definitions
- `tools_call(name: str, arguments: dict) -> dict` — Execute a tool by name
- `as_fastmcp(name: str = "modelport", **kwargs) -> FastMCP` — Create FastMCP application

**Behavior**:
- Generates flat-parameter MCP tools (not nested objects) for better LLM ergonomics
- Sanitizes parameter names using `normalize_feature_name()`
- Handles validation errors and timeouts with structured error responses
- Enriches tool descriptions with capability intent and field descriptions

**Error Handling**:
- Returns structured error dict (does not raise)
- Error format includes typed code, message, and recovery guidance
- Handles `CapabilityValidationError`, `TimeoutError`, and generic exceptions

**Responsibility**:
- Provide primary interface for MCP serving
- Transform Capability objects into MCP-compatible tools
- Handle all execution and error cases gracefully

**Example**:
```python
from modelport import Capability, CallableBackend
from modelport.server import MCPCapabilityServer

def predict(payload):
    return {"result": payload["amount"] * 0.01}

capability = Capability.from_model(
    ...,
    capability_id="calculator"
)
capability.attach_backend(CallableBackend(predict))

server = MCPCapabilityServer(capability)
mcp_app = server.as_fastmcp(name="my-models")
mcp_app.run(transport="stdio")
```

---

## Top-Level Modules

### `__init__.py` — Public API

**What it is**: Defines the public modelport API (19 exports).

**Exports** (by category):

**Core Classes**:
- `Capability` — Main interface

**Configuration/Metadata**:
- `Identity` — Capability identification
- `IntentOfUse` — Usage guidance
- `InputContract` — Input schema
- `OutputContract` — Output schema
- `GovernancePolicy` — Ownership metadata

**Execution Semantics**:
- `ExecutionSemantics` — Execution parameters
- `RetryPolicy` — Retry configuration
- `RateLimitPolicy` — Rate limit configuration

**Type Enums**:
- `TaskType` — ML task type
- `Modality` — Data modality
- `PredictionType` — Prediction output type

**Runtime/Backends**:
- `CallableBackend` — Custom function backend

**Validation**:
- `FieldError` — Single validation error
- `ValidationResult` — Validation result
- `CapabilityValidationError` — Validation exception

**Error Handling**:
- `CapabilityError` — Structured execution error
- `ErrorCode` — Error code enum
- `ErrorRecoverability` — Recovery enum

**Responsibility**:
- Expose only production-ready, user-facing APIs
- Keep minimal surface area for maintainability
- Enable users to build capabilities without deep codebase knowledge

---

### `utils.py` — Shared Utilities

**What it is**: Common utility functions used across the codebase.

**Key Functions**:

#### `normalize_feature_name(raw: str) -> str`
Converts any string into a valid JSON Schema property key.

**Steps**:
1. Strip leading/trailing whitespace
2. Replace non-alphanumeric sequences with `_`
3. Strip leading/trailing underscores
4. Prefix with `_` if starts with digit
5. Return `"_field"` if empty

**Use Cases**:
- Sanitizing feature names from datasets
- Creating safe MCP tool parameter names
- Generating valid Python identifiers

**Example**:
```python
normalize_feature_name("Feature Name")      # "Feature_Name"
normalize_feature_name("123abc")            # "_123abc"
normalize_feature_name("!!!")               # "_field"
```

**Responsibility**:
- Provide single source of truth for name normalization
- Enable consistent handling of arbitrary field names

---

### `logging.py` — Logging Configuration

**What it is**: Configure loguru for modelport applications (private function).

**Key Function**:

#### `configure_logging(level: str = "INFO") -> None`
Configures loguru with standard format.

**Behavior**:
- Removes existing handlers
- Adds stderr handler with specified level
- Uses rich format with timestamp, level, source location, and message

**Format**:
```
<green>{time:YYYY-MM-DD HH:mm:ss}</green> <level>{level: <8}</level> <cyan>{name}:{function}:{line}</cyan> - <level>{message}</level>
```

**Example**:
```python
from modelport.logging import configure_logging

configure_logging("DEBUG")   # Enable debug output
configure_logging("WARNING") # Only warnings and above
```

**Note**: This function is private (not exported from `__init__.py`) to reduce public API surface before v1.0.0.

**Responsibility**:
- Provide standard logging setup for applications
- Enable debug/production logging modes

---

## Design Principles

### 1. **Lean and Focused**
- Only features directly supporting "turn any ML model into an MCP tool in 3 lines"
- Removed: CLI, REST HTTP, plugin system, dead code

### 2. **Immutable Contracts**
- All contracts (InputContract, OutputContract, Identity, etc.) are immutable data classes
- Thread-safe and prevent accidental mutations

### 3. **Strategy Pattern for Backends**
- All backends implement the `ModelBackend` interface
- Easy to add new frameworks without modifying Capability

### 4. **Agent-Friendly Errors**
- All validation errors include structured suggestions LLMs can act on
- `CapabilityError` provides typed codes and recovery guidance

### 5. **Duck Typing for Framework Detection**
- Schema inferrers detect frameworks via `hasattr()` checks
- No inheritance or marker classes needed
- Enables support for new frameworks without modifying core

### 6. **Single Responsibility**
- Each module has one clear purpose
- `Capability` orchestrates, backends execute, validators validate, server exposes
- Easy to understand and modify

---

## File-by-File Quick Reference

| File | Purpose | Key Class | Public? |
|------|---------|-----------|---------|
| `capability.py` | Main user interface | `Capability` | ✓ |
| `identity.py` | Capability metadata | `Identity` | ✓ |
| `input_contract.py` | Input schema | `InputContract` | ✓ |
| `output_contract.py` | Output schema | `OutputContract` | ✓ |
| `intent.py` | Usage guidance | `IntentOfUse` | ✓ |
| `execution.py` | Execution parameters | `ExecutionSemantics` | ✓ |
| `governance.py` | Ownership metadata | `GovernancePolicy` | ✓ |
| `types.py` | Type enums | `TaskType`, `Modality` | ✓ |
| `errors.py` | Error types | `CapabilityError` | ✓ |
| `base.py` | Backend interface | `ModelBackend` | ✓ |
| `sklearn.py` | scikit-learn backend | `SklearnBackend` | ✓ |
| `xgboost.py` | XGBoost backend | `XGBoostBackend` | ✓ |
| `lightgbm.py` | LightGBM backend | `LightGBMBackend` | ✓ |
| `callable.py` | Custom function backend | `CallableBackend` | ✓ |
| `schema_inferrer.py` | Schema inference | Functions | ✓ |
| `errors.py` | Validation errors | `FieldError`, `ValidationResult` | ✓ |
| `schema_validator.py` | Validation logic | `SchemaValidator` | ✓ |
| `mcp_server.py` | MCP serving | `MCPCapabilityServer` | ✓ |
| `utils.py` | Shared utilities | Functions | ✓ |
| `logging.py` | Logging config | Functions | ✗ (private) |
