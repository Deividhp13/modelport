# core — Domain Models for Capability Definition

The `core` module defines the fundamental abstraction of modelport: the **Capability**. A capability is a self-describing ML model that knows its identity, purpose, input/output contracts, execution semantics, and governance metadata.

## Objective

Provide immutable, type-safe domain models that capture everything an AI agent needs to discover, understand, and safely invoke an ML model.

## Module Structure

```
core/
├── __init__.py           # Exports all public classes
├── capability.py         # Main Capability class
├── errors.py             # Structured error types
├── execution.py          # Runtime semantics (retry, rate limit, timeout)
├── governance.py         # Ownership and deprecation metadata
├── identity.py           # Stable identifiers
├── input_contract.py     # Input schema definition
├── intent.py             # Usage guidance
├── output_contract.py    # Output schema definition
└── types.py              # Enumerations (TaskType, Modality, PredictionType)
```

## Files

### `capability.py` — The Central Abstraction

**Purpose**: Define `Capability`, the primary class users interact with.

**Key Classes**:
- `Capability` — Main class combining identity, intent, contracts, execution, and governance
- `from_model()` — Factory method that auto-infers schemas from trained models
- `invoke()`, `invoke_async()`, `invoke_batch()`, `invoke_batch_async()` — Execution methods with validation, rate limiting, retry, and timeout

**Key Methods**:
- `attach_backend(backend)` — Attach a runtime backend for execution
- `validate_input(payload)` → `ValidationResult` — Check input matches contract
- `validate_output(payload)` → `ValidationResult` — Check output matches contract
- `summary_for_agent()` → `dict` — Compact summary for agent tool selection

**Design Notes**:
- Uses Pydantic for validation and immutability (`frozen=True`)
- Accepts both flat kwargs (`id="x"`) and nested objects (`identity=Identity(...)`)
- Lazy initialization: validators and backends attach only when needed
- Uses shared `ThreadPoolExecutor` for synchronous timeout support
- Returns structured `CapabilityError` on validation/execution failures
- Full async support via `invoke_async()` and `invoke_batch_async()`

**Example**:
```python
from modelport import Capability

cap = Capability.from_model(
    model,
    capability_id="fraud-detector",
    purpose="Detect fraudulent transactions",
    when_to_use=("High-value transactions",),
    when_not_to_use=("Low-value transactions",),
    limitations=("Only trained on 2024 data",),
    owner="fraud-team",
    field_descriptions={"amount": "USD", "country": "ISO code"},
)

# Invoke with validation + retry + timeout
result = cap.invoke({"amount": 1000, "country": "US"})
# {'prediction': 1, 'confidence': 0.95}
```

---

### `errors.py` — Structured Error Handling

**Purpose**: Define structured error models with error codes, recoverability hints, and retry guidance.

**Key Classes**:

- `ErrorCode` — Enum of error types:
  - `VALIDATION_ERROR` — Input/output failed schema validation
  - `BACKEND_ERROR` — Model prediction failed (e.g., NaN output)
  - `RATE_LIMITED` — Request exceeded rate limit
  - `TIMEOUT` — Execution exceeded timeout threshold
  - `INTERNAL_ERROR` — Unknown server error

- `ErrorRecoverability` — Enum:
  - `TRANSIENT` — Temporary failure, safe to retry
  - `FATAL` — Permanent failure, do not retry

- `CapabilityError` — Main error model with:
  - `code: ErrorCode`
  - `message: str`
  - `recoverable: ErrorRecoverability`
  - `retry_after_seconds: float | None`
  - `details: dict[str, Any]` — Framework-specific error context

- Factory methods: `from_validation_error()`, `from_backend_error()`, `from_rate_limit()`, `from_timeout()`, `internal()`

**Design Notes**:
- Immutable (`frozen=True`) for thread safety
- `to_mcp_response()` returns error in MCP protocol format
- `retry_after_seconds` guides clients on when to retry

**Example**:
```python
from modelport import CapabilityError, ErrorCode, ErrorRecoverability

# Create a structured error
error = CapabilityError.from_validation_error(
    message="Invalid input",
    details={"validation_errors": [...]}
)

# MCP response format
response = error.to_mcp_response()
# {'error': {'code': 'VALIDATION_ERROR', 'message': '...', 'recoverable': 'fatal', ...}}
```

---

### `identity.py` — Stable Identifier

**Purpose**: Define unique, stable identifiers for capabilities.

**Key Fields**:
- `id` — Machine-readable ID (lowercase, alphanumeric with dots/hyphens/underscores)
- `name` — Human-readable display name (auto-derived from `id` if not provided)
- `version` — Semantic version string (default: "1.0.0")
- `task_type` — Classification, regression, embedding, ranking, generation
- `modality` — Tabular, text, image, audio, multimodal
- `tags` — Arbitrary string tags for categorization

**Validation**:
- `id` must match `^[a-z0-9][a-z0-9._-]*$`
- `version` must be valid semver

---

### `intent.py` — Usage Guidance

**Purpose**: Document when and how to use the capability.

**Key Fields**:
- `purpose` — One-line description of what the model does
- `when_to_use` — Tuple of guidance strings for appropriate use cases
- `when_not_to_use` — Tuple of guidance strings for inappropriate use cases
- `limitations` — Tuple of known limitations or caveats

**Why This Matters**: LLMs use this metadata to decide whether to invoke the capability and provide context to users about appropriate use.

---

### `input_contract.py` — Input Schema

**Purpose**: Define the expected input data structure and field documentation.

**Key Classes**:
- `FieldDescription` — Per-field documentation
  - `name` — Field identifier
  - `description` — Human-readable explanation
  - `required` — Whether the field must be present

- `InputContract` — Container
  - `json_schema` — JSON Schema object defining structure and types
  - `field_descriptions` — Tuple of FieldDescription for each field

---

### `output_contract.py` — Output Schema

**Purpose**: Define the expected output data structure.

**Key Fields**:
- `prediction_type` — Label, score, probabilities, embedding_vector, or text
- `json_schema` — JSON Schema object defining structure

---

### `execution.py` — Runtime Semantics

**Purpose**: Configure execution behavior like timeouts, retries, and rate limits.

**Key Classes**:
- `ExecutionSemantics` — Container for all execution config
  - `timeout_seconds: float` — Max execution time (default: 30.0)
  - `retry: RetryPolicy` — Retry configuration
  - `rate_limit: RateLimitPolicy | None` — Rate limiting (optional)

- `RetryPolicy` — Retry configuration
  - `max_attempts: int` — Max attempts (default: 1, no retry)
  - `backoff_seconds: float` — Delay between attempts (default: 0.0)

- `RateLimitPolicy` — Rate limiting
  - `max_requests: int` — Max requests in window
  - `per_seconds: float` — Time window in seconds

**Defaults**: Safe, production-ready defaults out-of-the-box (30s timeout, no retry, no rate limit).

---

### `governance.py` — Ownership Metadata

**Purpose**: Track ownership and deprecation status.

**Key Fields**:
- `owner` — Team or individual responsible (default: "unknown")
- `deprecated` — Boolean flag for deprecation warning (default: False)

---

### `types.py` — Type Enumerations

**Purpose**: Define standard enumerations for task types, modalities, and prediction types.

**Enums**:
- `TaskType` — binary_classification, multiclass_classification, regression, ranking, embedding, generation
- `Modality` — tabular, text, image, audio, multimodal
- `PredictionType` — label, score, probabilities, embedding_vector, text

**Implementation**: Uses `StrEnum` for JSON serialization compatibility.

---

## Architecture

```
Capability (core abstraction)
├── identity: Identity (who/what)
├── intent: IntentOfUse (why/when)
├── input_contract: InputContract (what inputs)
├── output_contract: OutputContract (what outputs)
├── execution: ExecutionSemantics (how to run)
│   ├── retry: RetryPolicy
│   └── rate_limit: RateLimitPolicy | None
└── governance: GovernancePolicy (ownership)
```

## Design Patterns

1. **Immutability**: All models use `frozen=True` — safe for concurrent access
2. **Flat API**: Accept both `id="x"` and `identity=Identity(id="x")`
3. **Factory Methods**: `from_model()`, `model_validate()`
4. **Lazy Initialization**: Validators and backends construct only when needed
5. **Structured Errors**: Use `CapabilityError` for consistent error handling
