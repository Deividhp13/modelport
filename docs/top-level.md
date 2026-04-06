# Top-Level API and Utilities

This document describes the public API and utility modules at the top level of modelport.

## Public API (`__init__.py`)

The modelport package exports **5 core symbols** representing the essential interfaces for building and deploying ML capabilities. This minimal surface area prioritizes simplicity and stability over comprehensiveness.

### Exports

| Symbol | Module | Purpose |
|--------|--------|---------|
| `Capability` | `core.capability` | Main interface for defining ML capabilities |
| `CallableBackend` | `runtime.adapters.callable` | Wrap arbitrary Python functions as backends |
| `IntentOfUse` | `core.intent` | Document capability purpose, when to use, and limitations |
| `CapabilityError` | `core.errors` | Structured error for capability execution failures |
| `CapabilityValidationError` | `validation.errors` | Exception raised when validation fails |

**Example - Building a Basic Capability**:
```python
from modelport import Capability, CallableBackend

def my_predictor(payload):
    score = payload["amount"] * 0.01
    return {"prediction": 1 if score > 10 else 0}

capability = Capability.from_model(
    model=my_predictor,
    capability_id="my-classifier",
    purpose="Classify transactions",
    when_to_use=["when amount is high"]
)
capability.attach_backend(CallableBackend(my_predictor))

# Invoke
result = capability.invoke({"amount": 5000})
print(result)  # {"prediction": 1}
```

**Example - Exposing as MCP Tool**:
```python
from modelport.server import MCPCapabilityServer

server = MCPCapabilityServer(capability)
mcp_app = server.as_fastmcp(name="my-models")
mcp_app.run(transport="stdio")
```

---

## Advanced Usage

For advanced use cases, all types remain accessible via submodule imports. This keeps the public API minimal while providing full flexibility.

### Accessing Non-Public Types

**Type Enums and Execution Configuration**:
```python
from modelport.core.types import TaskType, Modality, PredictionType
from modelport.core.execution import ExecutionSemantics, RateLimitPolicy, RetryPolicy

# Define a capability with explicit task type
cap = Capability(
    capability_id="classifier",
    task_type=TaskType.CLASSIFICATION,
    modality=Modality.TABULAR,
    prediction_type=PredictionType.PROBABILITY
)

# Configure execution semantics
exec_sem = ExecutionSemantics(
    timeout_ms=5000,
    rate_limit_policy=RateLimitPolicy(requests_per_minute=100),
    retry_policy=RetryPolicy(max_retries=3)
)
cap.attach_execution_semantics(exec_sem)
```

**Contract and Metadata Types**:
```python
from modelport.core.input_contract import InputContract
from modelport.core.output_contract import OutputContract
from modelport.core.identity import Identity
from modelport.core.governance import GovernancePolicy

# Define contracts
input_contract = InputContract(
    schema={"type": "object", "properties": {...}}
)
output_contract = OutputContract(
    schema={"type": "object", "properties": {...}}
)

# Attach governance info
governance = GovernancePolicy(owner="data-science-team", sla_percent=99.5)
```

**Validation Framework**:
```python
from modelport.validation.errors import FieldError, ValidationResult

# Access validation internals
result = ValidationResult(valid=False, errors=[
    FieldError(field="amount", error_code="INVALID_TYPE")
])
```

### Submodule Structure

All types remain in their original modules. Import directly:

- **Type definitions**: `modelport.core.types`, `modelport.core.identity`
- **Contract schemas**: `modelport.core.input_contract`, `modelport.core.output_contract`
- **Execution config**: `modelport.core.execution`
- **Governance & metadata**: `modelport.core.governance`, `modelport.core.intent`
- **Error types**: `modelport.core.errors`, `modelport.validation.errors`
- **Backend adapters**: `modelport.runtime.adapters.{sklearn, xgboost, lightgbm, callable}`
- **MCP server**: `modelport.server`

---

## Utility Modules

### `utils.py` — Shared Utilities

**Purpose**: Common functions used across the codebase.

#### `normalize_feature_name(raw: str) -> str`

Converts any raw feature name into a valid JSON Schema property key.

**Behavior**:
1. Strips leading/trailing whitespace
2. Replaces sequences of non-alphanumeric characters with `_`
3. Strips leading/trailing underscores from the result
4. Prefixes with `_` if the result starts with a digit
5. Returns `"_field"` if the result is empty

**Examples**:
```python
normalize_feature_name("Feature Name")     # "Feature_Name"
normalize_feature_name("feature.name!")    # "feature_name"
normalize_feature_name("  spaced  ")       # "spaced"
normalize_feature_name("123abc")           # "_123abc"
normalize_feature_name("!!!")              # "_field"
```

**Use Cases**:
- Generating valid Python identifiers from arbitrary strings
- Sanitizing feature names for JSON Schema
- Creating safe MCP tool parameter names

---

### `logging.py` — Logging Configuration

**Purpose**: Configure loguru for modelport applications.

#### `configure_logging(level: str = "INFO") -> None`

Configures loguru with a standard format (now a private function, use `modelport.logging.configure_logging`).

**Behavior**:
- Removes existing handlers
- Adds stderr handler with specified level
- Uses timestamp, level, and source location in format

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

**Use Cases**:
- Application startup
- Debugging mode
- Production logging with different levels

**Note**: `configure_logging` was made private before v1.0.0 to reduce public API surface. Import from `modelport.logging` directly if needed.
