# modelport

**Turn any ML model into an MCP tool.**

`modelport` wraps your trained model behind a standardized, self-describing capability that AI agents can discover, understand, and safely invoke via MCP (Model Context Protocol).

## Architecture Overview

```
modelport/
├── core/           # Domain models — capability definition
├── runtime/        # Backends — model execution adapters
├── validation/     # Schema enforcement — input/output validation
├── server/         # Serving — MCP server
└── utils.py        # Shared utilities
```

## Design Principles

1. **Model-first**: `Capability.from_model()` auto-infers schemas from trained models
2. **Agent-friendly**: Rich metadata helps LLMs understand when/how to use capabilities
3. **Validation at edges**: Input/output validated against JSON Schema before and after execution
4. **Runtime safety**: Built-in timeout, retry, and rate limiting
5. **MCP-native**: First-class support for MCP protocol

## Submodules

| Module | Purpose |
|--------|---------|
| [core](./core/README.md) | Core domain models for capability definition |
| [runtime](./runtime/README.md) | Backend adapters for model execution |
| [validation](./validation/README.md) | JSON Schema validation for inputs/outputs |
| [server](./server/README.md) | MCP serving infrastructure |

## Quick Example

```python
from sklearn.linear_model import LogisticRegression
from modelport import Capability

# Train a model
model = LogisticRegression().fit(X, y)

# Create a capability with auto-inferred schema
capability = Capability.from_model(
    model,
    capability_id="iris-classifier",
    purpose="Predict iris species from measurements",
    when_to_use=("You have sepal/petal measurements",),
)

# Invoke directly
result = capability.invoke({"sepal_length": 5.1, ...})
# {'prediction': 'setosa', 'probabilities': {...}, 'confidence': 0.95}
```
