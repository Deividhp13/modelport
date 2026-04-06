# modelport Examples

These examples demonstrate how to use modelport to wrap ML models and expose them as MCP tools.

## Overview

All examples use the same **5-export public API**:

- `Capability` — Define and manage ML models with metadata
- `CallableBackend` — Wrap custom Python functions
- `IntentOfUse` — Document capability purpose and limitations
- `CapabilityError` — Structured errors for execution failures
- `CapabilityValidationError` — Structured errors for validation failures

Advanced types (e.g., `TaskType`, `Modality`, `ExecutionSemantics`) are imported directly from submodules.

## Examples

### 1️⃣ `01_basic_classifier/`

**What**: Expose a custom Python function (transaction risk scorer) as an MCP tool using `CallableBackend`.

**Key Concepts**:
- `CallableBackend` for wrapping arbitrary Python functions
- No ML framework required — just business logic
- MCP server pattern (stdio or HTTP)
- IntentOfUse documentation

**Run**:
```bash
uv sync
uv run python examples/01_basic_classifier/server.py --transport stdio
```

**Code**:
- `server.py` — Custom function wrapped as MCP tool

---

### 2️⃣ `02_mcp_server/`

**What**: Expose a trained sklearn model as an MCP tool (stdio or HTTP transport).

**Key Concepts**:
- Auto-backend detection for sklearn
- Single model, production-ready setup
- Two transport modes: stdio (local) and streamable-http (production)
- Ready for Claude Desktop or VSCode

**Run**:
```bash
uv sync
uv run python examples/02_mcp_server/server.py --transport stdio
```

**Connect from VSCode/Claude Desktop**: See `README.md` in this directory for configuration.

**Code**:
- `server.py` — Builds sklearn capability and runs MCP server

---

### 3️⃣ `03_gradient_boosting/`

**What**: Demonstrate advanced MCP patterns: input validation, error handling, ensemble classification.

**Key Concepts**:
- Input validation with custom error messages
- Graceful error handling for invalid data
- Ensemble voting for robust predictions
- Comprehensive IntentOfUse documentation
- Production-ready patterns

**Run**:
```bash
uv sync
uv run python examples/03_gradient_boosting/server.py --transport stdio
```

**Connect from VSCode/Claude Desktop**: See `README.md` in this directory for configuration.

**Code**:
- `server.py` — Ensemble classifier with validation and error handling

---

### 4️⃣ `04_multi_model_mcp/`

**What**: Expose multiple capabilities (XGBoost + LightGBM) in a single MCP server.

**Key Concepts**:
- Multiple capabilities with different models
- Single MCP server with multiple independent tools
- Agents can call both tools and compare predictions
- Gradient boosting backends (XGBoost, LightGBM)

**Run**:
```bash
uv sync --extra xgboost --extra lightgbm
uv run python examples/04_multi_model_mcp/server.py --transport stdio
```

**Connect from VSCode/Claude Desktop**: See `README.md` in this directory for configuration.

**Code**:
- `server.py` — Two gradient boosting capabilities in one MCP server

---

## Minimal Example

Here's the fastest way to wrap a model and use it:

```python
from modelport import Capability

# Train or load your model
model = ...  # sklearn, xgboost, lightgbm, or any callable

# Create a capability (auto-detects backend)
capability = Capability.from_model(
    model=model,
    capability_id="my-model",
    purpose="What this model does"
)

# Invoke with data
result = capability.invoke({"feature1": 1.5, "feature2": 2.0})
print(result)
```

## Exposing as MCP Tool

```python
from modelport.server import MCPCapabilityServer

server = MCPCapabilityServer(capability)
app = server.as_fastmcp(name="my-model")
app.run(transport="stdio")
```

---

## Advanced Usage

For advanced use cases, import directly from submodules:

```python
from modelport.core.types import TaskType, Modality, PredictionType
from modelport.core.execution import ExecutionSemantics, RetryPolicy

# Configure execution semantics
exec_sem = ExecutionSemantics(
    timeout_ms=5000,
    retry_policy=RetryPolicy(max_retries=3)
)

# Create capability with explicit metadata
capability = Capability(
    capability_id="my-model",
    task_type=TaskType.CLASSIFICATION,
    modality=Modality.TABULAR,
    prediction_type=PredictionType.PROBABILITY
)
```

See `docs/top-level.md` for complete advanced usage guide and all available submodules.

---

## Dependencies

### Base (all examples)
```bash
uv sync
```

### With Gradient Boosting Support
```bash
uv sync --extra xgboost --extra lightgbm
```

### Troubleshooting

- **Module not found**: Run `uv sync` first
- **Import errors**: Make sure you're running from the repository root
- **MCP connection issues**: Check `.vscode/mcp.json` configuration and VSCode MCP extension version
