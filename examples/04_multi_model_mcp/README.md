# Multi-Model MCP Example (XGBoost + LightGBM)

This example exposes two capabilities in a single MCP server:

- `iris-xgboost-classifier`
- `iris-lightgbm-classifier`

Both tools share the same Iris feature inputs and can be called independently by an MCP client.

## 1) Run the server

From the repository root:

```bash
uv sync --extra xgboost --extra lightgbm
uv run python examples/04_multi_model_mcp/server.py --transport stdio
```

For streamable HTTP mode:

```bash
uv run python examples/04_multi_model_mcp/server.py --transport streamable-http --host 127.0.0.1 --port 8000
```

In streamable HTTP mode, the MCP endpoint is available at:

- `http://127.0.0.1:8000/mcp`

## 2) Connect from VSCode

Create `.vscode/mcp.json` in this workspace.

### Option A: stdio server

```json
{
  "servers": {
    "iris-gbt-ensemble": {
      "command": "uv",
      "args": [
        "run",
        "python",
        "examples/04_multi_model_mcp/server.py",
        "--transport",
        "stdio"
      ]
    }
  }
}
```

### Option B: streamable HTTP MCP server

```json
{
  "servers": {
    "iris-gbt-ensemble": {
      "type": "http",
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

Then ask your agent to call both tools and compare predictions, for example:

```text
Call iris-xgboost-classifier and iris-lightgbm-classifier with:
sepal_length_cm=5.1, sepal_width_cm=3.5, petal_length_cm=1.4, petal_width_cm=0.2
Then compare confidence scores.
```
