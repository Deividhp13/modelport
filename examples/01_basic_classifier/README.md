# CallableBackend + MCP Server Example

This example exposes a custom Python function (transaction risk scorer) as an MCP tool.

Unlike sklearn/xgboost/lightgbm, `CallableBackend` lets you wrap any Python function — no ML framework required.

## Run

From the repository root:

```bash
uv sync
uv run python examples/01_basic_classifier/server.py --transport stdio
```

For streamable HTTP mode:

```bash
uv run python examples/01_basic_classifier/server.py --transport streamable-http --host 127.0.0.1 --port 8000
```

MCP endpoint: `http://127.0.0.1:8000/mcp`

## Connect from VSCode

Create `.vscode/mcp.json`:

```json
{
  "servers": {
    "transaction-scorer": {
      "command": "uv",
      "args": [
        "run",
        "python",
        "examples/01_basic_classifier/server.py",
        "--transport",
        "stdio"
      ]
    }
  }
}
```

Then ask Copilot:

```text
Use the transaction-scorer tool to evaluate a transaction with:
amount=5000, user_age=30, transaction_count=50
```

The tool will return a risk score and recommendation.

## Key Concepts

- **CallableBackend**: Wrap any Python function as a modelport backend
- **Custom Logic**: No ML framework required — just business rules
- **MCP Exposure**: Same server pattern as Examples 2 and 4
