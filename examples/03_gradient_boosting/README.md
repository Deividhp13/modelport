# Advanced MCP Patterns Example (Validation + Error Handling)

This example demonstrates production-ready patterns for MCP servers:
- Input validation with detailed error messages
- Graceful error handling
- Comprehensive IntentOfUse documentation
- Ensemble classification for robustness

This approach shows how to build tools that fail safely and document their behavior clearly.

## Run

From the repository root:

```bash
uv sync
uv run python examples/03_gradient_boosting/server.py --transport stdio
```

For streamable HTTP mode:

```bash
uv run python examples/03_gradient_boosting/server.py --transport streamable-http --host 127.0.0.1 --port 8000
```

MCP endpoint: `http://127.0.0.1:8000/mcp`

## Connect from VSCode

Create `.vscode/mcp.json`:

```json
{
  "servers": {
    "iris-ensemble": {
      "command": "uv",
      "args": [
        "run",
        "python",
        "examples/03_gradient_boosting/server.py",
        "--transport",
        "stdio"
      ]
    }
  }
}
```

Then ask Copilot:

```text
Use the iris-ensemble-classifier to classify a flower with:
sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2

Then try with invalid input (e.g., missing fields or negative values) to see error handling.
```

## Key Concepts

- **Input Validation**: Checks for required fields and valid ranges
- **Error Handling**: Raises clear validation errors
- **Ensemble Logic**: Multiple classifiers vote on prediction
- **IntentOfUse**: Comprehensive documentation of limitations
- **Production Ready**: Shows patterns for building robust MCP tools
