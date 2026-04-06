# MCP Server Example (stdio + streamable-http)

This example exposes a trained `scikit-learn` Iris classifier as an MCP tool an agent can call.

It supports both transport modes:

- `stdio` (best for local IDE testing: VSCode, Cursor, Claude Desktop)
- `streamable-http` (best for real server deployment)

## 1) Run the server

From the repository root:

```bash
uv sync
uv run python examples/02_mcp_server/server.py --transport stdio
```

For streamable HTTP mode:

```bash
uv run python examples/02_mcp_server/server.py --transport streamable-http --host 127.0.0.1 --port 8000
```

In streamable HTTP mode, MCP endpoint is available at:

- `http://127.0.0.1:8000/mcp`

## 2) Connect from VSCode (recommended quick test)

Create `.vscode/mcp.json` in this workspace.

### Option A: stdio server (local process)

```json
{
  "servers": {
    "iris-classifier": {
      "command": "uv",
      "args": [
        "run",
        "python",
        "examples/02_mcp_server/server.py",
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
    "iris-classifier": {
      "type": "http",
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

Then in VSCode:

1. Open Command Palette
2. Run `MCP: List Servers` and verify `iris-classifier` is available
3. Open Copilot Chat in agent mode and ask:

```text
Use the iris-classifier tool to classify a flower with:
sepal_length_cm=5.1, sepal_width_cm=3.5, petal_length_cm=1.4, petal_width_cm=0.2
```

You should see a tool call returning `prediction`, `probabilities`, and `confidence`.

## 3) Real-world workflow

- Start with `stdio` for local validation and prompt iteration
- Switch to `streamable-http` transport when deploying to a server/container
- Point clients to your deployed `/mcp` endpoint

This keeps the same capability and tool contract across local and deployed environments.
