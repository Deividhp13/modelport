# server — MCP Serving

The `server` module provides MCP serving primitives for exposing capabilities as tools to clients like Claude Desktop and Cursor.

## Objective

Expose one or more capabilities as discoverable, self-describing MCP tools.

## Files

### `mcp_server.py` — MCP Protocol Server

**Purpose**: Expose capabilities as MCP tools for LLM clients.

**Key Class**: `MCPCapabilityServer`

**Constructor**:
- `*capabilities: Capability` — one or more capabilities to expose

**Methods**:
- `tools_list() -> list[dict]` — return MCP tool definitions
- `tools_call(name, arguments) -> dict` — execute a tool call with structured error handling
- `as_fastmcp(**kwargs) -> FastMCP` — return a FastMCP application instance

**Error Handling**:
- Returns structured error dict when validation/execution fails (does not raise)
- Error format includes typed code and recoverable/fatal distinction
- Includes retry guidance for rate limits and timeouts

**Behavior**:
- Generates flat-parameter tools (not nested JSON objects) for better LLM ergonomics
- Sanitizes parameter names to valid Python identifiers
- Handles duplicate capability IDs by raising `ValueError`
- Enriches input schema with field descriptions from the capability's intent

**Tool Schema Example**:
```json
{
  "name": "fraud-detector",
  "description": "Detect fraudulent transactions.\nUse when: high-value transactions.\nInput requires: amount, country.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "amount": {"type": "number", "description": "Transaction amount in USD"},
      "country": {"type": "string", "description": "ISO country code"}
    },
    "required": ["amount", "country"]
  },
  "annotations": {"version": "1.0.0", "task_type": "binary_classification"}
}
```

**Error Response Example**:
```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Invalid input",
    "recoverable": "fatal",
    "details": {
      "validation_errors": [
        {"field": "amount", "message": "Must be a number"}
      ]
    }
  }
}
```

**Example**:
```python
from modelport import Capability, CallableBackend
from modelport.server import MCPCapabilityServer

# Create capability
def predict(payload):
    return {"result": payload["amount"] * 0.01}

capability = Capability.from_model(
    ...,
    capability_id="calculator"
)
capability.attach_backend(CallableBackend(predict))

# Expose as MCP server
server = MCPCapabilityServer(capability)
mcp_app = server.as_fastmcp(name="my-models")
mcp_app.run(transport="stdio")
```

## Architecture

```
server/
├── __init__.py
└── mcp_server.py
```

## Design Patterns

1. **Flat Parameters**: MCP tools use flat args for better LLM ergonomics
2. **Structured Errors**: Errors are typed, not strings, for agent consumption
3. **Single Protocol Focus**: MCP is the primary integration surface
