"""Integration test for MCP error handling."""

from modelport.core.capability import Capability
from modelport.runtime.adapters.callable import CallableBackend
from modelport.server.mcp_server import MCPCapabilityServer


def test_mcp_error_handling_integration():
    """Test that MCP server properly formats errors for clients."""

    # Create a simple capability
    cap = Capability(
        id="test-model",
        purpose="Test model",
        input_schema={
            "type": "object",
            "properties": {"value": {"type": "number"}},
            "required": ["value"],
        },
        output_schema={"type": "object", "properties": {"result": {"type": "number"}}},
    )
    cap.attach_backend(CallableBackend(lambda x: {"result": x["value"] * 2}))

    server = MCPCapabilityServer(cap)

    # Test 1: Successful prediction
    result = server.tools_call("test-model", {"value": 5})
    assert "result" in result
    assert result["result"] == 10

    # Test 2: Validation error (missing required field)
    result = server.tools_call("test-model", {})
    assert "error" in result
    error = result["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert error["recoverable"] == "recoverable"
    assert "validation_errors" in error["details"]

    # Test 3: Unknown tool
    result = server.tools_call("nonexistent", {})
    assert "error" in result
    error = result["error"]
    assert error["code"] == "INTERNAL_ERROR"
    assert error["recoverable"] == "fatal"
    assert "Unknown tool" in error["message"]

    # Test 4: Backend error (exception during execution)
    error_cap = Capability(
        id="error-model",
        purpose="Error model",
        input_schema={
            "type": "object",
            "properties": {"value": {"type": "number"}},
            "required": ["value"],
        },
        output_schema={"type": "object", "properties": {"result": {"type": "number"}}},
    )
    error_cap.attach_backend(
        CallableBackend(lambda x: (_ for _ in ()).throw(ValueError("Model error")))
    )

    server_with_error = MCPCapabilityServer(error_cap)
    result = server_with_error.tools_call("error-model", {"value": 5})
    assert "error" in result
    error = result["error"]
    assert error["code"] == "BACKEND_ERROR"
    assert "ValueError" in error["message"]
    assert error["details"]["error_type"] == "ValueError"
