import pytest

from modelport.core.capability import Capability
from modelport.runtime.adapters.callable import CallableBackend
from modelport.server.mcp_server import MCPCapabilityServer, _build_param_mapping


def test_mcp_server_tools(sample_capability) -> None:
    sample_capability.attach_backend(
        CallableBackend(lambda _: {"prediction": 0, "confidence": 0.8})
    )
    server = MCPCapabilityServer(sample_capability)

    listing = server.tools_list()
    assert listing[0]["name"] == "fraud-detector"
    assert "amount" in listing[0]["inputSchema"]["properties"]
    assert listing[0]["annotations"]["version"] == sample_capability.identity.version

    result = server.tools_call("fraud-detector", {"amount": 1.2, "country": "ES"})
    assert result["prediction"] == 0


def test_mcp_server_unknown_tool_raises(sample_capability) -> None:
    server = MCPCapabilityServer()

    result = server.tools_call("missing", {})

    assert "error" in result
    assert result["error"]["code"] == "INTERNAL_ERROR"
    assert "Unknown tool" in result["error"]["message"]


def test_mcp_server_duplicate_capability_raises(sample_capability) -> None:
    duplicate = Capability(
        id="fraud-detector",
        purpose="Duplicate",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
    )

    with pytest.raises(ValueError, match="Duplicate capability id"):
        MCPCapabilityServer(sample_capability, duplicate)


def test_mcp_server_validation_error_shape(sample_capability) -> None:
    sample_capability.attach_backend(
        CallableBackend(lambda _: {"prediction": 0, "confidence": 0.8})
    )
    server = MCPCapabilityServer(sample_capability)
    result = server.tools_call("fraud-detector", {"amount": 1.2})

    assert "error" in result
    assert result["error"]["code"] == "VALIDATION_ERROR"
    assert "message" in result["error"]
    assert result["error"]["recoverable"] == "recoverable"
    assert "details" in result["error"]
    assert "validation_errors" in result["error"]["details"]


def test_mcp_server_fastmcp_build(sample_capability) -> None:
    sample_capability.attach_backend(
        CallableBackend(lambda _: {"prediction": 0, "confidence": 0.8})
    )
    server = MCPCapabilityServer(sample_capability)
    app = server.as_fastmcp(name="custom")
    assert app is not None


def test_mcp_server_handler_sanitizes_special_field_names() -> None:
    mapping = _build_param_mapping(["field name", "field-name", "1field"])
    assert mapping["field name"] == "field_name"
    assert mapping["field-name"] == "field_name_2"
    assert mapping["1field"] == "_1field"
