"""MCP server exposing capabilities as flat-parameter tools with rich descriptions."""

from __future__ import annotations

from inspect import Parameter, Signature
from typing import Any

from loguru import logger
from mcp.server.fastmcp import FastMCP

from modelport.core.capability import Capability
from modelport.core.errors import CapabilityError, ErrorCode, ErrorRecoverability
from modelport.utils import normalize_feature_name
from modelport.validation.errors import CapabilityValidationError


def _build_tool_description(capability: Capability) -> str:
    """Build a rich, LLM-friendly tool description from a capability."""

    parts = [capability.intent.purpose]

    if capability.intent.when_to_use:
        parts.append("Use when: " + "; ".join(capability.intent.when_to_use) + ".")

    if capability.intent.when_not_to_use:
        parts.append(
            "Don't use when: " + "; ".join(capability.intent.when_not_to_use) + "."
        )

    input_contract = capability.input_contract
    required_fields = [f.name for f in input_contract.field_descriptions if f.required]
    if required_fields:
        parts.append("Input requires: " + ", ".join(required_fields) + ".")

    if capability.intent.limitations:
        parts.append("Limitations: " + "; ".join(capability.intent.limitations) + ".")

    return "\n".join(parts)


def _enrich_input_schema(capability: Capability) -> dict[str, Any]:
    """Inject field descriptions into the input JSON Schema."""

    schema = dict(capability.input_contract.json_schema)
    properties = schema.get("properties", {})

    for field in capability.input_contract.field_descriptions:
        if field.name in properties:
            prop = properties[field.name]
            if isinstance(prop, dict) and field.description:
                prop["description"] = field.description

    return schema


def _build_param_mapping(param_names: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    used_safe_names: set[str] = set()
    for original_name in param_names:
        safe_name = normalize_feature_name(original_name)
        if safe_name in used_safe_names:
            suffix = 2
            candidate = f"{safe_name}_{suffix}"
            while candidate in used_safe_names:
                suffix += 1
                candidate = f"{safe_name}_{suffix}"
            safe_name = candidate
        mapping[original_name] = safe_name
        used_safe_names.add(safe_name)
    return mapping


def _make_handler(
    capability: Capability,
    param_names: list[str],
) -> Any:
    """Create a handler with a custom signature for FastMCP.

    FastMCP extracts tool schemas via inspect.signature(). We avoid dynamic
    code generation and use a kwargs wrapper with an explicit __signature__.
    """

    mapping = _build_param_mapping(param_names)
    signature_parameters = [
        Parameter(
            safe_name,
            kind=Parameter.POSITIONAL_OR_KEYWORD,
            annotation=Any,
            default=None,
        )
        for safe_name in mapping.values()
    ]

    def handler(**kwargs: Any) -> dict[str, Any]:
        arguments = {
            original_name: kwargs[safe_name]
            for original_name, safe_name in mapping.items()
            if safe_name in kwargs and kwargs[safe_name] is not None
        }
        try:
            return capability.invoke(arguments)
        except CapabilityValidationError as exc:
            error = CapabilityError.from_validation_error(str(exc), exc.result.errors)
            return error.to_mcp_response()
        except TimeoutError:
            error = CapabilityError.from_timeout("prediction")
            return error.to_mcp_response()
        except Exception as exc:
            error = CapabilityError.from_backend_error(exc)
            return error.to_mcp_response()

    handler.__name__ = f"handler_{capability.identity.id}"
    handler.__signature__ = Signature(signature_parameters)  # type: ignore[attr-defined]
    return handler


class MCPCapabilityServer:
    """Expose capabilities as MCP tools with flat parameters."""

    def __init__(self, *capabilities: Capability):
        self.capabilities: dict[str, Capability] = {}
        for capability in capabilities:
            capability_id = capability.identity.id
            if capability_id in self.capabilities:
                raise ValueError(f"Duplicate capability id: {capability_id}")
            self.capabilities[capability_id] = capability
        self._logger = logger.bind(component="mcp_server")

    def tools_list(self) -> list[dict[str, Any]]:
        """Return tool metadata in MCP list format with flat schemas."""

        tools = []
        for cap in self.capabilities.values():
            tools.append(
                {
                    "name": cap.identity.id,
                    "description": _build_tool_description(cap),
                    "inputSchema": _enrich_input_schema(cap),
                    "annotations": {
                        "version": cap.identity.version,
                        "task_type": cap.identity.task_type,
                        "modality": cap.identity.modality,
                    },
                }
            )
        return tools

    def tools_call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a tool by name with flat arguments."""

        capability = self.capabilities.get(name)
        if capability is None:
            error = CapabilityError(
                code=ErrorCode.INTERNAL_ERROR,
                message=f"Unknown tool: {name}",
                recoverable=ErrorRecoverability.FATAL,
            )
            return error.to_mcp_response()
        try:
            return capability.invoke(arguments)
        except CapabilityValidationError as exc:
            error = CapabilityError.from_validation_error(str(exc), exc.result.errors)
            return error.to_mcp_response()
        except TimeoutError:
            error = CapabilityError.from_timeout("prediction")
            return error.to_mcp_response()
        except Exception as exc:
            error = CapabilityError.from_backend_error(exc)
            return error.to_mcp_response()

    def as_fastmcp(self, name: str = "modelport", **fastmcp_kwargs: Any) -> FastMCP:
        """Create a FastMCP server with rich tool descriptions and flat parameters."""

        app = FastMCP(name, **fastmcp_kwargs)

        for capability_id, cap in self.capabilities.items():
            description = _build_tool_description(cap)
            input_schema = _enrich_input_schema(cap)
            param_names = list(input_schema.get("properties", {}).keys())

            handler = _make_handler(cap, param_names)

            app.add_tool(
                handler,
                name=capability_id,
                description=description,
            )
            self._logger.info("registered MCP tool: {}", capability_id)

        return app
