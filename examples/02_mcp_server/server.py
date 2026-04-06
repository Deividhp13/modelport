"""
Example 2: MCP Server (stdio + streamable-http)

This example exposes a trained scikit-learn classifier as an MCP tool.
An MCP client (agent, IDE, etc.) can call this tool to make predictions.

Key Features:
- Supports both stdio (local testing) and streamable-http (production) transports
- Auto-backend detection for sklearn models
- Configurable timeout and retry logic
- Ready for Claude Desktop, VSCode, or other MCP clients

Usage:
    python server.py --transport stdio              # Local testing
    python server.py --transport streamable-http    # Production server
"""

from __future__ import annotations

import argparse
from typing import Any

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from modelport import Capability
from modelport.server import MCPCapabilityServer


def build_server() -> MCPCapabilityServer:
    """Build and return MCP server with Iris classifier capability."""
    iris: Any = load_iris()
    x = iris.data
    y = iris.target
    feature_names = list(iris.feature_names)

    model = LogisticRegression(max_iter=200)
    model.fit(x, y)

    capability = Capability.from_model(
        model,
        capability_id="iris-classifier",
        purpose="Predict iris flower species from measurements.",
        when_to_use=(
            "You have sepal and petal measurements and need species classification",
        ),
        when_not_to_use=("You need regression or continuous-valued outputs",),
        limitations=("Only trained on Iris dataset",),
        owner="example-team",
        feature_names=feature_names,
        field_descriptions={name: f"{name} (cm)" for name in feature_names},
        tags=("example", "sklearn", "mcp"),
    )

    server = MCPCapabilityServer(capability)
    return server


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expose a trained sklearn model as an MCP tool."
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport to run.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind.")
    args = parser.parse_args()

    server = build_server()

    app = server.as_fastmcp(name="iris-classifier", host=args.host, port=args.port)
    app.run(transport=args.transport)


if __name__ == "__main__":
    main()
