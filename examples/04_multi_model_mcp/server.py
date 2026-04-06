"""
Example 4: Multi-Model MCP Server (XGBoost + LightGBM)

This example exposes two different models as tools in a single MCP server.
An agent can call either tool independently and compare their predictions.

Architecture:
- One MCPCapabilityServer wraps multiple Capability objects
- Each capability represents a different model
- All tools are exposed to MCP clients simultaneously
- Agents can call both tools and compare results

Usage:
    python server.py --transport stdio              # Local testing
    python server.py --transport streamable-http    # Production server
"""

from __future__ import annotations

import argparse

from lightgbm import LGBMClassifier
from sklearn.datasets import load_iris
from xgboost import XGBClassifier

from modelport import Capability
from modelport.server import MCPCapabilityServer


def build_server() -> MCPCapabilityServer:
    """Build and return MCP server with two capabilities (XGBoost + LightGBM)."""
    iris = load_iris(as_frame=True)
    x = iris.data
    y = iris.target
    feature_names = list(x.columns)
    field_descriptions = {name: f"{name} (cm)" for name in feature_names}

    xgb_model = XGBClassifier(
        n_estimators=40,
        max_depth=3,
        learning_rate=0.2,
        eval_metric="mlogloss",
    )
    xgb_model.fit(x, y)

    lgbm_model = LGBMClassifier(
        n_estimators=40,
        max_depth=3,
        learning_rate=0.2,
        verbose=-1,
    )
    lgbm_model.fit(x, y)

    xgb_capability = Capability.from_model(
        xgb_model,
        capability_id="iris-xgboost-classifier",
        purpose="Predict iris species using an XGBoost classifier.",
        when_to_use=("You want a gradient boosting baseline for iris classification",),
        when_not_to_use=("You need regression or continuous-valued outputs",),
        limitations=("Trained only on Iris dataset",),
        owner="example-team",
        feature_names=feature_names,
        field_descriptions=field_descriptions,
        tags=("example", "xgboost", "mcp"),
    )

    lgbm_capability = Capability.from_model(
        lgbm_model,
        capability_id="iris-lightgbm-classifier",
        purpose="Predict iris species using a LightGBM classifier.",
        when_to_use=("You want a gradient boosting baseline for iris classification",),
        when_not_to_use=("You need regression or continuous-valued outputs",),
        limitations=("Trained only on Iris dataset",),
        owner="example-team",
        feature_names=feature_names,
        field_descriptions=field_descriptions,
        tags=("example", "lightgbm", "mcp"),
    )

    return MCPCapabilityServer(xgb_capability, lgbm_capability)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expose XGBoost and LightGBM capabilities as MCP tools."
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport to run.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind.",
    )
    args = parser.parse_args()

    server = build_server()

    app = server.as_fastmcp(name="iris-gbt-ensemble", host=args.host, port=args.port)
    app.run(transport=args.transport)


if __name__ == "__main__":
    main()
