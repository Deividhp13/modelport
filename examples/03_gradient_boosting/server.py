"""
Example 3: Advanced MCP Patterns (Error Handling + Validation)

This example demonstrates advanced patterns for production MCP servers:
- Input validation with custom error handling
- Structured error responses
- IntentOfUse documentation for clarity
- Metadata-driven capability configuration

The example wraps an ensemble of simple predictors that can fail gracefully
when given invalid input.

Usage:
    python server.py --transport stdio              # Local testing
    python server.py --transport streamable-http    # Production server
"""

from __future__ import annotations

import argparse
from typing import Any

from modelport import Capability, IntentOfUse
from modelport.server import MCPCapabilityServer


def iris_ensemble_predictor(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensemble predictor that validates input and handles errors gracefully.

    Combines simple rule-based classifiers for robustness.
    """
    # Input validation
    required_fields = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    for field in required_fields:
        if field not in payload:
            raise ValueError(f"Missing required field: {field}")

        try:
            value = float(payload[field])
            if value < 0:
                raise ValueError(f"{field} must be non-negative")
        except (TypeError, ValueError) as e:
            raise ValueError(f"Invalid value for {field}: {e}") from e

    # Extract with defaults
    sl = float(payload["sepal_length"])
    sw = float(payload["sepal_width"])
    pl = float(payload["petal_length"])
    pw = float(payload["petal_width"])

    # Simple ensemble logic (rule-based classifiers)
    predictions = []

    # Classifier 1: Based on petal length
    if pl < 2.5:
        predictions.append("setosa")
    elif pl < 5.0:
        predictions.append("versicolor")
    else:
        predictions.append("virginica")

    # Classifier 2: Based on sepal length and width ratio
    ratio = sl / sw if sw != 0 else 1.0
    if ratio < 1.5:
        predictions.append("setosa")
    elif ratio < 2.0:
        predictions.append("versicolor")
    else:
        predictions.append("virginica")

    # Classifier 3: Based on petal width
    if pw < 1.0:
        predictions.append("setosa")
    elif pw < 1.8:
        predictions.append("versicolor")
    else:
        predictions.append("virginica")

    # Majority vote
    from collections import Counter

    votes = Counter(predictions)
    prediction = votes.most_common(1)[0][0]
    confidence = votes.most_common(1)[0][1] / len(predictions)

    return {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "voters": {
            "petal_length": predictions[0],
            "sepal_ratio": predictions[1],
            "petal_width": predictions[2],
        },
    }


def build_server() -> MCPCapabilityServer:
    """Build MCP server with advanced error handling capability."""
    capability = Capability.from_model(
        model=iris_ensemble_predictor,
        capability_id="iris-ensemble-classifier",
        purpose="Classify iris species using an ensemble of simple classifiers",
        intent=IntentOfUse(
            when_to_use=[
                "When you need robust iris classification",
                "When you want to understand individual classifier opinions",
            ],
            when_not_to_use=[
                "For production where accuracy is critical — use trained models"
            ],
            limitations=[
                "Uses simple rule-based heuristics, not trained on data",
                "Requires all four features",
                "Confidence is based on ensemble agreement, not model uncertainty",
            ],
        ),
        field_descriptions={
            "sepal_length": "Sepal length in cm (must be >= 0)",
            "sepal_width": "Sepal width in cm (must be >= 0)",
            "petal_length": "Petal length in cm (must be >= 0)",
            "petal_width": "Petal width in cm (must be >= 0)",
        },
        tags=("example", "ensemble", "validation", "advanced"),
    )

    server = MCPCapabilityServer(capability)
    return server


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expose an ensemble classifier with validation as an MCP tool."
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
    app = server.as_fastmcp(name="iris-ensemble", host=args.host, port=args.port)
    app.run(transport=args.transport)


if __name__ == "__main__":
    main()
