"""
Example 1: CallableBackend + MCP Server

This example demonstrates how to wrap arbitrary Python functions as MCP tools.
Unlike sklearn/xgboost/lightgbm models, CallableBackend lets you use any Python
function — no ML framework required. This is useful for:
- Custom scoring/ranking logic
- Business rules engines
- Data transformation pipelines
- Algorithms you've built yourself

The function is exposed as an MCP tool that an agent can call.

Usage:
    python server.py --transport stdio              # Local testing
    python server.py --transport streamable-http    # Production server
"""

from __future__ import annotations

import argparse

from modelport import CallableBackend, Capability, IntentOfUse
from modelport.server import MCPCapabilityServer


def transaction_scorer(payload: dict) -> dict:
    """Custom scoring function for transactions.

    This is arbitrary Python code — not a trained model.
    It takes transaction data and returns a risk score.
    """
    amount = payload.get("amount", 0)
    user_age = payload.get("user_age", 0)
    transaction_count = payload.get("transaction_count", 0)

    # Custom business logic
    base_score = amount / 1000.0
    age_factor = 1.0 if user_age > 25 else 1.5
    frequency_bonus = 0.1 * min(transaction_count, 10)

    final_score = (base_score * age_factor) - frequency_bonus
    risk_level = (
        "high" if final_score > 5.0 else "low" if final_score < 2.0 else "medium"
    )

    return {
        "risk_score": round(final_score, 2),
        "risk_level": risk_level,
        "recommendation": f"Review transaction with {risk_level} risk",
    }


def build_server() -> MCPCapabilityServer:
    """Build MCP server with custom callable backend."""
    # Create capability from custom function
    capability = Capability.from_model(
        model=transaction_scorer,
        capability_id="transaction-risk-scorer",
        purpose="Score transaction risk based on amount, user age, and history",
        intent=IntentOfUse(
            when_to_use=["When processing new transactions"],
            when_not_to_use=["For historical analysis"],
            limitations=["Uses simple heuristics, not trained model"],
        ),
        field_descriptions={
            "amount": "Transaction amount in dollars",
            "user_age": "User age in years",
            "transaction_count": "Number of past transactions by this user",
        },
    )

    # Explicitly attach CallableBackend
    capability.attach_backend(CallableBackend(transaction_scorer))

    server = MCPCapabilityServer(capability)
    return server


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expose a custom Python function as an MCP tool."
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
    app = server.as_fastmcp(name="transaction-scorer", host=args.host, port=args.port)
    app.run(transport=args.transport)


if __name__ == "__main__":
    main()
