"""Shared utilities for modelport."""

from __future__ import annotations

import re


def normalize_feature_name(raw: str) -> str:
    """Convert any raw feature name into a valid JSON Schema property key."""

    safe = re.sub(r"[^a-zA-Z0-9]+", "_", raw.strip()).strip("_")
    if safe and safe[0].isdigit():
        safe = "_" + safe
    return safe or "_field"
