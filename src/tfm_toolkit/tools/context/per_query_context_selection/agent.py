"""Compatibility imports for the original agent module."""

from ...context_engineering.per_query_context_selection import (
    ContextPredictionTools,
    EligibleHistory,
    tool_definitions,
)

__all__ = ["ContextPredictionTools", "EligibleHistory", "tool_definitions"]
