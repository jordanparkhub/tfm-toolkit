"""Tool calls over a host-bound prediction task and its eligible history."""

import json
from typing import Any

import numpy as np
import pandas as pd

from ....context_engineering import NearestContext
from ....core import Backend, Predictor
from ...session import EligibleHistory, ToolkitSession


def tool_definitions() -> list[dict[str, Any]]:
    """Return JSON-compatible names, descriptions and argument schemas."""
    return [
        {
            "name": "describe_prediction_context",
            "description": (
                "Inspect the bound queries, eligible labeled history and available distance "
                "features. Use this when the history scope or feasible row budget is unclear."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "predict_with_context",
            "description": (
                "Predict the bound queries. Use full to share all eligible history across "
                "queries. Use nearest when the request calls for similar history per query "
                "or a smaller per-query context. Nearest requires a positive row budget "
                "and explicit numeric similarity columns. If candidate eligibility is "
                "unknown, inspect first. A nearest policy does not establish better accuracy."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "policy": {"type": "string", "enum": ["full", "nearest"]},
                    "max_context_rows": {"type": "integer", "minimum": 1},
                    "similarity_columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                },
                "required": ["policy"],
                "additionalProperties": False,
            },
        },
    ]


class ContextPredictionTools:
    """Dispatch tool calls using host-owned tables and a supplied prediction backend."""

    def __init__(
        self, *, backend: Backend, queries: pd.DataFrame, history: EligibleHistory | None
    ) -> None:
        self._session = ToolkitSession(backend=backend, queries=queries, history=history)

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Return a JSON-compatible result or an actionable validation error."""
        if name == "describe_prediction_context":
            if arguments:
                return _error("invalid_arguments", "Inspection takes no arguments.")
            return self._describe()
        if name != "predict_with_context":
            return _error("unknown_tool", "Use a name from tool_definitions().")

        policy = arguments.get("policy")
        budget = arguments.get("max_context_rows")
        columns = arguments.get("similarity_columns")
        if set(arguments) - {"policy", "max_context_rows", "similarity_columns"}:
            return _error("invalid_arguments", "Use only the documented arguments.")
        if policy == "full":
            if set(arguments) != {"policy"}:
                return _error("invalid_arguments", "Full takes only the policy argument.")
        elif policy == "nearest":
            if type(budget) is not int or budget < 1:
                return _error("invalid_arguments", "Supply a positive integer row budget.")
            if (
                not isinstance(columns, list)
                or not columns
                or not all(isinstance(column, str) for column in columns)
                or len(set(columns)) != len(columns)
            ):
                return _error("invalid_arguments", "Supply a list of distinct similarity columns.")
        else:
            return _error("invalid_arguments", "Choose full or nearest.")

        history = self._session.history
        if history is None or history.features.empty:
            return _error(
                "missing_eligible_history",
                "Provide labeled history verified for the bound queries before predicting.",
            )

        selector = None
        applied_columns: list[str] = []
        if policy == "nearest":
            assert isinstance(columns, list) and isinstance(budget, int)
            if not set(columns).issubset(self._similarity_columns()):
                return _error(
                    "invalid_similarity_columns",
                    "Inspect and choose finite numeric columns available in both tables.",
                )
            if budget < len(history.features):
                applied_columns = columns
            selector = NearestContext(min(budget, len(history.features)), similarity_columns=columns)

        try:
            predictor = Predictor(backend=self._session.backend, context_policy=selector).fit(
                history.features, history.labels
            )
            run = predictor.predict_with_context(self._session.queries)
        except ValueError as error:
            return _error("prediction_rejected", str(error))
        except ImportError as error:
            return _error("backend_unavailable", str(error))

        shared_context = policy == "full" or not applied_columns
        return {
            "status": "ok",
            "backend": type(self._session.backend).__name__,
            "history_scope": history.scope,
            "uses_all_eligible_history": shared_context,
            "policy": policy,
            "requested_max_context_rows": budget,
            "similarity_columns_used": applied_columns,
            "predictions": [
                {
                    "query_position": position,
                    "prediction": prediction,
                    "context_rows_used": len(rows),
                    **({} if shared_context else {"context_row_positions": list(rows)}),
                }
                for position, (prediction, rows) in enumerate(
                    zip(json.loads(run.predictions.to_json(orient="values")), run.context_positions)
                )
            ],
        }

    def _describe(self) -> dict[str, Any]:
        history = self._session.history
        has_history = history is not None and not history.features.empty
        return {
            "status": "ok",
            "query_rows": len(self._session.queries),
            "backend": type(self._session.backend).__name__,
            "history_available": has_history,
            "history_scope": history.scope if history is not None and has_history else None,
            "eligible_rows": len(history.features) if history is not None else 0,
            "similarity_columns": self._similarity_columns(),
        }

    def _similarity_columns(self) -> list[str]:
        if self._session.history is None:
            return []
        context = self._session.history.features.select_dtypes(include="number", exclude="complex")
        queries = self._session.queries.select_dtypes(include="number", exclude="complex")
        if not context.columns.is_unique or not queries.columns.is_unique:
            return []
        return [
            column
            for column in context.columns
            if isinstance(column, str)
            and column in queries.columns
            and np.isfinite(context[column].to_numpy(dtype=float, na_value=np.nan)).all()
            and np.isfinite(queries[column].to_numpy(dtype=float, na_value=np.nan)).all()
        ]


def _error(code: str, message: str) -> dict[str, Any]:
    return {"status": "error", "code": code, "message": message}
