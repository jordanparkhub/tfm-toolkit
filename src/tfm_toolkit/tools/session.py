"""Host-owned task inputs shared by tool calls."""

from dataclasses import dataclass

import pandas as pd

from ..core import Backend


@dataclass(frozen=True)
class EligibleHistory:
    """History verified by the host as eligible for every bound query."""

    scope: str
    features: pd.DataFrame
    labels: pd.Series


class ToolkitSession:
    """Bind a backend to a snapshot of the queries and verified history."""

    def __init__(
        self, *, backend: Backend, queries: pd.DataFrame, history: EligibleHistory | None
    ) -> None:
        self.backend = backend
        self.queries = queries.copy()
        self.history = (
            EligibleHistory(history.scope, history.features.copy(), history.labels.copy())
            if history is not None
            else None
        )
