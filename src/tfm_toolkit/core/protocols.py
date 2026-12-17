"""Interfaces shared by prediction, context policies and model adapters."""

from collections.abc import Callable, Iterator
from typing import Protocol

import pandas as pd

PredictBatch = Callable[[pd.DataFrame], pd.Series]


class PredictClasses(Protocol):
    """Optional probability interface on a prepared classification predictor."""

    def __call__(self, X_query: pd.DataFrame) -> pd.Series:
        ...

    def predict_proba(self, X_query: pd.DataFrame) -> pd.DataFrame:
        """Return one column per fitted class, named with the class label."""
        ...


class Backend(Protocol):
    """Prepare a predictor for a table of labeled context rows."""

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series) -> PredictBatch:
        """Return a callable that predicts one value per query in query order."""
        ...


SelectContext = Callable[[pd.DataFrame], Iterator[tuple[int, ...]]]


class ContextPolicy(Protocol):
    """Prepare a selector that yields one tuple of context row positions per query."""

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series) -> SelectContext:
        ...
