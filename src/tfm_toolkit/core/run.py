"""Results of a prediction with the applied context for each query."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import pandas as pd

from .protocols import PredictBatch


@dataclass(frozen=True)
class ExplanationInputs:
    """Original queries and prepared predictors aligned by query position."""

    queries: pd.DataFrame
    predictors: tuple[Callable[[pd.DataFrame], pd.Series | pd.DataFrame], ...]
    probabilities: pd.DataFrame | None = None
    context: tuple[pd.DataFrame, pd.Series] | None = field(default=None, repr=False, compare=False)
    prepare_context: Callable[[pd.DataFrame, pd.Series], PredictBatch] | None = field(
        default=None, repr=False, compare=False
    )


@dataclass(frozen=True)
class PredictionRun:
    """Predictions and context row positions, aligned by query position."""

    predictions: pd.Series
    context_positions: tuple[Sequence[int], ...]
    explanation_inputs: ExplanationInputs | None = field(default=None, repr=False, compare=False)
