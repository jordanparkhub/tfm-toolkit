"""Results of a prediction with the applied context for each query."""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PredictionRun:
    """Predictions and context row positions, aligned by query position."""

    predictions: pd.Series
    context_positions: tuple[Sequence[int], ...]
