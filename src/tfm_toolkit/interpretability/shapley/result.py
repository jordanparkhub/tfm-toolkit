"""Feature contributions on the original regression scale."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ShapleyResult:
    """Rows follow query position. Counts include all scored donor rows."""

    values: pd.DataFrame
    base_values: pd.Series
    predictions: pd.Series
    standard_errors: pd.DataFrame | None
    n_evaluations: int
    masker: str
    estimator: str
    n_permutations: int | None
    random_state: int | None
    background_size: int | None
