"""Measure how retained context examples contribute to a query prediction."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from ..core import PredictionRun
from ._prediction import PredictionTarget
from .shapley import estimators


@dataclass(frozen=True)
class ContextEffects:
    prediction: float
    class_label: object
    removals: pd.DataFrame


@dataclass(frozen=True)
class ContextContributions:
    prediction: float
    baseline: float
    class_label: object
    contributions: pd.Series
    standard_errors: pd.Series | None
    reference_positions: tuple[int, ...]
    n_evaluations: int


def context_effects(
    run: PredictionRun,
    *,
    query_position: int | None = None,
    class_label=None,
    row_positions: Sequence[int] | None = None,
) -> ContextEffects:
    """Remove one selected row at a time and score the remaining context."""
    target = PredictionTarget.select(run, query_position, class_label)
    selected = tuple(target.context_positions)
    positions = selected if row_positions is None else tuple(row_positions)
    _validate_positions(positions, selected)
    if target.inputs.context is None or target.inputs.prepare_context is None:
        raise ValueError("This run has no retained context. Create a new PredictionRun.")
    rows: list[tuple[int, float, float, str | None]] = []
    for position in positions:
        try:
            prediction = target.score_context([row for row in selected if row != position])
        except ValueError as error:
            rows.append((position, np.nan, np.nan, str(error)))
        else:
            rows.append((position, prediction, prediction - target.prediction, None))
    return ContextEffects(
        target.prediction,
        target.class_label,
        pd.DataFrame(rows, columns=["context_position", "prediction", "change", "error"]),
    )


def context_contributions(
    run: PredictionRun,
    *,
    reference_positions: Sequence[int],
    query_position: int | None = None,
    class_label=None,
    n_permutations: int | None = None,
    random_state: int = 0,
) -> ContextContributions:
    """Attribute selected rows above a nonempty subset held in every coalition.

    Enumerate subsets for up to ten non-reference rows by default. Set
    n_permutations to estimate contributions by sampling permutations.
    """
    target = PredictionTarget.select(run, query_position, class_label)
    selected = tuple(target.context_positions)
    reference = tuple(reference_positions)
    _validate_positions(reference, selected)
    players = tuple(row for row in selected if row not in reference)
    if not reference or not players:
        raise ValueError("Provide a nonempty reference and leave at least one row to attribute.")
    width = len(players)
    full = (1 << width) - 1
    orders = None
    if n_permutations is None:
        if width > 10:
            raise ValueError("Set n_permutations for more than ten non-reference rows.")
        masks = range(full + 1)
    else:
        if (
            isinstance(n_permutations, bool)
            or not isinstance(n_permutations, Integral)
            or n_permutations < 2
        ):
            raise ValueError("n_permutations must be an integer of at least two.")
        rng = np.random.default_rng(random_state)
        orders = np.stack([rng.permutation(width) for _ in range(n_permutations)])
        masks = sorted({0, *(after for _, _, after in estimators.paths(orders))})

    scores = {full: np.array([target.prediction])}
    for mask in masks:
        if mask == full:
            continue
        included = set(reference)
        included.update(row for i, row in enumerate(players) if mask & (1 << i))
        scores[mask] = np.array([target.score_context([row for row in selected if row in included])])
    errors = None
    if orders is None:
        values = estimators.exact(scores, width)
    else:
        values, errors = estimators.permutation(scores, orders)
    return ContextContributions(
        target.prediction,
        float(scores[0][0]),
        target.class_label,
        pd.Series(values[:, 0], index=players, name="contribution"),
        None if errors is None else pd.Series(errors[:, 0], index=players, name="standard_error"),
        reference,
        len(scores) - 1,
    )


def _validate_positions(positions, selected):
    if any(
        isinstance(row, bool) or not isinstance(row, Integral) or row not in selected
        for row in positions
    ):
        raise ValueError("Use row positions from the query's selected context.")
    if len(set(positions)) != len(positions):
        raise ValueError("Context positions must be unique.")
