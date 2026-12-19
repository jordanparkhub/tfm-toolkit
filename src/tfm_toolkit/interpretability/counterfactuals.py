"""Search allowed query edits that meet a prediction threshold."""

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations, islice, product
from numbers import Integral, Real
from typing import Literal

import numpy as np
import pandas as pd

from ..core import PredictionRun
from ._prediction import PredictionTarget


@dataclass(frozen=True)
class Counterfactual:
    changes: dict[Hashable, object]
    prediction: float
    distance: float


@dataclass(frozen=True)
class Counterfactuals:
    prediction: float
    class_label: object
    candidates: tuple[Counterfactual, ...]
    n_evaluations: int
    search_complete: bool


def counterfactuals(
    run: PredictionRun,
    *,
    target: float,
    direction: Literal["at_least", "at_most"],
    allowed_values: Mapping[Hashable, Iterable],
    query_position: int | None = None,
    class_label: Hashable | None = None,
    max_evaluations: int = 1024,
    top_k: int = 5,
) -> Counterfactuals:
    """Search a finite grid with context fixed, trying fewer edits first."""
    outcome = PredictionTarget.select(run, query_position, class_label)
    return _search(outcome, target, direction, allowed_values, max_evaluations, top_k)


def _search(
    outcome, target, direction, allowed_values, max_evaluations, top_k, *, score=None, trace=None
):
    if direction not in ("at_least", "at_most"):
        raise ValueError("Choose direction='at_least' or 'at_most'.")
    if not isinstance(target, Real) or not np.isfinite(target):
        raise ValueError("Supply a finite numeric target.")
    if outcome.inputs.probabilities is not None and not 0 <= target <= 1:
        raise ValueError("Class probability targets must be in [0, 1].")
    for value, name in [(max_evaluations, "max_evaluations"), (top_k, "top_k")]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not allowed_values:
        raise ValueError("Supply allowed values for at least one feature.")

    query = outcome.query
    choices = {}
    for feature, values in allowed_values.items():
        if feature not in query.columns:
            raise ValueError(f"Unknown feature {feature!r}.")
        original = query[feature].iloc[0]
        choices[feature] = _options(original, values)

    def meets(score):
        return score >= target if direction == "at_least" else score <= target

    if meets(outcome.prediction):
        return Counterfactuals(
            outcome.prediction,
            outcome.class_label,
            (Counterfactual({}, outcome.prediction, 0.0),),
            0,
            True,
        )

    grid = _grid(choices)
    remaining = max_evaluations
    candidates = []
    while remaining:
        batch = list(islice(grid, min(remaining, 256)))
        if not batch:
            break
        rows = query.iloc[np.zeros(len(batch), dtype=int)].reset_index(drop=True)
        for feature in choices:
            if any(feature in changes for changes, _ in batch):
                original = query[feature].iloc[0]
                rows[feature] = [changes.get(feature, original) for changes, _ in batch]
        scores = outcome.scores(rows) if score is None else score(rows)
        for (changes, distance), value in zip(batch, scores):
            candidate = Counterfactual(changes, float(value), distance)
            if trace is not None:
                trace.append(candidate)
            if meets(value):
                candidates.append(candidate)
        remaining -= len(batch)
    complete = next(grid, None) is None
    candidates.sort(key=lambda item: (len(item.changes), item.distance))
    return Counterfactuals(
        outcome.prediction,
        outcome.class_label,
        tuple(candidates[:top_k]),
        max_evaluations - remaining,
        complete,
    )


def _options(original, values):
    if isinstance(values, (str, bytes)):
        raise ValueError("Supply an iterable of allowed scalar values.")
    values = list(values)
    if not values or any(not pd.api.types.is_scalar(value) or pd.isna(value) for value in values):
        raise ValueError("Allowed values must be nonempty and contain only non-missing scalars.")
    values = list(dict.fromkeys(values))
    numeric = all(
        isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value)
        for value in [original, *values]
    )
    if any(isinstance(value, Real) and not np.isfinite(value) for value in values):
        raise ValueError("Numeric counterfactual values must be finite.")
    if numeric:
        numeric_values = [float(original), *map(float, values)]
        scale = max(numeric_values) - min(numeric_values)
    else:
        scale = 0.0
    return [
        (value, abs(float(value) - float(original)) / scale if scale else 1.0)
        for value in values
        if pd.isna(original) or value != original
    ]


def _grid(choices):
    features = [feature for feature, options in choices.items() if options]
    for count in range(1, len(features) + 1):
        for edited in combinations(features, count):
            for options in product(*(choices[feature] for feature in edited)):
                values, distances = zip(*options)
                yield dict(zip(edited, values)), sum(distances)
