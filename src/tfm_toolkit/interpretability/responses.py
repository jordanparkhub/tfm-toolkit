"""Compare edited queries using each query's retained context."""

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from itertools import islice, product
from math import prod
from numbers import Integral
from typing import Literal

import pandas as pd

from ..core import PredictionRun
from ._prediction import PredictionTarget
from ._replay import (
    _automatic,
    _edit_groups,
    _edited_rows,
    _replay,
    _rounds_integer,
    _validate_values,
    score_edits,
)


@dataclass(frozen=True)
class PartialDependence:
    """Individual conditional expectations and their mean over the retained queries."""

    individual: pd.DataFrame
    average: pd.Series
    class_label: Hashable | None
    context_positions: tuple[Sequence[int], ...]


@dataclass(frozen=True)
class WhatIf:
    """Recorded scores, scenario predictions and signed changes in query order."""

    original: pd.Series
    predictions: pd.DataFrame
    changes: pd.DataFrame
    scenarios: dict[str, dict[Hashable, object]]
    class_label: Hashable | None
    context_positions: tuple[Sequence[int], ...]


def partial_dependence(
    run: PredictionRun,
    grid: Mapping[Hashable, Iterable[object]],
    *,
    class_label: Hashable | None = None,
    max_evaluations: int = 10_000,
    batch_queries: bool | Literal["auto"] = "auto",
) -> PartialDependence:
    """Score a one- or two-feature grid at each query's original context.

    Parameters
    ----------
    run
        Nonempty run created with retain_for_explanation=True.
    grid
        One or two feature names mapped to ordered, distinct scalar values.
        The last feature varies fastest in a Cartesian product.
    class_label
        Required for classification. Use the same class probability for every
        query, regardless of predicted class. Omit for regression.
    max_evaluations
        Maximum number of queries times grid points. Defaults to 10,000.
        Unchanged inputs use the recorded score and count toward this limit.
    batch_queries
        The default "auto" keeps each original context group intact for
        each edit. For batch-invariant models, True splits large groups
        into blocks of 256 queries. False packs edits for one query at a
        time and requires invariance to the other edits in the batch.

    Returns
    -------
    PartialDependence
        Individual scores of shape (queries, points) with the query index
        and a named Index or MultiIndex of grid points. The average Series
        uses that same grid and weights each query position equally.

    Raises
    ------
    ValueError
        For missing retention, invalid features, values or output selection,
        or a grid exceeding the budget. Reduce the grid or raise the limit.
    """
    limit = _point_limit(run, class_label, max_evaluations)
    columns, edits = _grid(run, grid, limit)
    _, individual = _replay(run, class_label, columns, edits, batch_queries)
    return PartialDependence(individual, individual.mean(axis=0), class_label, run.context_positions)


def partial_dependence_by_class(
    run: PredictionRun,
    grid: Mapping[Hashable, Iterable[object]],
    *,
    max_evaluations: int = 10_000,
) -> dict[Hashable, PartialDependence]:
    """Return a PDP and ICE per retained class using one automatic sweep.

    Uses the same grid and row-by-point budget as partial_dependence.
    Each prediction returns all probabilities in retained class order.
    """
    labels = _classes(run)
    columns, edits = _grid(run, grid, _point_limit(run, labels[0], max_evaluations))
    return {
        label: PartialDependence(frame, frame.mean(axis=0), label, run.context_positions)
        for label, _, frame in _automatic(run, labels, columns, edits)
    }


def _grid(run, grid, limit):
    if not isinstance(grid, Mapping) or len(grid) not in (1, 2):
        raise ValueError("Supply a grid for one or two features.")
    inputs = run.explanation_inputs
    assert inputs is not None
    schema = inputs.queries.dtypes.to_dict()
    axes = []
    for feature, values in grid.items():
        if isinstance(values, (str, bytes, Mapping, Set)) or not isinstance(values, Iterable):
            raise ValueError("Supply an ordered iterable of values for each feature.")
        axis = list(islice(values, limit + 1))
        if not axis or len(axis) > limit:
            raise ValueError("Grid axes must be nonempty and fit within max_evaluations.")
        _validate_values(axis)
        labels = pd.Index(
            axis, dtype=object if pd.api.types.is_object_dtype(schema.get(feature)) else None
        )
        if _rounds_integer(axis, labels):
            labels = pd.Index(axis, dtype=object)
        if not labels.is_unique:
            raise ValueError("Grid values must be distinct within each feature.")
        axes.append(labels)
    if prod(map(len, axes)) > limit:
        raise ValueError("Grid exceeds max_evaluations. Reduce the grid or increase the budget.")

    features = list(grid)
    if len(features) == 1:
        columns = axes[0].rename(features[0])
    else:
        columns = pd.MultiIndex.from_product(axes, names=features)
    edits = [dict(zip(features, point)) for point in product(*axes)]
    return columns, edits


def what_if(
    run: PredictionRun,
    scenarios: Mapping[str, Mapping[Hashable, object]],
    *,
    class_label: Hashable | None = None,
    max_evaluations: int = 10_000,
    batch_queries: bool | Literal["auto"] = "auto",
    validate_edit: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> WhatIf:
    """Apply named edits independently to every original query at fixed context.

    Parameters
    ----------
    run
        Nonempty run created with retain_for_explanation=True.
    scenarios
        Nonempty names mapped to feature replacements. Each replacement is
        one non-missing scalar. Omitted features keep their original values.
    class_label
        Required for classification. Selects a single probability by label
        from the retained class order. Omit for regression.
    max_evaluations
        Maximum number of queries times scenarios. Defaults to 10,000.
        Unchanged inputs use the recorded score and count toward this limit.
    batch_queries
        The default "auto" keeps each original context group intact for
        each edit. For batch-invariant models, True splits large groups
        into blocks of 256 queries. False packs edits for one query at a
        time and requires invariance to the other edits in the batch.
    validate_edit
        Optional check of each fully edited query table before prediction.
        Return a boolean Series in query order with the original index.
        Any false or missing decision rejects the entire request.

    Returns
    -------
    WhatIf
        The original score Series and (queries, scenarios) predictions and
        changes, in input order. Changes equal predictions minus original.

    Raises
    ------
    ValueError
        For missing retention, invalid edits or output selection, or a budget
        too small to score every scenario. No partial results are returned.
    """
    limit = _point_limit(run, class_label, max_evaluations)
    assert run.explanation_inputs is not None
    columns, edits = _scenarios(run.explanation_inputs.queries, scenarios, limit, validate_edit)
    original, predictions = _replay(run, class_label, columns, list(edits.values()), batch_queries)
    changes_frame = predictions.sub(original, axis="index")
    return WhatIf(original, predictions, changes_frame, edits, class_label, run.context_positions)


def what_if_by_class(
    run: PredictionRun,
    scenarios: Mapping[str, Mapping[Hashable, object]],
    *,
    max_evaluations: int = 10_000,
    validate_edit: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> dict[Hashable, WhatIf]:
    """Return all class results using one automatic sweep of named edits.

    Query positions, baseline and signed changes follow what_if. The budget
    counts requested query-scenario pairs before any reuse. As in what_if,
    validate_edit must approve every row of each scenario before scoring.
    Each scenario is checked once for all classes.
    """
    labels = _classes(run)
    limit = _point_limit(run, labels[0], max_evaluations)
    assert run.explanation_inputs is not None
    columns, edits = _scenarios(run.explanation_inputs.queries, scenarios, limit, validate_edit)
    return {
        label: WhatIf(
            original,
            frame,
            frame.sub(original, axis="index"),
            {name: dict(values) for name, values in edits.items()},
            label,
            run.context_positions,
        )
        for label, original, frame in _automatic(run, labels, columns, list(edits.values()))
    }


def _classes(run: PredictionRun) -> list[Hashable]:
    inputs = run.explanation_inputs
    if inputs is None or inputs.probabilities is None or inputs.probabilities.empty:
        raise ValueError("Use a classification run with retain_for_explanation=True.")
    return list(inputs.probabilities.columns)


def _scenarios(queries, scenarios, limit, validate_edit):
    if not isinstance(scenarios, Mapping) or not scenarios:
        raise ValueError("Supply at least one named scenario.")
    if len(scenarios) > limit:
        raise ValueError("Scenarios exceed max_evaluations. Reduce their number or increase the budget.")
    edits = {}
    for name, changes in scenarios.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(changes, Mapping)
            or not changes
        ):
            raise ValueError("Each scenario needs a nonempty name and a mapping of feature edits.")
        _validate_values(changes.values())
        edits[name] = dict(changes)
    if validate_edit is not None:
        _check_proposals(queries, edits, validate_edit)
    columns = pd.Index(list(edits), name="scenario")
    return columns, edits


def _check_proposals(
    queries: pd.DataFrame,
    edits: dict[str, dict[Hashable, object]],
    validate_edit: Callable[[pd.DataFrame], pd.Series],
) -> None:
    """Check one proposal at a time, using the same column types as replay."""
    if not callable(validate_edit):
        raise ValueError("validate_edit must be callable.")
    groups = _edit_groups(queries, list(edits.values()))
    dtypes = {j: dict(signature) for signature, points in groups.items() for j in points}
    for j, (name, edit) in enumerate(edits.items()):
        rows = _edited_rows(queries, edit, dtypes[j])
        valid = validate_edit(rows)
        if (
            not isinstance(valid, pd.Series)
            or valid.dtype.kind != "b"
            or not valid.index.equals(queries.index)
        ):
            raise ValueError(f"validate_edit must return an aligned boolean Series for {name!r}.")
        if valid.isna().any() or not valid.all():
            raise ValueError(f"validate_edit rejected one or more rows of scenario {name!r}.")


def _point_limit(run: PredictionRun, class_label: Hashable | None, max_evaluations: int) -> int:
    inputs = run.explanation_inputs
    if inputs is None or run.predictions.empty:
        raise ValueError("Use predict_with_context(..., retain_for_explanation=True).")
    if inputs.probabilities is not None and class_label is None:
        raise ValueError("Supply one class_label for all classification queries.")
    return _budget(max_evaluations) // len(run.predictions)


def _budget(max_evaluations: int) -> int:
    if (
        isinstance(max_evaluations, bool)
        or not isinstance(max_evaluations, Integral)
        or max_evaluations < 1
    ):
        raise ValueError("max_evaluations must be a positive integer.")
    return int(max_evaluations)


def _selected_what_if(
    target: PredictionTarget, scenarios, max_evaluations, validate_edit, cache
) -> WhatIf:
    columns, edits = _scenarios(target.query, scenarios, _budget(max_evaluations), validate_edit)
    original = pd.Series([target.prediction], index=target.query.index, name="original")
    scores = score_edits(target, list(edits.values()), cache)
    predictions = pd.DataFrame([scores], index=original.index, columns=columns)
    return WhatIf(
        original,
        predictions,
        predictions.sub(original, axis="index"),
        edits,
        target.class_label,
        (target.context_positions,),
    )
