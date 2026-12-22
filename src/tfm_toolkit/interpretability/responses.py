"""Compare edited queries using each query's retained context."""

from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass
from decimal import Decimal
from itertools import islice, product
from math import isfinite, prod
from numbers import Integral, Real
from typing import Literal

import numpy as np
import pandas as pd

from ..core import PredictionRun
from ._prediction import PredictionTarget
from .shapley.maskers import numeric_scores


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
    batch_queries: bool | Literal["auto"] = False,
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
        If True, score one grid point at a time across queries sharing the
        same prepared predictor and context. Verify batch stability first.
        The default False scores one query at a time. "auto" preserves each
        original context group in full, streaming short sweeps and reusing
        identical edits in long sweeps. It never mixes distinct scenarios.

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
    batch_queries: bool | Literal["auto"] = False,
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
        If True, score one scenario at a time across queries sharing the
        same prepared predictor and context. Verify batch stability first.
        The default False scores one query at a time. "auto" preserves each
        original context group in full, streaming short sweeps and reusing
        identical edits in long sweeps. It never mixes distinct scenarios.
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
    columns, edits = _scenarios(run, scenarios, limit, validate_edit)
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
    columns, edits = _scenarios(run, scenarios, limit, validate_edit)
    return {
        label: WhatIf(
            original, frame, frame.sub(original, axis="index"), edits, label, run.context_positions
        )
        for label, original, frame in _automatic(run, labels, columns, list(edits.values()))
    }


def _classes(run: PredictionRun) -> list[Hashable]:
    inputs = run.explanation_inputs
    if inputs is None or inputs.probabilities is None or inputs.probabilities.empty:
        raise ValueError("Use a classification run with retain_for_explanation=True.")
    return list(inputs.probabilities.columns)


def _scenarios(run, scenarios, limit, validate_edit):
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
        _check_proposals(run, edits, validate_edit)
    columns = pd.Index(list(edits), name="scenario")
    return columns, edits


def _check_proposals(
    run: PredictionRun,
    edits: dict[str, dict[Hashable, object]],
    validate_edit: Callable[[pd.DataFrame], pd.Series],
) -> None:
    """Check one proposal at a time, using the same column types as replay."""
    if not callable(validate_edit):
        raise ValueError("validate_edit must be callable.")
    inputs = run.explanation_inputs
    assert inputs is not None
    queries = inputs.queries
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
    if (
        isinstance(max_evaluations, bool)
        or not isinstance(max_evaluations, Integral)
        or max_evaluations < 1
    ):
        raise ValueError("max_evaluations must be a positive integer.")
    return int(max_evaluations) // len(run.predictions)


def _validate_values(values: Iterable[object]) -> None:
    for value in values:
        if not pd.api.types.is_scalar(value) or pd.isna(value):
            raise ValueError("Edits must be non-missing scalar values.")
        if isinstance(value, (complex, np.complexfloating)) or (
            isinstance(value, (Real, Decimal)) and not isfinite(value)
        ):
            raise ValueError("Numeric edits must be finite and real.")


def _rounds_integer(values: list[object], inferred: pd.Series | pd.Index) -> bool:
    """Mixed integer and floating-point inputs can lose low bits during inference."""
    return inferred.dtype.kind == "f" and any(
        isinstance(value, Integral) and int(value) != float(converted)
        for value, converted in zip(values, inferred)
    )


def _same_value(a: object, b: object, *, typed: bool = False) -> bool:
    """Compare in Python so NumPy cannot narrow the other operand."""
    if typed and type(a) is not type(b):
        return False  # Object columns can encode distinct tokens such as 1 and 1.0.
    if pd.isna(a) or pd.isna(b):
        return False  # Replacements are always non-missing.
    left = a.item() if isinstance(a, np.number) else a
    right = b.item() if isinstance(b, np.number) else b
    return bool(left == right)


def _edit_dtype(dtype, value):
    """Keep the column type when it represents this edit losslessly."""
    if isinstance(dtype, np.dtype) and dtype.kind in "iuf":
        if type(value) is dtype.type or (type(value) is float and dtype == np.dtype(float)):
            return dtype
        if (
            type(value) is int
            and dtype.kind in "iu"
            and np.iinfo(dtype).min <= value <= np.iinfo(dtype).max
        ):
            return dtype
    try:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            candidate = pd.Series([value], dtype=dtype)
        if candidate.dtype == dtype and _same_value(candidate.iloc[0], value):
            return dtype
    except (TypeError, ValueError, OverflowError):
        pass
    if dtype.kind in "iuf" and isinstance(value, Real) and _same_value(float(value), value):
        return "Float64" if isinstance(dtype, pd.api.extensions.ExtensionDtype) else np.dtype(float)
    return np.dtype(object)


def _edit_groups(queries: pd.DataFrame, edits: list[dict[Hashable, object]]) -> dict:
    """Separate edits that would change the dtype of a neighboring scenario."""
    known = set(queries.columns)
    groups: dict = {}
    cache: dict = {}
    for j, changes in enumerate(edits):
        widened = {}
        for feature, value in changes.items():
            if feature not in known:
                raise ValueError(f"Unknown feature {feature!r}. Use a complete column label.")
            dtype = queries[feature].dtype
            if isinstance(dtype, pd.CategoricalDtype) and value not in dtype.categories:
                raise ValueError(f"Unknown category {value!r} for {feature!r}.")
            key = (feature, type(value), value)
            if key not in cache:
                cache[key] = _edit_dtype(dtype, value)
            if cache[key] != dtype:
                widened[feature] = cache[key]
        groups.setdefault(frozenset(widened.items()), []).append(j)
    return groups


def _changed(fields: dict, i: int, edit: dict) -> bool:
    return any(
        not _same_value(fields[k].iat[i], v, typed=pd.api.types.is_object_dtype(fields[k].dtype))
        for k, v in edit.items()
    )


def _contexts(run: PredictionRun, batch_queries: bool) -> Iterable[list[int]]:
    inputs = run.explanation_inputs
    assert inputs is not None
    # Both the prepared scorer and its selected context must match.
    by_context: dict = {}
    for i, (scorer, positions) in enumerate(zip(inputs.predictors, run.context_positions)):
        context = positions if isinstance(positions, range) else tuple(positions)
        key = (id(scorer), context) if batch_queries else i
        by_context.setdefault(key, []).append(i)

    return by_context.values()


def _settings(
    points: list[int], edits: list[dict[Hashable, object]], n_rows: int
) -> Iterator[tuple[int, list[int]]]:
    """Avoid a lookup table when there are more queries than settings."""
    if len(points) <= n_rows:
        for j in points:
            yield j, [j]
        return
    # Different names can share a prediction. Only merge identical typed
    # replacements, never approximate numbers or different object tokens.
    aliases: dict = {}
    for j in points:
        key = frozenset((k, type(v), v, repr(v)) for k, v in edits[j].items())
        aliases.setdefault(key, []).append(j)
    for group in aliases.values():
        yield group[0], group


def _edited_rows(source: pd.DataFrame, edit: dict, widened: dict) -> pd.DataFrame:
    """Make an independent table with the lossless types chosen by _edit_groups."""
    rows = source.copy()
    for feature, value in edit.items():
        dtype = widened.get(feature, source[feature].dtype)
        if isinstance(dtype, np.dtype) and dtype.kind in "iuf":
            rows[feature] = np.full(len(rows), value, dtype=dtype)
        elif isinstance(dtype, pd.CategoricalDtype):
            code = dtype.categories.get_loc(value)
            rows[feature] = pd.Categorical.from_codes(np.full(len(rows), code), dtype=dtype)
        else:
            rows[feature] = pd.Series([value] * len(rows), index=rows.index, dtype=dtype)
    return rows


def _changed_rows(rows: pd.DataFrame, edit: dict, widened: dict) -> np.ndarray:
    """Compare in the original dtype only after lossless conversion was verified."""
    mask = np.zeros(len(rows), dtype=bool)
    for feature, value in edit.items():
        field = rows[feature]
        dtype = field.dtype
        if feature not in widened and isinstance(dtype, np.dtype) and dtype.kind in "iuf":
            mask |= field.to_numpy(copy=False) != np.asarray(value, dtype=dtype)
        elif feature not in widened and isinstance(dtype, pd.CategoricalDtype):
            mask |= field.array.codes != dtype.categories.get_loc(value)
        else:
            typed = pd.api.types.is_object_dtype(dtype)
            mask |= np.fromiter(
                (not _same_value(v, value, typed=typed) for v in field.array), bool, count=len(rows)
            )
    return mask


def _class_scores(frame: pd.DataFrame, labels: Sequence, index: pd.Index) -> np.ndarray:
    """Read a full probability matrix once when its columns already match."""
    if len(labels) == len(frame.columns) and list(frame.columns) == list(labels):
        if not frame.index.equals(index) or any(dtype.kind not in "iuf" for dtype in frame.dtypes):
            raise ValueError("Expected numeric probabilities aligned with the queries.")
        values = frame.to_numpy(dtype=float, copy=False, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError("Expected finite class probabilities.")
        return values
    return np.column_stack([numeric_scores(frame[k], index) for k in labels])


def _automatic(
    run: PredictionRun,
    labels: Sequence[Hashable | None],
    columns: pd.Index,
    edits: list[dict[Hashable, object]],
) -> Iterator[tuple[Hashable | None, pd.Series, pd.DataFrame]]:
    inputs = run.explanation_inputs
    assert inputs is not None
    queries = inputs.queries
    groups = _edit_groups(queries, edits)
    probabilities = inputs.probabilities
    if probabilities is None:
        if labels != [None]:
            raise ValueError("class_label is only available for classification.")
        original = numeric_scores(run.predictions, queries.index)[:, None]
    else:
        if any(k not in probabilities.columns for k in labels):
            raise ValueError("Unknown class label.")
        original = _class_scores(probabilities, labels, queries.index)
    scores = np.repeat(original[:, None, :], len(edits), axis=1)

    for indices in _contexts(run, True):
        predict = inputs.predictors[indices[0]]
        source = queries if len(indices) == len(queries) else queries.iloc[indices]
        positions = np.asarray(indices)
        for signature, points in groups.items():
            dtypes = dict(signature)
            for j, destinations in _settings(points, edits, len(indices)):
                edit = edits[j]
                changed = _changed_rows(source, edit, dtypes)
                if not changed.any():
                    continue
                # GPU kernels can depend on batch shape. Keep the exact query
                # group even when some rows already have the requested values.
                rows = _edited_rows(source, edit, dtypes)
                output = predict(rows)
                if probabilities is None:
                    values = numeric_scores(output, rows.index)[:, None]
                else:
                    values = _class_scores(output, labels, rows.index)
                if source is queries and len(destinations) == 1 and changed.all():
                    scores[:, j, :] = values
                else:
                    scores[positions[changed, None], destinations, :] = values[changed, None, :]

    for k, label in enumerate(labels):
        yield (
            label,
            pd.Series(original[:, k], index=queries.index, copy=True),
            pd.DataFrame(scores[:, :, k], index=queries.index, columns=columns),
        )


def _replay(
    run: PredictionRun,
    class_label: Hashable | None,
    columns: pd.Index,
    edits: list[dict[Hashable, object]],
    batch_queries: bool | Literal["auto"],
) -> tuple[pd.Series, pd.DataFrame]:
    inputs = run.explanation_inputs
    assert inputs is not None
    if isinstance(batch_queries, str) and batch_queries == "auto":
        _, baseline, frame = next(_automatic(run, [class_label], columns, edits))
        return baseline, frame
    if not isinstance(batch_queries, bool):
        raise ValueError('batch_queries must be False, True or "auto".')
    queries = inputs.queries
    groups = _edit_groups(queries, edits)
    fields = {key: queries[key] for key in dict.fromkeys(k for edit in edits for k in edit)}
    if inputs.probabilities is None:
        original = numeric_scores(run.predictions, queries.index)
    else:
        if class_label not in inputs.probabilities.columns:
            raise ValueError(f"Unknown class label {class_label!r}.")
        original = numeric_scores(inputs.probabilities[class_label], queries.index)
    scores = np.repeat(original[:, None], len(edits), axis=1)

    for indices in _contexts(run, batch_queries):
        target = PredictionTarget.select(run, indices[0], class_label)
        for signature, points in groups.items():
            dtypes = dict(signature)
            if batch_queries:
                # Match direct inference on one edit at a time. Keep unchanged
                # rows in mixed blocks to preserve the predictor's batch shape.
                for j in points:
                    for start in range(0, len(indices), 256):
                        block = indices[start : start + 256]
                        changed = np.array([_changed(fields, i, edits[j]) for i in block])
                        if not changed.any():
                            continue
                        rows = queries.iloc[block].reset_index(drop=True)
                        for feature, value in edits[j].items():
                            dtype = dtypes.get(feature, fields[feature].dtype)
                            rows[feature] = pd.Series([value] * len(block), dtype=dtype)
                        scores[np.asarray(block)[changed], j] = target.scores(rows)[changed]
                continue

            i = indices[0]
            pending = ((i, j) for j in points if _changed(fields, i, edits[j]))
            while batch := list(islice(pending, 256)):
                source, dest = zip(*batch)
                rows = queries.iloc[list(source)].reset_index(drop=True)
                for feature in dict.fromkeys(key for j in dest for key in edits[j]):
                    field = fields[feature]
                    values = [
                        edits[j][feature] if feature in edits[j] else field.iat[i] for i, j in batch
                    ]
                    dtype = dtypes.get(feature, field.dtype)
                    rows[feature] = pd.Series(values, dtype=dtype)
                scores[source, dest] = target.scores(rows)

    index = run.predictions.index
    return pd.Series(original, index=index, name="original", copy=True), pd.DataFrame(
        scores, index=index, columns=columns
    )
