"""Attribute one prediction and evaluate changes to its input values."""

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..core import PredictionRun
from ._prediction import PredictionTarget
from .shapley import FeatureShapley


@dataclass(frozen=True)
class FeatureContributions:
    prediction: float
    baseline: float
    contributions: pd.Series
    standard_errors: pd.Series | None
    class_label: object


@dataclass(frozen=True)
class FeatureEffects:
    attribution: FeatureContributions
    response_curves: dict[Hashable, pd.DataFrame]


def feature_contributions(
    run: PredictionRun,
    *,
    query_position: int | None = None,
    class_label: Hashable | None = None,
    explainer: FeatureShapley | None = None,
) -> FeatureContributions:
    """Attribute a single prediction to its query features."""
    target = PredictionTarget.select(run, query_position, class_label)
    inputs = target.inputs
    probabilities = inputs.probabilities
    if probabilities is not None:
        column = probabilities.columns.get_loc(target.class_label)
        probabilities = probabilities.iloc[[target.position], [column]]
        predict = inputs.predictors[target.position]

        def score(rows):
            return predict(rows).iloc[:, [column]]
    else:
        score = inputs.predictors[target.position]

    selected = replace(
        inputs,
        queries=target.query,
        predictors=(score,),
        probabilities=probabilities,
    )
    one_query = PredictionRun(
        run.predictions.iloc[[target.position]],
        (target.context_positions,),
        selected,
    )
    if explainer is None:
        replay_context = inputs.context
        if replay_context is None:
            explainer = FeatureShapley(masker="missing", random_state=0)
        else:
            rows = replay_context[0].iloc[list(target.context_positions)]
            donors = rows.sample(n=min(len(rows), 16), random_state=0)
            explainer = FeatureShapley(masker="background", background=donors, random_state=0)
    result = explainer.explain(one_query)
    contributions = result.values.iloc[0]
    errors = None if result.standard_errors is None else result.standard_errors.iloc[0]
    if probabilities is None:
        baseline = result.base_values.iloc[0]
    else:
        baseline = result.base_values.iloc[0, 0]
        contributions = contributions.droplevel("class")
        if errors is not None:
            errors = errors.droplevel("class")
    return FeatureContributions(
        target.prediction, float(baseline), contributions, errors, target.class_label
    )


def feature_response(
    run: PredictionRun,
    feature: Hashable,
    values: Iterable,
    *,
    query_position: int | None = None,
    class_label: Hashable | None = None,
) -> pd.DataFrame:
    """Score a series of values for one feature at fixed context."""
    target = PredictionTarget.select(run, query_position, class_label)
    return _response(target, feature, values)


def _response(target, feature, values, *, score=None):
    query = target.query
    if feature not in query.columns:
        raise ValueError(f"Unknown feature {feature!r}.")
    values = list(values)
    if not values:
        raise ValueError("Supply at least one value to evaluate.")
    rows = query.iloc[np.zeros(len(values), dtype=int)].reset_index(drop=True)
    rows[feature] = values
    scores = target.scores(rows) if score is None else score(rows)
    return pd.DataFrame({"value": values, "prediction": scores, "change": scores - target.prediction})


def feature_effects(
    run: PredictionRun,
    *,
    features: Mapping[Hashable, Iterable] | Sequence[Hashable] | None = None,
    query_position: int | None = None,
    class_label: Hashable | None = None,
    explainer: FeatureShapley | None = None,
) -> FeatureEffects:
    """Combine attribution with response curves for the same query and output."""
    target = PredictionTarget.select(run, query_position, class_label)
    attribution = feature_contributions(
        run,
        query_position=target.position,
        class_label=target.class_label,
        explainer=explainer,
    )
    grids = _response_grids(target, attribution, features)
    return FeatureEffects(
        attribution, {feature: _response(target, feature, values) for feature, values in grids.items()}
    )


def _response_grids(target, attribution, features):
    grids = {}
    if isinstance(features, Mapping):
        grids = features
    else:
        context = target.inputs.context
        if context is None and features is not None:
            raise ValueError("Supply a mapping of features to values when context is unavailable.")
        if context is not None:
            rows = context[0].iloc[list(target.context_positions)]
            if features is None:
                ranked = attribution.contributions.abs().sort_values(ascending=False, kind="stable")
                for feature in ranked.index:
                    column = rows[feature]
                    if (
                        pd.api.types.is_numeric_dtype(column)
                        and not pd.api.types.is_complex_dtype(column)
                        and not pd.api.types.is_bool_dtype(column)
                    ):
                        values = _default_grid(column, target.query[feature].iloc[0])
                        if values:
                            grids[feature] = values
                            break
            else:
                if isinstance(features, (str, bytes)):
                    features = [features]
                for feature in features:
                    if feature not in rows.columns:
                        raise ValueError(f"Unknown feature {feature!r}.")
                    values = _default_grid(rows[feature], target.query[feature].iloc[0])
                    if not values:
                        raise ValueError(f"Supply explicit values for feature {feature!r}.")
                    grids[feature] = values
    return grids


def _default_grid(column: pd.Series, current) -> list:
    observed = column.dropna().unique()
    if pd.api.types.is_complex_dtype(column):
        return []
    if pd.api.types.is_numeric_dtype(column):
        observed = np.sort(observed[np.isfinite(observed)])
        if not len(observed):
            return []
        points = np.linspace(0, len(observed) - 1, min(9, len(observed))).astype(int)
        numeric_values = set(observed[points])
        if not pd.isna(current) and np.isfinite(current):
            numeric_values.add(current)
        return sorted(numeric_values)
    values = list(observed[:9])
    if not pd.isna(current) and current not in values:
        values.append(current)
    return values
