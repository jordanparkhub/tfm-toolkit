"""Explore a retained prediction one question at a time."""

from collections.abc import Hashable, Iterable, Mapping, Sequence
from copy import deepcopy
from typing import Literal

import numpy as np
import pandas as pd

from ..core import PredictionRun
from ._prediction import PredictionTarget
from .context_effects import ContextEffects, _validate_positions, context_effects
from .counterfactuals import Counterfactual, _search
from .dashboard import PredictionDashboard, _view
from .feature_effects import _default_grid, _response, _response_grids, feature_contributions
from .shapley import FeatureShapley


def analyze(
    run: PredictionRun,
    *,
    query_position: int | None = None,
    class_label: Hashable | None = None,
    explainer: FeatureShapley | None = None,
    feature_labels: Mapping[Hashable, str] | None = None,
) -> "PredictionAnalysis":
    """Select one retained prediction without running inference. Start a new session for a new output."""
    selected = PredictionTarget.select(run, query_position, class_label)
    return PredictionAnalysis(selected, explainer, feature_labels)


class PredictionAnalysis:
    """Session-local results for one query, class and fixed model. Call analyze() to create one."""

    def __init__(self, selected, explainer, labels):
        self._selected = selected
        self._explainer = explainer
        self._labels = dict(labels or {})
        self._settings = dict(query_position=selected.position, class_label=selected.class_label)
        self._attribution = None
        self._curves = {}
        self._scores = {}
        self._removals = None
        self._search = None

    @property
    def prediction(self) -> float:
        return self._selected.prediction

    def _score(self, rows):
        # Preserve column dtypes and scalar types (e.g. True vs 1) across batches.
        schema = tuple(rows.dtypes)
        keys = [
            (schema, tuple((type(x), x) for x in row)) for row in rows.itertuples(index=False, name=None)
        ]
        try:
            missing = {key: i for i, key in enumerate(keys) if key not in self._scores}
        except TypeError:  # Unhashable object-valued cells cannot be cached safely.
            return self._selected.scores(rows)
        if missing:
            batch = rows.iloc[list(missing.values())].reset_index(drop=True)
            self._scores.update(zip(missing, self._selected.scores(batch)))
        return np.array([self._scores[key] for key in keys])

    def _view(self, **parts):
        return _view(self._selected, self._labels, **parts)

    def feature_effects(self) -> PredictionDashboard:
        """Compute feature attribution once. Use feature_response for input edits."""
        if self._attribution is None:
            self._attribution = feature_contributions(
                self._selected.run,
                explainer=self._explainer,
                **self._settings,
            )
        return self._view(attribution=self._attribution, result=deepcopy(self._attribution))

    def feature_response(self, feature: Hashable, values: Iterable | None = None) -> PredictionDashboard:
        """Vary one input at fixed context. Default to a grid from the selected context."""
        selected = self._selected
        if feature not in selected.query.columns:
            raise ValueError(f"Unknown feature {feature!r}.")
        if values is None:
            if selected.inputs.context is not None:
                column = selected.inputs.context[0][feature].iloc[list(selected.context_positions)]
                values = _default_grid(column, selected.query[feature].iloc[0])
            if not values:
                raise ValueError(f"Supply explicit values for feature {feature!r}.")
        curve = _response(selected, feature, values, score=self._score)
        self._curves[feature] = curve
        return self._view(curves={feature: curve}, result=curve.copy())

    def context_effects(self, row_positions: Sequence[int] | None = None) -> PredictionDashboard:
        """Remove selected rows individually. Default to the first eight for bounded replay."""
        selected = self._selected
        positions = tuple(selected.context_positions[:8] if row_positions is None else row_positions)
        _validate_positions(positions, selected.context_positions)
        known = set() if self._removals is None else set(self._removals.context_position)
        missing = [p for p in positions if p not in known]
        if missing or self._removals is None:
            new = context_effects(selected.run, row_positions=missing, **self._settings).removals
            self._removals = pd.concat([self._removals, new], ignore_index=True)
        rows = self._removals.set_index("context_position").loc[list(positions)].reset_index()
        result = ContextEffects(self.prediction, selected.class_label, rows)
        return self._view(removals=rows, result=result)

    def counterfactuals(
        self,
        *,
        target: float,
        allowed_values: Mapping[Hashable, Iterable],
        direction: Literal["at_least", "at_most"] = "at_most",
        max_evaluations: int = 1024,
        top_k: int = 5,
    ) -> PredictionDashboard:
        """Search allowed edits at fixed context. The budget counts cached edits too."""
        trace: list[Counterfactual] = []
        result = _search(
            self._selected,
            target,
            direction,
            allowed_values,
            max_evaluations,
            top_k,
            score=self._score,
            trace=trace,
        )
        trace.sort(key=lambda item: (len(item.changes), item.distance))
        self._search = (target, direction, top_k, result, trace)
        return self._view(search=self._search, result=deepcopy(result))

    def dashboard(self) -> PredictionDashboard:
        """Snapshot completed analyses, using the latest grid per feature and latest search."""
        return self._view(
            attribution=self._attribution,
            curves=self._curves,
            removals=self._removals,
            search=self._search,
        )


def prediction_dashboard(
    run: PredictionRun,
    *,
    query_position: int | None = None,
    class_label: Hashable | None = None,
    features: Mapping[Hashable, Iterable] | Sequence[Hashable] | None = None,
    row_positions: Sequence[int] | None = None,
    target: float | None = None,
    direction: Literal["at_least", "at_most"] = "at_most",
    allowed_values: Mapping[Hashable, Iterable] | None = None,
    max_evaluations: int = 1024,
    explainer: FeatureShapley | None = None,
    feature_labels: Mapping[Hashable, str] | None = None,
) -> PredictionDashboard:
    """Build a dashboard for a single regression output or class probability.

    By default, evaluate removal of the first eight selected rows. Supply
    both target and allowed_values to include a counterfactual search.
    """
    if (target is None) != (allowed_values is None):
        raise ValueError("Supply both target and allowed_values for counterfactual search.")
    session = analyze(
        run,
        query_position=query_position,
        class_label=class_label,
        explainer=explainer,
        feature_labels=feature_labels,
    )
    attribution = session.feature_effects().result
    for name, values in _response_grids(session._selected, attribution, features).items():
        session.feature_response(name, values)
    session.context_effects(row_positions)
    if target is not None and allowed_values is not None:
        session.counterfactuals(
            target=target,
            direction=direction,
            allowed_values=allowed_values,
            max_evaluations=max_evaluations,
        )
    return session.dashboard()
