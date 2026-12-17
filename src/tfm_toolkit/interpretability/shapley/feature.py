"""Local query-feature attribution using the original prepared predictors."""

from numbers import Integral
from typing import Literal

import numpy as np
import pandas as pd

from ...core import PredictionRun
from . import estimators
from .maskers import numeric_scores, score_masks
from .result import ShapleyResult


class FeatureShapley:
    """Estimate query-feature contributions with each regression context fixed."""

    def __init__(
        self,
        *,
        masker: Literal["missing", "background"],
        background: pd.DataFrame | None = None,
        estimator: Literal["exact", "permutation"] = "permutation",
        n_permutations: int = 128,
        random_state: int | None = None,
        batch_size: int = 256,
    ) -> None:
        if masker not in ("missing", "background"):
            raise ValueError("Choose masker='missing' or 'background'.")
        if masker == "background":
            if not isinstance(background, pd.DataFrame) or background.empty:
                raise ValueError("Supply a nonempty background DataFrame.")
            if not background.columns.is_unique:
                raise ValueError("Background feature names must be unique.")
        elif background is not None:
            raise ValueError("Use masker='background' to supply reference rows.")
        if estimator not in ("exact", "permutation"):
            raise ValueError("Choose estimator='exact' or 'permutation'.")
        if not isinstance(n_permutations, Integral) or n_permutations < 2:
            raise ValueError("n_permutations must be at least 2 to estimate standard errors.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if random_state is not None and (
            isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None.")
        self.masker = masker
        self.background = None if background is None else background.copy()
        self.estimator = estimator
        self.n_permutations = int(n_permutations)
        self.random_state = random_state
        self.batch_size = int(batch_size)

    def explain(self, run: PredictionRun) -> ShapleyResult:
        """Explain a run created with retain_for_explanation=True."""
        inputs = run.explanation_inputs
        if inputs is None or run.predictions.empty:
            raise ValueError("Call predict_with_context on queries with retain_for_explanation=True.")
        queries = inputs.queries
        if len(inputs.predictors) != len(queries):
            raise ValueError("Expected one prepared predictor per query.")
        expected = numeric_scores(run.predictions, queries.index)
        width = queries.shape[1]
        sampled = self.estimator == "permutation"
        if not sampled and width > 10:
            raise ValueError("Exact Shapley supports at most 10 features. Use permutation.")
        background = self.background
        if background is not None:
            if set(background.columns) != set(queries.columns):
                raise ValueError("Background columns must match query features.")
            background = background.reindex(columns=queries.columns)

        rng = np.random.default_rng(self.random_state)
        values = np.empty(queries.shape)
        errors = np.empty_like(values) if sampled else None
        bases = np.empty(len(queries))
        evaluations = 0
        full = (1 << width) - 1
        for pos, predict in enumerate(inputs.predictors):
            if sampled:
                orders = np.stack([rng.permutation(width) for _ in range(self.n_permutations)])
                masks = sorted({0, *(after for _, _, after in estimators.paths(orders))})
            else:
                masks = list(range(full + 1))
            scores, count = score_masks(
                queries.iloc[[pos]], predict, masks, background, self.batch_size
            )
            if not np.isclose(scores[full], expected[pos], rtol=1e-6, atol=1e-8):
                raise ValueError(f"Masked batch did not reproduce the prediction at query {pos}.")
            # Use the recorded value to avoid replay rounding drift.
            scores[full] = expected[pos]
            evaluations += count
            bases[pos] = scores[0]
            if sampled:
                values[pos], errors[pos] = estimators.permutation(scores, orders)
            else:
                values[pos] = estimators.exact(scores, width)

        return ShapleyResult(
            values=pd.DataFrame(values, index=queries.index, columns=queries.columns),
            base_values=pd.Series(bases, index=queries.index, name="baseline"),
            predictions=run.predictions.copy(),
            standard_errors=None if errors is None else pd.DataFrame(
                errors, index=queries.index, columns=queries.columns
            ),
            n_evaluations=evaluations,
            masker=self.masker,
            estimator=self.estimator,
            n_permutations=self.n_permutations if sampled else None,
            random_state=self.random_state if sampled else None,
            background_size=None if background is None else len(background),
        )
