"""Local query-feature attribution using the original prepared predictors."""

from numbers import Integral
from typing import Literal, TypedDict

import numpy as np
import pandas as pd

from ...core import PredictionRun
from . import estimators
from .maskers import numeric_scores, score_masks
from .result import ClassificationShapleyResult, ShapleyResult


class _Metadata(TypedDict):
    n_evaluations: int
    masker: str
    estimator: str
    n_permutations: int | None
    random_state: int | None
    background_size: int | None


class FeatureShapley:
    """Estimate query-feature contributions with each prediction context fixed."""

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
        self.masker: Literal["missing", "background"] = masker
        self.background: pd.DataFrame | None = None if background is None else background.copy()
        self.estimator: Literal["exact", "permutation"] = estimator
        self.n_permutations: int = int(n_permutations)
        self.random_state: int | None = random_state
        self.batch_size: int = int(batch_size)

    def explain(self, run: PredictionRun) -> ShapleyResult | ClassificationShapleyResult:
        """Explain a run created with retain_for_explanation=True."""
        inputs = run.explanation_inputs
        if inputs is None or run.predictions.empty:
            raise ValueError("Call predict_with_context on queries with retain_for_explanation=True.")
        queries = inputs.queries
        if len(inputs.predictors) != len(queries):
            raise ValueError("Expected one prepared predictor per query.")
        probabilities = inputs.probabilities
        expected = (
            numeric_scores(run.predictions, queries.index)[:, None]
            if probabilities is None
            else probabilities.to_numpy(dtype=float)
        )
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
        values = np.empty((*queries.shape, expected.shape[1]))
        errors = np.empty_like(values) if sampled else None
        bases = np.empty_like(expected)
        evaluations = 0
        full = (1 << width) - 1
        for pos, predict in enumerate(inputs.predictors):
            if sampled:
                orders = np.stack([rng.permutation(width) for _ in range(self.n_permutations)])
                masks = sorted({0, *(after for _, _, after in estimators.paths(orders))})
            else:
                masks = list(range(full + 1))

            def score(batch: pd.DataFrame) -> np.ndarray:
                result = predict(batch)
                if probabilities is None:
                    return numeric_scores(result, batch.index)[:, None]
                return result.to_numpy(dtype=float)

            scores, count = score_masks(
                queries.iloc[[pos]], score, masks, background, self.batch_size, expected.shape[1]
            )
            if not np.allclose(scores[full], expected[pos], rtol=1e-6, atol=1e-8):
                raise ValueError(f"Masked batch did not reproduce the prediction at query {pos}.")
            # Use the recorded value to avoid replay rounding drift.
            scores[full] = expected[pos]
            evaluations += count
            bases[pos] = scores[0]
            if sampled:
                assert errors is not None
                values[pos], errors[pos] = estimators.permutation(scores, orders)
            else:
                values[pos] = estimators.exact(scores, width)

        metadata: _Metadata = {
            "n_evaluations": evaluations,
            "masker": self.masker,
            "estimator": self.estimator,
            "n_permutations": self.n_permutations if sampled else None,
            "random_state": self.random_state if sampled else None,
            "background_size": None if background is None else len(background),
        }
        if probabilities is None:
            return ShapleyResult(
                values=pd.DataFrame(values[:, :, 0], index=queries.index, columns=queries.columns),
                base_values=pd.Series(bases[:, 0], index=queries.index, name="baseline"),
                predictions=run.predictions.copy(),
                standard_errors=None
                if errors is None
                else pd.DataFrame(errors[:, :, 0], index=queries.index, columns=queries.columns),
                **metadata,
            )

        columns = pd.MultiIndex.from_product(
            [probabilities.columns, queries.columns.to_flat_index()], names=["class", "feature"]
        )

        def class_feature_frame(array: np.ndarray) -> pd.DataFrame:
            return pd.DataFrame(
                array.transpose(0, 2, 1).reshape(len(queries), len(columns)),
                index=queries.index,
                columns=columns,
            )

        return ClassificationShapleyResult(
            values=class_feature_frame(values),
            base_values=pd.DataFrame(bases, index=queries.index, columns=probabilities.columns),
            predictions=probabilities.copy(),
            standard_errors=None if errors is None else class_feature_frame(errors),
            **metadata,
        )
