"""Shared prediction interface for tabular foundation models."""

from collections.abc import Callable
from typing import cast

import numpy as np
import pandas as pd

from .protocols import Backend, ContextPolicy, PredictBatch, PredictClasses, SelectContext
from .run import ExplanationInputs, PredictionRun


class Predictor:
    """Bind a backend to labeled context and optionally select rows per query.

    Fit prepares inference context. Predict returns a Series in query order,
    including when query index labels repeat.
    """

    def __init__(self, *, backend: Backend, context_policy: ContextPolicy | None = None) -> None:
        self.backend = backend
        self.context_policy = context_policy
        self._context: tuple[pd.DataFrame, pd.Series] | None = None
        self._predict_full: PredictBatch | None = None
        self._select_context: SelectContext | None = None

    def fit(self, X_context: pd.DataFrame, y_context: pd.Series) -> "Predictor":
        """Store aligned context rows and prepare the backend or context policy."""
        if X_context.empty or not X_context.columns.is_unique:
            raise ValueError("X_context must contain rows and unique feature column names.")
        if not isinstance(y_context, pd.Series) or not y_context.index.equals(X_context.index):
            raise ValueError("y_context must be a pandas Series with the same index as X_context.")
        if y_context.isna().any():
            raise ValueError("y_context must contain non-missing labels.")

        features, labels = X_context.copy(), y_context.copy()
        predict_full = None
        select_context = None
        if self.context_policy is None:
            predict_full = self.backend.prepare(features, labels)
        else:
            select_context = self.context_policy.prepare(features, labels)

        self._context = features, labels
        self._predict_full = predict_full
        self._select_context = select_context
        return self

    def predict(self, X_query: pd.DataFrame) -> pd.Series:
        """Return one prediction for each row in X_query."""
        return self.predict_with_context(X_query).predictions

    def predict_with_context(
        self, X_query: pd.DataFrame, *, retain_for_explanation: bool = False
    ) -> PredictionRun:
        """Return predictions and row positions in the fitted context table.

        Retention keeps queries and one prepared predictor per distinct context.
        """
        if self._context is None:
            raise ValueError("Call fit(X_context, y_context) before predict(X_query).")

        task = getattr(self.backend, "task", None)
        if retain_for_explanation and task not in ("classification", "regression"):
            raise ValueError("Explanation requires a classification or regression backend.")

        features, labels = self._context
        if not X_query.columns.is_unique or set(X_query.columns) != set(features.columns):
            raise ValueError("X_query must contain exactly the context feature columns.")
        queries = X_query.reindex(columns=features.columns)
        if queries.empty:
            return PredictionRun(pd.Series(index=queries.index, dtype=object, name="prediction"), ())

        classes = None
        if retain_for_explanation and task == "classification":
            classes = pd.Index(labels.unique(), name="class", tupleize_cols=False)

        if self._predict_full is not None:
            predictions = _predict_in_order(self._predict_full, queries).rename("prediction")
            positions = range(len(features))
            inputs = None
            if retain_for_explanation:
                scorer: Callable[[pd.DataFrame], pd.Series | pd.DataFrame] = self._predict_full
                probabilities = None
                if classes is not None:
                    score_probabilities = _probability_scorer(self._predict_full, classes, classes)
                    probabilities = score_probabilities(queries)
                    scorer = score_probabilities
                inputs = ExplanationInputs(
                    queries.copy(),
                    (scorer,) * len(queries),
                    probabilities,
                    (features, labels),
                    self.backend.prepare,
                )
            return PredictionRun(predictions, (positions,) * len(queries), inputs)

        assert self._select_context is not None
        selections = list(self._select_context(queries))
        if len(selections) != len(queries):
            raise ValueError("The context policy must return one selection per query.")

        groups: dict[tuple[int, ...], list[int]] = {}
        for query_position, selection in enumerate(selections):
            groups.setdefault(selection, []).append(query_position)

        prepared = {}
        predictions = []
        probability_groups = []
        for context_positions, query_positions in groups.items():
            rows = list(context_positions)
            predict_batch = self.backend.prepare(features.iloc[rows], labels.iloc[rows])
            if classes is not None:
                context_classes = pd.Index(labels.iloc[rows].unique(), tupleize_cols=False)
                scorer = _probability_scorer(predict_batch, context_classes, classes)
                prepared[context_positions] = scorer
                probability_groups.append(
                    scorer(queries.iloc[query_positions]).set_axis(query_positions)
                )
            elif retain_for_explanation:
                prepared[context_positions] = predict_batch
            result = _predict_in_order(predict_batch, queries.iloc[query_positions])
            predictions.append(pd.Series(result.array, index=query_positions))

        combined = pd.concat(predictions).sort_index()
        inputs = None
        if retain_for_explanation:
            probabilities = None
            if probability_groups:
                probabilities = pd.concat(probability_groups).sort_index().set_axis(queries.index)
            inputs = ExplanationInputs(
                queries.copy(),
                tuple(prepared[rows] for rows in selections),
                probabilities,
                (features, labels),
                self.backend.prepare,
            )
        return PredictionRun(
            pd.Series(combined.array, index=queries.index, name="prediction"),
            tuple(selections),
            inputs,
        )


def _predict_in_order(predict_batch: PredictBatch, queries: pd.DataFrame) -> pd.Series:
    result = predict_batch(queries)
    if not isinstance(result, pd.Series) or not result.index.equals(queries.index):
        raise ValueError("Backend must return a pandas Series with the same index as its queries.")
    return result


def _probability_scorer(
    predict: PredictBatch, context_classes: pd.Index, classes: pd.Index
) -> Callable[[pd.DataFrame], pd.DataFrame]:
    if not callable(getattr(predict, "predict_proba", None)):
        raise ValueError("Classification explanations require a prepared predictor with predict_proba.")

    def score(queries: pd.DataFrame) -> pd.DataFrame:
        result = cast(PredictClasses, predict).predict_proba(queries)
        if (
            not isinstance(result, pd.DataFrame)
            or not result.index.equals(queries.index)
            or not result.columns.is_unique
            or len(result.columns) != len(context_classes)
            or not context_classes.isin(result.columns).all()
        ):
            raise ValueError(
                "predict_proba must return a DataFrame aligned to query rows and fitted classes."
            )
        if any(dtype.kind not in "iuf" for dtype in result.dtypes):
            raise ValueError("predict_proba must return real numeric probabilities.")
        values = result.to_numpy(dtype=float, na_value=np.nan)
        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 1).any()
            or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6)
        ):
            raise ValueError("predict_proba must return finite probabilities in [0, 1] summing to one.")
        return result.reindex(columns=classes, fill_value=0.0)

    return score
