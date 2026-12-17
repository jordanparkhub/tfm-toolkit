"""Shared prediction interface for tabular foundation models."""

import pandas as pd

from .protocols import Backend, ContextPolicy, PredictBatch, SelectContext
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

        Retention keeps queries and one regression predictor per distinct context.
        """
        if self._context is None:
            raise ValueError("Call fit(X_context, y_context) before predict(X_query).")

        if retain_for_explanation and getattr(self.backend, "task", None) != "regression":
            raise ValueError("Explanation requires a backend declaring task='regression'.")

        features, labels = self._context
        if not X_query.columns.is_unique or set(X_query.columns) != set(features.columns):
            raise ValueError("X_query must contain exactly the context feature columns.")
        queries = X_query.reindex(columns=features.columns)
        if queries.empty:
            return PredictionRun(pd.Series(index=queries.index, dtype=object, name="prediction"), ())

        if self._predict_full is not None:
            predictions = _predict_in_order(self._predict_full, queries).rename("prediction")
            positions = range(len(features))
            inputs = None
            if retain_for_explanation:
                inputs = ExplanationInputs(queries.copy(), (self._predict_full,) * len(queries))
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
        for context_positions, query_positions in groups.items():
            rows = list(context_positions)
            predict_batch = self.backend.prepare(features.iloc[rows], labels.iloc[rows])
            if retain_for_explanation:
                prepared[context_positions] = predict_batch
            result = _predict_in_order(predict_batch, queries.iloc[query_positions])
            predictions.append(pd.Series(result.array, index=query_positions))

        combined = pd.concat(predictions).sort_index()
        inputs = None
        if retain_for_explanation:
            inputs = ExplanationInputs(queries.copy(), tuple(prepared[rows] for rows in selections))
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
