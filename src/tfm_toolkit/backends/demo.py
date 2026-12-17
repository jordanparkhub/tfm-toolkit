"""Offline backend shared by examples, tests and benchmarks."""

import pandas as pd


class ContextMean:
    """Offline demo backend that returns the mean label of its context."""

    task = "regression"

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series):
        mean = y_context.mean()

        def predict(X_query: pd.DataFrame) -> pd.Series:
            return pd.Series(mean, index=X_query.index)

        return predict
