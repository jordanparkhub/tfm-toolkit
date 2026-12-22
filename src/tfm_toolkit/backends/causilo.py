"""Optional local Causilo adapter."""

import os
from typing import Any, Literal

import pandas as pd

from ..core.protocols import PredictBatch


class Causilo:
    """Prepare a local Causilo 1.5.1 estimator for a labeled context."""

    def __init__(self, task: Literal["classification", "regression"], **model_options: Any) -> None:
        if task not in ("classification", "regression"):
            raise ValueError("Causilo task must be 'classification' or 'regression'.")
        self.task = task
        self.model_options = model_options

    @staticmethod
    def enable_deterministic_cuda() -> None:
        """Opt a dedicated worker into deterministic CUDA operations before fitting.

        Call once before CUDA initialization. The cuBLAS workspace and PyTorch
        algorithm settings affect the whole process. They can increase latency
        and cause unsupported operations to raise. Recheck predictions on the
        chosen hardware with the same fitted estimator and input shape.
        """
        import torch

        if torch.cuda.is_initialized():
            raise RuntimeError("Start a fresh worker and configure reproducibility before using CUDA.")
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8") != ":4096:8":
            raise RuntimeError("Use a worker with CUBLAS_WORKSPACE_CONFIG=:4096:8 or unset it first.")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series) -> PredictBatch:
        if self.task == "classification" and y_context.nunique() < 2:
            raise ValueError(
                "Causilo classification needs at least two classes in the selected "
                "context. Increase n_neighbors or use the full context."
            )

        try:
            from causilo import CausiloClassifier, CausiloRegressor
        except ModuleNotFoundError as error:
            if error.name != "causilo":
                raise
            raise ImportError(
                "Install the Causilo extra with python -m pip install -e '.[causilo]'."
            ) from error

        estimator_class = CausiloClassifier if self.task == "classification" else CausiloRegressor
        estimator = estimator_class(**self.model_options)
        estimator.fit(X_context, y_context)

        if self.task == "classification":
            return _PreparedClassifier(estimator)

        def predict(X_query: pd.DataFrame) -> pd.Series:
            return pd.Series(estimator.predict(X_query), index=X_query.index, name="prediction")

        return predict


class _PreparedClassifier:
    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def __call__(self, X_query: pd.DataFrame) -> pd.Series:
        return pd.Series(self.estimator.predict(X_query), index=X_query.index, name="prediction")

    def predict_proba(self, X_query: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            self.estimator.predict_proba(X_query),
            index=X_query.index,
            columns=self.estimator.classes_,
        )
