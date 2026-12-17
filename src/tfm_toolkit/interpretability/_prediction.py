"""Select a single query and scalar output from a retained prediction."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from ..core import PredictionRun
from ..core.predictor import _probability_scorer
from ..core.run import ExplanationInputs
from .shapley.maskers import numeric_scores


@dataclass(frozen=True)
class PredictionTarget:
    run: PredictionRun
    inputs: ExplanationInputs
    position: int
    class_label: object
    prediction: float

    @classmethod
    def select(cls, run, query_position, class_label):
        inputs = run.explanation_inputs
        if inputs is None or run.predictions.empty:
            raise ValueError("Use predict_with_context(..., retain_for_explanation=True).")
        if query_position is None and len(run.predictions) == 1:
            query_position = 0
        if (
            isinstance(query_position, bool)
            or not isinstance(query_position, Integral)
            or not 0 <= query_position < len(run.predictions)
        ):
            raise ValueError("Choose a valid query_position (required for multiple queries).")

        recorded = run.predictions.iloc[query_position]
        if inputs.probabilities is None:
            if class_label is not None:
                raise ValueError("class_label is only available for classification.")
        else:
            if class_label is None:
                class_label = recorded
            if class_label not in inputs.probabilities.columns:
                raise ValueError(f"Unknown class label {class_label!r}.")
            column = inputs.probabilities.columns.get_loc(class_label)
            recorded = inputs.probabilities.iloc[query_position, column]
        return cls(run, inputs, query_position, class_label, float(recorded))

    @property
    def query(self):
        return self.inputs.queries.iloc[[self.position]]

    @property
    def context_positions(self):
        return self.run.context_positions[self.position]

    def scores(self, rows: pd.DataFrame) -> np.ndarray:
        return self._scores(self.inputs.predictors[self.position](rows), rows.index)

    def score_context(self, positions) -> float:
        if self.inputs.context is None or self.inputs.prepare_context is None:
            raise ValueError("This run has no retained context. Create a new PredictionRun.")
        if not positions:
            raise ValueError("The context would be empty.")
        features, labels = self.inputs.context
        labels = labels.iloc[list(positions)]
        probabilities = self.inputs.probabilities
        if probabilities is not None and labels.nunique() < 2:
            raise ValueError("The context would have fewer than two classes.")
        predict = self.inputs.prepare_context(features.iloc[list(positions)], labels)
        if probabilities is not None:
            classes = pd.Index(labels.unique(), tupleize_cols=False)
            predict = _probability_scorer(predict, classes, probabilities.columns)
        query = self.query
        return float(self._scores(predict(query), query.index)[0])

    def _scores(self, output, index) -> np.ndarray:
        if self.inputs.probabilities is not None:
            output = output.iloc[:, output.columns.get_loc(self.class_label)]
        return numeric_scores(output, index)
