"""Explore feature and context effects with a small offline prediction."""

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.context_engineering import NearestContext
from tfm_toolkit.interpretability import (
    context_contributions,
    context_effects,
    counterfactuals,
    feature_effects,
)


class DemoRegressor:
    task = "regression"

    def prepare(self, features, labels):
        offset = labels.mean()

        def predict(rows):
            return offset + 2 * rows["temperature"] - rows["pressure"]

        return predict


if __name__ == "__main__":
    history = pd.DataFrame({"temperature": [2, 3, 4, 9], "pressure": [1, 1, 2, 2]})
    labels = pd.Series([1, 2, 5, 9])
    query = pd.DataFrame({"temperature": [3], "pressure": [1]})
    predictor = Predictor(
        backend=DemoRegressor(), context_policy=NearestContext(3, similarity_columns=["temperature"])
    ).fit(history, labels)
    run = predictor.predict_with_context(query, retain_for_explanation=True)

    features = feature_effects(run, features={"temperature": [2, 3, 4, 5]})
    print(features.attribution)
    print(features.response_curves["temperature"])
    print(context_effects(run).removals)
    print(context_contributions(run, reference_positions=[0]).contributions)
    print(
        counterfactuals(
            run,
            target=10,
            direction="at_least",
            allowed_values={"temperature": [2, 3, 4, 5], "pressure": [1, 2]},
        ).candidates
    )
