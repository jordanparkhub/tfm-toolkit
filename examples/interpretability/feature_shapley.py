"""Explain two predictions with different nearest contexts, entirely offline."""

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.context_engineering import NearestContext
from tfm_toolkit.interpretability import FeatureShapley


class DemoRegression:
    """Add a feature interaction to the selected mean label."""

    task = "regression"

    def prepare(self, features, labels):
        offset = labels.mean()

        def predict(queries):
            x = queries["x"].fillna(0)
            y = queries["y"].fillna(0)
            return offset + x + x * y

        return predict


def main() -> None:
    context = pd.DataFrame({"x": [0, 2, 8, 10], "y": [1, 2, 3, 4]})
    labels = pd.Series([-2, -2, 2, 2])
    queries = pd.DataFrame({"x": [2, 8], "y": [4, 1]})
    predictor = Predictor(
        backend=DemoRegression(),
        context_policy=NearestContext(n_neighbors=2, similarity_columns=["x"]),
    ).fit(context, labels)
    run = predictor.predict_with_context(queries, retain_for_explanation=True)

    for explainer in [
        FeatureShapley(masker="missing", estimator="exact"),
        FeatureShapley(
            masker="background",
            background=context,
            estimator="permutation",
            n_permutations=128,
            random_state=42,
        ),
    ]:
        result = explainer.explain(run)
        np.testing.assert_allclose(result.values.sum(axis=1) + result.base_values, result.predictions)
        print(result.masker, result.estimator)
        print(pd.concat([result.base_values, result.values, result.predictions], axis=1))


if __name__ == "__main__":
    main()
