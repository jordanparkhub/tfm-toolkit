"""Compare a grid and named scenarios with two different retained contexts."""

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.context_engineering import NearestContext
from tfm_toolkit.interpretability import analyze, partial_dependence, what_if


class DemoRegressor:
    task = "regression"

    def prepare(self, features, labels):
        offset = labels.mean()

        def predict(rows):
            return offset + rows["temperature"] * rows["pressure"]

        return predict


if __name__ == "__main__":
    history = pd.DataFrame({"temperature": [0, 10], "pressure": [2, 3]})
    queries = pd.DataFrame({"temperature": [1, 9], "pressure": [2, 3]}, index=["A", "B"])
    predictor = Predictor(
        backend=DemoRegressor(), context_policy=NearestContext(1, similarity_columns=["temperature"])
    ).fit(history, pd.Series([2, 12]))
    run = predictor.predict_with_context(queries, retain_for_explanation=True)

    curve = partial_dependence(run, {"temperature": [1, 5, 9]})
    print(curve.context_positions)
    print(curve.individual)
    print(curve.average)

    surface = partial_dependence(run, {"temperature": [1, 5, 9], "pressure": [2, 3]})
    print(surface.average.unstack("pressure"))

    scenarios = what_if(
        run, {"temperature only": {"temperature": 5}, "both": {"temperature": 5, "pressure": 2}}
    )
    print(scenarios.original)
    print(scenarios.predictions)
    print(scenarios.changes)

    # The demo scores rows independently. Pack edits for each query.
    packed = what_if(run, scenarios.scenarios, batch_queries=False)
    pd.testing.assert_frame_equal(packed.predictions, scenarios.predictions)

    # Both names request the same edit. Reuse is local to each original context.
    edits = {**scenarios.scenarios, "same as first": {"temperature": 5}}
    automatic = what_if(run, edits, batch_queries="auto")
    pd.testing.assert_series_equal(
        automatic.predictions["temperature only"],
        automatic.predictions["same as first"],
        check_names=False,
    )
    session = analyze(run, query_position=0)
    session.feature_response("temperature", [1, 5, 9])
    offers = session.what_if(scenarios.scenarios)
    pd.testing.assert_frame_equal(offers.result.changes, scenarios.changes.iloc[:1])
