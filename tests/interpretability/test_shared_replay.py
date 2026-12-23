"""Cross-API contracts for one retained prediction and its original context."""

import pandas as pd
import pytest

from tfm_toolkit import Predictor
from tfm_toolkit.interpretability import (
    analyze,
    counterfactuals,
    feature_response,
    partial_dependence,
    what_if,
    what_if_by_class,
)

from .test_auto_responses import BatchRegressor
from .test_edit_rules import Classifier


def retained(backend, table):
    return (
        Predictor(backend=backend)
        .fit(table, pd.Series([0] * len(table), index=table.index))
        .predict_with_context(table, retain_for_explanation=True)
    )


def test_scenario_is_independent_of_its_neighbors_and_order():
    run = retained(BatchRegressor(), pd.DataFrame({"x": [1, 9]}))
    for xs in ([5], [5, 6], [7, 5, 6]):
        edits = {str(x): {"x": x} for x in xs}
        result = what_if(run, edits)
        assert result.changes["5"].tolist() == [4, -4]
        assert partial_dependence(run, {"x": xs}).individual[5].tolist() == [25, 26]
        assert (
            feature_response(run, "x", xs, query_position=1).set_index("value").at[5, "prediction"] == 26
        )
    cf = counterfactuals(
        run, query_position=1, target=26, direction="at_most", allowed_values={"x": [5]}
    )
    assert cf.candidates[0].prediction == 26


def test_counterfactual_must_pass_what_if_at_the_same_precision():
    class Backend:
        task = "regression"

        def prepare(self, x, y):
            return lambda q: q.x + 1

    run = retained(Backend(), pd.DataFrame({"x": pd.Series([2**24], dtype="float32")}))
    value = 2**24 + 4
    assert feature_response(run, "x", [2**24, value]).change.tolist() == [0, 4]
    assert what_if(run, {"edit": {"x": value}}).predictions.iat[0, 0] == value
    assert not counterfactuals(
        run, target=value + 1, direction="at_least", allowed_values={"x": [value]}
    ).candidates


def test_category_replay_and_session_cache():
    calls = []

    class Backend:
        task = "regression"

        def prepare(self, x, y):
            def predict(q):
                calls.append(len(q))
                return q.x.cat.codes.astype(float)

            return predict

    run = retained(Backend(), pd.DataFrame({"x": pd.Categorical(["a"], categories=["a", "b"])}))
    assert feature_response(run, "x", ["b"]).prediction.tolist() == [1]
    session = analyze(run)
    calls.clear()
    session.feature_response("x", ["b"])
    cf = session.counterfactuals(target=1, direction="at_least", allowed_values={"x": ["b"]})
    result = session.what_if({"<offer>": cf.result.candidates[0].changes})
    assert result.result.predictions.iat[0, 0] == 1
    assert calls == [1]
    assert session.dashboard()._data["scenarios"][0]["name"] == "<offer>"
    assert "<offer>" not in result.to_html()
    with pytest.raises(ValueError, match="rejected"):
        session.what_if({"bad": {"x": "b"}}, validate_edit=lambda rows: rows.x.eq("a"))


def test_metadata_does_not_alias_across_classes():
    run = (
        Predictor(backend=Classifier())
        .fit(pd.DataFrame({"price": [1, 2]}), pd.Series(["a", "b"]))
        .predict_with_context(pd.DataFrame({"price": [1]}), retain_for_explanation=True)
    )
    result = what_if_by_class(run, {"offer": {"price": 3}})
    result["a"].scenarios["offer"]["price"] = 4
    assert result["b"].scenarios["offer"]["price"] == 3


def test_session_validates_only_selected_row_and_counts_requested_scenarios():
    run = retained(BatchRegressor(), pd.DataFrame({"x": [1, 9]}, index=["a", "b"]))
    session = analyze(run, query_position=1)
    edits = {"offer": {"x": 5}}
    result = session.what_if(
        edits, max_evaluations=1, validate_edit=lambda rows: rows.index.to_series().eq("b")
    ).result
    pd.testing.assert_frame_equal(result.changes, what_if(run, edits).changes.iloc[[1]])
    with pytest.raises(ValueError, match="max_evaluations"):
        session.what_if({**edits, "again": {"x": 5}}, max_evaluations=1)
    assert session.dashboard()._data["scenarios"][0]["name"] == "offer"
