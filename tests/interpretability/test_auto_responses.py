"""Check auto replay against a predictor sensitive to batch size and row order."""

import unittest

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.context_engineering import NearestContext
from tfm_toolkit.interpretability import (
    partial_dependence,
    partial_dependence_by_class,
    what_if,
    what_if_by_class,
)


class BatchRegressor:
    task = "regression"

    def __init__(self):
        self.sizes = []

    def prepare(self, features, labels):
        offset = labels.mean()

        def predict(rows):
            self.sizes.append(len(rows))
            return rows["x"] + offset + 10 * len(rows) + np.arange(len(rows))

        return predict


class AutoResponseTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame({"x": [0, 10]})
        self.labels = pd.Series([100, 200])
        self.backend = BatchRegressor()
        self.predictor = Predictor(backend=self.backend).fit(self.history, self.labels)

    def test_checked_and_scored_edits_preserve_category_codes_and_numeric_width(self):
        checked, scored = [], []

        class Typed:
            task = "regression"

            def prepare(self, features, labels):
                def predict(rows):
                    scored.append(rows)
                    return rows.plan.cat.codes.astype(float) + rows.units

                return predict

        def validate(rows):
            checked.append(rows)
            return pd.Series(True, index=rows.index)

        table = pd.DataFrame(
            {
                "plan": pd.Categorical(
                    [None, "plus", "basic"], categories=["plus", "basic", "other"], ordered=True
                ),
                "units": np.array([1, 2, 3], dtype="uint8"),
            },
            index=[5, 5, 7],
        )
        fit = Predictor(backend=Typed()).fit(table, pd.Series([0, 1, 2], index=table.index))
        run = fit.predict_with_context(table, retain_for_explanation=True)
        scored.clear()
        edits = {"plan": {"plan": "plus"}, "both": {"plan": "other", "units": 255}}
        result = what_if(run, edits, validate_edit=validate, batch_queries="auto")
        np.testing.assert_array_equal(result.predictions, [[1, 257], [2, 257], [3, 257]])
        self.assertEqual(len(scored), 2)
        for proposal, actual in zip(checked, scored, strict=True):
            pd.testing.assert_frame_equal(actual, proposal, check_exact=True)
            pd.testing.assert_series_equal(actual.dtypes, table.dtypes)
        checked[0].iloc[0, 1] = 9
        self.assertEqual(scored[0].iloc[0, 1], 1)
        pd.testing.assert_frame_equal(run.explanation_inputs.queries, table, check_exact=True)

    def test_auto_distinguishes_adjacent_large_unsigned_integers(self):
        class Parity:
            task = "regression"

            def prepare(self, features, labels):
                return lambda rows: (rows.x % 2).astype(float)

        first = 2**63
        table = pd.DataFrame({"x": np.array([first, first + 1], dtype="uint64")}, index=[4, 4])
        fit = Predictor(backend=Parity()).fit(table, pd.Series([0, 1], index=table.index))
        run = fit.predict_with_context(table, retain_for_explanation=True)
        edits = {"even": {"x": first}, "odd": {"x": first + 1}}
        out = what_if(run, edits, batch_queries="auto")
        np.testing.assert_array_equal(out.predictions, [[0, 1], [0, 1]])
        np.testing.assert_array_equal(out.changes, [[0, 1], [-1, 0]])

    def test_auto_replaces_nan_and_keeps_a_finer_edit_than_float32(self):
        class Echo:
            task = "regression"

            def prepare(self, features, labels):
                return lambda rows: rows.x.fillna(-1).astype(float)

        table = pd.DataFrame({"x": np.array([np.nan, 1], dtype="float32")})
        fit = Predictor(backend=Echo()).fit(table, pd.Series([0, 1]))
        run = fit.predict_with_context(table, retain_for_explanation=True)
        close = 1 + 2**-32
        edits = {"fill": {"x": 1}, "precise": {"x": close}}
        out = what_if(run, edits, batch_queries="auto")
        np.testing.assert_array_equal(out.predictions, [[1, close], [1, close]])
        np.testing.assert_array_equal(out.original, [-1, 1])
        pd.testing.assert_frame_equal(run.explanation_inputs.queries, table, check_exact=True)

    def test_auto_preserves_direct_shape_above_manual_chunk_limit(self):
        table = pd.DataFrame({"x": np.arange(257)}, index=[4] * 257)
        run = self.predictor.predict_with_context(table, retain_for_explanation=True)
        direct = self.predictor.predict(table.assign(x=3))
        self.backend.sizes.clear()
        edits = {"three": {"x": 3}}
        result = what_if(run, edits, batch_queries="auto")
        np.testing.assert_array_equal(result.predictions["three"], direct)
        pd.testing.assert_index_equal(result.predictions.index, table.index)
        np.testing.assert_array_equal(result.changes["three"], direct - run.predictions)
        curve = partial_dependence(run, {"x": [3]}, batch_queries="auto")
        np.testing.assert_array_equal(curve.individual[3], direct)
        self.assertEqual(curve.average[3], direct.mean())
        self.assertEqual(self.backend.sizes, [257, 257])

        self.backend.sizes.clear()
        what_if(run, edits, batch_queries=True)
        self.assertEqual(self.backend.sizes, [256, 1])

    def test_auto_keeps_interleaved_contexts_and_partial_no_ops(self):
        predictor = Predictor(backend=self.backend, context_policy=NearestContext(1))
        predictor.fit(self.history, self.labels)
        table = pd.DataFrame({"x": [1, 9, 0, 8, 2]}, index=[7] * 5)
        run = predictor.predict_with_context(table, retain_for_explanation=True)
        # Rows 0, 2 and 4 share one context. Rows 1 and 3 share the other.
        offsets = np.array([130, 220, 131, 221, 132])
        expected = offsets[:, None] + [9, 1]
        curve = partial_dependence(run, {"x": [9, 1]}, batch_queries="auto")
        np.testing.assert_array_equal(curve.individual, expected)
        np.testing.assert_array_equal(curve.average, expected.mean(axis=0))
        result = what_if(run, {"high": {"x": 9}, "low": {"x": 1}}, batch_queries="auto")
        self.assertEqual(result.context_positions, ((0,), (1,), (0,), (1,), (0,)))
        np.testing.assert_array_equal(result.predictions, expected)
        np.testing.assert_array_equal(result.original, offsets + table.x.to_numpy())
        pd.testing.assert_frame_equal(run.explanation_inputs.queries, table)

    def test_many_edits_on_one_query_preserve_single_row_predictions(self):
        table = pd.DataFrame({"x": [0]})
        run = self.predictor.predict_with_context(table, retain_for_explanation=True)
        edits = {str(i): {"x": i} for i in range(33)}
        edits["repeat"] = {"x": 1}
        self.backend.sizes.clear()
        with self.assertRaisesRegex(ValueError, "max_evaluations"):
            what_if(run, edits, batch_queries="auto", max_evaluations=len(edits) - 1)
        self.assertEqual(self.backend.sizes, [])
        result = what_if(run, edits, batch_queries="auto")
        self.assertEqual(result.predictions.columns.tolist(), list(edits))
        np.testing.assert_array_equal(result.changes, [[*range(33), 1]])
        curve = partial_dependence(run, {"x": range(33)}, batch_queries="auto")
        np.testing.assert_array_equal(curve.individual, [160 + np.arange(33)])
        self.backend.sizes.clear()
        what_if(run, {"same": {"x": 0}}, batch_queries="auto")
        self.assertEqual(self.backend.sizes, [])
        what_if(run, edits, batch_queries=False)
        self.assertEqual(self.backend.sizes, [33])

    def test_auto_distinguishes_equal_tokens_with_different_types(self):
        class Tokens:
            task = "regression"

            def prepare(self, features, labels):
                return lambda rows: rows.code.astype(str).map({"0": 0, "1": 1, "1.0": 2})

        table = pd.DataFrame({"code": pd.Series([0], dtype=object)})
        predictor = Predictor(backend=Tokens()).fit(table, pd.Series([0]))
        run = predictor.predict_with_context(table, retain_for_explanation=True)
        edits = {"int": {"code": 1}, "float": {"code": 1.0}, "again": {"code": 1}}
        result = what_if(run, edits, batch_queries="auto")
        np.testing.assert_array_equal(result.predictions, [[1, 2, 1]])

    def test_auto_uses_selected_probability_and_original_batch_size(self):
        class Classifier:
            task = "classification"

            def prepare(self, features, labels):
                return self

            def __call__(self, rows):
                return self.predict_proba(rows).idxmax(axis=1)

            def predict_proba(self, rows):
                p = (rows.x + len(rows)) / 16
                return pd.DataFrame({"high": p, "low": 1 - p})

        predictor = Predictor(backend=Classifier()).fit(self.history, pd.Series(["low", "high"]))
        run = predictor.predict_with_context(self.history, retain_for_explanation=True)
        curve = partial_dependence(run, {"x": [10, 0]}, class_label="low", batch_queries="auto")
        np.testing.assert_array_equal(curve.individual, [[0.25, 0.875]] * 2)
        result = what_if(run, {"set": {"x": 2}}, class_label="high", batch_queries="auto")
        np.testing.assert_array_equal(result.predictions, [[0.25], [0.25]])
        np.testing.assert_array_equal(result.changes, [[0.125], [-0.5]])

    def test_all_classes_reject_regression_before_scoring(self):
        run = self.predictor.predict_with_context(self.history, retain_for_explanation=True)
        self.backend.sizes.clear()
        with self.assertRaises(ValueError):
            partial_dependence_by_class(run, {"x": [1]})
        with self.assertRaises(ValueError):
            what_if_by_class(run, {"set": {"x": 1}})
        self.assertEqual(self.backend.sizes, [])


class TokenClassifier:
    task = "classification"

    def __init__(self):
        self.calls = []

    def prepare(self, features, labels):
        return self

    def __call__(self, rows):
        return self.predict_proba(rows).idxmax(axis=1)

    def predict_proba(self, rows):
        self.calls.append(rows.copy())
        p = rows.code.astype(str).map({"0": 0.125, "1": 0.25, "1.0": 0.5, "2": 0.625})
        return pd.DataFrame({"a": p, "b": 0.75 - p, "c": 0.25})


class ClassResponseTests(unittest.TestCase):
    def setUp(self):
        self.backend = TokenClassifier()
        self.labels = ["c", "a", "b"]
        history = pd.DataFrame({"code": pd.Series([0, 1, 2], dtype=object)})
        predictor = Predictor(backend=self.backend).fit(history, pd.Series(self.labels))
        self.table = history.iloc[[0, 0]]
        self.run = predictor.predict_with_context(self.table, retain_for_explanation=True)
        self.backend.calls.clear()

    def test_mutating_the_returned_baseline_keeps_retained_probabilities_intact(self):
        original = self.run.explanation_inputs.probabilities.copy()
        result = what_if_by_class(self.run, {"two": {"code": 2}})
        result["a"].original.iloc[0] = 0.99
        pd.testing.assert_frame_equal(
            self.run.explanation_inputs.probabilities, original, check_exact=True
        )

    def test_one_call_per_changed_point_for_all_classes(self):
        grid = {"code": [2, 0, 1]}
        with self.assertRaisesRegex(ValueError, "max_evaluations"):
            partial_dependence_by_class(self.run, grid, max_evaluations=5)
        self.assertEqual(self.backend.calls, [])
        curves = partial_dependence_by_class(self.run, grid, max_evaluations=6)
        self.assertEqual(list(curves), self.labels)
        self.assertEqual([len(rows) for rows in self.backend.calls], [2, 2])
        np.testing.assert_array_equal(curves["a"].average, [0.625, 0.125, 0.25])
        for label, result in curves.items():
            single = partial_dependence(self.run, grid, class_label=label, batch_queries="auto")
            self.assertEqual(result.class_label, label)
            self.assertEqual(result.context_positions, self.run.context_positions)
            pd.testing.assert_frame_equal(result.individual, single.individual, check_exact=True)
            pd.testing.assert_series_equal(result.average, single.average, check_exact=True)

    def test_share_calls_across_labels_and_repeated_edits_without_merging_types(self):
        edits = {"int": {"code": 1}, "float": {"code": 1.0}, "again": {"code": 1}, "keep": {"code": 0}}
        with self.assertRaisesRegex(ValueError, "max_evaluations"):
            what_if_by_class(self.run, edits, max_evaluations=7)
        self.assertEqual(self.backend.calls, [])
        outputs = what_if_by_class(self.run, edits, max_evaluations=8)
        self.assertEqual(list(outputs), self.labels)
        self.assertEqual([len(rows) for rows in self.backend.calls], [2, 2])
        self.assertTrue(all(rows.code.dtype == object for rows in self.backend.calls))
        np.testing.assert_array_equal(outputs["a"].predictions, [[0.25, 0.5, 0.25, 0.125]] * 2)
        for label, result in outputs.items():
            single = what_if(self.run, edits, class_label=label, batch_queries="auto")
            self.assertEqual(result.class_label, label)
            self.assertEqual(result.context_positions, self.run.context_positions)
            self.assertEqual(result.predictions.columns.tolist(), list(edits))
            self.assertIs(type(result.scenarios["int"]["code"]), int)
            self.assertIs(type(result.scenarios["float"]["code"]), float)
            pd.testing.assert_series_equal(result.original, single.original, check_exact=True)
            pd.testing.assert_frame_equal(result.predictions, single.predictions, check_exact=True)
            pd.testing.assert_frame_equal(result.changes, single.changes, check_exact=True)
        pd.testing.assert_frame_equal(self.run.explanation_inputs.queries, self.table)
