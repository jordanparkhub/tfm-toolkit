import unittest

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.context_engineering import NearestContext


class RecordingBackend:
    def __init__(self):
        self.contexts = []
        self.queries = []

    def prepare(self, X_context, y_context):
        self.contexts.append((X_context.copy(), y_context.copy()))
        mean = y_context.mean()

        def predict(X_query):
            self.queries.append(X_query.copy())
            return pd.Series(mean, index=X_query.index)

        return predict


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.X_context = pd.DataFrame(
            {"x": [0.0, 1.0, 10.0, 11.0], "group": ["a", "b", "a", "b"]}
        )
        self.y_context = pd.Series([0, 2, 10, 12], name="y")
        self.X_query = pd.DataFrame(
            {"group": ["a", "b", "a"], "x": [0.0, 11.0, 1.0]}, index=[7, 3, 7]
        )
        self.backend = RecordingBackend()

    def test_full_context_is_prepared_once_and_reused(self):
        predictor = Predictor(backend=self.backend).fit(self.X_context, self.y_context)
        for _ in range(2):
            result = predictor.predict(self.X_query)
            self.assertEqual(result.tolist(), [6.0, 6.0, 6.0])
        self.assertEqual(len(self.backend.contexts), 1)
        features, labels = self.backend.contexts[0]
        pd.testing.assert_frame_equal(features, self.X_context)
        pd.testing.assert_series_equal(labels, self.y_context)
        self.assertEqual(self.backend.queries[0].columns.tolist(), ["x", "group"])

    def test_per_query_selection_groups_equal_contexts_and_preserves_order(self):
        predictor = Predictor(backend=self.backend, context_policy=NearestContext(n_neighbors=2))
        predictor.fit(self.X_context, self.y_context)
        self.assertEqual(self.backend.contexts, [])

        result = predictor.predict(self.X_query)
        self.assertEqual(result.tolist(), [1.0, 11.0, 1.0])
        self.assertEqual(result.index.tolist(), [7, 3, 7])
        self.assertEqual(
            [features.index.tolist() for features, _ in self.backend.contexts],
            [[0, 1], [2, 3]],
        )
        self.assertEqual(len(self.backend.queries[0]), 2)

    def test_full_neighbor_budget_does_not_require_numeric_features(self):
        predictor = Predictor(backend=self.backend, context_policy=NearestContext(n_neighbors=4))
        predictor.fit(self.X_context.drop(columns="x"), self.y_context)
        self.assertEqual(predictor.predict(self.X_query.drop(columns="x")).tolist(), [6.0] * 3)

    def test_rejects_incompatible_query_schema(self):
        predictor = Predictor(backend=self.backend).fit(self.X_context, self.y_context)
        with self.assertRaisesRegex(ValueError, "exactly the context feature columns"):
            predictor.predict(self.X_query.drop(columns="group"))
        self.assertEqual(self.backend.queries, [])

    def test_rejects_invalid_neighbor_count(self):
        for count in (0, 1.5, True):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "n_neighbors"):
                NearestContext(n_neighbors=count)
        predictor = Predictor(backend=self.backend, context_policy=NearestContext(n_neighbors=5))
        with self.assertRaisesRegex(ValueError, "number of context rows"):
            predictor.fit(self.X_context, self.y_context)

    def test_rejects_nonfinite_numeric_selection_values(self):
        predictor = Predictor(backend=self.backend, context_policy=NearestContext(n_neighbors=2))
        with self.assertRaisesRegex(ValueError, "finite numeric context"):
            predictor.fit(self.X_context.assign(x=[float("nan"), 1, 10, 11]), self.y_context)
        predictor.fit(self.X_context, self.y_context)
        with self.assertRaisesRegex(ValueError, "finite numeric query"):
            predictor.predict(self.X_query.assign(x=[float("nan"), 11.0, 1.0]))

    def test_rejects_prediction_before_fit_and_misaligned_labels(self):
        predictor = Predictor(backend=self.backend)
        with self.assertRaisesRegex(ValueError, "before predict"):
            predictor.predict(self.X_query)
        with self.assertRaisesRegex(ValueError, "same index"):
            predictor.fit(self.X_context, self.y_context.iloc[::-1])
        self.assertEqual(self.backend.contexts, [])

    def test_refitting_does_not_change_another_predictors_context(self):
        policy = NearestContext(n_neighbors=2)
        first = Predictor(backend=self.backend, context_policy=policy)
        second = Predictor(backend=self.backend, context_policy=policy)
        first.fit(self.X_context, self.y_context)
        second.fit(self.X_context, self.y_context + 100)
        self.assertEqual(first.predict(self.X_query).tolist(), [1.0, 11.0, 1.0])
        self.assertEqual(second.predict(self.X_query).tolist(), [101.0, 111.0, 101.0])
