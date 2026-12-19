import unittest

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.context_engineering import NearestContext
from tfm_toolkit.interpretability import ClassificationShapleyResult, FeatureShapley


class PreparedClassifier:
    def __init__(self, classes):
        self.classes = sorted(classes)
        self.batch_sizes = []
        self.invalid = False

    def __call__(self, queries):
        return self.predict_proba(queries).idxmax(axis=1)

    def predict_proba(self, queries):
        self.batch_sizes.append(len(queries))
        shift = 0.02 * queries["x"].fillna(0) + 0.1 * queries["z"].fillna(0)
        baseline = 1 / len(self.classes)
        probabilities = {label: baseline for label in self.classes}
        probabilities[self.classes[0]] = baseline + shift
        probabilities[self.classes[1]] = baseline - shift
        frame = pd.DataFrame(probabilities, index=queries.index)
        if self.invalid:
            frame.iloc[:, 0] = 2
        return frame


class ClassificationBackend:
    task = "classification"

    def __init__(self):
        self.prepared = []

    def prepare(self, features, labels):
        predict = PreparedClassifier(labels.unique())
        self.prepared.append(predict)
        return predict


class ClassificationShapleyTests(unittest.TestCase):
    def setUp(self):
        self.backend = ClassificationBackend()
        self.features = pd.DataFrame({"x": [0, 1, 8, 9], "z": [0, 1, 0, 1]})
        self.labels = pd.Series(["b", "a", "c", "b"])
        self.queries = pd.DataFrame({"x": [1, 8], "z": [1, 0]}, index=[5, 5])

    def test_multiclass_both_estimators_and_maskers(self):
        predictor = Predictor(backend=self.backend).fit(self.features, self.labels)
        run = predictor.predict_with_context(self.queries, retain_for_explanation=True)
        pd.testing.assert_series_equal(run.predictions, predictor.predict(self.queries))
        for estimator in ("exact", "permutation"):
            for masker in ("missing", "background"):
                with self.subTest(estimator=estimator, masker=masker):
                    background = self.features if masker == "background" else None
                    result = FeatureShapley(
                        masker=masker,
                        background=background,
                        estimator=estimator,
                        batch_size=3,
                        random_state=42,
                    ).explain(run)
                    self.assertIsInstance(result, ClassificationShapleyResult)
                    self.assertEqual(result.predictions.columns.tolist(), ["b", "a", "c"])
                    self.assertEqual(result.values.index.tolist(), [5, 5])
                    self.assertEqual(result.n_evaluations, 8 if background is None else 26)
                    for label in result.predictions:
                        np.testing.assert_allclose(
                            result.base_values[label] + result.values[label].sum(axis=1),
                            result.predictions[label],
                        )
                    np.testing.assert_allclose(result.values["c"], 0)
                    np.testing.assert_allclose(result.values["a"], -result.values["b"])
                    if masker == "missing":
                        np.testing.assert_allclose(result.values["a"], [[0.02, 0.1], [0.16, 0]])
                    if estimator == "exact":
                        self.assertIsNone(result.standard_errors)
                    else:
                        self.assertTrue(result.standard_errors.columns.equals(result.values.columns))
        self.assertEqual(len(self.backend.prepared), 1)
        self.assertLessEqual(max(self.backend.prepared[0].batch_sizes), 3)

    def test_contexts_align_classes_by_label(self):
        predictor = Predictor(
            backend=self.backend, context_policy=NearestContext(2, similarity_columns=["x"])
        ).fit(self.features, self.labels)
        run = predictor.predict_with_context(self.queries, retain_for_explanation=True)
        result = FeatureShapley(masker="missing", estimator="exact").explain(run)
        self.assertEqual(len(self.backend.prepared), 2)
        self.assertEqual(run.predictions.tolist(), ["a", "b"])
        np.testing.assert_allclose(result.base_values, [[0.5, 0.5, 0], [0.5, 0, 0.5]])
        np.testing.assert_allclose(result.predictions, [[0.38, 0.62, 0], [0.66, 0, 0.34]])
        np.testing.assert_allclose(result.values["c"].iloc[0], 0)
        np.testing.assert_allclose(result.values["a"].iloc[1], 0)

    def test_rejects_invalid_probabilities_during_replay(self):
        predictor = Predictor(backend=self.backend).fit(self.features, self.labels)
        run = predictor.predict_with_context(self.queries, retain_for_explanation=True)
        self.backend.prepared[0].invalid = True
        with self.assertRaisesRegex(ValueError, "summing to one"):
            FeatureShapley(masker="missing").explain(run)
