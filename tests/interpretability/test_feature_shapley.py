import unittest

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.context_engineering import NearestContext
from tfm_toolkit.interpretability import FeatureShapley


class InteractionBackend:
    """The context mean shifts the baseline. Missing features contribute zero."""

    task = "regression"

    def __init__(self):
        self.preparations = 0
        self.calls = []
        self.shift = 0.0
        self.allow_missing = True

    def prepare(self, features, labels):
        self.preparations += 1
        offset = labels.mean()

        def predict(rows):
            self.calls.append(len(rows))
            if not self.allow_missing and rows.isna().any().any():
                raise ValueError("Missing inputs unsupported.")
            a = rows["a"].fillna(0)
            b = rows["b"].fillna(0)
            return offset + a + a * b + self.shift

        return predict


class FeatureShapleyTests(unittest.TestCase):
    def setUp(self):
        self.backend = InteractionBackend()
        self.context = pd.DataFrame({"a": [0, 2, 8, 10], "b": [1, 2, 3, 4]})
        self.labels = pd.Series([-2, -2, 2, 2])
        self.query = pd.DataFrame({"b": [4], "a": [2]}, index=[7])
        self.predictor = Predictor(backend=self.backend).fit(self.context, self.labels)
        self.run = self.predictor.predict_with_context(self.query, retain_for_explanation=True)
        self.background = pd.DataFrame({"b": [1, 3], "a": [1, 3]}, index=[5, 5])

    def test_exact_missing_splits_interaction(self):
        result = FeatureShapley(masker="missing", estimator="exact").explain(self.run)
        self.assertEqual(list(result.values.columns), ["a", "b"])
        np.testing.assert_allclose(result.values, [[6, 4]])
        self.assertEqual(result.base_values.tolist(), [0])
        self.assertEqual(result.n_evaluations, 4)
        self.assertIsNone(result.standard_errors)
        self.assertEqual(self.backend.calls, [1, 4])

    def test_whole_donors_across_batches(self):
        # v(empty)=7, v(a)=6, v(b)=10 and v(a,b)=10.
        result = FeatureShapley(
            masker="background", background=self.background, estimator="exact", batch_size=3
        ).explain(self.run)
        np.testing.assert_allclose(result.values, [[-0.5, 3.5]])
        self.assertEqual(result.base_values.tolist(), [7])
        self.assertEqual(result.n_evaluations, 7)
        self.assertEqual(result.n_evaluations, sum(self.backend.calls[1:]))
        self.assertLessEqual(max(self.backend.calls), 3)

    def test_permutations_reuse_masks_and_report_sampling_error(self):
        for masker, background in [("missing", None), ("background", self.background)]:
            with self.subTest(masker=masker):
                explainer = FeatureShapley(
                    masker=masker, background=background, random_state=42, n_permutations=512
                )
                result = explainer.explain(self.run)
                exact = FeatureShapley(
                    masker=masker, background=background, estimator="exact"
                ).explain(self.run)
                pd.testing.assert_frame_equal(result.values, explainer.explain(self.run).values)
                self.assertEqual(result.n_evaluations, exact.n_evaluations)
                self.assertTrue((result.standard_errors > 0).all().all())
                np.testing.assert_allclose(result.values, exact.values, atol=0.5)
                np.testing.assert_allclose(
                    result.base_values + result.values.sum(axis=1), result.predictions
                )

    def test_selected_context_is_fixed_even_after_refit_and_edits(self):
        predictor = Predictor(
            backend=self.backend,
            context_policy=NearestContext(2, similarity_columns=["a"]),
        ).fit(self.context, self.labels)
        queries = pd.DataFrame({"a": [8, 2, 8], "b": [1, 4, 2]}, index=[7, 7, 7])
        run = predictor.predict_with_context(queries, retain_for_explanation=True)
        queries["a"] = 100
        predictor.fit(self.context, self.labels + 100)
        before = self.backend.preparations
        result = FeatureShapley(masker="missing", estimator="exact").explain(run)
        self.assertEqual(self.backend.preparations, before)
        self.assertEqual(result.values.index.tolist(), [7, 7, 7])
        np.testing.assert_allclose(result.base_values, [2, -2, 2])
        np.testing.assert_allclose(result.values, [[12, 4], [6, 4], [16, 8]])

    def test_rejects_changed_or_nonfinite_prediction(self):
        explainer = FeatureShapley(masker="missing")
        self.backend.shift = 1.0
        with self.assertRaisesRegex(ValueError, "reproduce"):
            explainer.explain(self.run)
        self.backend.shift = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            explainer.explain(self.run)

    def test_run_requires_retention_and_probability_support_for_classification(self):
        ordinary = self.predictor.predict_with_context(self.query)
        self.assertIsNone(ordinary.explanation_inputs)
        with self.assertRaisesRegex(ValueError, "retain_for_explanation"):
            FeatureShapley(masker="missing").explain(ordinary)
        self.backend.task = "classification"
        with self.assertRaisesRegex(ValueError, "predict_proba"):
            self.predictor.predict_with_context(self.query, retain_for_explanation=True)

    def test_unsupported_missing_values_do_not_change_the_game(self):
        self.backend.allow_missing = False
        with self.assertRaisesRegex(ValueError, "Missing inputs unsupported"):
            FeatureShapley(masker="missing", estimator="exact").explain(self.run)

    def test_exact_with_dummy_feature_and_small_batches(self):
        context = self.context.assign(dummy=1)
        run = self.predictor.fit(context, self.labels).predict_with_context(
            self.query.assign(dummy=99), retain_for_explanation=True
        )
        result = FeatureShapley(
            masker="missing", estimator="exact", batch_size=1
        ).explain(run)
        np.testing.assert_allclose(result.values, [[6, 4, 0]])
        self.assertEqual(result.n_evaluations, 8)

    def test_invalid_configuration_and_schema(self):
        for args in [
            {"masker": "unknown"},
            {"masker": "background"},
            {"masker": "background", "background": self.background.iloc[:0]},
            {"masker": "missing", "background": self.background},
            {"masker": "missing", "estimator": "other"},
            {"masker": "missing", "batch_size": 0},
            {"masker": "missing", "n_permutations": 1},
            {"masker": "missing", "random_state": -1},
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                FeatureShapley(**args)
        with self.assertRaisesRegex(ValueError, "columns"):
            FeatureShapley(masker="background", background=self.background[["b"]]).explain(self.run)

    def test_wide_input_only_permutations_and_dummy_features(self):
        features = self.context.assign(**{f"x{i}": i for i in range(64)})
        run = self.predictor.fit(features, self.labels).predict_with_context(
            features.iloc[[1]], retain_for_explanation=True
        )
        with self.assertRaisesRegex(ValueError, "10 features"):
            FeatureShapley(masker="missing", estimator="exact").explain(run)
        result = FeatureShapley(masker="missing", n_permutations=4, random_state=2).explain(run)
        np.testing.assert_allclose(result.values.iloc[:, 2:], 0)
        np.testing.assert_allclose(result.values.sum(axis=1), run.predictions)
