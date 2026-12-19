import json
import re
import unittest
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.context_engineering import NearestContext
from tfm_toolkit.interpretability import (
    FeatureShapley,
    analyze,
    context_contributions,
    context_effects,
    counterfactuals,
    feature_effects,
    feature_response,
    prediction_dashboard,
)


class Regressor:
    task = "regression"

    def prepare(self, features, labels):
        offset = labels.sum()

        def predict(queries):
            return offset + 2 * queries["x"].fillna(0) + queries["z"].fillna(0)

        return predict


class Classifier:
    task = "classification"

    def prepare(self, features, labels):
        class Prepared:
            def __call__(self, rows):
                return self.predict_proba(rows).idxmax(axis=1)

            def predict_proba(self, rows):
                probability = (0.2 + rows["x"].fillna(0) * 0.1).clip(0, 1)
                return pd.DataFrame({"stay": 1 - probability, "churn": probability})

        return Prepared()


class PredictionAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame({"x": [0, 1, 5, 9], "z": [2, 2, 2, 2]}, index=[6, 6, 6, 6])
        self.labels = pd.Series([1, 2, 4, 8], index=self.history.index)
        self.query = pd.DataFrame({"x": [1], "z": [2]}, index=[6])
        self.predictor = Predictor(
            backend=Regressor(), context_policy=NearestContext(3, similarity_columns=["x"])
        ).fit(self.history, self.labels)
        self.run = self.predictor.predict_with_context(self.query, retain_for_explanation=True)

    def test_feature_effects_composes_attribution_and_response(self):
        result = feature_effects(
            self.run,
            features={"x": [0, 1, 9]},
            explainer=FeatureShapley(masker="missing", estimator="exact"),
        )
        self.assertEqual(result.attribution.baseline, 7)
        self.assertEqual(result.attribution.contributions.to_dict(), {"x": 2, "z": 2})
        self.assertEqual(result.response_curves["x"]["prediction"].tolist(), [9, 11, 27])
        self.assertEqual(feature_response(self.run, "x", [1])["change"].tolist(), [0])
        self.assertEqual(list(feature_effects(self.run).response_curves), ["x"])
        inferred = feature_effects(self.run, features=["z", "x"])
        self.assertEqual(inferred.response_curves["x"]["value"].tolist(), [0, 1, 5])
        self.assertEqual(inferred.response_curves["z"]["value"].tolist(), [2])

    def test_context_effects_keep_original_selection_after_refit(self):
        self.predictor.fit(self.history, self.labels * 10)
        result = context_effects(self.run)
        self.assertEqual(result.removals["context_position"].tolist(), [0, 1, 2])
        self.assertEqual(result.removals["change"].tolist(), [-1, -2, -4])
        for permutations in (None, 8):
            contribution = context_contributions(
                self.run, reference_positions=[0], n_permutations=permutations
            )
            self.assertEqual(contribution.baseline, 5)
            self.assertEqual(contribution.contributions.to_dict(), {1: 2, 2: 4})
        with self.assertRaisesRegex(ValueError, "selected context"):
            context_effects(self.run, row_positions=[3])

    def test_counterfactual_search_uses_allowed_edits_and_reports_budget(self):
        config = dict(target=15, direction="at_least", allowed_values={"x": [1, 3], "z": [3, 5]})
        result = counterfactuals(self.run, **config)
        self.assertEqual(result.candidates[0].changes, {"x": 3})
        self.assertEqual(result.candidates[0].prediction, 15)
        self.assertEqual(result.n_evaluations, 5)
        self.assertTrue(result.search_complete)
        limited = counterfactuals(self.run, max_evaluations=1, **config)
        self.assertFalse(limited.search_complete)
        self.assertEqual(limited.n_evaluations, 1)
        self.assertEqual(limited.candidates[0].changes, {"x": 3})

    def test_class_probability_response_and_counterfactual_agree(self):
        labels = pd.Series(["stay", "churn", "stay", "churn"], index=self.history.index)
        run = (
            Predictor(backend=Classifier())
            .fit(self.history, labels)
            .predict_with_context(self.query, retain_for_explanation=True)
        )
        result = feature_effects(run, class_label="churn", features={"x": [1, 3]})
        np.testing.assert_allclose(result.response_curves["x"]["prediction"], [0.3, 0.5])
        self.assertAlmostEqual(
            result.attribution.baseline + result.attribution.contributions.sum(),
            0.3,
        )
        edits = counterfactuals(
            run,
            class_label="churn",
            target=0.49,
            direction="at_least",
            allowed_values={"x": [2, 3]},
        )
        self.assertEqual(edits.candidates[0].changes, {"x": 3})
        self.assertAlmostEqual(edits.candidates[0].prediction, 0.5)

    def test_dashboard_renders_real_analysis_and_unique_fragments(self):
        dashboard = prediction_dashboard(
            self.run,
            features={"x": [1, 3]},
            row_positions=[1],
            target=15,
            direction="at_least",
            allowed_values={"x": [2, 3]},
            feature_labels={"x": "</script>"},
        )
        fragment = dashboard.to_html(fragment=True)
        data_script = re.search(r'type="application/json"[^>]*>([^<]+)</script>', fragment)
        payload = json.loads(data_script.group(1))
        self.assertEqual(payload["prediction"], 11)
        self.assertFalse(payload["probability"])
        self.assertEqual(payload["features"][0]["label"], "</script>")
        self.assertEqual(payload["removals"][0]["change"], -2)
        self.assertEqual(payload["search"]["candidates"][0]["prediction"], 15)
        self.assertNotEqual(fragment, dashboard.to_html(fragment=True))
        self.assertIn('sandbox="allow-scripts"', dashboard._repr_html_())
        with TemporaryDirectory() as directory:
            path = dashboard.save_html(directory + "/analysis.html")
            self.assertTrue(path.read_text().startswith("<!doctype html>"))

    def test_dashboard_search_is_optional(self):
        dashboard = prediction_dashboard(self.run, features={"x": [1]})
        self.assertIn('"search": null', dashboard.to_html(fragment=True))
        with self.assertRaisesRegex(ValueError, "both target and allowed_values"):
            prediction_dashboard(self.run, target=15)

    def test_incremental_analysis_only_scores_new_edits(self):
        from unittest.mock import patch

        from tfm_toolkit.interpretability._prediction import PredictionTarget

        calls = []
        score = PredictionTarget.scores

        def record(target, rows):
            calls.append(rows["x"].tolist())
            return score(target, rows)

        with patch.object(PredictionTarget, "scores", record):
            a = analyze(self.run)
            self.assertEqual(a.dashboard()._data["prediction"], 11)
            self.assertEqual(calls, [])
            self.assertEqual(a.feature_response("x").result.value.tolist(), [0, 1, 5])
            self.assertIsNone(a.dashboard()._data["baseline"])
            a.feature_response("x", [0, 5])
            edits = a.counterfactuals(target=15, direction="at_least", allowed_values={"x": [5, 7]})
            self.assertEqual(edits.result.candidates[0].prediction, 19)
            a.dashboard().to_html()
            self.assertEqual(calls, [[0, 1, 5], [7]])
            with self.assertRaisesRegex(ValueError, "Unknown feature"):
                a.feature_response("missing")

    def test_analysis_caches_attribution_and_removals(self):
        from unittest.mock import patch

        from tfm_toolkit.interpretability._prediction import PredictionTarget

        explainer = FeatureShapley(masker="missing", estimator="exact")
        a = analyze(self.run, explainer=explainer)
        with patch.object(FeatureShapley, "explain", wraps=explainer.explain) as explain:
            self.assertEqual(a.feature_effects().result.baseline, 7)
            a.feature_effects()
            explain.assert_called_once()
        with patch.object(PredictionTarget, "score_context", return_value=10) as predict:
            first = a.context_effects([0])
            a.context_effects([1, 0])
            self.assertEqual(predict.call_count, 2)
            self.assertEqual(len(first._data["removals"]), 1)
            self.assertEqual(len(a.dashboard()._data["removals"]), 2)
            with self.assertRaises(ValueError):
                a.context_effects([True])

    def test_session_class_selection_and_search_snapshot(self):
        labels = pd.Series(["stay", "churn", "stay", "churn"], index=self.history.index)
        run = (
            Predictor(backend=Classifier())
            .fit(self.history, labels)
            .predict_with_context(
                self.query,
                retain_for_explanation=True,
            )
        )
        a = analyze(run, class_label="churn")
        self.assertAlmostEqual(a.prediction, 0.3)
        response = a.feature_response("x", [1, 3])
        response.result.loc[0, "prediction"] = 0
        search = a.counterfactuals(target=0.49, direction="at_least", allowed_values={"x": [2, 3]})
        self.assertEqual(search.result.candidates[0].changes, {"x": 3})
        snapshot = a.dashboard()
        self.assertEqual(len(snapshot._data["search"]["evaluated"]), 2)
        self.assertAlmostEqual(snapshot._data["features"][0]["curve"][0]["prediction"], 0.3)
        a.counterfactuals(target=0.4, allowed_values={"x": [2]})
        self.assertEqual(a.dashboard()._data["search"]["examined"], 0)
        self.assertEqual(snapshot._data["search"]["examined"], 2)
        self.assertEqual(response.to_html(fragment=True).count("data-visualize-await-ready"), 1)
