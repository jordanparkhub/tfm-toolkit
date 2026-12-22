import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo


class CausiloTests(unittest.TestCase):
    def setUp(self):
        self.X_context = pd.DataFrame({"x": [0, 1]})
        self.y_context = pd.Series([0, 2])
        self.X_query = pd.DataFrame({"x": [2, 3, 4]})

    def test_cuda_reproducibility_requires_explicit_worker_setup(self):
        torch = Mock()
        torch.cuda.is_initialized.return_value = False
        with patch.dict(sys.modules, {"torch": torch}), patch.dict(os.environ):
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            Causilo("regression", device="cuda")
            self.assertNotIn("CUBLAS_WORKSPACE_CONFIG", os.environ)
            torch.use_deterministic_algorithms.assert_not_called()
            Causilo.enable_deterministic_cuda()
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            torch.use_deterministic_algorithms.assert_called_once_with(True)

    def test_cuda_setup_preserves_running_workers_and_explicit_config(self):
        torch = Mock()
        with patch.dict(sys.modules, {"torch": torch}), patch.dict(os.environ):
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            torch.cuda.is_initialized.return_value = True
            with self.assertRaisesRegex(RuntimeError, "fresh worker"):
                Causilo.enable_deterministic_cuda()
            self.assertNotIn("CUBLAS_WORKSPACE_CONFIG", os.environ)
            torch.cuda.is_initialized.return_value = False
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
            with self.assertRaisesRegex(RuntimeError, "CUBLAS_WORKSPACE_CONFIG"):
                Causilo.enable_deterministic_cuda()
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":16:8")
            torch.use_deterministic_algorithms.assert_not_called()

    def test_causilo_adapter_uses_context_labels_and_options(self):
        fitted = []

        class Regressor:
            def __init__(self, *, device):
                self.device = device

            def fit(self, features, labels):
                fitted.append((self.device, features.copy(), labels.copy()))

            def predict(self, queries):
                return [24.0] * len(queries)

        module = SimpleNamespace(CausiloRegressor=Regressor, CausiloClassifier=None)
        with patch.dict(sys.modules, {"causilo": module}):
            predictor = Predictor(backend=Causilo("regression", device="cpu"))
            predictor.fit(self.X_context, self.y_context)
        result = predictor.predict(self.X_query)

        self.assertEqual(result.tolist(), [24.0, 24.0, 24.0])
        device, features, labels = fitted[0]
        self.assertEqual(device, "cpu")
        pd.testing.assert_frame_equal(features, self.X_context)
        pd.testing.assert_series_equal(labels, self.y_context)

    def test_causilo_classification_keeps_labels_and_aligns_probabilities(self):
        calls = []

        class Classifier:
            def fit(self, features, labels):
                self.classes_ = ["a", "z"]

            def predict(self, queries):
                return ["a"] * len(queries)

            def predict_proba(self, queries):
                calls.append(len(queries))
                return [[0.75, 0.25]] * len(queries)

        module = SimpleNamespace(CausiloClassifier=Classifier, CausiloRegressor=None)
        with patch.dict(sys.modules, {"causilo": module}):
            predictor = Predictor(backend=Causilo("classification")).fit(
                self.X_context, pd.Series(["z", "a"])
            )
        self.assertEqual(predictor.predict(self.X_query).tolist(), ["a"] * 3)
        self.assertEqual(calls, [])
        run = predictor.predict_with_context(self.X_query, retain_for_explanation=True)
        self.assertEqual(run.predictions.tolist(), ["a"] * 3)
        self.assertEqual(run.explanation_inputs.probabilities.columns.tolist(), ["z", "a"])
        self.assertEqual(run.explanation_inputs.probabilities.iloc[0].tolist(), [0.25, 0.75])
        self.assertEqual(calls, [3])
