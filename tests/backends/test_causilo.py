import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo


class CausiloTests(unittest.TestCase):
    def setUp(self):
        self.X_context = pd.DataFrame({"x": [0, 1]})
        self.y_context = pd.Series([0, 2])
        self.X_query = pd.DataFrame({"x": [2, 3, 4]})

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
