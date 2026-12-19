import json
import unittest

import pandas as pd

from tfm_toolkit.backends.demo import ContextMean
from tfm_toolkit.tools.context_engineering.per_query_context_selection import (
    ContextPredictionTools,
    EligibleHistory,
    tool_definitions,
)


class ContextToolCallTests(unittest.TestCase):
    def setUp(self):
        features = pd.DataFrame({"x": [0, 1, 10, 11], "distractor": [100, 200, 0, 1]})
        self.history = EligibleHistory(
            "verified same-machine history", features, pd.Series([0, 2, 10, 12])
        )
        self.queries = pd.DataFrame({"x": [10, 0], "distractor": [100, 0]}, index=[1, 1])
        self.tools = ContextPredictionTools(
            backend=ContextMean(), queries=self.queries, history=self.history
        )

    def test_inspection_and_explicit_local_choice(self):
        definitions = json.loads(json.dumps(tool_definitions()))
        self.assertEqual(
            {entry["name"] for entry in definitions},
            {"describe_prediction_context", "predict_with_context"},
        )
        inspection = self.tools.call("describe_prediction_context", {})
        self.assertEqual(inspection["eligible_rows"], 4)
        self.assertEqual(inspection["similarity_columns"], ["x", "distractor"])

        result = self.tools.call(
            "predict_with_context",
            {"policy": "nearest", "similarity_columns": ["x"], "max_context_rows": 2},
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["similarity_columns_used"], ["x"])
        self.assertEqual(result["history_scope"], inspection["history_scope"])
        self.assertEqual(
            result["predictions"],
            [
                {
                    "query_position": 0,
                    "prediction": 11,
                    "context_rows_used": 2,
                    "context_row_positions": [2, 3],
                },
                {
                    "query_position": 1,
                    "prediction": 1,
                    "context_rows_used": 2,
                    "context_row_positions": [0, 1],
                },
            ],
        )

    def test_full_route_and_budget_above_available_history(self):
        full = self.tools.call("predict_with_context", {"policy": "full"})
        nearest = self.tools.call(
            "predict_with_context",
            {"policy": "nearest", "similarity_columns": ["x"], "max_context_rows": 32},
        )
        self.assertEqual(full["policy"], "full")
        self.assertTrue(full["uses_all_eligible_history"])
        self.assertNotIn("context_row_positions", full["predictions"][0])
        self.assertEqual(full["predictions"], nearest["predictions"])
        self.assertEqual(nearest["requested_max_context_rows"], 32)
        self.assertEqual(nearest["similarity_columns_used"], [])
        self.assertEqual(nearest["predictions"][0]["context_rows_used"], 4)

    def test_missing_history_stops_before_prediction(self):
        tools = ContextPredictionTools(backend=ContextMean(), queries=self.queries, history=None)
        inspection = tools.call("describe_prediction_context", {})
        self.assertFalse(inspection["history_available"])
        result = tools.call("predict_with_context", {"policy": "full"})
        self.assertEqual(result["code"], "missing_eligible_history")

    def test_invalid_arguments_are_recoverable(self):
        for arguments, expected_code in (
            ({"policy": "full", "max_context_rows": 2}, "invalid_arguments"),
            ({"policy": "nearest", "max_context_rows": True}, "invalid_arguments"),
            (
                {"policy": "nearest", "max_context_rows": 2, "similarity_columns": ["unknown"]},
                "invalid_similarity_columns",
            ),
        ):
            with self.subTest(arguments=arguments):
                result = self.tools.call("predict_with_context", arguments)
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["code"], expected_code)

    def test_host_edits_do_not_change_the_bound_task(self):
        self.history.features["x"] = 100
        self.history.labels[:] = 0
        self.queries["x"] = 100
        result = self.tools.call(
            "predict_with_context",
            {"policy": "nearest", "similarity_columns": ["x"], "max_context_rows": 2},
        )
        self.assertEqual([row["prediction"] for row in result["predictions"]], [11, 1])
