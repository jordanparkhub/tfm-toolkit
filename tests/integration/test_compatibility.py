import unittest

from tfm_toolkit import Predictor
from tfm_toolkit.context_engineering import NearestContext
from tfm_toolkit.core import PredictionRun
from tfm_toolkit import prediction
from tfm_toolkit.tools.context import per_query_context_selection as legacy
from tfm_toolkit.tools.context.per_query_context_selection import agent
from tfm_toolkit.tools.context_engineering import per_query_context_selection as current


class CompatibilityTests(unittest.TestCase):
    def test_original_imports_share_the_implementations(self):
        self.assertIs(prediction.Predictor, Predictor)
        self.assertIs(prediction.PredictionRun, PredictionRun)
        self.assertIs(legacy.NearestContext, NearestContext)
        self.assertIs(agent.ContextPredictionTools, current.ContextPredictionTools)
        self.assertIs(agent.EligibleHistory, current.EligibleHistory)
        self.assertIs(agent.tool_definitions, current.tool_definitions)
