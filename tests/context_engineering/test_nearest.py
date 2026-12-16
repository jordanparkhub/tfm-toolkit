import unittest

import pandas as pd

from tfm_toolkit.context_engineering import NearestContext


class NearestContextTests(unittest.TestCase):
    def test_selected_positions_follow_context_order_even_with_duplicate_labels(self):
        features = pd.DataFrame({"x": [0, 1, 10, 11]}, index=[7, 7, 8, 8])
        labels = pd.Series([0, 2, 10, 12], index=features.index)
        select = NearestContext(n_neighbors=2).prepare(features, labels)
        self.assertEqual(list(select(pd.DataFrame({"x": [11, 1]}))), [(2, 3), (0, 1)])
