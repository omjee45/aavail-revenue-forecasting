import unittest
import numpy as np
import pandas as pd
from cslib import engineer_features


class ModelTest(unittest.TestCase):
    def test_engineer_features_shape(self):
        dates = pd.date_range("2019-01-01", periods=60, freq="D")
        df = pd.DataFrame({
            "date": dates,
            "revenue": np.random.uniform(100, 500, size=60),
            "unique_invoices": np.random.randint(1, 10, size=60),
            "total_views": np.random.randint(10, 100, size=60),
        })
        X, y, out_dates = engineer_features(df, training=True)
        self.assertEqual(len(X), 30)
        self.assertEqual(len(y), 30)
        self.assertEqual(len(out_dates), 30)
