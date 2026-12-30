import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from forecast import FEATURES, add_features, generate_demand, metrics

class TestData(unittest.TestCase):
    def test_generation_is_reproducible(self):
        a, b = generate_demand(60), generate_demand(60)
        self.assertTrue(a["demand"].equals(b["demand"]))

    def test_demand_non_negative(self):
        self.assertTrue((generate_demand()["demand"] >= 0).all())

class TestFeatures(unittest.TestCase):
    def test_no_missing_after_features(self):
        df = add_features(generate_demand(200))
        self.assertFalse(df[FEATURES].isna().any().any())

    def test_lag_7_is_last_week(self):
        raw = generate_demand(60)
        df = add_features(raw)
        row = df.iloc[10]
        expected = raw.loc[raw["date"] == row["date"] - __import__("pandas").Timedelta(days=7),
                           "demand"].iloc[0]
        self.assertAlmostEqual(row["lag_7"], expected)

    def test_rolling_mean_excludes_today(self):
        raw = generate_demand(60)
        df = add_features(raw)
        row = df.iloc[10]
        window = raw.loc[raw["date"] < row["date"], "demand"].tail(7)
        self.assertAlmostEqual(row["rolling_mean_7"], window.mean())

class TestMetrics(unittest.TestCase):
    def test_perfect_prediction(self):
        import numpy as np
        scores = metrics(np.array([100.0, 200.0]), np.array([100.0, 200.0]))
        self.assertEqual(scores["MAE"], 0.0)
        self.assertEqual(scores["MAPE %"], 0.0)

if __name__ == "__main__":
    unittest.main()
