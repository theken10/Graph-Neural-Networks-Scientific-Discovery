"""Unit tests for regression metrics edge cases."""
import unittest

import numpy as np

from src.evaluation.metrics import regression_metrics


class RegressionMetricsTests(unittest.TestCase):
    def test_perfect_predictions(self):
        result = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(result["mae"], 0.0)
        self.assertEqual(result["rmse"], 0.0)
        self.assertAlmostEqual(result["r2"], 1.0)

    def test_known_errors(self):
        result = regression_metrics([2.0, 4.0], [1.0, 2.0])
        self.assertAlmostEqual(result["mae"], 1.5)
        self.assertAlmostEqual(result["rmse"], np.sqrt(2.5))

    def test_accepts_column_vectors(self):
        result = regression_metrics([[1.0], [2.0]], [[1.0], [3.0]])
        self.assertAlmostEqual(result["mae"], 0.5)

    def test_rejects_empty_inputs(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            regression_metrics([], [])

    def test_rejects_different_shapes(self):
        with self.assertRaisesRegex(ValueError, "same shape"):
            regression_metrics([1.0, 2.0], [1.0])

    def test_rejects_non_finite_values(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            regression_metrics([1.0, float("nan")], [1.0, 2.0])

    def test_constant_targets_return_nan_r2(self):
        result = regression_metrics([1.0, 2.0], [1.0, 1.0])
        self.assertTrue(np.isnan(result["r2"]))
        self.assertAlmostEqual(result["mae"], 0.5)


if __name__ == "__main__":
    unittest.main()
