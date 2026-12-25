"""Regression tests for Monte-Carlo dropout input validation."""
import unittest

import numpy as np
import torch
import torch.nn as nn

from src.evaluation.uncertainty import mc_predict


class MCDropoutValidationTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Linear(1, 1)

    def test_rejects_non_positive_or_non_integer_sample_counts(self):
        for value in (0, -1, 2.5, 2.0, True, np.float64(3.0)):
            with self.subTest(T=value):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    mc_predict(self.model, [], "cpu", 0.0, 1.0, T=value)

    def test_accepts_numpy_integer_sample_count_before_loader_validation(self):
        with self.assertRaisesRegex(ValueError, "empty data loader"):
            mc_predict(self.model, [], "cpu", 0.0, 1.0, T=np.int64(1))

    def test_empty_loader_raises_clear_error(self):
        with self.assertRaisesRegex(ValueError, "empty data loader"):
            mc_predict(self.model, [], "cpu", 0.0, 1.0, T=1)


if __name__ == "__main__":
    unittest.main()
