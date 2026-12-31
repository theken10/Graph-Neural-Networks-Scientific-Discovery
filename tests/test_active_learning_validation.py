"""Argument-validation and acquisition-budget tests for the active-learning CLI."""
import argparse
import unittest
from types import SimpleNamespace

from src.training.active_learning import next_query_size, validate_args


def make_args(**overrides):
    values = {
        "init_frac": 0.05,
        "max_frac": 0.25,
        "step_frac": 0.05,
        "pool_size": 100,
        "epochs": 2,
        "mc_samples": 5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class ActiveLearningArgumentTests(unittest.TestCase):
    def test_valid_configuration_is_accepted(self):
        validate_args(make_args(), argparse.ArgumentParser())

    def test_initial_fraction_must_be_below_maximum(self):
        with self.assertRaises(SystemExit):
            validate_args(make_args(init_frac=0.3), argparse.ArgumentParser())

    def test_step_fraction_must_be_positive(self):
        with self.assertRaises(SystemExit):
            validate_args(make_args(step_frac=0), argparse.ArgumentParser())

    def test_pool_size_must_be_positive(self):
        with self.assertRaises(SystemExit):
            validate_args(make_args(pool_size=0), argparse.ArgumentParser())

    def test_epoch_count_must_be_positive(self):
        with self.assertRaises(SystemExit):
            validate_args(make_args(epochs=0), argparse.ArgumentParser())

    def test_mc_sample_count_must_be_positive(self):
        with self.assertRaises(SystemExit):
            validate_args(make_args(mc_samples=0), argparse.ArgumentParser())

    def test_query_size_is_capped_by_remaining_budget(self):
        self.assertEqual(next_query_size(10, 90, 100, 0.50, 0.30), 20)

    def test_query_size_is_capped_by_pool_size(self):
        self.assertEqual(next_query_size(10, 3, 100, 0.20, 0.50), 3)

    def test_query_size_is_zero_when_budget_is_exhausted(self):
        self.assertEqual(next_query_size(30, 70, 100, 0.10, 0.30), 0)

    def test_small_positive_budget_keeps_minimum_one_sample(self):
        self.assertEqual(next_query_size(1, 9, 10, 0.01, 0.30), 1)


if __name__ == "__main__":
    unittest.main()
