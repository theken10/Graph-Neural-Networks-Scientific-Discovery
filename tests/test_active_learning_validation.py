"""Argument-validation tests for the active-learning experiment CLI."""
import argparse
import unittest
from types import SimpleNamespace

from src.training.active_learning import validate_args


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

    def test_integer_options_reject_booleans_and_floats(self):
        for field in ("pool_size", "epochs", "mc_samples"):
            for value in (True, 2.5):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(SystemExit):
                        validate_args(make_args(**{field: value}), argparse.ArgumentParser())

    def test_fraction_options_reject_non_finite_and_boolean_values(self):
        for field in ("init_frac", "step_frac", "max_frac"):
            for value in (float("nan"), float("inf"), True):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(SystemExit):
                        validate_args(make_args(**{field: value}), argparse.ArgumentParser())


if __name__ == "__main__":
    unittest.main()
