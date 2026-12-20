"""Tests for deterministic QM9 splits and nested training subsets."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.datasets.qm9 import GAP_IDX, SelectTarget, load_qm9, make_splits, train_subset


class QM9SplitTests(unittest.TestCase):
    def test_split_sizes_and_disjointness(self):
        train, val, test = make_splits(100, seed=7, n_train=70, n_val=15)
        self.assertEqual((len(train), len(val), len(test)), (70, 15, 15))
        self.assertEqual(len(set(train.tolist()) & set(val.tolist())), 0)
        self.assertEqual(len(set(train.tolist()) & set(test.tolist())), 0)
        self.assertEqual(len(set(val.tolist()) & set(test.tolist())), 0)

    def test_split_is_reproducible_for_same_seed(self):
        first = make_splits(100, seed=19, n_train=70, n_val=15)
        second = make_splits(100, seed=19, n_train=70, n_val=15)
        for left, right in zip(first, second):
            self.assertTrue(torch.equal(left, right))

    def test_different_seed_changes_order(self):
        first = make_splits(100, seed=1, n_train=70, n_val=15)
        second = make_splits(100, seed=2, n_train=70, n_val=15)
        self.assertFalse(torch.equal(first[0], second[0]))

    def test_training_subsets_are_nested(self):
        train_idx = torch.arange(100)
        small = train_subset(train_idx, 0.1)
        medium = train_subset(train_idx, 0.25)
        large = train_subset(train_idx, 0.5)
        self.assertTrue(torch.equal(small, medium[:len(small)]))
        self.assertTrue(torch.equal(medium, large[:len(medium)]))

    def test_small_fraction_keeps_one_sample(self):
        subset = train_subset(torch.arange(10), 0.001)
        self.assertEqual(len(subset), 1)

    def test_invalid_split_sizes_are_rejected(self):
        with self.assertRaises(ValueError):
            make_splits(10, n_train=10, n_val=1)

    def test_empty_training_subset_is_rejected(self):
        with self.assertRaises(ValueError):
            train_subset(torch.tensor([], dtype=torch.long), 0.5)

    def test_invalid_training_fraction_is_rejected(self):
        for fraction in (0.0, -0.1, 1.1):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    train_subset(torch.arange(10), fraction)


class QM9TargetValidationTests(unittest.TestCase):
    def test_default_target_is_gap_index(self):
        self.assertEqual(SelectTarget().idx, GAP_IDX)

    def test_accepts_python_and_numpy_integer_indices(self):
        self.assertEqual(SelectTarget(2).idx, 2)
        self.assertEqual(SelectTarget(np.int64(3)).idx, 3)

    def test_rejects_invalid_target_indices(self):
        for target in (True, False, -1, 1.5, "4", None):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "non-negative integer"):
                    SelectTarget(target)

    def test_loader_rejects_invalid_target_before_dataset_initialization(self):
        with patch("src.datasets.qm9.QM9") as qm9:
            with self.assertRaisesRegex(ValueError, "non-negative integer"):
                load_qm9(target=True)
            qm9.assert_not_called()


if __name__ == "__main__":
    unittest.main()
