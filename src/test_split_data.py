"""Participant integrity with unequal group sizes and row-identifiable features."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal

from split_data import get_train_validation_data


class TestParticipantSplit(unittest.TestCase):
    def setUp(self):
        self.subjects = np.repeat(np.arange(1, 11), np.arange(2, 12))
        self.X = np.column_stack([np.arange(len(self.subjects)), self.subjects])
        self.y = np.arange(len(self.subjects)) % 6 + 1

    def test_only_training_is_loaded_and_whole_groups_and_row_alignment_are_preserved(self):
        def training_only(split):
            self.assertEqual(split, "train")
            return self.X, self.y, self.subjects

        with patch("split_data.load_split", side_effect=training_only) as loader:
            X_train, X_val, y_train, y_val, s_train, s_val = get_train_validation_data()
        loader.assert_called_once_with("train")
        self.assertEqual(np.intersect1d(s_train, s_val).size, 0)
        self.assertEqual(len(np.unique(s_val)), 2)
        combined_rows = np.concatenate([X_train[:, 0], X_val[:, 0]])
        assert_array_equal(np.sort(combined_rows), np.arange(len(self.X)))
        for X, y, subjects in ((X_train, y_train, s_train), (X_val, y_val, s_val)):
            assert_array_equal(y, self.y[X[:, 0]])
            assert_array_equal(subjects, self.subjects[X[:, 0]])
            for subject in np.unique(subjects):
                self.assertEqual(np.sum(subjects == subject), np.sum(self.subjects == subject))

    def test_split_is_deterministic_without_mutating_source_rows(self):
        originals = [values.copy() for values in (self.X, self.y, self.subjects)]
        with patch("split_data.load_split", return_value=(self.X, self.y, self.subjects)):
            first = get_train_validation_data()
            second = get_train_validation_data()
        for a, b in zip(first, second):
            assert_array_equal(a, b)
        for values, original in zip((self.X, self.y, self.subjects), originals):
            assert_array_equal(values, original)

    def test_overlap_is_rejected_even_if_a_splitter_regresses(self):
        # Deliberately break the splitter to exercise the runtime guard.
        with patch("split_data.load_split", return_value=(self.X, self.y, self.subjects)):
            with patch("split_data.GroupShuffleSplit") as splitter:
                splitter.return_value.split.return_value = iter([(np.array([0, 2]), np.array([1, 3]))])
                with self.assertRaisesRegex(ValueError, "must not overlap"):
                    get_train_validation_data()
