"""Loader contracts tested with tiny on-disk fixtures, without the UCI archive."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_array_equal

from load_data import load_split


class TestLoadData(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.folder = self.root / "train"
        self.folder.mkdir()
        self.X = np.array([[1., 2.], [3., 4.], [5., 6.]])
        self.y = np.array([1, 2, 6])
        self.subjects = np.array([1, 3, 3])
        self.write_files(self.X, self.y, self.subjects)

    def write_files(self, X, y, subjects):
        for prefix, values in (("X", X), ("y", y), ("subject", subjects)):
            np.savetxt(self.folder / f"{prefix}_train.txt", values)

    def test_rows_remain_aligned_and_identifiers_are_integers(self):
        X, y, subjects = load_split("train", self.root)
        assert_array_equal(X, self.X)
        assert_array_equal(y, self.y)
        assert_array_equal(subjects, self.subjects)
        self.assertTrue(np.issubdtype(y.dtype, np.integer))
        self.assertTrue(np.issubdtype(subjects.dtype, np.integer))

    def test_one_row_and_one_feature_keep_sample_and_feature_axes(self):
        for X, y, subjects in ((self.X[:1], self.y[:1], self.subjects[:1]),
                               (self.X[:, :1], self.y, self.subjects)):
            with self.subTest(shape=X.shape):
                self.write_files(X, y, subjects)
                loaded, _, _ = load_split("train", self.root)
                assert_array_equal(loaded, X)

    def test_invalid_split_is_rejected_before_file_access(self):
        for split in ("validation", "../train", "", None):
            with self.subTest(split=split), self.assertRaises(ValueError):
                load_split(split, self.root)

    def test_missing_file_explains_dataset_setup(self):
        (self.folder / "subject_train.txt").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "scripts/download_data.py"):
            load_split("train", self.root)

    def test_misaligned_or_multicolumn_identifiers_are_rejected(self):
        for y, subjects in ((self.y[:2], self.subjects),
                            (self.y, self.subjects[:2]),
                            (np.column_stack([self.y, self.y]), self.subjects)):
            with self.subTest(y_shape=y.shape, subject_shape=subjects.shape):
                self.write_files(self.X, y, subjects)
                with self.assertRaisesRegex(ValueError, "aligned"):
                    load_split("train", self.root)

    def test_nonfinite_features_labels_or_participants_are_rejected(self):
        for index in range(3):
            values = [self.X.copy(), self.y.astype(float), self.subjects.astype(float)]
            values[index].flat[0] = np.nan
            self.write_files(*values)
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "finite"):
                load_split("train", self.root)

    def test_invalid_activity_or_participant_ids_are_not_truncated(self):
        for y, subjects in (([1, 2, 1.5], self.subjects), ([1, 2, 7], self.subjects),
                            (self.y, [1, 3, 3.5]), (self.y, [0, 3, 3])):
            with self.subTest(y=y, subjects=subjects):
                self.write_files(self.X, y, subjects)
                with self.assertRaises(ValueError):
                    load_split("train", self.root)
