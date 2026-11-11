"""Run all PCA tests with: python -m unittest discover -s src -p 'test_pca*.py' -v"""

import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from pca import PCAFromScratch
from pca_analysis import calculate_explained_variance, main
from split_data import get_train_validation_data


class TestPCAExplainedVariance(unittest.TestCase):
    def setUp(self):
        self.X = np.array([
            [2., 0., 1.], [0., 2., 1.], [3., 1., 0.],
            [1., 3., 0.], [4., 2., 3.], [2., 4., 3.],
        ])

    def test_variances_and_ratios_match_covariance_eigenvalues(self):
        eigenvalues = np.linalg.eigvalsh(np.cov(self.X, rowvar=False))[::-1]
        for count in (1, 2, 3):
            with self.subTest(n_components=count):
                pca = PCAFromScratch(count).fit(self.X)
                assert_allclose(pca.explained_variance_, eigenvalues[:count])
                assert_allclose(pca.explained_variance_ratio_,
                                eigenvalues[:count] / eigenvalues.sum())
                if count < 3:
                    self.assertLess(pca.explained_variance_ratio_.sum(), 1.0)

    def test_all_components_preserve_total_variance_for_tall_and_wide_data(self):
        for X in (self.X, self.X.T):
            with self.subTest(shape=X.shape):
                pca = PCAFromScratch(min(X.shape)).fit(X)
                assert_allclose(pca.explained_variance_.sum(),
                                np.var(X, axis=0, ddof=1).sum())
                assert_allclose(pca.explained_variance_ratio_.sum(), 1.0)

    def test_zero_variance_and_single_sample_have_finite_zero_ratios(self):
        for X in (np.full((5, 3), 7.0), np.array([[1., 2., 3.]])):
            with self.subTest(shape=X.shape):
                pca = PCAFromScratch(min(X.shape)).fit(X)
                self.assertTrue(np.isfinite(pca.explained_variance_).all())
                self.assertTrue(np.isfinite(pca.explained_variance_ratio_).all())
                assert_array_equal(pca.explained_variance_, 0.0)
                assert_array_equal(pca.explained_variance_ratio_, 0.0)

    def test_transform_does_not_change_training_variances(self):
        pca = PCAFromScratch(2).fit(self.X)
        variances = pca.explained_variance_.copy()
        ratios = pca.explained_variance_ratio_.copy()
        pca.transform(self.X * 10 + 100)
        assert_array_equal(pca.explained_variance_, variances)
        assert_array_equal(pca.explained_variance_ratio_, ratios)

    def test_refitting_updates_variances_and_ratios(self):
        pca = PCAFromScratch(2).fit(self.X)
        pca.fit(np.full_like(self.X, 5.0))
        assert_array_equal(pca.explained_variance_, 0.0)
        assert_array_equal(pca.explained_variance_ratio_, 0.0)


class TestPCAAnalysis(unittest.TestCase):
    def test_requested_totals_match_covariance_and_increase(self):
        X = np.random.default_rng(42).normal(size=(150, 120))
        original = X.copy()
        eigenvalues = np.linalg.eigvalsh(np.cov(X, rowvar=False))[::-1]
        results = calculate_explained_variance(X)
        self.assertEqual([row["n_components"] for row in results], [20, 50, 100])
        ratios = []
        for row in results:
            expected = eigenvalues[:row["n_components"]].sum() / eigenvalues.sum()
            assert_allclose(row["total_explained_variance_ratio"], expected)
            assert_allclose(row["variance_preserved_percent"], 100 * expected)
            ratios.append(row["total_explained_variance_ratio"])
        self.assertTrue(np.all(np.diff(ratios) > 0))
        self.assertTrue(all(0 < ratio < 1 for ratio in ratios))
        assert_array_equal(X, original)

    def test_analysis_fits_only_training_participants_and_saves_totals(self):
        # Exercise the real participant splitter with synthetic source data.
        # The guard fails before any held-out split could be loaded.
        X = np.random.default_rng(7).normal(size=(200, 120))
        y = np.zeros(200, dtype=int)
        subjects = np.repeat(np.arange(10), 20)

        def load_training_only(split):
            self.assertEqual(split, "train")
            return X, y, subjects

        with tempfile.TemporaryDirectory() as temporary_dir:
            with patch("split_data.load_split", side_effect=load_training_only) as loader:
                X_train, _, _, _, train_subjects, val_subjects = get_train_validation_data()
                self.assertEqual(np.intersect1d(train_subjects, val_subjects).size, 0)
                self.assertLess(len(X_train), len(X))
                loader.reset_mock()

                with patch("pca_analysis.PCAFromScratch.fit", autospec=True,
                           side_effect=PCAFromScratch.fit) as fit:
                    with redirect_stdout(StringIO()) as output:
                        results = main(temporary_dir)
                loader.assert_called_once_with("train")
                self.assertEqual(fit.call_count, 3)
                for call in fit.call_args_list:
                    assert_array_equal(call.args[1], X_train)

            eigenvalues = np.linalg.eigvalsh(np.cov(X_train, rowvar=False))[::-1]
            csv_path = Path(temporary_dir) / "pca_explained_variance.csv"
            with csv_path.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))
            self.assertEqual(len(rows), 3)
            for row, result in zip(rows, results):
                count = int(row["n_components"])
                expected = eigenvalues[:count].sum() / eigenvalues.sum()
                self.assertEqual(count, result["n_components"])
                assert_allclose(float(row["total_explained_variance_ratio"]), expected)
                assert_allclose(float(row["variance_preserved_percent"]), 100 * expected)
                self.assertIn(f"{100 * expected:.2f}%", output.getvalue())

            plot_path = Path(temporary_dir) / "pca_explained_variance.png"
            self.assertEqual(plot_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
