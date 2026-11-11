"""Run from the project root with: python src/test_pca.py"""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from load_data import load_split
from pca import PCAFromScratch
from split_data import get_train_validation_data


class TestPCAFromScratch(unittest.TestCase):
    def setUp(self):
        self.X = np.array([
            [2.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
            [3.0, 1.0, 0.0],
            [1.0, 3.0, 0.0],
            [4.0, 2.0, 3.0],
            [2.0, 4.0, 3.0],
        ])

    def test_known_principal_direction(self):
        # All variation lies along [1, 2, 0]. The third feature is constant.
        X = np.array([[-3., -6., 2.], [-1., -2., 2.],
                      [1., 2., 2.], [3., 6., 2.]])
        pca = PCAFromScratch(1).fit(X)
        expected_direction = np.array([1., 2., 0.]) / np.sqrt(5)

        # Either sign is correct for a principal component.
        assert_allclose(abs(pca.components_[0] @ expected_direction), 1.0)
        reconstructed = pca.transform(X) @ pca.components_ + pca.mean_
        assert_allclose(reconstructed, X, atol=1e-12)

    def test_components_and_variances_match_covariance(self):
        pca = PCAFromScratch(2)
        transformed = pca.fit_transform(self.X)
        covariance = np.cov(self.X, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        expected_variances = eigenvalues[::-1][:2]

        assert_allclose(pca.components_ @ pca.components_.T,
                        np.eye(2), atol=1e-12)
        assert_allclose(transformed.mean(axis=0), 0.0, atol=1e-12)
        assert_allclose(np.cov(transformed, rowvar=False),
                        np.diag(expected_variances), atol=1e-12)

        # Compare subspaces so a harmless sign change does not fail the test.
        expected_basis = eigenvectors[:, -2:]
        assert_allclose(pca.components_.T @ pca.components_,
                        expected_basis @ expected_basis.T, atol=1e-12)

    def test_all_components_reconstruct_original_data(self):
        pca = PCAFromScratch(self.X.shape[1])
        transformed = pca.fit_transform(self.X)
        reconstructed = transformed @ pca.components_ + pca.mean_
        assert_allclose(reconstructed, self.X, atol=1e-12)

    def test_fit_transform_matches_separate_steps(self):
        pca = PCAFromScratch(2)
        self.assertIs(pca.fit(self.X), pca)
        assert_allclose(PCAFromScratch(2).fit_transform(self.X),
                        pca.transform(self.X), atol=1e-12)

    def test_validation_uses_training_mean_without_refitting(self):
        pca = PCAFromScratch(2).fit(self.X)
        training_mean = pca.mean_.copy()
        training_components = pca.components_.copy()
        # A shifted validation set catches accidental validation centering.
        X_val = self.X[:2] + np.array([20.0, -10.0, 5.0])
        transformed = pca.transform(X_val)
        expected = (X_val - self.X.mean(axis=0)) @ training_components.T

        assert_allclose(transformed, expected, atol=1e-12)
        self.assertFalse(np.allclose(transformed.mean(axis=0), 0.0))
        assert_array_equal(pca.mean_, training_mean)
        assert_array_equal(pca.components_, training_components)

    def test_input_arrays_are_not_modified(self):
        original = self.X.copy()
        PCAFromScratch(2).fit_transform(self.X)
        assert_array_equal(self.X, original)

    def test_constant_data_produces_finite_zeros(self):
        X = np.full((5, 3), 7.0)
        transformed = PCAFromScratch(2).fit_transform(X)
        self.assertEqual(transformed.shape, (5, 2))
        self.assertTrue(np.isfinite(transformed).all())
        assert_allclose(transformed, 0.0, atol=1e-12)

    def test_invalid_component_counts_are_rejected(self):
        for n_components in (0, -1, 4, 1.5, True, "2", None):
            with self.subTest(n_components=n_components):
                with self.assertRaises(ValueError):
                    PCAFromScratch(n_components).fit(self.X)

        # Reduced SVD also limits the count when samples < features.
        with self.assertRaises(ValueError):
            PCAFromScratch(3).fit(self.X[:2])

    def test_transform_before_fit_is_rejected(self):
        with self.assertRaises(RuntimeError):
            PCAFromScratch(2).transform(self.X)

    def test_invalid_training_arrays_are_rejected(self):
        invalid_arrays = [
            np.array([1.0, 2.0, 3.0]),
            np.empty((0, 3)),
            np.empty((3, 0)),
            np.ones((2, 2, 2)),
        ]
        for value in (np.nan, np.inf, -np.inf):
            X = self.X.copy()
            X[0, 0] = value
            invalid_arrays.append(X)

        for X in invalid_arrays:
            with self.subTest(shape=X.shape, finite=np.isfinite(X).all()):
                with self.assertRaises(ValueError):
                    PCAFromScratch(1).fit(X)

    def test_invalid_transform_arrays_are_rejected(self):
        pca = PCAFromScratch(2).fit(self.X)
        invalid_arrays = [np.ones(3), np.ones((2, 2)),
                          np.ones((2, 2, 3))]
        for value in (np.nan, np.inf, -np.inf):
            X = self.X.copy()
            X[0, 0] = value
            invalid_arrays.append(X)

        for X in invalid_arrays:
            with self.subTest(shape=X.shape, finite=np.isfinite(X).all()):
                with self.assertRaises(ValueError):
                    pca.transform(X)


class TestPCAOnHAR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def load_training_only(split):
            # Fail before reading any held-out data if the loader changes.
            if split != "train":
                raise AssertionError("PCA tests must only load the training split.")
            return load_split(split)

        with patch("split_data.load_split", side_effect=load_training_only) as loader:
            (cls.X_train, cls.X_val, cls.y_train, cls.y_val,
             cls.subjects_train, cls.subjects_val) = get_train_validation_data()
            loader.assert_called_once_with("train")

    def test_participant_separated_split(self):
        self.assertEqual(self.X_train.shape[1], 561)
        self.assertEqual(self.X_val.shape[1], 561)
        self.assertEqual(len(self.X_train), len(self.y_train))
        self.assertEqual(len(self.X_val), len(self.y_val))
        self.assertEqual(len(self.X_train), len(self.subjects_train))
        self.assertEqual(len(self.X_val), len(self.subjects_val))
        self.assertGreater(len(self.X_train), 0)
        self.assertGreater(len(self.X_val), 0)
        overlap = np.intersect1d(self.subjects_train, self.subjects_val)
        self.assertEqual(overlap.size, 0)

    def test_20_50_and_100_components(self):
        original_train = self.X_train.copy()
        original_val = self.X_val.copy()

        for n_components in (20, 50, 100):
            with self.subTest(n_components=n_components):
                pca = PCAFromScratch(n_components)
                X_train_pca = pca.fit_transform(self.X_train)
                training_mean = pca.mean_.copy()
                training_components = pca.components_.copy()

                # Reuse the fitted PCA; validation data never goes into fit.
                X_val_pca = pca.transform(self.X_val)

                self.assertEqual(X_train_pca.shape,
                                 (len(self.X_train), n_components))
                self.assertEqual(X_val_pca.shape,
                                 (len(self.X_val), n_components))
                self.assertEqual(pca.components_.shape, (n_components, 561))
                self.assertTrue(np.isfinite(X_train_pca).all())
                self.assertTrue(np.isfinite(X_val_pca).all())
                assert_allclose(training_mean, original_train.mean(axis=0))
                assert_allclose(X_train_pca.mean(axis=0), 0.0, atol=1e-10)
                assert_allclose(pca.components_ @ pca.components_.T,
                                np.eye(n_components), atol=1e-10)
                assert_allclose(X_val_pca,
                                (original_val - training_mean) @ training_components.T,
                                atol=1e-10)
                assert_array_equal(pca.mean_, training_mean)
                assert_array_equal(pca.components_, training_components)
                assert_array_equal(self.X_train, original_train)
                assert_array_equal(self.X_val, original_val)

                variances = np.var(X_train_pca, axis=0, ddof=1)
                self.assertTrue(np.all(np.diff(variances) <= 1e-10))
                print(f"\n{n_components} components: "
                      f"training {self.X_train.shape} -> {X_train_pca.shape}; "
                      f"validation {self.X_val.shape} -> {X_val_pca.shape}",
                      flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
