"""Tests for training-only preprocessing and the focused four-way comparison."""

import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from load_data import load_split
from pca import PCAFromScratch
from split_data import get_train_validation_data
from svm_pca_experiment import evaluate_configuration, main


class TestSVMPCAExperiment(unittest.TestCase):
    def test_known_metrics_and_total_pipeline_timings(self):
        centers = np.repeat(np.arange(6, dtype=float) * 10, 5)
        X_train = np.column_stack([centers, centers * 3 + 5])
        y_train = np.repeat(np.arange(1, 7), 5)
        validation = np.array([0., 10., 20., 30., 40., 0.])
        X_val = np.column_stack([validation, validation * 3 + 5])
        y_val = np.arange(1, 7)

        for count in (None, 1):
            with self.subTest(n_components=count):
                with patch("svm_pca_experiment.time.perf_counter",
                           side_effect=[10., 10.25, 20., 20.5]):
                    row = evaluate_configuration(X_train, X_val, y_train, y_val, count)
                # Predictions are [1, 2, 3, 4, 5, 1], so class 6 has F1 = 0.
                self.assertAlmostEqual(row["accuracy"], 5 / 6)
                self.assertAlmostEqual(row["macro_f1"], 7 / 9)
                self.assertEqual(row["training_time_s"], 0.25)
                self.assertEqual(row["prediction_time_s"], 0.5)
                self.assertEqual(row["n_input_features"], 2 if count is None else 1)
                self.assertAlmostEqual(row["effective_gamma"], 0.5)
                if count is None:
                    self.assertIsNone(row["pca_variance_retained_ratio"])
                else:
                    self.assertAlmostEqual(row["pca_variance_retained_ratio"], 1.)

    def test_scaler_and_pca_fit_only_training_and_transform_shifted_validation(self):
        rng = np.random.default_rng(42)
        X_train = rng.normal(size=(140, 120)) * np.arange(1, 121) + 10
        X_val = rng.normal(size=(20, 120)) + 1000
        y_train = np.arange(140) % 6 + 1
        y_val = np.arange(20) % 6 + 1
        original_train, original_val = X_train.copy(), X_val.copy()

        with patch("svm_pca_experiment.StandardScaler.fit", autospec=True,
                   side_effect=StandardScaler.fit) as scaler_fit:
            with patch("svm_pca_experiment.PCAFromScratch.fit", autospec=True,
                       side_effect=PCAFromScratch.fit) as pca_fit:
                with patch("svm_pca_experiment.PCAFromScratch.transform", autospec=True,
                           side_effect=PCAFromScratch.transform) as pca_transform:
                    with patch("svm_pca_experiment.SVC.fit", autospec=True,
                               side_effect=SVC.fit) as svm_fit:
                        with patch("svm_pca_experiment.SVC.predict", autospec=True,
                                   side_effect=SVC.predict) as svm_predict:
                            row = evaluate_configuration(X_train, X_val, y_train, y_val, 20)

        self.assertEqual(scaler_fit.call_count, 1)
        assert_array_equal(scaler_fit.call_args.args[1], X_train)
        scaler = scaler_fit.call_args.args[0]
        assert_allclose(scaler.mean_, X_train.mean(axis=0))
        assert_allclose(scaler.var_, X_train.var(axis=0))
        self.assertEqual(scaler.n_samples_seen_, 140)
        scaled_train = (X_train - X_train.mean(axis=0)) / X_train.std(axis=0)
        scaled_val = (X_val - X_train.mean(axis=0)) / X_train.std(axis=0)
        self.assertEqual(pca_fit.call_count, 1)
        assert_allclose(pca_fit.call_args.args[1], scaled_train)
        pca = pca_fit.call_args.args[0]
        self.assertEqual(pca.components_.shape, (20, 120))
        assert_allclose(pca.mean_, scaled_train.mean(axis=0), atol=1e-12)
        self.assertEqual(pca_transform.call_count, 2)
        assert_allclose(pca_transform.call_args_list[0].args[1], scaled_train)
        assert_allclose(pca_transform.call_args_list[1].args[1], scaled_val)
        self.assertEqual(svm_fit.call_count, 1)
        self.assertEqual(svm_predict.call_count, 1)
        assert_allclose(svm_fit.call_args.args[1],
                        (scaled_train - pca.mean_) @ pca.components_.T, atol=1e-12)
        assert_array_equal(svm_fit.call_args.args[2], y_train)
        assert_allclose(svm_predict.call_args.args[1],
                        (scaled_val - pca.mean_) @ pca.components_.T, atol=1e-12)
        self.assertEqual(svm_predict.call_args.args[1].shape, (20, 20))
        self.assertEqual(row["n_input_features"], 20)
        assert_array_equal(X_train, original_train)
        assert_array_equal(X_val, original_val)

    def test_all_four_configurations_metrics_and_files_using_shared_split(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(200, 120))
        y = np.arange(200) % 6 + 1
        subjects = np.repeat(np.arange(10), 20)
        predictions = []

        def training_only(split):
            self.assertEqual(split, "train")
            return X, y, subjects

        original_predict = SVC.predict

        def capture_predictions(model, values):
            predicted = original_predict(model, values)
            self.assertEqual(predicted.shape, (40,))
            predictions.append(predicted)
            return predicted

        with patch("split_data.load_split", side_effect=training_only) as loader:
            X_train, X_val, y_train, y_val, train_subjects, val_subjects = get_train_validation_data()
            self.assertEqual(np.intersect1d(train_subjects, val_subjects).size, 0)
            loader.reset_mock()
            with tempfile.TemporaryDirectory() as temporary_dir:
                with patch("svm_pca_experiment.SVC.fit", autospec=True,
                           side_effect=SVC.fit) as fit:
                    with patch("svm_pca_experiment.SVC.predict", autospec=True,
                               side_effect=capture_predictions):
                        with redirect_stdout(StringIO()):
                            results = main(temporary_dir)
                loader.assert_called_once_with("train")
                self.assertEqual(len(results), 4)
                self.assertEqual(fit.call_count, 4)
                self.assertEqual([row["n_input_features"] for row in results], [120, 100, 50, 20])
                self.assertEqual([row["configuration"] for row in results], [
                    "SVM (all features)", "SVM + PCA (100)", "SVM + PCA (50)", "SVM + PCA (20)"
                ])
                for row, call, predicted in zip(results, fit.call_args_list, predictions):
                    model, features, labels = call.args
                    self.assertEqual(features.shape, (160, row["n_input_features"]))
                    assert_array_equal(labels, y_train)
                    self.assertEqual((model.kernel, model.C, model.gamma, model.random_state),
                                     ("rbf", 1., "scale", 42))
                    self.assertAlmostEqual(row["effective_gamma"], model._gamma)
                    self.assertEqual(row["accuracy"], accuracy_score(y_val, predicted))
                    self.assertEqual(row["macro_f1"], f1_score(y_val, predicted, average="macro", zero_division=0))
                    self.assertGreaterEqual(row["training_time_s"], 0.)
                    self.assertGreaterEqual(row["prediction_time_s"], 0.)
                self.assertIsNone(results[0]["pca_variance_retained_ratio"])
                ratios = [row["pca_variance_retained_ratio"] for row in results[1:]]
                self.assertTrue(1 >= ratios[0] > ratios[1] > ratios[2] > 0)

                with (Path(temporary_dir) / "svm_pca_comparison.csv").open(
                    newline="", encoding="utf-8"
                ) as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), 4)
                for saved, result in zip(rows, results):
                    for key, value in result.items():
                        if value is None:
                            self.assertEqual(saved[key], "")
                        elif isinstance(value, str):
                            self.assertEqual(saved[key], value)
                        else:
                            self.assertAlmostEqual(float(saved[key]), value)
                with Image.open(Path(temporary_dir) / "svm_pca_comparison.png") as plot:
                    self.assertEqual(plot.format, "PNG")
                    plot.verify()

    def test_real_har_split_matches_baselines_and_loads_only_training(self):
        def training_only(split):
            self.assertEqual(split, "train")
            return load_split(split)

        with patch("split_data.load_split", side_effect=training_only) as loader:
            X_train, X_val, y_train, y_val, train_subjects, val_subjects = get_train_validation_data()
        loader.assert_called_once_with("train")
        self.assertEqual(X_train.shape, (5551, 561))
        self.assertEqual(X_val.shape, (1801, 561))
        self.assertEqual(len(y_train), 5551)
        self.assertEqual(len(y_val), 1801)
        self.assertEqual(np.intersect1d(train_subjects, val_subjects).size, 0)
        assert_array_equal(np.unique(val_subjects), [1, 3, 15, 25, 27])


if __name__ == "__main__":
    unittest.main(verbosity=2)
