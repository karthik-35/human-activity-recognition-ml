"""Run with: python -m unittest discover -s src -p 'test_svm.py' -v"""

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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from load_data import load_split
from split_data import get_train_validation_data
from svm import train_svm


class TestSVM(unittest.TestCase):
    def setUp(self):
        # Distinct class centers give known predictions with a real RBF SVM.
        self.X_train = np.repeat(np.arange(6, dtype=float) * 10, 5).reshape(-1, 1)
        self.y_train = np.repeat(np.arange(1, 7), 5)
        self.X_val = np.array([[0.], [10.], [20.], [30.], [40.], [0.]])
        self.y_val = np.arange(1, 7)

    def synthetic_split(self, X_val):
        return (
            self.X_train, X_val, self.y_train, self.y_val,
            np.full(30, 1), np.full(6, 2)
        )

    def test_known_predictions_metrics_timings_and_output_files(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            results_dir = Path(temporary_dir) / "results"
            with patch("svm.get_train_validation_data",
                       return_value=self.synthetic_split(self.X_val)) as splitter:
                with patch("svm.time.perf_counter", side_effect=[10., 10.25, 20., 20.5]):
                    with redirect_stdout(StringIO()):
                        model = train_svm(results_dir)
            splitter.assert_called_once_with()
            predictions = model.predict(self.X_val)
            self.assertEqual(predictions.shape, self.y_val.shape)
            assert_array_equal(predictions, [1, 2, 3, 4, 5, 1])

            svc = model.named_steps["svc"]
            self.assertIsInstance(svc, SVC)
            self.assertEqual(svc.kernel, "rbf")
            self.assertEqual(svc.C, 1.0)
            self.assertEqual(svc.gamma, "scale")
            self.assertEqual(svc.random_state, 42)

            with (results_dir / "svm_metrics.csv").open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames, [
                    "Model", "Accuracy", "Macro-F1",
                    "Training Time (s)", "Prediction Time (s)"
                ])
                rows = list(reader)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["Model"], "SVM (RBF)")
            self.assertAlmostEqual(float(rows[0]["Accuracy"]), 5 / 6)
            # Class 1 F1 = 2/3; classes 2-5 = 1; class 6 = 0.
            self.assertAlmostEqual(float(rows[0]["Macro-F1"]), 7 / 9)
            self.assertEqual(float(rows[0]["Training Time (s)"]), 0.25)
            self.assertEqual(float(rows[0]["Prediction Time (s)"]), 0.5)

            with (results_dir / "svm_classification_report.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames, [
                    "Activity", "Precision", "Recall", "F1", "Support"
                ])
                report = list(reader)
            self.assertEqual([row["Activity"] for row in report], [
                "Walking", "Walking Upstairs", "Walking Downstairs",
                "Sitting", "Standing", "Laying", "macro avg", "weighted avg"
            ])
            expected_scores = [(0.5, 1., 2 / 3)] + [(1., 1., 1.)] * 4 + [(0., 0., 0.)]
            for row, expected in zip(report[:6], expected_scores):
                assert_allclose([float(row[key]) for key in ("Precision", "Recall", "F1")],
                                expected)
                self.assertEqual(int(row["Support"]), 1)
            for row in report[6:]:
                self.assertAlmostEqual(float(row["F1"]), 7 / 9)
                self.assertEqual(int(row["Support"]), 6)

            with Image.open(results_dir / "svm_confusion_matrix.png") as plot:
                self.assertEqual(plot.format, "PNG")
                plot.verify()

    def test_scaler_is_fitted_only_on_training_and_reused_for_shifted_validation(self):
        # A large validation shift catches accidental fitting on validation data.
        shifted_val = self.X_val + 1000
        original_train = self.X_train.copy()
        original_val = shifted_val.copy()
        with tempfile.TemporaryDirectory() as temporary_dir:
            with patch("svm.get_train_validation_data",
                       return_value=self.synthetic_split(shifted_val)):
                with patch("svm.StandardScaler.fit", autospec=True,
                           side_effect=StandardScaler.fit) as fit:
                    with patch("svm.SVC.predict", autospec=True,
                               side_effect=SVC.predict) as predict:
                        with redirect_stdout(StringIO()):
                            model = train_svm(temporary_dir)
                        self.assertEqual(predict.call_count, 1)
                        expected_val = (shifted_val - self.X_train.mean(axis=0)) / self.X_train.std(axis=0)
                        assert_allclose(predict.call_args.args[1], expected_val)
                    self.assertEqual(fit.call_count, 1)
                    assert_array_equal(fit.call_args.args[1], self.X_train)
                    scaler = model.named_steps["scaler"]
                    self.assertEqual(scaler.n_samples_seen_, len(self.X_train))
                    assert_allclose(scaler.mean_, self.X_train.mean(axis=0))
                    assert_allclose(scaler.var_, self.X_train.var(axis=0))
                    training_mean = scaler.mean_.copy()
                    model.predict(shifted_val + 1000)
                    self.assertEqual(fit.call_count, 1)
                    assert_array_equal(scaler.mean_, training_mean)
        assert_array_equal(self.X_train, original_train)
        assert_array_equal(shifted_val, original_val)

    def test_real_data_matches_shared_split_without_loading_held_out_test(self):
        def training_only(split):
            # Fail before reading any held-out data if the loader changes.
            self.assertEqual(split, "train")
            return load_split(split)

        with patch("split_data.load_split", side_effect=training_only) as loader:
            X_train, X_val, y_train, y_val, train_subjects, val_subjects = get_train_validation_data()
            self.assertEqual(X_train.shape, (5551, 561))
            self.assertEqual(X_val.shape, (1801, 561))
            self.assertEqual(len(np.unique(train_subjects)), 16)
            self.assertEqual(np.intersect1d(train_subjects, val_subjects).size, 0)
            assert_array_equal(np.unique(val_subjects), [1, 3, 15, 25, 27])
            loader.reset_mock()

            with tempfile.TemporaryDirectory() as temporary_dir:
                with patch("svm.SVC.fit", autospec=True, side_effect=SVC.fit) as fit:
                    with patch("svm.SVC.predict", autospec=True, side_effect=SVC.predict) as predict:
                        with redirect_stdout(StringIO()):
                            model = train_svm(temporary_dir)
                loader.assert_called_once_with("train")
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(predict.call_count, 1)
                scaler = model.named_steps["scaler"]
                assert_allclose(scaler.mean_, X_train.mean(axis=0))
                self.assertEqual(scaler.n_samples_seen_, len(X_train))
                assert_allclose(fit.call_args.args[1], scaler.transform(X_train))
                assert_array_equal(fit.call_args.args[2], y_train)
                assert_allclose(predict.call_args.args[1], scaler.transform(X_val))
                predictions = model.predict(X_val)
                self.assertEqual(predictions.shape, y_val.shape)
                self.assertTrue(np.isin(predictions, np.arange(1, 7)).all())
                self.assertEqual(model.named_steps["svc"].fit_status_, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
