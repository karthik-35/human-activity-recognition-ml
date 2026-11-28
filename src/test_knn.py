"""Run with: python -m unittest discover -s src -p 'test_knn.py' -v"""

import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal
from sklearn.neighbors import KNeighborsClassifier

from knn import train_knn
from load_data import load_split
from split_data import get_train_validation_data


class TestKNN(unittest.TestCase):
    def test_known_predictions_metrics_timing_and_saved_outputs(self):
        # Five identical neighbors for each class make predictions unambiguous.
        X_train = np.repeat(np.arange(6, dtype=float) * 10, 5).reshape(-1, 1)
        y_train = np.repeat(np.arange(1, 7), 5)
        X_val = np.array([[0.], [10.], [20.], [30.], [40.], [0.]])
        y_val = np.arange(1, 7)
        split = (
            X_train, X_val, y_train, y_val,
            np.full(30, 1), np.full(6, 2)
        )

        with tempfile.TemporaryDirectory() as temporary_dir:
            results_dir = Path(temporary_dir) / "results"
            with patch("knn.get_train_validation_data", return_value=split) as splitter:
                with patch("knn.time.perf_counter", side_effect=[10., 10.25, 20., 20.5]):
                    with redirect_stdout(StringIO()):
                        model = train_knn(results_dir)
            splitter.assert_called_once_with()
            self.assertIsInstance(model, KNeighborsClassifier)
            self.assertEqual(model.n_neighbors, 5)
            assert_array_equal(model.predict(X_val), [1, 2, 3, 4, 5, 1])

            with (results_dir / "knn_metrics.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["Model"], "KNN (k=5)")
            self.assertAlmostEqual(float(row["Accuracy"]), 5 / 6)
            # Class 1 F1 = 2/3; classes 2-5 = 1; class 6 = 0.
            self.assertAlmostEqual(float(row["Macro-F1"]), 7 / 9)
            self.assertEqual(float(row["Training Time (s)"]), 0.25)
            self.assertEqual(float(row["Prediction Time (s)"]), 0.5)
            plot = results_dir / "knn_confusion_matrix.png"
            self.assertEqual(plot.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_real_data_uses_shared_split_and_never_loads_held_out_test(self):
        def load_training_only(split):
            # Reject any held-out access before it can reach the filesystem.
            self.assertEqual(split, "train")
            return load_split(split)

        with patch("split_data.load_split", side_effect=load_training_only) as loader:
            # Random Forest calls this same helper with no arguments.
            X_train, X_val, y_train, _, train_subjects, val_subjects = get_train_validation_data()
            self.assertEqual(np.intersect1d(train_subjects, val_subjects).size, 0)
            self.assertEqual(X_train.shape, (5551, 561))
            self.assertEqual(X_val.shape, (1801, 561))
            assert_array_equal(np.unique(val_subjects), [1, 3, 15, 25, 27])
            loader.reset_mock()

            with tempfile.TemporaryDirectory() as temporary_dir:
                with patch("knn.KNeighborsClassifier.fit", autospec=True,
                           side_effect=KNeighborsClassifier.fit) as fit:
                    with patch("knn.KNeighborsClassifier.predict", autospec=True,
                               side_effect=KNeighborsClassifier.predict) as predict:
                        with redirect_stdout(StringIO()):
                            train_knn(temporary_dir)

            loader.assert_called_once_with("train")
            self.assertEqual(fit.call_count, 1)
            self.assertEqual(predict.call_count, 1)
            assert_array_equal(fit.call_args.args[1], X_train)
            assert_array_equal(fit.call_args.args[2], y_train)
            assert_array_equal(predict.call_args.args[1], X_val)


if __name__ == "__main__":
    unittest.main(verbosity=2)
