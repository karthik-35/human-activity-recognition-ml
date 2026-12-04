"""Real lightweight forest fits; all outputs stay in temporary directories."""

import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from random_forest import train_random_forest
from split_data import get_train_validation_data


class TestRandomForest(unittest.TestCase):
    def test_training_boundary_known_metrics_participant_masks_timings_and_outputs(self):
        X_train = np.repeat(np.arange(6, dtype=float) * 10, 5).reshape(-1, 1)
        y_train = np.repeat(np.arange(1, 7), 5)
        # Unequal participant sizes distinguish pooled scores from subject averages.
        X_val = np.concatenate([[0., 10., 20., 30., 40., 0.],
                                np.repeat(np.arange(6) * 10., 2)]).reshape(-1, 1)
        y_val = np.concatenate([np.arange(1, 7), np.repeat(np.arange(1, 7), 2)])
        subjects_val = np.repeat([2, 3], [6, 12])
        split = (X_train, X_val, y_train, y_val, np.ones(30, dtype=int), subjects_val)
        expected = np.concatenate([[1, 2, 3, 4, 5, 1], np.repeat(np.arange(1, 7), 2)])

        with tempfile.TemporaryDirectory() as temporary_dir:
            output = Path(temporary_dir) / "nested" / "results"
            with patch("random_forest.get_train_validation_data", return_value=split):
                with patch("random_forest.RandomForestClassifier.fit", autospec=True,
                           side_effect=RandomForestClassifier.fit) as fit:
                    with patch("random_forest.RandomForestClassifier.predict", autospec=True,
                               side_effect=RandomForestClassifier.predict) as predict:
                        with patch("random_forest.time.perf_counter",
                                   side_effect=[10., 10.25, 20., 20.5]):
                            with redirect_stdout(StringIO()):
                                model = train_random_forest(output)
            fit.assert_called_once()
            predict.assert_called_once()
            assert_array_equal(fit.call_args.args[1], X_train)
            assert_array_equal(fit.call_args.args[2], y_train)
            assert_array_equal(predict.call_args.args[1], X_val)
            assert_array_equal(model.predict(X_val), expected)
            self.assertEqual((model.n_estimators, model.random_state, model.n_jobs), (100, 42, -1))
            with (output / "random_forest_metrics.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(float(rows[0]["Accuracy"]), 17 / 18)
            self.assertAlmostEqual(float(rows[0]["Macro-F1"]), f1_score(y_val, expected, average="macro"))
            self.assertEqual(float(rows[0]["Training Time (s)"]), .25)
            self.assertEqual(float(rows[0]["Prediction Time (s)"]), .5)
            with (output / "random_forest_participants.csv").open(newline="") as source:
                participants = list(csv.DictReader(source))
            self.assertEqual([int(row["Participant"]) for row in participants], [2, 3])
            for row, accuracy, macro_f1 in zip(participants, [5 / 6, 1.], [7 / 9, 1.]):
                self.assertAlmostEqual(float(row["Accuracy"]), accuracy)
                self.assertAlmostEqual(float(row["Macro-F1"]), macro_f1)
            with Image.open(output / "random_forest_confusion_matrix.png") as plot:
                self.assertEqual(plot.format, "PNG")
                plot.verify()

    def test_real_splitter_excludes_validation_participants_and_forest_is_deterministic(self):
        subjects = np.repeat(np.arange(1, 11), 12)
        y = np.tile(np.repeat(np.arange(1, 7), 2), 10)
        X = np.column_stack([y * 10., np.arange(120)])

        def training_only(split):
            self.assertEqual(split, "train")
            return X, y, subjects

        with patch("split_data.load_split", side_effect=training_only) as loader:
            X_train, X_val, y_train, y_val, s_train, s_val = get_train_validation_data()
            self.assertEqual(np.intersect1d(s_train, s_val).size, 0)
            models = []
            for _ in range(2):
                with tempfile.TemporaryDirectory() as output:
                    with patch("random_forest.RandomForestClassifier.fit", autospec=True,
                               side_effect=RandomForestClassifier.fit) as fit:
                        with redirect_stdout(StringIO()):
                            models.append(train_random_forest(output))
                    assert_array_equal(fit.call_args.args[1], X_train)
                    assert_array_equal(fit.call_args.args[2], y_train)
                    # The row identifier proves that no held-out group entered fit.
                    fitted_rows = fit.call_args.args[1][:, 1].astype(int)
                    self.assertEqual(np.intersect1d(subjects[fitted_rows], s_val).size, 0)
            self.assertEqual(loader.call_count, 3)
        predictions = [model.predict(X_val) for model in models]
        assert_array_equal(predictions[0], predictions[1])
        self.assertEqual(predictions[0].shape, y_val.shape)
        self.assertEqual(accuracy_score(y_val, predictions[0]), 1.)
