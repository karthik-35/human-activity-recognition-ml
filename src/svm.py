"""RBF SVM baseline using the shared participant-separated validation split."""

import csv
from pathlib import Path
import time

import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from split_data import get_train_validation_data


def train_svm(results_dir=None):
    """Fit a scaler and SVM on training participants; save validation results."""
    (
        X_train, X_val,
        y_train, y_val,
        subjects_train, subjects_val
    ) = get_train_validation_data()

    # fit learns scaling from X_train only. predict reuses the fitted scaler.
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)),
    ])

    # Include preprocessing in both timings so they cover the full pipeline.
    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_val)
    prediction_time = time.perf_counter() - start

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)
    activity_labels = [1, 2, 3, 4, 5, 6]
    activity_names = [
        "Walking", "Walking Upstairs", "Walking Downstairs",
        "Sitting", "Standing", "Laying"
    ]
    report = classification_report(
        y_val, predictions,
        labels=activity_labels,
        target_names=activity_names,
        output_dict=True,
        zero_division=0
    )

    if results_dir is None:
        results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Match the Random Forest and KNN summary columns and metric definitions.
    with (results_dir / "svm_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Model", "Accuracy", "Macro-F1",
            "Training Time (s)", "Prediction Time (s)"
        ])
        writer.writerow([
            "SVM (RBF)", accuracy, macro_f1, training_time, prediction_time
        ])

    report_file = results_dir / "svm_classification_report.csv"
    with report_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Activity", "Precision", "Recall", "F1", "Support"])
        for name in activity_names + ["macro avg", "weighted avg"]:
            scores = report[name]
            writer.writerow([
                name, scores["precision"], scores["recall"],
                scores["f1-score"], int(scores["support"])
            ])

    display = ConfusionMatrixDisplay.from_predictions(
        y_val, predictions,
        labels=activity_labels,
        display_labels=activity_names,
        cmap="Blues",
        xticks_rotation=45
    )
    display.ax_.set_title("SVM (RBF) - Validation Confusion Matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(results_dir / "svm_confusion_matrix.png", dpi=200)
    plt.close(display.figure_)

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Training participants: {len(set(subjects_train))}")
    print(f"Validation participants: {sorted(set(subjects_val.tolist()))}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Training time (including scaling): {training_time:.6f} seconds")
    print(f"Prediction time (including scaling): {prediction_time:.6f} seconds")
    print(f"Results saved to: {results_dir}")

    return model


if __name__ == "__main__":
    train_svm()
