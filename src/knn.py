"""KNN baseline on the same participant split used by Random Forest."""

import csv
from pathlib import Path
import time

import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, f1_score
from sklearn.neighbors import KNeighborsClassifier

from split_data import get_train_validation_data


def train_knn(results_dir=None):
    """Train 5-neighbor KNN and save validation metrics and a confusion matrix."""
    (
        X_train, X_val,
        y_train, y_val,
        subjects_train, subjects_val
    ) = get_train_validation_data()

    # Use the supplied HAR features directly, as Random Forest does.
    model = KNeighborsClassifier(n_neighbors=5)

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_val)
    prediction_time = time.perf_counter() - start

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)

    if results_dir is None:
        results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Keep the same CSV columns as the Random Forest results for comparison.
    results_file = results_dir / "knn_metrics.csv"
    with results_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Model", "Accuracy", "Macro-F1",
            "Training Time (s)", "Prediction Time (s)"
        ])
        writer.writerow([
            "KNN (k=5)", accuracy, macro_f1, training_time, prediction_time
        ])

    activity_names = [
        "Walking", "Walking Upstairs", "Walking Downstairs",
        "Sitting", "Standing", "Laying"
    ]
    display = ConfusionMatrixDisplay.from_predictions(
        y_val,
        predictions,
        labels=[1, 2, 3, 4, 5, 6],
        display_labels=activity_names,
        cmap="Blues",
        xticks_rotation=45
    )
    display.ax_.set_title("KNN (k=5) - Validation Confusion Matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(results_dir / "knn_confusion_matrix.png", dpi=200)
    plt.close(display.figure_)

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Training participants: {len(set(subjects_train))}")
    print(f"Validation participants: {sorted(set(subjects_val.tolist()))}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Training time: {training_time:.6f} seconds")
    print(f"Prediction time: {prediction_time:.6f} seconds")
    print(f"Results saved to: {results_dir}")

    return model


if __name__ == "__main__":
    train_knn()
