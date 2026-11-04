
import time
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    ConfusionMatrixDisplay
)
import csv
from split_data import get_train_validation_data


def train_random_forest():
    (
        X_train, X_val,
        y_train, y_val,
        subjects_train, subjects_val
    ) = get_train_validation_data()

    print("Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    # Measure training time
    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    # Measure prediction time
    start = time.perf_counter()
    predictions = model.predict(X_val)
    prediction_time = time.perf_counter() - start

    # Evaluate predictions
    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(
        y_val, predictions, average="macro"
    )


    # Create and save the confusion matrix
    activity_names = [
        "Walking",
        "Walking Upstairs",
        "Walking Downstairs",
        "Sitting",
        "Standing",
        "Laying"
    ]

    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(exist_ok=True)

    ConfusionMatrixDisplay.from_predictions(
        y_val,
        predictions,
        labels=[1, 2, 3, 4, 5, 6],
        display_labels=activity_names,
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title("Random Forest - Validation Confusion Matrix")
    plt.tight_layout()
    plt.savefig(results_dir / "random_forest_confusion_matrix.png", dpi=200)
    plt.close()

    print("Confusion matrix saved in results/")

    print("\nRandom Forest Results")
    print("----------------------")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Training time: {training_time:.3f} seconds")
    print(f"Prediction time: {prediction_time:.3f} seconds")


    print("\nPerformance by Participant")
    print("--------------------------")

    for subject_id in sorted(set(subjects_val)):
        mask = subjects_val == subject_id

        accuracy = accuracy_score(
            y_val[mask], predictions[mask]
        )

        macro_f1 = f1_score(
            y_val[mask],
            predictions[mask],
            average="macro",
            labels=[1, 2, 3, 4, 5, 6],
            zero_division=0
        )

        print(
            f"Participant {subject_id}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro-F1={macro_f1:.4f}"
        )
    


    # Save overall evaluation results
    results_file = results_dir / "random_forest_metrics.csv"

    with open(results_file, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Model", "Accuracy", "Macro-F1",
            "Training Time (s)", "Prediction Time (s)"
        ])

        writer.writerow([
            "Random Forest",
            accuracy_score(y_val, predictions),
            f1_score(y_val, predictions, average="macro"),
            training_time,
            prediction_time
        ])

    print("\nResults saved to:", results_file)

    # Save overall evaluation results
    results_file = results_dir / "random_forest_metrics.csv"

    with open(results_file, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Model", "Accuracy", "Macro-F1",
            "Training Time (s)", "Prediction Time (s)"
        ])

        writer.writerow([
            "Random Forest",
            accuracy_score(y_val, predictions),
            f1_score(y_val, predictions, average="macro"),
            training_time,
            prediction_time
        ])

    print("\nResults saved to:", results_file)



    return model


if __name__ == "__main__":
    train_random_forest()
