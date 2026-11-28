"""Compare the RBF SVM baseline with 100, 50, and 20 scratch PCA components."""

import csv
from pathlib import Path
import time

from matplotlib.figure import Figure
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pca import PCAFromScratch
from split_data import get_train_validation_data


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
COMPONENT_COUNTS = (None, 100, 50, 20)


def evaluate_configuration(X_train, X_val, y_train, y_val, n_components=None):
    """Fit fresh preprocessing and SVM; time all training and prediction steps."""
    scaler = StandardScaler()
    pca = PCAFromScratch(n_components) if n_components is not None else None
    model = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)

    start = time.perf_counter()
    X_train_model = scaler.fit_transform(X_train)
    if pca is not None:
        X_train_model = pca.fit_transform(X_train_model)
    model.fit(X_train_model, y_train)
    training_time = time.perf_counter() - start

    # Reuse training means, scales, and PCA directions for validation.
    start = time.perf_counter()
    X_val_model = scaler.transform(X_val)
    if pca is not None:
        X_val_model = pca.transform(X_val_model)
    predictions = model.predict(X_val_model)
    prediction_time = time.perf_counter() - start

    n_features = X_train_model.shape[1]
    # This is SVC's documented gamma="scale" formula, using training data only.
    variance = X_train_model.var()
    effective_gamma = 1.0 / (n_features * variance) if variance > 0 else 1.0
    retained_ratio = None
    if pca is not None:
        retained_ratio = float(pca.explained_variance_ratio_.sum())

    return {
        "configuration": "SVM (all features)" if pca is None else f"SVM + PCA ({n_components})",
        "n_input_features": n_features,
        "accuracy": accuracy_score(y_val, predictions),
        "macro_f1": f1_score(y_val, predictions, average="macro", zero_division=0),
        "training_time_s": training_time,
        "prediction_time_s": prediction_time,
        "pca_variance_retained_ratio": retained_ratio,
        "effective_gamma": effective_gamma,
    }


def save_results(results, output_dir):
    """Write the comparison table and a grouped accuracy/macro-F1 chart."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "svm_pca_comparison.csv"
    plot_path = output_dir / "svm_pca_comparison.png"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    figure = Figure(figsize=(10, 5.5), layout="constrained")
    axis = figure.subplots()
    positions = np.arange(len(results))
    width = 0.36
    for offset, metric, label, color in [
        (-width / 2, "accuracy", "Validation accuracy", "#2878a5"),
        (width / 2, "macro_f1", "Validation macro-F1", "#d77a2b"),
    ]:
        bars = axis.bar(
            positions + offset,
            [100 * row[metric] for row in results],
            width, label=label, color=color
        )
        axis.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9)
    axis.set_xticks(positions, [
        f"All features\n({row['n_input_features']})"
        if row["pca_variance_retained_ratio"] is None
        else f"PCA\n({row['n_input_features']})"
        for row in results
    ])
    axis.set_ylabel("Validation score (%)")
    axis.set_ylim(0, 110)
    axis.set_yticks(range(0, 101, 20))
    axis.set_xlabel("Features supplied to RBF SVM")
    axis.set_title("SVM with and without PCA\nSame participant-separated validation split")
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="lower right")
    figure.savefig(plot_path, dpi=180)
    return csv_path, plot_path


def main(output_dir=RESULTS_DIR):
    X_train, X_val, y_train, y_val, train_subjects, val_subjects = get_train_validation_data()
    # Keep the shared split's separation explicit in this experiment too.
    if np.intersect1d(train_subjects, val_subjects).size:
        raise ValueError("Training and validation participants must not overlap.")

    print(f"Training: {X_train.shape}, {len(np.unique(train_subjects))} participants")
    print(f"Validation: {X_val.shape}, participants {np.unique(val_subjects).tolist()}")
    results = []
    for count in COMPONENT_COUNTS:
        row = evaluate_configuration(X_train, X_val, y_train, y_val, count)
        results.append(row)
        variance = row["pca_variance_retained_ratio"]
        variance_text = "N/A" if variance is None else f"{100 * variance:.2f}%"
        print(
            f"{row['configuration']}: accuracy={row['accuracy']:.4f}, "
            f"macro-F1={row['macro_f1']:.4f}, train={row['training_time_s']:.6f}s, "
            f"predict={row['prediction_time_s']:.6f}s, variance={variance_text}, "
            f"effective gamma={row['effective_gamma']:.8f}"
        )

    csv_path, plot_path = save_results(results, output_dir)
    print(f"Saved results: {csv_path}")
    print(f"Saved plot: {plot_path}")
    return results


if __name__ == "__main__":
    main()
