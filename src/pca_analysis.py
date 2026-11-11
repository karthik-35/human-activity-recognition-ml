"""Run from the project root with: python src/pca_analysis.py"""

import csv
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from pca import PCAFromScratch
from split_data import get_train_validation_data


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
COMPONENT_COUNTS = (20, 50, 100)


def calculate_explained_variance(X_train, component_counts=COMPONENT_COUNTS):
    """Measure retained variance relative to all features in training data."""
    results = []
    for n_components in component_counts:
        pca = PCAFromScratch(n_components).fit(X_train)
        total_ratio = float(pca.explained_variance_ratio_.sum())
        results.append({
            "n_components": n_components,
            "total_explained_variance_ratio": total_ratio,
            "variance_preserved_percent": 100 * total_ratio,
        })
    return results


def save_results(results, output_dir=RESULTS_DIR):
    """Save the same totals as a CSV and a labeled comparison plot."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "pca_explained_variance.csv"
    plot_path = output_dir / "pca_explained_variance.png"

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=[
            "n_components",
            "total_explained_variance_ratio",
            "variance_preserved_percent",
        ])
        writer.writeheader()
        writer.writerows(results)

    figure = Figure(figsize=(6.4, 4.2), layout="constrained")
    axis = figure.subplots()
    bars = axis.bar(
        [str(row["n_components"]) for row in results],
        [row["variance_preserved_percent"] for row in results],
        color="#2878a5",
        width=0.6,
    )
    axis.bar_label(bars, fmt="%.2f%%", padding=4)
    axis.set_xlabel("Number of PCA components")
    axis.set_ylabel("Total variance preserved (%)")
    axis.set_title("PCA explained variance\nParticipant-separated training data")
    axis.set_ylim(0, 105)
    axis.set_yticks(range(0, 101, 20))
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(plot_path, dpi=150)
    return csv_path, plot_path


def main(output_dir=RESULTS_DIR):
    # The shared splitter loads only the HAR training split. Fit PCA on its
    # training participants, leaving validation participants out of the fit.
    X_train, _, _, _, subjects_train, _ = get_train_validation_data()
    results = calculate_explained_variance(X_train)

    print(f"Training data: {len(X_train)} samples, {X_train.shape[1]} features, "
          f"{len(np.unique(subjects_train))} participants")
    for row in results:
        print(f"{row['n_components']:3d} components: "
              f"{row['variance_preserved_percent']:.2f}% of total variance preserved")

    csv_path, plot_path = save_results(results, output_dir)
    print(f"Saved results: {csv_path}")
    print(f"Saved plot: {plot_path}")
    return results


if __name__ == "__main__":
    main()
