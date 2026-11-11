"""Plot saved validation results without training a model or loading sensor data.

Run from the project root: python src/plot_random_forest_participants.py
"""

import csv
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def plot_participant_results():
    csv_path = RESULTS_DIR / "random_forest_participants.csv"
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        rows = sorted(csv.DictReader(csv_file), key=lambda row: int(row["Participant"]))

    participants = [int(row["Participant"]) for row in rows]
    accuracy = np.array([float(row["Accuracy"]) for row in rows])
    macro_f1 = np.array([float(row["Macro-F1"]) for row in rows])
    if not participants or len(set(participants)) != len(participants):
        raise ValueError("Results must contain unique validation participants.")
    for scores in (accuracy, macro_f1):
        if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
            raise ValueError("Accuracy and macro-F1 must be finite fractions from 0 to 1.")

    figure = Figure(figsize=(9, 5), layout="constrained")
    axis = figure.subplots()
    positions = np.arange(len(participants))
    width = 0.36
    accuracy_bars = axis.bar(
        positions - width / 2, 100 * accuracy, width,
        label="Accuracy", color="#2878a5",
    )
    f1_bars = axis.bar(
        positions + width / 2, 100 * macro_f1, width,
        label="Macro-F1", color="#d18f26",
    )
    for bars in (accuracy_bars, f1_bars):
        axis.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)

    axis.set_xticks(positions, [str(participant) for participant in participants])
    axis.set_xlabel("Validation participant")
    axis.set_ylabel("Score (%)")
    axis.set_ylim(0, 110)
    axis.set_yticks(range(0, 101, 20))
    axis.set_title("Random Forest validation performance by participant", pad=34)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
                ncol=2, frameon=False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.25)

    plot_path = RESULTS_DIR / "random_forest_participants.png"
    figure.savefig(plot_path, dpi=200)
    print(f"Saved participant comparison: {plot_path}")
    return plot_path


if __name__ == "__main__":
    plot_participant_results()
