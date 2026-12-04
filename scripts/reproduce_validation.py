"""Rerun the existing validation experiments without replacing tracked results."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from knn import train_knn
from pca_analysis import main as analyze_pca
from random_forest import train_random_forest
from split_data import get_train_validation_data
from svm import train_svm
from svm_pca_experiment import main as compare_svm_pca


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "validation")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output == ROOT / "results" or ROOT / "results" in output.parents:
        parser.error("Choose an output directory outside historical results/.")
    if output.exists() and any(output.iterdir()):
        parser.error("Choose a new or empty output directory to preserve prior runs.")

    # Record public split identifiers and package versions, never local machine paths.
    X_train, X_val, _, _, train_subjects, val_subjects = get_train_validation_data()
    manifest = {
        "evaluation": "participant-separated validation; no held-out test evaluation",
        "random_state": 42,
        "training_shape": list(X_train.shape),
        "validation_shape": list(X_val.shape),
        "training_participants": sorted(set(train_subjects.tolist())),
        "validation_participants": sorted(set(val_subjects.tolist())),
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in
                     ("numpy", "scipy", "scikit-learn", "matplotlib", "pillow")},
    }
    train_knn(output)
    train_random_forest(output)
    train_svm(output)
    analyze_pca(output)
    compare_svm_pca(output)
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
