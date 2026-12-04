
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "UCI HAR Dataset"

def load_split(split, data_dir=None):
    """Load aligned UCI feature, activity, and participant rows without fitting.

    ``data_dir`` permits small on-disk fixtures without changing global paths.
    """
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'.")
    folder = (DATA_DIR if data_dir is None else Path(data_dir)) / split

    try:
        X = np.loadtxt(folder / f"X_{split}.txt", ndmin=2)
        y = np.loadtxt(folder / f"y_{split}.txt", ndmin=1)
        subjects = np.loadtxt(folder / f"subject_{split}.txt", ndmin=1)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Missing UCI HAR files in {folder}. "
            "See README.md dataset setup; run python scripts/download_data.py "
            "for training data (add --include-test only when needed)."
        ) from error

    if (not X.size or y.ndim != 1 or subjects.ndim != 1
            or len(X) != len(y) or len(X) != len(subjects)):
        raise ValueError("Features, labels, and participants must have aligned, non-empty rows.")
    if not all(np.isfinite(values).all() for values in (X, y, subjects)):
        raise ValueError("Dataset values must be finite.")
    if not np.isin(y, np.arange(1, 7)).all():
        raise ValueError("Activity labels must be integers from 1 to 6.")
    if not np.isin(subjects, np.arange(1, 31)).all():
        raise ValueError("Participant IDs must be integers from 1 to 30.")

    return X, y.astype(int), subjects.astype(int)

if __name__ == "__main__":
    X_train, y_train, subjects_train = load_split("train")
    X_test, y_test, subjects_test = load_split("test")

    print("Training samples:", X_train.shape[0])
    print("Testing samples:", X_test.shape[0])
    print("Number of features:", X_train.shape[1])
    print("Activity classes:", np.unique(y_train))
    print("Training participants:", len(np.unique(subjects_train)))
    print("Testing participants:", len(np.unique(subjects_test)))
    print("Participant overlap:",
          np.intersect1d(subjects_train, subjects_test))
