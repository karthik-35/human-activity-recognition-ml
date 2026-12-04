
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from load_data import load_split


def get_train_validation_data():
    X, y, subjects = load_split("train")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, val_idx = next(
        splitter.split(X, y, groups=subjects)
    )

    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    subjects_train = subjects[train_idx]
    subjects_val = subjects[val_idx]

    if np.intersect1d(subjects_train, subjects_val).size:
        raise ValueError("Training and validation participants must not overlap.")

    return (
        X_train, X_val,
        y_train, y_val,
        subjects_train, subjects_val
    )


if __name__ == "__main__":
    (
        X_train, X_val,
        y_train, y_val,
        subjects_train, subjects_val
    ) = get_train_validation_data()

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Features:", X_train.shape[1])
    print("Training participants:", len(np.unique(subjects_train)))
    print("Validation participants:", len(np.unique(subjects_val)))
    print(
        "Participant overlap:",
        np.intersect1d(subjects_train, subjects_val)
    )
