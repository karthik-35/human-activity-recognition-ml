
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "UCI HAR Dataset"

def load_split(split):
    folder = DATA_DIR / split

    X = np.loadtxt(folder / f"X_{split}.txt")
    y = np.loadtxt(folder / f"y_{split}.txt", dtype=int)
    subjects = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)

    return X, y, subjects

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
