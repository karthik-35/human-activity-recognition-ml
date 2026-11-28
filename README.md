
# Human Activity Recognition Using Machine Learning

CSCE 4205 - Machine Learning Group Project

## Project Overview

This project uses smartphone sensor data to recognize six human activities:

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

We use the UCI Human Activity Recognition (HAR) dataset and compare three machine learning algorithms:

1. K-Nearest Neighbors (KNN)
2. Random Forest
3. RBF-kernel Support Vector Machine (SVM)

We will also study how PCA dimensionality reduction affects SVM performance.

## Team Responsibilities

- Neevia Vinod: KNN
- Karthikeya Pullemla: Random Forest
- Milan Chaulagain: RBF-kernel SVM
- All members: PCA experiments, report, and presentation

## Dataset

Source: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

The dataset contains 10,299 samples, 561 features, and data from 30 participants.

Download and extract the dataset into:

data/UCI HAR Dataset/

The dataset is excluded from GitHub.

## Setup

Use Python 3.11.

Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running KNN

```bash
python src/knn.py
```

This baseline uses scikit-learn's `KNeighborsClassifier(n_neighbors=5)` with
the default uniform voting and Euclidean distance. It uses the 561 supplied
HAR features directly, without additional scaling or PCA.

KNN calls the same `get_train_validation_data()` helper as Random Forest:
5,551 training samples from 16 participants and 1,801 validation samples from
participants 1, 3, 15, 25, and 27. The held-out test set is never loaded.
The script saves validation accuracy, macro-F1, and timings to
`results/knn_metrics.csv`, and a labeled confusion matrix to
`results/knn_confusion_matrix.png`. Timings measure only `fit` and validation
`predict`, excluding data loading, metric calculation, and plotting; they vary
by computer and workload. KNN stores training examples during fitting, so most
of its computation happens during prediction.

Run the KNN tests (including a check against the local HAR training data):

```bash
python -m unittest discover -s src -p 'test_knn.py' -v
```

## Running Random Forest

```bash
python src/random_forest.py
```

This trains Random Forest and evaluates it on a participant-separated validation set.

## Current Random Forest Results

| Metric | Validation Result |
|---|---|
| Accuracy | 93.11% |
| Macro-F1 | 92.33% |
| Training time | Approximately 0.7 seconds |
| Prediction time | Approximately 0.015 seconds |

These are validation results, not final test results.

## Running SVM

```bash
python src/svm.py
```

This baseline uses a scikit-learn pipeline with `StandardScaler` followed by
`SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)`. Other SVC options
keep their defaults; probability estimation is disabled. No hyperparameter
tuning or PCA is performed.

The RBF kernel depends on distances between samples. StandardScaler centers
each feature and scales it to unit variance so features with larger variation
do not dominate those distances. The pipeline fits the scaler only on training
participants, then transforms validation samples using those same training
means and scales. Validation data never contributes to fitting either step.

SVM calls the same `get_train_validation_data()` helper as Random Forest and
KNN: 5,551 training samples from 16 participants and 1,801 validation samples
from participants 1, 3, 15, 25, and 27. There is no participant overlap, and
the held-out test set is never loaded. All 561 supplied features are used.

Accuracy is the fraction of correctly classified validation samples. Macro-F1
is the unweighted mean of the six activity F1 scores, using the same definition
as the existing baselines. The classification report includes per-class
precision, recall, F1, and support (the number of true samples), followed by
macro and support-weighted averages. Undefined precision or F1 is recorded as
zero. Confusion matrix rows are true activities; columns are predicted ones.

| Metric | SVM Validation Result |
|---|---|
| Accuracy | 94.78% |
| Macro-F1 | 94.25% |
| Training time | 0.432295 seconds |
| Prediction time | 0.489224 seconds |

Timings measure pipeline `fit` and `predict`, including training-time scaling
and validation-time transformation respectively. Data loading, evaluation,
and plotting are excluded. These are single-run timings and depend on the
computer and workload. SVM scored higher on this validation split than the
saved Random Forest (93.11% accuracy) and KNN (90.62% accuracy) baselines;
these results do not establish performance on the held-out test set.

The script saves `results/svm_metrics.csv`,
`results/svm_classification_report.csv`, and
`results/svm_confusion_matrix.png`.

Run all project tests, including the SVM tests, with the dataset installed:

```bash
python -m unittest discover -s src -p 'test_*.py' -v
```

The SVM tests check the shared participant split, training-only scaler fitting,
validation transformation, prediction shape, known metric values, and output
files. Test outputs go to temporary directories so saved results are preserved.

## PCA Explained Variance

Run the analysis with the project virtual environment active:

```bash
python src/pca_analysis.py
```

This reuses our NumPy PCA implementation for 20, 50, and 100 components.
PCA is fitted only on the training participants returned by the existing
participant-separated split (`random_state=42`). Validation participants are
excluded from fitting, and the held-out test split is never loaded.
Features are centered using their training means, with no additional scaling.

For each principal component, the explained variance is its squared singular
value divided by `n_train - 1`. Its explained variance ratio divides that
variance by the total variance across all training features, including discarded
components. Summing the retained ratios gives the total fraction preserved.
For data with no variation, the implementation reports zero variances and ratios.

The script prints the totals and saves `results/pca_explained_variance.csv` and
`results/pca_explained_variance.png`. The CSV contains a fraction in
`total_explained_variance_ratio` and a percentage in `variance_preserved_percent`.

Run the original PCA tests and the explained variance tests together:

```bash
python -m unittest discover -s src -p 'test_pca*.py' -v
```

## Generated Results

The `results/` folder contains:

- `knn_metrics.csv`
- `knn_confusion_matrix.png`
- `svm_metrics.csv`
- `svm_classification_report.csv`
- `svm_confusion_matrix.png`
- `random_forest_confusion_matrix.png`
- `random_forest_metrics.csv`
- `random_forest_participants.csv`
- `pca_explained_variance.csv`
- `pca_explained_variance.png`

## Project Status

- [x] Dataset loading
- [x] Participant-separated training and validation
- [x] Random Forest implementation
- [x] Random Forest evaluation
- [x] KNN implementation and validation evaluation
- [x] SVM implementation and validation evaluation
- [ ] PCA experiments
- [ ] Final test evaluation
- [ ] Final report and presentation
