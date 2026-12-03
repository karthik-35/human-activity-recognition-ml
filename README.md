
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

## Focused SVM + PCA Comparison

**Research question:** Does reducing the number of features with PCA make RBF
SVM faster while preserving its validation accuracy?

Run the four configurations with the project virtual environment active:

```bash
python src/svm_pca_experiment.py
```

The experiment compares all 561 features against 100, 50, and 20 components
from our existing NumPy `PCAFromScratch`. Every configuration uses the same
5,551 training samples and 1,801 validation samples from
`get_train_validation_data()`. Training and validation participants never
overlap. The held-out test set is never loaded or evaluated.

Each configuration independently fits a fresh `StandardScaler` on training
data. PCA, when used, is fitted on the standardized training data only.
Validation data is transformed using those fitted training means, scales,
and PCA directions. PCA scores are not whitened or scaled again. Every SVM
uses `SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)` with all other
settings at their defaults. No hyperparameter search is performed.

Training time includes scaling and transforming training data, fitting and
applying PCA when present, and fitting SVM. Prediction time includes validation
scaling, PCA transformation when present, and SVM prediction. Data loading,
metrics, and plotting are excluded. Preprocessing is recomputed for each
configuration, with no shared fitted scaler or cached PCA decomposition.

| Configuration | SVM input features | Accuracy | Macro-F1 | Training (s) | Prediction (s) | PCA variance retained |
|---|---:|---:|---:|---:|---:|---:|
| SVM, all features | 561 | 94.78% | 94.25% | 0.434768 | 0.491318 | N/A |
| SVM + PCA 100 | 100 | 94.45% | 93.89% | 0.221329 | 0.155827 | 95.07% |
| SVM + PCA 50 | 50 | 92.84% | 92.25% | 0.172355 | 0.104416 | 87.89% |
| SVM + PCA 20 | 20 | 88.78% | 88.00% | 0.155105 | 0.074761 | 77.73% |

![Validation accuracy and macro-F1 for the four SVM configurations](results/svm_pca_comparison.png)

The full-feature SVM achieved the highest accuracy and macro-F1. PCA with 100
components was the closest: accuracy dropped by 0.33 percentage points while
training was about 1.96 times faster and prediction was about 3.15 times faster
in this run, even including PCA overhead. Reducing to 50 or 20 components saved
more time but reduced accuracy by 1.94 or 6.00 percentage points respectively.
PCA keeps directions with high variance, which are not necessarily the
directions that best distinguish activities; retaining variance does not
guarantee retaining classification accuracy.

The CSV stores scores as fractions, timings in seconds, and
`pca_variance_retained_ratio` as a fraction of total **standardized training**
variance. This differs from the earlier PCA explained-variance analysis, which
uses unscaled features. The no-PCA row leaves the retained-variance field
blank because no PCA was fitted. It reruns the baseline for comparable timings;
the original Random Forest, KNN, and SVM results files are preserved.

**Comparison limitations:** `gamma="scale"` uses
`1 / (n_input_features * training_input.var())`, where `training_input` is the
data reaching SVM after preprocessing. Keeping this setting fixed does not
keep its numeric value fixed: effective gamma changes from about 0.00178253
without PCA to 0.00187491, 0.00202824, and 0.00229331 with 100, 50, and 20
components. Each value is recorded in the CSV. Thus, the comparison measures
the combined effect of dimensionality reduction and the resulting automatic
kernel-width adjustment, rather than isolating feature count at fixed gamma.
This is one participant split and one timing run per configuration, in a fixed
order; small accuracy differences and speed ratios may vary with participants,
computer workload, and timing repetition. These are validation results and
make no claim about final held-out test performance.

The script saves `results/svm_pca_comparison.csv` and
`results/svm_pca_comparison.png`. Run all project tests with:

```bash
python -m unittest discover -s src -p 'test_*.py' -v
```

The new experiment tests check participant separation, training-only scaler
and PCA fitting, validation transformations, component dimensions, all four
configurations, known metric values, timings, and CSV/PNG outputs. Test outputs
use temporary directories and preserve the recorded experiment results.

## Generated Results

The `results/` folder contains:

- `knn_metrics.csv`
- `knn_confusion_matrix.png`
- `svm_metrics.csv`
- `svm_classification_report.csv`
- `svm_confusion_matrix.png`
- `svm_pca_comparison.csv`
- `svm_pca_comparison.png`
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
- [x] Focused SVM + PCA comparison (100, 50, and 20 components)
- [ ] Final test evaluation
- [x] Final report and presentation
