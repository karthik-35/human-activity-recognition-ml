# Human Activity Recognition: Generalization to Unseen Participants

Classify six activities from smartphone accelerometer and gyroscope features,
comparing **KNN, Random Forest, and RBF SVM** on the UCI HAR dataset. The central
question is whether models generalize to people excluded from training. A focused
study examines the validation accuracy and runtime tradeoff of PCA before SVM.

**Built as part of a three-person team project** for CSCE 4205 — Machine Learning.
Documented team roles: Neevia Vinod (KNN), Karthikeya Pullemla (Random Forest),
Milan Chaulagain (SVM); PCA experiments, report, and presentation were shared work.
These are team results; repository commit authorship does not establish individual
implementation ownership.

- **Data:** 10,299 windows, 561 supplied features, six activities, 30 participants.
- **Design:** 5,551 fitting rows / 16 participants and 1,801 validation rows / five
  different participants. The official 2,947-row test split remains reserved.
- **Methodology:** shared participant split, training-only scaling/PCA, fixed seeds,
  accuracy and macro-F1, confusion matrices, and Random Forest participant analysis.
- **Strongest saved result:** SVM reaches **94.78% validation accuracy / 94.25%
  macro-F1**; PCA-100 reaches **94.45% validation accuracy / 93.89% macro-F1**
  with lower recorded runtime.
  Random Forest's participant 25 result (**79.22% accuracy**) shows why
  aggregate performance alone is insufficient.
- **Engineering:** NumPy/SVD PCA with mathematical correctness tests, preprocessing
  boundary tests, verified data download, isolated reproduction outputs, and CI.
- **Limits:** one validation split, single-run timings, and no finalized held-out
  test evaluation. These results do not establish deployment performance.

## Recorded validation results

All classifier scores below use the same participant-separated validation set.
Accuracy is the fraction of correctly classified windows; macro-F1 gives each
activity equal weight. These pooled metrics are not averages over participants.

| Model | Validation accuracy | Validation macro-F1 | Source |
|---|---:|---:|---|
| KNN, k=5 | 90.62% | 90.03% | [CSV](results/knn_metrics.csv) |
| Random Forest, 100 trees | 93.11% | 92.33% | [CSV](results/random_forest_metrics.csv) |
| RBF SVM, C=1 | 94.78% | 94.25% | [CSV](results/svm_metrics.csv) |

Each baseline has a labeled confusion matrix in `results/`. SVM also has a
[per-class report](results/svm_classification_report.csv). Only Random Forest has
[saved participant metrics](results/random_forest_participants.csv): participant
25 scores 79.22% accuracy / 75.19% macro-F1, while participant 15 scores 100% on
both. All six activities occur for each of these validation participants. The
[participant report](reports/random_forest_validation.md) discusses the variation
without attributing it to an untested cause.

The CSVs include fit/prediction seconds from individual runs. They are historical
observations, not hardware benchmarks. No fitted model files, per-window
predictions, confidence intervals, or held-out test metrics are tracked.

## Dataset and evaluation protocol

Use [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones),
DOI [10.24432/C54S4K](https://doi.org/10.24432/C54S4K). The six labels are walking,
walking upstairs, walking downstairs, sitting, standing, and laying. Recognizing
these activities from inertial sensors is relevant to mobile and wearable sensing;
separating people tests transfer beyond the people used for fitting.

The project uses the dataset's **561 precomputed features**, rather than training
on raw signals. UCI provides features from 2.56-second windows with 50% overlap
and describes them as normalized to [-1, 1]. Grouping by participant keeps all
windows from a person together. Upstream feature extraction and normalization
are supplied by UCI and are not reproduced or independently audited here.

| Subset | Windows | Participants | Purpose |
|---|---:|---:|---|
| Official training split | 7,352 | 21 | Source for fitting and validation |
| Fitting subset | 5,551 | 16 | Fit estimators and preprocessing |
| Validation subset | 1,801 | 5 | Compare models and PCA configurations |
| Official held-out test split | 2,947 | 9 | Reserved; no final evaluation recorded |

[The shared splitter](src/split_data.py) loads only `train`, then uses
`GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)`. The fraction refers
to participants, not rows; it is not stratified by activity.

- Fitting IDs: **5, 6, 7, 8, 11, 14, 16, 17, 19, 21, 22, 23, 26, 28, 29, 30**.
- Validation IDs: **1, 3, 15, 25, 27**.
- Official test IDs: **2, 4, 9, 10, 12, 13, 18, 20, 24**.

These sets are disjoint in the official files. The splitter rejects overlapping
fitting/validation participant sets. IDs are grouping metadata, never model
features. No script performs a hyperparameter search or selects settings using
test performance. The loader can read the official test split explicitly, but
training, validation, PCA analysis, and automated tests do not request it.

## Models and preprocessing

| Method | Repository preprocessing | Estimator settings |
|---|---|---|
| KNN | Supplied features directly | `KNeighborsClassifier(n_neighbors=5)`; uniform votes, default Euclidean distance |
| Random Forest | Supplied features directly | `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)` |
| RBF SVM | `StandardScaler` in a scikit-learn pipeline | `SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)` |
| SVM + PCA | Training-fitted StandardScaler, then NumPy `PCAFromScratch`; no whitening | Same SVC settings |

Other estimator options retain scikit-learn defaults; SVM probability estimation
is disabled. KNN has no random fitting step. Every scaler and PCA is fitted only
on fitting rows; validation uses the stored training statistics and directions.
No repository feature selection or learned normalization uses validation/test
rows. The three baselines use different preprocessing, so this compares these
configured pipelines rather than isolating estimator choice alone.

## Focused study: SVM with PCA

**Question:** Does reducing the input dimensions make RBF SVM faster while
preserving validation accuracy? The independent variable is no PCA versus
100, 50, or 20 components. The split, labels, scaler procedure, C, kernel, and
random seed stay fixed. Each configuration fits fresh preprocessing on fitting
rows. Metrics and all values below come from the
[focused-study CSV](results/svm_pca_comparison.csv).

| SVM input | Validation accuracy | Validation macro-F1 | Fit (s) | Predict (s) | Standardized training variance retained |
|---|---:|---:|---:|---:|---:|
| All 561 features | 94.78% | 94.25% | 0.434768 | 0.491318 | N/A |
| PCA 100 | 94.45% | 93.89% | 0.221329 | 0.155827 | 95.07% |
| PCA 50 | 92.84% | 92.25% | 0.172355 | 0.104416 | 87.89% |
| PCA 20 | 88.78% | 88.00% | 0.155105 | 0.074761 | 77.73% |

![SVM validation comparison](results/svm_pca_comparison.png)

Full-feature SVM has the highest saved scores. PCA-100 comes closest, with an
accuracy decrease of 0.33 percentage points and lower recorded fit/prediction
time. More aggressive reduction lowers accuracy further. Retaining feature
variance does not guarantee retaining information useful for classification.

Fit time includes training scaling, PCA fitting/projection when used, and SVM
fitting. Prediction time includes validation transformations and prediction.
Loading, metrics, and plots are excluded. Preprocessing is recomputed per
configuration. The no-PCA baseline is rerun in this study for comparable timing.

**Control limitation:** `gamma="scale"` computes
`1 / (n_input_features * training_input.var())`. Its numeric value changes after
PCA, so this study measures dimensionality reduction together with automatic
kernel-width adjustment. Effective gamma is recorded in the CSV. It does not
isolate feature count at fixed gamma. There is one timing run per configuration,
in fixed order, with no uncertainty estimates or repeated participant splits.

The separate [PCA variance analysis](results/pca_explained_variance.csv) fits
centered **unscaled** fitting features: 20, 50, and 100 components retain 86.25%,
93.36%, and 97.40% of training variance. Those totals differ from the standardized
SVM study. PCA uses reduced SVD; explained variance ratios divide retained sample
variances by total training variance, including discarded directions.

## Reproduce

Run from the repository root with **Python 3.11**:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python -m unittest discover -s src -p 'test_*.py' -v
python scripts/reproduce_validation.py
```

The downloader retrieves the official approximately 58 MB outer ZIP, checks its
SHA-256, opens the nested `UCI HAR Dataset.zip`, and extracts metadata plus the
three **training** files to `data/UCI HAR Dataset/`. Data is ignored by Git.
It refuses to overwrite different local files. For an existing official outer
ZIP, use `python scripts/download_data.py --archive /path/to/download.zip`.
Alternatively, manually extract the inner dataset folder at the same location.
The scripts need `train/X_train.txt`, `train/y_train.txt`, and
`train/subject_train.txt`; raw inertial signal files are unnecessary.

`reproduce_validation.py` runs all three baselines, unscaled PCA variance analysis,
and the four SVM/PCA configurations. It writes to ignored `outputs/validation/`,
including package versions and public participant IDs in `run_manifest.json`.
It requires a new/empty output directory; subsequent runs can use
`--output-dir outputs/another-run`. Historical `results/` files are preserved.
The participant chart can separately be regenerated from its recorded CSV.
Numerical libraries/platforms can affect floating-point results; timings vary.
Direct dependency pins retain the original scientific-package versions, but
transitive dependencies are not fully locked. Historical runs have no manifests.

The original entry points remain supported. **These overwrite their corresponding
files in `results/`**, so prefer the isolated reproduction command above:

```bash
python src/knn.py
python src/random_forest.py
python src/svm.py
python src/pca_analysis.py
python src/svm_pca_experiment.py
python src/plot_random_forest_participants.py  # chart from recorded CSV only
```

No preprocessing command is required before training: scripts load the supplied
features and fit their own preprocessing. None of these commands evaluates the
held-out test set. `download_data.py --include-test` optionally places official
test files on disk; it does not evaluate them. `python src/load_data.py` is a
metadata inspection command that reads both official splits and therefore needs
those optional test files.

## Tests and CI

[GitHub Actions](.github/workflows/tests.yml) uses Python 3.11 and a headless plotting
backend. It first runs synthetic tests without any dataset, then downloads only
the public training files from the verified archive and runs **every test**.
No credentials, GPU, held-out data, or timing thresholds are required. Existing
HAR integration tests remain mandatory. The workflow's first test step lists the
same data-independent cases that can be run locally without downloading data.

Coverage includes row alignment and loader failures; deterministic whole-participant
splitting; actual KNN, forest, and SVM fits; training-only scaler/PCA fitting;
known metric values; participant masking; PCA mathematics and invalid components;
and CSV/PNG outputs in temporary directories. Tests do not prove generalization
beyond this dataset or exhaustive correctness of scikit-learn. No lint/format tool
is configured.

## Project layout

```text
.github/workflows/tests.yml           # synthetic tests + full HAR integration suite
scripts/
  download_data.py                    # verified official data setup
  reproduce_validation.py            # isolated validation runs and run manifest
src/
  load_data.py, split_data.py         # aligned loading and participant grouping
  knn.py, random_forest.py, svm.py     # three validation baselines
  pca.py, pca_analysis.py             # NumPy PCA and unscaled variance analysis
  svm_pca_experiment.py               # focused standardized PCA/SVM study
  plot_random_forest_participants.py  # chart from recorded participant CSV
  test_*.py                          # synthetic and HAR integration tests
results/
  {knn,random_forest,svm}_metrics.csv
  {knn,random_forest,svm}_confusion_matrix.png
  random_forest_participants.{csv,png}
  svm_classification_report.csv
  pca_explained_variance.{csv,png}
  svm_pca_comparison.{csv,png}
reports/
  random_forest_validation.md
  repository_review.md                # methodology review and remaining limitations
requirements.txt
README.md
data/UCI HAR Dataset/                # local, ignored
outputs/                            # local reproduction outputs, ignored
```

## Limitations and team context

The saved experiments use one fixed validation split with five validation people.
Repeated inspection can influence model choices; validation scores are exploratory
selection evidence, not an unbiased final estimate. There are no group cross-validation
intervals, repeated timing measurements, or final held-out test results. Participant
analysis currently covers only Random Forest. Upstream normalization is inherited
from the supplied features. A final experiment should freeze the model and protocol
before fitting on the official training split and evaluating the reserved test
participants once; that experiment is not implemented here.

This repository originated as a CSCE 4205 team project comparing three methods and
then studying one in more depth. Documented responsibilities remain Neevia Vinod
(KNN), Karthikeya Pullemla (Random Forest), Milan Chaulagain (SVM), and all members
(PCA experiments, report, presentation). The earlier README marked the final course
report and presentation complete, but those deliverables are not tracked here.
Individual implementation ownership beyond the documented roles cannot be verified
from commit authorship alone. No project source-code license is currently included;
team agreement is needed before choosing one.

Dataset citation: Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., and Parra, X.
(2013), *Human Activity Recognition Using Smartphones*, UCI Machine Learning
Repository, DOI [10.24432/C54S4K](https://doi.org/10.24432/C54S4K).
The [UCI dataset page](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
lists the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [official archive](https://archive.ics.uci.edu/static/public/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones.zip)
also contains a legacy `README.txt` prohibiting commercial use, which differs from
the current UCI license listing. The downloader preserves that notice locally.
Clarify these differing notices with the dataset maintainers before commercial
dataset use or redistribution. The dataset is not redistributed in this repository.
Neither dataset notice licenses the team's source code.

Related paper: Anguita, Ghio, Oneto, Parra, and Reyes-Ortiz,
*A Public Domain Dataset for Human Activity Recognition Using Smartphones*,
ESANN 2013; see the linked UCI dataset and its accompanying documentation.
