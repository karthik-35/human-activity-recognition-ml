# Repository methodology and engineering review

Scope: review of the original repository at `0ede957`, completed before source or
README changes, followed by bounded reproducibility and correctness improvements.
The review inspected every tracked source file, test, CSV, PNG, report, README,
requirements file, ignore rules, and visible commit history. No Git history was
rewritten, no commits/pushes were made, and repository visibility was not changed.

## Host assessment and positioning

The original landing page initially resembled a course assignment: course heading,
team responsibilities, setup, and separate model-running sections appeared before
a compact comparison. Nevertheless, the implementation supports a carefully
designed classical ML experiment. Its strongest evidence is the participant split,
training-only preprocessing, an implemented SVM/PCA study, and participant analysis.
The original overview's future-tense PCA sentence contradicted the completed study.

A supported portfolio description is:

> Built as part of a three-person team project: human activity recognition evaluated
> under participant-separated validation, comparing KNN, Random Forest, and RBF SVM,
> with training-only preprocessing, a focused PCA/SVM study, and Random Forest
> participant-level analysis.

Feature it as evidence of ML experimental judgment and reproducible software.
Do not describe the validation scores as final test performance, imply individual
ownership of teammates' work, or claim a deployment-ready recognition system.

## Dataset verification and participant integrity

Verified against the actual files in the [official UCI archive](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones),
including its README and feature documentation:

| Partition | Rows | Features | Classes | Participant IDs |
|---|---:|---:|---:|---|
| Official training | 7,352 | 561 | 6 | 1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30 |
| Fitting subset | 5,551 | 561 | 6 | 5, 6, 7, 8, 11, 14, 16, 17, 19, 21, 22, 23, 26, 28, 29, 30 |
| Validation | 1,801 | 561 | 6 | 1, 3, 15, 25, 27 |
| Official test | 2,947 | 561 | 6 | 2, 4, 9, 10, 12, 13, 18, 20, 24 |

The total is 10,299 rows and 30 participants. `subject_train.txt` and
`subject_test.txt` identify the participant for each corresponding feature/label
row. `load_split` preserves this row order. `GroupShuffleSplit` partitions original
training rows by these IDs, with `test_size=0.2`, one split, and seed 42. This
reserves five of 21 participants, not exactly 20% of rows. The splitter is not
class-stratified. All six activities occur for each validation participant.

Original train and test participant sets are disjoint, and all fitting/validation
rows remain inside the original train set. The original runtime overlap check was
an `assert`; it is now a `ValueError`, retaining enforcement under `python -O`.
Automated split tests exercise whole groups, unequal group sizes, row alignment,
determinism, and a deliberately broken splitter. Official test metadata was
inspected to verify counts and separation; no test predictions or metrics were
computed. Test features were not used for fitting or model decisions.

## Transformation and leakage trace

| Path | Fit inputs | Validation handling | Finding |
|---|---|---|---|
| KNN | Supplied fitting feature matrix and fitting labels | Predict on supplied validation features | No repository-fitted preprocessing |
| Random Forest | Supplied fitting feature matrix and fitting labels | Predict on supplied validation features | No repository-fitted preprocessing |
| SVM pipeline | StandardScaler fits fitting rows; SVC fits scaled fitting rows | Scaler transforms with training statistics, then SVC predicts | Training-only fit boundary |
| PCA variance analysis | Centering and SVD fit unscaled fitting rows | No validation metric in this analysis | Training-only exploratory feature analysis |
| Focused SVM/PCA | Fresh scaler fits fitting rows; PCA fits standardized fitting rows; SVC fits their projections | Existing scaler and PCA transform validation rows, then SVC predicts | Training-only fit boundary |

There is no concatenation of splits, repository feature selection, or participant
ID feature. No hyperparameter-search implementation uses validation or test rows
for fitting. Fixed baseline settings and PCA configurations are compared on
validation. Baseline selection and interpretation therefore concern validation;
repeated inspection can make those scores optimistic as model-selection evidence.

UCI supplies already extracted/normalized features. Its README describes values
bounded in [-1, 1], but the repository does not recreate or verify the upstream
normalization fit population. The training-only guarantee applies to transformations
implemented here, not an audit of the original dataset-generation process.

The metadata CLI in `load_data.py` explicitly reads both splits. This is separate
from training and evaluation. All implemented model/analysis entry points request
only `train`. No finalized held-out test experiment or test result artifact exists.
Visible source/history cannot establish what may have been run outside this repo.

## Model implementation and artifacts

All baselines fit once and predict once on the same validation subset. Their
functions return fitted estimators but do not serialize them.

| Model | Preprocessing and parameters | Saved validation outputs |
|---|---|---|
| KNN | Supplied 561 features; k=5; uniform voting; default Euclidean metric; no random fitting step | Accuracy, macro-F1, fit/predict time CSV; confusion PNG |
| Random Forest | Supplied 561 features; 100 trees; seed 42; `n_jobs=-1`; remaining defaults | Overall metric/timing CSV; per-participant CSV; confusion PNG |
| SVM | StandardScaler then RBF SVC; C=1; gamma=`scale`; seed 42; probability disabled; remaining defaults | Overall metric/timing CSV; class precision/recall/F1/support CSV; confusion PNG |

For KNN/forest, timings cover estimator fit and predict. SVM timings include its
scaling steps. Loading, metrics, and plotting are excluded. There is no tuning
loop or cross-validation. Fairness is limited to a shared split/metric definition;
preprocessing is not identical across baseline algorithms.

The small flat `src/` layout is adequate for this scope. Repeated metric/plot logic
was left intact. Changes address correctness and reproducibility rather than style:
loader errors/shape/finite-value/ID checks; a runtime split guard; an optional forest
output directory; verified data setup; isolated reproduction; and meaningful CI.

## Results inventory and supported findings

Every tracked result file was inspected. There are seven CSVs and six PNGs:

| Artifact | Meaning |
|---|---|
| `knn_metrics.csv`, `knn_confusion_matrix.png` | Validation accuracy 90.62%, macro-F1 90.03%; one-run timings and class confusions |
| `random_forest_metrics.csv`, `random_forest_confusion_matrix.png` | Validation accuracy 93.11%, macro-F1 92.33%; one-run timings and class confusions |
| `svm_metrics.csv`, `svm_confusion_matrix.png` | Validation accuracy 94.78%, macro-F1 94.25%; one-run pipeline timings and class confusions |
| `svm_classification_report.csv` | Six class reports and macro/weighted averages; total support 1,801 |
| `random_forest_participants.csv`, `.png` | Five validation participants' accuracy and six-class macro-F1 |
| `pca_explained_variance.csv`, `.png` | Training-only, unscaled-feature retained variance for 20/50/100 components |
| `svm_pca_comparison.csv`, `.png` | Four validation configurations, dimensions, scores, timings, standardized retained variance, and effective gamma |

All classifier metrics are validation metrics. PCA variance alone is an exploratory
training-feature statistic. None of the artifacts contains held-out test scores.
The confusion matrices are images rather than machine-readable matrices. They
show activity errors; the SVM class report provides machine-readable class metrics.
For example, its walking-downstairs F1 is approximately 85.02%, below its other
class F1 values. No training scores, predictions, fitted models, logs, run hardware
metadata, or historical environment manifests are tracked. Timing observations
are supported but are not repeated benchmarks.

## Participant-level analysis

Random Forest computes `mask = subjects_val == subject_id` and applies it to both
validation labels and their aligned predictions. Accuracy uses those rows; macro-F1
uses labels 1–6 explicitly and `zero_division=0`. Every validation person has all
six activities, making these six-class comparisons interpretable. If a future
subset lacks activities, the fixed-label zero policy would need explanation.

Participant 25 has the lowest recorded scores: 79.22% accuracy and 75.19% macro-F1.
Participant 15 has 100% on both; the report honestly discusses variation without
inferring a cause. Overall scores pool all validation rows, rather than averaging
participant metrics. This is one of the strongest aspects of the project, although
it covers only Random Forest and five validation people. Participant sample counts
and per-class participant results are not saved in the participant CSV.

## Focused study status

The selected algorithm is RBF SVM. The completed question is whether PCA reduces
pipeline runtime while preserving validation accuracy. The independent variable
is no PCA versus 100/50/20 components. Controlled settings include split, labels,
scaler procedure, C, kernel, and seed. Fresh training-only scaling/PCA is recomputed
per configuration. PCA scores are neither whitened nor rescaled.

The saved no-PCA accuracy/macro-F1 is 94.78%/94.25%; PCA-100 is 94.45%/93.89%;
PCA-50 is 92.84%/92.25%; PCA-20 is 88.78%/88.00%. PCA-100 is closest to the baseline,
while further reduction loses more accuracy. The CSV supports lower single-run
fit/predict times with PCA; it does not establish stable speedups.

The numeric value of `gamma="scale"` changes with feature count and projected
training variance. The effective values are saved, so the confound is visible.
This is a controlled pipeline comparison, not a pure fixed-gamma dimension study.
The separate unscaled PCA variance analysis must not be substituted for standardized
variance retained in the SVM study. No final-test conclusion is supported.

## Test-by-test review and CI

The original 29 test methods were read individually:

- `test_knn.py` (2): known predictions/metrics/timing/output files; real-HAR shared
  split and exact train/predict inputs, with a guard against loading test data.
- `test_pca.py` (13): known direction; covariance/subspace agreement; reconstruction;
  fit-transform agreement; training-mean reuse; input immutability; constant data;
  invalid component counts; transform-before-fit; invalid fit/transform arrays;
  real-HAR separation; real-HAR 20/50/100-component transformations.
- `test_pca_analysis.py` (7): eigenvalue agreement; total variance for tall/wide
  matrices; zero/single-sample behavior; transform state preservation; refitting;
  requested variance totals; actual analysis fit boundary and CSV/PNG outputs.
- `test_svm.py` (3): known predictions/class-report/metrics/timings/files; shifted
  validation scaler-fit boundary; real-HAR pipeline inputs and participant split.
- `test_svm_pca_experiment.py` (4): known metrics/timing/gamma; shifted validation
  scaler/PCA fit and transform boundaries; four real synthetic fits and saved
  outputs; real-HAR split identity and training-only loading.

These tests already provided meaningful ML correctness checks. They did not prove
repeated-split robustness, production input compatibility, or estimator correctness
beyond the cases tested. Missing direct loader/split/forest coverage motivated 15
new synthetic methods: seven loader tests, three split tests, two forest tests,
and three downloader tests. Forest tests use actual estimator fits and deliberately
unequal participant sizes to distinguish pooled and per-participant metrics.
Downloader fixtures check checksum rejection, explicit member extraction, default
training-only extraction, optional test extraction, and conflict preservation.
No original test file was modified. No tests were weakened, removed, skipped,
xfailed, or disabled.

No CI existed originally. The new read-only workflow installs Python 3.11
dependencies and runs 39 data-independent tests before any download, then extracts
training files from the verified approximately 58 MB public archive and runs all
44 tests. It needs no credentials or GPU and imposes no timing thresholds. Test
outputs use temporary directories. A final check rejects modifications to recorded
results. The workflow has been checked locally; no GitHub-hosted run is claimed.

## Reproducibility, provenance, and attribution

The original requirements file was a 114-package environment freeze including
unused notebook tooling. The reduced file retains all five relevant direct pins:
NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, Matplotlib 3.11.2, Pillow 13.0.0.
Dependencies installed into a fresh Python 3.11.8 environment and `pip check` passed.
Transitive dependencies are not fully locked. No absolute personal paths are used
in source/config; data paths derive from repository paths.

Data and reproduction output directories are ignored. The new reproduction script
records public participant IDs, shapes, Python/package versions, and validation-only
status. It requires an empty destination outside historical `results/`. It does
not save local hostnames, machine paths, or credentials. Historical result files
remain unchanged; their original machine/version provenance is still unavailable.

The original README documents Neevia Vinod for KNN, Karthikeya Pullemla for Random
Forest, Milan Chaulagain for SVM, and all members for PCA, report, and presentation.
All visible commits use one author identity, including model commits assigned to
teammates. That does not prove sole implementation ownership. The revised README
preserves those documented roles while identifying the work as a three-person
team project. It does not invent a new individual contribution breakdown.

The prior README marked course report/presentation complete, but neither deliverable
is tracked. The revised README states that distinction instead of treating a
checkbox as evidence of an available artifact.

## Verification performed after changes

- Fresh Python 3.11.8 environment: dependency installation and `pip check` passed.
- Original pre-change run without data: 27 tests executed, four missing-file errors;
  two PCA integration methods could not start because class setup failed.
- Full final suite: **44 tests passed**, zero failures/errors/skips (4.163 seconds).
- Data-independent CI-equivalent suite: **39 tests passed**, zero failures/errors/skips
  (0.880 seconds). These are test durations, not model-performance benchmarks.
- Actual network `python scripts/download_data.py`: official checksum verified;
  seven training/metadata files available, no official test files extracted.
- `python scripts/reproduce_validation.py`: three baselines, unscaled PCA analysis,
  and four SVM/PCA configurations completed in ignored `outputs/validation/`.
  No standalone model command wrote to historical results.
- Seven CSV comparisons: **81 non-timing numeric values matched** with
  `rtol=1e-10, atol=1e-12`; all row counts, columns, and text fields matched. Timing
  columns were intentionally not compared as deterministic results.
- Workflow YAML parsed and trigger/permission/Python settings were checked.
- Python compilation and `git diff --check` passed. No lint/formatter is configured.
- Recorded `results/` files and all original tests have no diff.

README metrics come from the linked recorded CSVs and were independently reproduced
as above. Historical timings remain supported historical observations and were not
replaced by the rerun. Training/validation participant separation is enforced;
scaler/PCA fitting remains training-only. No held-out test evaluation or tuning was
performed during this work.

## Remaining limitations and publication decisions

One split and five validation people provide limited evidence about new populations.
Different baseline preprocessing, changing effective gamma, no timing repetitions,
and absent original manifests remain explicit limitations. There is no final-test
runner/result, no repeated group evaluation, and no persisted model/prediction audit
trail. Upstream normalization is inherited. CI depends on public package/UCI network
availability. The initial local checks were followed by a successful
[GitHub Actions run on `e7f1499`](https://github.com/karthik-35/human-activity-recognition-ml/actions/runs/47447191704).

There is no discovered technical blocker to presenting the repository honestly as
a validation-only team project. The owner confirmed that course policy permits
public source-code publication and that the teammates agreed to publication.
No source-code license is currently supplied; choosing one remains a separate
team decision. Course deliverables should be linked only if available and
authorized.

Recommendation: feature the repository for an SWE/ML internship portfolio, emphasizing
participant-separated evaluation, preprocessing boundaries, and participant-level
variation. A finalized held-out experiment would strengthen the evidence later;
it should freeze all choices before evaluating the reserved test participants once.
