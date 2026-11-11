# Random Forest Validation Results

We trained a scikit-learn Random Forest classifier with 100 decision trees,
`random_state=42`, and `n_jobs=-1` to use the available CPU cores. The model used
the 561 supplied HAR features directly, without PCA. Training used 5,551 samples
from 16 participants. Random Forest combines predictions from multiple decision
trees to classify the six activities.

The existing code uses `GroupShuffleSplit` with `test_size=0.2` and
`random_state=42` to divide the original HAR training split by participant ID.
This reserves approximately 20% of participants for validation, rather than
randomly separating individual samples. All samples from a participant stay in
the same subset. Validation therefore measures performance on people who were
not included in training. The resulting validation set contains 1,801 samples
from participants 1, 3, 15, 25, and 27. There is no participant overlap, and the
held-out test split was not used.

The saved overall validation **accuracy is 93.11%** and **macro-F1 is 92.33%**.
Accuracy measures the proportion of correctly classified samples. Macro-F1
averages the F1 scores of the six activities, giving each activity equal weight.
These overall metrics are computed across all validation samples, not by taking
a simple average of the participant scores. The recorded training time was
**0.712 seconds**, and prediction on the full validation set took **0.0146 seconds**.

| Validation participant | Accuracy | Macro-F1 |
|---:|---:|---:|
| 1 | 96.25% | 96.03% |
| 3 | 93.55% | 92.61% |
| 15 | 100.00% | 100.00% |
| 25 | 79.22% | 75.19% |
| 27 | 98.94% | 98.98% |

![Accuracy and macro-F1 for each validation participant](../results/random_forest_participants.png)

Participant 15 achieved the highest scores, followed by participant 27.
Participant 25 had the lowest scores: 79.22% accuracy and 75.19% macro-F1.
The accuracy difference between the highest and lowest participants was
20.78 percentage points. This shows that the strong overall result does not
represent every participant equally well. The saved summary scores alone do
not explain why participant 25 was more difficult to classify.

These results are limited to one participant split and one model configuration,
with only five validation participants. No repeated-split evaluation or
confidence intervals are reported, so the results do not establish how much
performance would vary for other participants. Timing reflects one recorded
run and depends on the computer and workload. These are validation results;
final held-out test performance has not been measured here.

Sources: [training code](../src/random_forest.py),
[participant split](../src/split_data.py),
[overall metrics](../results/random_forest_metrics.csv), and
[participant metrics](../results/random_forest_participants.csv).
The existing CSV results were used without retraining or changing them.

To regenerate the chart from the saved participant CSV, activate the project
virtual environment and run:

```bash
python src/plot_random_forest_participants.py
```
