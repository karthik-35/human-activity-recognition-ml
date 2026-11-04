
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

## Generated Results

The `results/` folder contains:

- `random_forest_confusion_matrix.png`
- `random_forest_metrics.csv`
- `random_forest_participants.csv`

## Project Status

- [x] Dataset loading
- [x] Participant-separated training and validation
- [x] Random Forest implementation
- [x] Random Forest evaluation
- [ ] KNN implementation
- [ ] SVM implementation
- [ ] PCA experiments
- [ ] Final test evaluation
- [ ] Final report and presentation
