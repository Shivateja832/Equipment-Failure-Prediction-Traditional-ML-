# Equipment Failure Prediction

Classical machine-learning application for predicting equipment failure from industrial sensor readings. It trains and compares **Logistic Regression** and **Random Forest** on the public UCI AI4I 2020 Predictive Maintenance Dataset, reports holdout metrics and overfitting indicators, and can score new sensor rows.

## Requirements

- Python 3.10 or later
- Internet access for the first training run if you do not provide a local dataset

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Alternatively, install dependencies from `requirements.txt`. Run commands from the project root.

## Train and compare

```powershell
python -m equipment_failure train
```

The first run downloads the original CSV from [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) and caches it under `data/raw/`; later runs reuse that cache. To use a local copy:

```powershell
python -m equipment_failure train --data "C:\path\to\ai4i2020.csv"
```

The stratified 80/20 split and random seed 42 are the defaults. The run writes:

- `artifacts/metrics.json` — train and test metrics, feature interpretation, and train/test performance gaps for both models.
- `artifacts/models.joblib` — fitted preprocessing/model pipelines for prediction.

Use `--test-size` (strictly between 0 and 0.5) or `--output-dir` to change those defaults.

## Predict from sensor readings

After training, score the included sample:

```powershell
python -m equipment_failure predict --input data/sample_input.csv
```

The default classifier is Random Forest. Select Logistic Regression with `--classifier logistic_regression`; set `--model` and `--output` to use different artifact/output paths. The output CSV contains `failure_probability` and `predicted_failure` (0/1 at a 0.5 threshold).

Input requires these columns: `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`. Extra columns are ignored. The input is the six sensor/product-type fields only; it must not contain target or post-failure labels.

The included [sample input](data/sample_input.csv) and [sample output](data/sample_output.csv) show a default Random Forest prediction run; one of the three example rows is flagged above the 0.5 threshold.

## Dataset, target, and feature engineering

- **Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset (10,000 synthetic industrial records).
- **Target:** `Machine failure` (`1` = failure, `0` = no failure).
- **Excluded from predictors:** `UDI` and `Product ID` are identifiers. Failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are retrospective diagnostic labels, not prospective sensor readings, and can expose target-related information.
- **Label consistency:** In the downloaded source, 27 rows disagree between `Machine failure` and the logical OR of the five failure-mode flags: 18 have `RNF=1` while `Machine failure=0`, and 9 have `Machine failure=1` with all five flags set to 0. The application therefore treats `Machine failure` as the authoritative target and does not reconstruct it from the mode flags.
- **Categorical feature:** `Type` is one-hot encoded. Numeric sensor features are standardized for Logistic Regression; Random Forest receives the same preprocessing for a consistent input pipeline. Preprocessing is fitted on training data only.
- **Engineered features:** temperature difference (`Process temperature - Air temperature`) represents the sensor temperature gap. Mechanical power proxy (`Torque × Rotational speed × 2π/60`) combines two related operating measurements into a physically interpretable approximate power in watts. Original readings remain available to the models.

## Evaluation and interpretation

`metrics.json` reports precision, recall, F1, ROC-AUC, average precision (PR-AUC), balanced accuracy, and confusion-matrix counts at a fixed probability threshold of 0.5. It includes failure prevalence because the dataset is class-imbalanced; precision/recall, average precision, and the confusion matrix therefore accompany balanced accuracy. No threshold tuning or hyperparameter search is performed.

For each model, metrics are computed on both its training rows and the untouched stratified test rows. The train-minus-test F1 and ROC-AUC differences are descriptive overfitting indicators: large positive gaps can signal overfitting, but one split is not proof. Compare test results between models rather than relying on training scores.

Top Logistic Regression features are shown as signed coefficients in the transformed feature space; top Random Forest features are impurity-based importance values. These are model-specific associations, not causal effects. Correlated sensor inputs can divide or distort importance.

## Reproduced holdout results

With the default 80/20 stratified split (seed 42) and class-weighted estimators, one observed run (Python 3.11.1, pandas 3.1.2, NumPy 2.4.6, scikit-learn 1.9.1) produced:

| Model | Test precision | Test recall | Test F1 | Test ROC-AUC | Test average precision | Train-to-test F1 gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.177 | 0.868 | 0.294 | 0.934 | 0.466 | -0.018 |
| Random Forest | 0.929 | 0.765 | 0.839 | 0.968 | 0.861 | 0.156 |

On this run, Random Forest had higher test precision, F1, ROC-AUC, and average precision, while Logistic Regression caught more failures (higher recall) but generated more false alarms. Random Forest's positive train/test F1 gap indicates some overfitting signal, although its test performance remained stronger on this split. Exact metrics can vary with dependency versions; the dataset's failure rate was 3.39%, and these metrics should not be treated as a production performance guarantee.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Assumptions, trade-offs, and production improvements

- **Assumptions:** UCI's synthetic AI4I records are suitable to demonstrate the requested binary classification workflow; failure labels are the target; all six supplied input fields are measured before a prediction is made.
- **Trade-offs:** A single stratified holdout keeps the comparison simple and reproducible but makes estimates split-dependent. Fixed 0.5 threshold and class weighting avoid tuning on the test data, but they do not encode operating costs. Built-in feature importance is easy to inspect but not causal or directly comparable across model families.
- **Production improvements:** Validate on time-ordered and machine/site-separated data; calibrate probabilities and select thresholds with maintenance costs and intervention capacity; use cross-validation and repeated evaluation; monitor drift, failure recall, false alarms, and data quality; add model/version governance and secure serving; establish safety review before operational use.
