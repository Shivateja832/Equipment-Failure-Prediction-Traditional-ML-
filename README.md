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

Run commands from the project root. For a non-editable install, use `python -m pip install -r requirements.txt`; that file installs the local project and reads its dependencies from `pyproject.toml`, so package versions are not duplicated.

## Train and compare

```powershell
python -m equipment_failure train
```

The first run downloads the original CSV from [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) and caches it under `data/raw/`; later runs reuse that cache. To use a local copy:

```powershell
python -m equipment_failure train --data "C:\path\to\ai4i2020.csv"
```

The stratified 80/20 split and random seed 42 are the defaults. The run writes:

- `artifacts/metrics.json` — cross-validation, train, and test metrics; feature interpretation; and cross-validation and train/test performance gaps for both models.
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

For each model, repeated stratified 5-fold cross-validation (two repeats, ten folds total) runs only on the training partition. The report includes mean and standard deviation for each validation metric and the mean training-minus-validation gap. Final metrics are also computed on the untouched stratified test rows. These CV and train/test differences are overfitting indicators, not proof; the repeated folds show variability beyond a single split. Compare validation and final test results rather than relying on training scores.

Top Logistic Regression features are shown as signed coefficients in the transformed feature space; top Random Forest features are impurity-based importance values. These are model-specific associations, not causal effects. Correlated sensor inputs can divide or distort importance.

## Reproduced holdout results

With the default 80/20 stratified split (seed 42) and class-weighted estimators, one observed run (Python 3.11.1, pandas 3.1.2, NumPy 2.4.6, scikit-learn 1.9.1) produced:

| Model | Test precision | Test recall | Test F1 | Test ROC-AUC | Test average precision | Train-to-test F1 gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.177 | 0.868 | 0.294 | 0.934 | 0.466 | -0.018 |
| Random Forest | 0.946 | 0.779 | 0.855 | 0.966 | 0.860 | 0.140 |

On this run, Random Forest had higher test precision, F1, and average precision, while Logistic Regression caught more failures (higher recall) but generated more false alarms. Random Forest's positive train/test F1 gap indicates some overfitting signal, although its test performance remained stronger on this split. Exact metrics can vary with dependency versions; the dataset's failure rate was 3.39%, and these metrics should not be treated as a production performance guarantee.

Repeated cross-validation was run on the training partition only (five stratified folds, repeated twice; ten validation folds total):

| Model | CV F1 mean ± SD | CV ROC-AUC mean ± SD | CV train-validation F1 gap |
| --- | ---: | ---: | ---: |
| Logistic Regression | 0.273 ± 0.017 | 0.919 ± 0.013 | 0.003 |
| Random Forest | 0.824 ± 0.031 | 0.972 ± 0.014 | 0.171 |

Random Forest leads on mean cross-validation F1 and ROC-AUC, but its larger train-validation gap signals a meaningful overfitting risk. Logistic Regression has a small cross-validation F1 gap and higher recall at the fixed 0.5 threshold. These differences make the model trade-off clearer than a single holdout score alone.

## Tests

```powershell
python -m unittest discover -s tests -v
```

GitHub Actions runs the dependency check, test suite, and wheel build on pushes and pull requests to `main`.

## Assumptions, trade-offs, and production improvements

- **Assumptions:** UCI's synthetic AI4I records are suitable to demonstrate the requested binary classification workflow; failure labels are the target; all six supplied input fields are measured before a prediction is made.
- **Trade-offs:** Repeated cross-validation plus a stratified final holdout gives more robust estimates than one split, but random splits still do not establish generalization to future periods or unseen sites. The fixed 0.5 threshold and class weighting do not encode operating costs. Built-in feature importance is easy to inspect but not causal or directly comparable across model families.
- **Production improvements:** Validated on time-ordered and machine/site-separated data; calibrate probabilities and select thresholds with maintenance costs and intervention capacity; stress-test performance across future periods and sites; monitor drift, failure recall, false alarms, and data quality; add model/version governance and secure serving; establish safety review before operational use.
