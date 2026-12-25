"""Command-line training, evaluation, and prediction interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from equipment_failure.data import (
    RAW_FEATURES,
    TARGET,
    engineer_features,
    load_dataset,
    validate_training_data,
)
from equipment_failure.models import (
    CV_SPLITS,
    RANDOM_STATE,
    build_models,
    evaluate_cross_validation,
    evaluate_model,
    get_feature_interpretation,
)


def train(data_path: Path | None, output_dir: Path, test_size: float) -> dict[str, Any]:
    """Fit both classifiers and save models, metrics, and feature interpretations."""
    if not 0 < test_size < 0.5:
        raise ValueError("--test-size must be greater than 0 and less than 0.5.")

    dataset = load_dataset(data_path)
    raw_features, labels = validate_training_data(dataset)
    features = engineer_features(raw_features)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    minority_train_count = int(y_train.value_counts().min())
    if minority_train_count < CV_SPLITS:
        raise ValueError(
            f"Repeated stratified cross-validation requires at least {CV_SPLITS} "
            f"training examples in each class; the training split has {minority_train_count}."
        )

    models = build_models()
    results: dict[str, Any] = {
        "dataset": {
            "name": "AI4I 2020 Predictive Maintenance Dataset",
            "source": "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset",
            "rows": int(len(dataset)),
            "failure_rate": float(labels.mean()),
            "split": {
                "strategy": "stratified random holdout",
                "random_state": RANDOM_STATE,
                "test_size": test_size,
                "train_rows": int(len(y_train)),
                "test_rows": int(len(y_test)),
            },
        },
        "models": {},
    }

    for name, model in models.items():
        cross_validation = evaluate_cross_validation(model, x_train, y_train)
        model.fit(x_train, y_train)
        train_metrics = evaluate_model(model, x_train, y_train)
        test_metrics = evaluate_model(model, x_test, y_test)
        results["models"][name] = {
            "cross_validation": cross_validation,
            "train": train_metrics,
            "test": test_metrics,
            "overfitting_analysis": {
                "f1_train_minus_test": train_metrics["f1"] - test_metrics["f1"],
                "roc_auc_train_minus_test": train_metrics["roc_auc"] - test_metrics["roc_auc"],
                "cv_f1_train_minus_validation": cross_validation["metrics"]["f1"][
                    "train_minus_validation_mean"
                ],
                "interpretation": (
                    "Positive holdout or cross-validation gaps indicate better in-sample "
                    "than validation performance; they are warning signals, not proof "
                    "of overfitting."
                ),
            },
            "top_features": get_feature_interpretation(model),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "models.joblib"
    joblib.dump(
        {
            "models": models,
            "raw_features": RAW_FEATURES,
            "target": TARGET,
            "threshold": 0.5,
        },
        model_path,
    )
    results["model_artifact"] = model_path.name
    (output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return results


def predict(model_path: Path, input_path: Path, output_path: Path, model_name: str) -> pd.DataFrame:
    """Predict failure probabilities for a CSV containing the six required sensor fields."""
    artifact = joblib.load(model_path)
    if model_name not in artifact["models"]:
        available = ", ".join(sorted(artifact["models"]))
        raise ValueError(f"Unknown model {model_name!r}. Choose one of: {available}.")

    input_data = pd.read_csv(input_path)
    missing = [column for column in artifact["raw_features"] if column not in input_data.columns]
    if missing:
        raise ValueError(f"Prediction input is missing required columns: {', '.join(missing)}")
    sensor_features = input_data[artifact["raw_features"]].copy()
    for column in artifact["raw_features"][1:]:
        sensor_features[column] = pd.to_numeric(sensor_features[column], errors="raise")
    if sensor_features.isna().any().any():
        raise ValueError("Prediction input features must not contain missing values.")

    model_features = engineer_features(sensor_features)
    model = artifact["models"][model_name]
    probabilities = model.predict_proba(model_features)[:, 1]
    predictions = (probabilities >= artifact["threshold"]).astype(int)
    output = pd.DataFrame(
        {
            "failure_probability": probabilities,
            "predicted_failure": predictions,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="equipment-failure",
        description="Train/evaluate Logistic Regression and Random Forest, or predict from sensor data.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and compare both classifiers.")
    train_parser.add_argument(
        "--data",
        type=Path,
        help="CSV path; if omitted, download and cache the UCI AI4I dataset.",
    )
    train_parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    train_parser.add_argument("--test-size", type=float, default=0.2)

    predict_parser = subparsers.add_parser("predict", help="Predict failures from a sensor CSV.")
    predict_parser.add_argument("--model", type=Path, default=Path("artifacts/models.joblib"))
    predict_parser.add_argument("--input", type=Path, required=True)
    predict_parser.add_argument("--output", type=Path, default=Path("artifacts/predictions.csv"))
    predict_parser.add_argument(
        "--classifier",
        choices=["logistic_regression", "random_forest"],
        default="random_forest",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "train":
        results = train(args.data, args.output_dir, args.test_size)
        print(json.dumps(results, indent=2))
    else:
        predictions = predict(args.model, args.input, args.output, args.classifier)
        print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
