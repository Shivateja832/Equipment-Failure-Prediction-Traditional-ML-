"""Model creation and evaluation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from equipment_failure.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES

RANDOM_STATE = 42
CV_SPLITS = 5
CV_REPEATS = 2
CV_SCORING = (
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
    "balanced_accuracy",
)


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_models() -> dict[str, Pipeline]:
    """Create preprocessing pipelines and the two required classifiers."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        class_weight="balanced_subsample",
                        min_samples_leaf=2,
                        n_estimators=100,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(model: Pipeline, features: pd.DataFrame, labels: pd.Series) -> dict[str, Any]:
    """Return binary-classification metrics at the default 0.5 probability threshold."""
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "rows": int(len(labels)),
        "failures": int(labels.sum()),
        "failure_rate": float(labels.mean()),
        "threshold": 0.5,
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def evaluate_cross_validation(
    model: Pipeline,
    features: pd.DataFrame,
    labels: pd.Series,
) -> dict[str, Any]:
    """Evaluate a model on repeated stratified folds and report train/validation variability."""
    cv_model = clone(model)
    if isinstance(cv_model.named_steps["classifier"], RandomForestClassifier):
        cv_model.set_params(classifier__n_jobs=1)

    splitter = RepeatedStratifiedKFold(
        n_splits=CV_SPLITS,
        n_repeats=CV_REPEATS,
        random_state=RANDOM_STATE,
    )
    scores = cross_validate(
        cv_model,
        features,
        labels,
        cv=splitter,
        scoring=CV_SCORING,
        return_train_score=True,
        n_jobs=1,
    )
    metrics: dict[str, dict[str, float]] = {}
    for metric in CV_SCORING:
        validation_scores = scores[f"test_{metric}"]
        train_scores = scores[f"train_{metric}"]
        metrics[metric] = {
            "validation_mean": float(np.mean(validation_scores)),
            "validation_std": float(np.std(validation_scores)),
            "train_mean": float(np.mean(train_scores)),
            "train_minus_validation_mean": float(
                np.mean(train_scores) - np.mean(validation_scores)
            ),
        }
    return {
        "folds": int(len(scores["test_f1"])),
        "splits": CV_SPLITS,
        "repeats": CV_REPEATS,
        "metrics": metrics,
    }


def get_feature_interpretation(model: Pipeline, limit: int = 10) -> list[dict[str, Any]]:
    """Return model-specific coefficients or impurity importances for engineered features."""
    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessor"]
    names = preprocessor.get_feature_names_out()

    if isinstance(classifier, LogisticRegression):
        values = classifier.coef_[0]
        ranked_indices = np.argsort(np.abs(values))[::-1][:limit]
        return [
            {"feature": str(names[index]), "coefficient": float(values[index])}
            for index in ranked_indices
        ]

    if isinstance(classifier, RandomForestClassifier):
        values = classifier.feature_importances_
        ranked_indices = np.argsort(values)[::-1][:limit]
        return [
            {"feature": str(names[index]), "importance": float(values[index])}
            for index in ranked_indices
        ]

    raise TypeError(f"Unsupported classifier for interpretation: {type(classifier).__name__}")
