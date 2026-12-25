"""Dataset acquisition and validation."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
DATASET_FILENAME = "ai4i2020.csv"

RAW_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature difference [K]",
    "Mechanical power proxy [W]",
]
CATEGORICAL_FEATURES = ["Type"]
ENGINEERED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Machine failure"


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load a supplied CSV or download and cache the official UCI dataset."""
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(f"Dataset CSV does not exist: {path}")
        return pd.read_csv(path)

    destination = Path("data") / "raw" / DATASET_FILENAME
    if destination.is_file():
        return pd.read_csv(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(DATASET_URL, headers={"User-Agent": "equipment-failure-prediction/1.0"})
    with urlopen(request, timeout=60) as response:
        archive_bytes = response.read()

    with ZipFile(BytesIO(archive_bytes)) as archive:
        csv_names = [
            name for name in archive.namelist()
            if Path(name).name.lower() == DATASET_FILENAME
        ]
        if len(csv_names) != 1:
            raise ValueError(
                f"Expected one {DATASET_FILENAME!r} file in the UCI archive; "
                f"found {len(csv_names)}."
            )
        csv_bytes = archive.read(csv_names[0])

    destination.write_bytes(csv_bytes)
    return pd.read_csv(BytesIO(csv_bytes))


def validate_training_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate required columns, labels, and feature values; exclude target-leakage fields."""
    required = RAW_FEATURES + [TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    if data[required].isna().any().any():
        raise ValueError("Required feature and target columns must not contain missing values.")

    labels = data[TARGET]
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{TARGET!r} must contain only binary 0/1 labels.")
    if labels.nunique() != 2 or labels.value_counts().min() < 2:
        raise ValueError(
            "Training requires at least two examples from each target class for a "
            "stratified train/test split."
        )

    features = data[RAW_FEATURES].copy()
    for column in RAW_FEATURES[1:]:
        features[column] = pd.to_numeric(features[column], errors="raise")
    features["Type"] = features["Type"].astype(str)
    return features, labels.astype(int)


def engineer_features(features: pd.DataFrame) -> pd.DataFrame:
    """Add temperature delta and a torque/speed-based mechanical power proxy."""
    missing = [column for column in RAW_FEATURES if column not in features.columns]
    if missing:
        raise ValueError(f"Input is missing required feature columns: {', '.join(missing)}")

    engineered = features[RAW_FEATURES].copy()
    engineered["Temperature difference [K]"] = (
        engineered["Process temperature [K]"] - engineered["Air temperature [K]"]
    )
    engineered["Mechanical power proxy [W]"] = (
        engineered["Torque [Nm]"] * engineered["Rotational speed [rpm]"] * (2 * 3.141592653589793 / 60)
    )
    engineered["Type"] = engineered["Type"].astype(str)
    return engineered[ENGINEERED_FEATURES]
