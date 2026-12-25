import pandas as pd
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from equipment_failure.data import (
    ENGINEERED_FEATURES,
    RAW_FEATURES,
    TARGET,
    engineer_features,
    load_dataset,
    validate_training_data,
)


class DataTests(unittest.TestCase):
    @staticmethod
    def sample_rows() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "UDI": [1, 2, 3, 4],
                "Product ID": ["M1", "L1", "H1", "M2"],
                "Type": ["M", "L", "H", "M"],
                "Air temperature [K]": [298.1, 299.0, 300.0, 301.0],
                "Process temperature [K]": [308.6, 309.0, 310.0, 311.0],
                "Rotational speed [rpm]": [1551, 1400, 1800, 1600],
                "Torque [Nm]": [42.8, 50.0, 25.0, 30.0],
                "Tool wear [min]": [0, 20, 120, 180],
                "Machine failure": [0, 1, 1, 0],
                "TWF": [0, 1, 1, 0],
                "HDF": [0, 0, 0, 0],
            }
        )

    def test_training_validation_excludes_identifiers_and_failure_modes(self):
        features, labels = validate_training_data(self.sample_rows())

        self.assertEqual(list(features.columns), RAW_FEATURES)
        self.assertNotIn("TWF", features.columns)
        self.assertEqual(list(labels), [0, 1, 1, 0])
        self.assertEqual(labels.name, TARGET)

    def test_feature_engineering_adds_temperature_delta_and_power_proxy(self):
        raw_features, _ = validate_training_data(self.sample_rows())
        engineered = engineer_features(raw_features)

        self.assertEqual(list(engineered.columns), ENGINEERED_FEATURES)
        self.assertAlmostEqual(engineered.loc[0, "Temperature difference [K]"], 10.5)
        self.assertAlmostEqual(
            engineered.loc[0, "Mechanical power proxy [W]"],
            42.8 * 1551 * (2 * 3.141592653589793 / 60),
        )

    def test_training_validation_rejects_missing_required_column(self):
        data = self.sample_rows().drop(columns=["Torque [Nm]"])

        with self.assertRaisesRegex(ValueError, "Torque"):
            validate_training_data(data)

    def test_training_validation_rejects_non_binary_target(self):
        data = self.sample_rows()
        data.loc[0, TARGET] = 2

        with self.assertRaisesRegex(ValueError, "binary"):
            validate_training_data(data)

    def test_dataset_loader_rejects_a_missing_explicit_path(self):
        with TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.csv"

            with self.assertRaisesRegex(FileNotFoundError, "missing.csv"):
                load_dataset(missing_path)
