import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from equipment_failure.cli import predict, train
from equipment_failure.models import build_models


class PipelineTests(unittest.TestCase):
    def test_training_rejects_too_few_minority_rows_for_cross_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "small_training.csv"
            rows = []
            for index in range(10):
                failure = int(index < 4)
                rows.append(
                    {
                        "Type": "M",
                        "Air temperature [K]": 298.0,
                        "Process temperature [K]": 308.0,
                        "Rotational speed [rpm]": 1500 + index,
                        "Torque [Nm]": 40.0,
                        "Tool wear [min]": index,
                        "Machine failure": failure,
                    }
                )
            pd.DataFrame(rows).to_csv(dataset_path, index=False)

            with self.assertRaisesRegex(ValueError, "at least 5 training examples"):
                train(dataset_path, root / "artifacts", 0.2)

    def test_training_artifacts_can_score_sensor_rows(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "training.csv"
            output_directory = root / "artifacts"
            prediction_input = root / "sensor_readings.csv"

            rows = []
            for index in range(80):
                failure = int(index % 4 == 0)
                rows.append(
                    {
                        "UDI": index + 1,
                        "Product ID": f"M{index}",
                        "Type": ("L", "M", "H")[index % 3],
                        "Air temperature [K]": 298 + (index % 5) * 0.2,
                        "Process temperature [K]": 308 + (index % 5) * 0.2,
                        "Rotational speed [rpm]": 2800 if failure else 1500 + index % 100,
                        "Torque [Nm]": 5 if failure else 35 + index % 20,
                        "Tool wear [min]": index * 2,
                        "Machine failure": failure,
                        "TWF": failure,
                        "HDF": 0,
                        "PWF": 0,
                        "OSF": 0,
                        "RNF": 0,
                    }
                )
            pd.DataFrame(rows).to_csv(dataset_path, index=False)
            pd.DataFrame(
                [
                    {
                        "Type": "L",
                        "Air temperature [K]": 298.8,
                        "Process temperature [K]": 308.8,
                        "Rotational speed [rpm]": 1450,
                        "Torque [Nm]": 45,
                        "Tool wear [min]": 100,
                    }
                ]
            ).to_csv(prediction_input, index=False)

            models = build_models()
            models["random_forest"].set_params(
                classifier__n_estimators=10,
                classifier__n_jobs=1,
            )
            with patch("equipment_failure.cli.build_models", return_value=models):
                results = train(dataset_path, output_directory, 0.2)
            predictions = predict(
                output_directory / "models.joblib",
                prediction_input,
                root / "predictions.csv",
                "random_forest",
            )

            self.assertEqual(results["dataset"]["rows"], 80)
            self.assertEqual(
                set(results["models"]),
                {"logistic_regression", "random_forest"},
            )
            for model_results in results["models"].values():
                self.assertEqual(model_results["cross_validation"]["splits"], 5)
                self.assertEqual(model_results["cross_validation"]["repeats"], 2)
                self.assertEqual(model_results["cross_validation"]["folds"], 10)
                self.assertGreaterEqual(
                    model_results["cross_validation"]["metrics"]["f1"]["validation_std"],
                    0,
                )
                self.assertIn(
                    "cv_f1_train_minus_validation",
                    model_results["overfitting_analysis"],
                )
            self.assertEqual(len(predictions), 1)
            self.assertTrue(0 <= predictions.loc[0, "failure_probability"] <= 1)
            self.assertIn(predictions.loc[0, "predicted_failure"], (0, 1))
            self.assertTrue((output_directory / "metrics.json").is_file())
            self.assertTrue((output_directory / "models.joblib").is_file())


if __name__ == "__main__":
    unittest.main()
