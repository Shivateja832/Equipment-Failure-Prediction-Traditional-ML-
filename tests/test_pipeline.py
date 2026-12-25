import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from equipment_failure.cli import predict, train


class PipelineTests(unittest.TestCase):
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
            self.assertEqual(len(predictions), 1)
            self.assertTrue(0 <= predictions.loc[0, "failure_probability"] <= 1)
            self.assertIn(predictions.loc[0, "predicted_failure"], (0, 1))
            self.assertTrue((output_directory / "metrics.json").is_file())
            self.assertTrue((output_directory / "models.joblib").is_file())


if __name__ == "__main__":
    unittest.main()
