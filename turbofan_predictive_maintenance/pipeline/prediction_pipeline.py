"""
Prediction pipeline for the Turbofan Engine Predictive Maintenance project.

Input contract:
    The input CSV must already contain the same transformed / engineered
    feature columns used to train the promoted model. This module does not
    recreate lag, rolling, difference, or other feature-engineering steps
    from raw sensor history.

Default behavior:
    1. Load artifacts/production_model/model.joblib.
    2. Read data/processed/test_fd004_transformed_all_cycles.csv.
    3. Select the latest cycle for each engine (unit).
    4. Apply the saved training imputer and estimator.
    5. Clip predictions to the configured RUL range [0, 125].
    6. Save artifacts/predictions/predictions.csv.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


LOGGER = logging.getLogger("turbofan_prediction_pipeline")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

DEFAULT_MODEL_PATH = Path("artifacts/production_model/model.joblib")
DEFAULT_INPUT_PATH = Path("data/processed/test_fd004_transformed_all_cycles.csv")
DEFAULT_OUTPUT_PATH = Path("artifacts/predictions/predictions.csv")


class PredictionPipelineError(Exception):
    """Raised when prediction cannot safely be completed."""


class TurbofanPredictionPipeline:
    """Generate RUL predictions with the model selected by model_pusher.py."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        min_rul: float = 0.0,
        max_rul: float = 125.0,
    ) -> None:
        if min_rul >= max_rul:
            raise ValueError("min_rul must be smaller than max_rul.")

        self.model_path = Path(model_path)
        self.min_rul = float(min_rul)
        self.max_rul = float(max_rul)

        self.imputer: Any = None
        self.estimator: Any = None
        self.features: list[str] = []
        self.model_metadata: dict[str, Any] = {}

        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Production model was not found: {self.model_path.resolve()}. "
                "Run model_pusher.py first."
            )

        LOGGER.info("Loading production model from %s", self.model_path)
        artifact = joblib.load(self.model_path)

        if not isinstance(artifact, dict):
            raise PredictionPipelineError(
                "Expected model.joblib to contain a dictionary artifact."
            )

        if "imputer" not in artifact or "features" not in artifact:
            raise PredictionPipelineError(
                "The artifact must contain 'imputer' and 'features'."
            )

        # The project's Linear Regression artifact stores its estimator under
        # 'pipeline'; the other traditional ML artifacts use 'model'.
        self.estimator = artifact.get("pipeline")
        estimator_key = "pipeline"

        if self.estimator is None:
            self.estimator = artifact.get("model")
            estimator_key = "model"

        if self.estimator is None or not hasattr(self.estimator, "predict"):
            raise PredictionPipelineError(
                "No estimator with a predict() method was found under "
                "artifact['pipeline'] or artifact['model']."
            )

        features = artifact["features"]
        if not isinstance(features, (list, tuple)) or len(features) == 0:
            raise PredictionPipelineError(
                "The artifact's 'features' value must be a non-empty list."
            )

        self.imputer = artifact["imputer"]
        self.features = list(features)

        metadata_path = self.model_path.parent / "model_metadata.json"
        if metadata_path.exists():
            try:
                import json

                self.model_metadata = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError) as exc:
                LOGGER.warning("Could not read model metadata: %s", exc)

        model_name = self.model_metadata.get(
            "selected_model", self.estimator.__class__.__name__
        )
        LOGGER.info(
            "Loaded %s using artifact key '%s' with %d features.",
            model_name,
            estimator_key,
            len(self.features),
        )

    @staticmethod
    def read_input(input_path: str | Path) -> pd.DataFrame:
        """Read a transformed input CSV."""
        path = Path(input_path)
        if not path.is_file():
            raise FileNotFoundError(f"Input CSV was not found: {path.resolve()}")

        df = pd.read_csv(path)

        if df.empty:
            raise PredictionPipelineError(f"Input CSV is empty: {path}")

        # Remove MongoDB's generated identifier if the CSV came from MongoDB.
        if "_id" in df.columns:
            df = df.drop(columns=["_id"])

        return df

    @staticmethod
    def select_latest_cycle(
        df: pd.DataFrame,
        latest_only: bool = True,
    ) -> pd.DataFrame:
        """
        Select one latest observation per engine.

        If latest_only=False, all rows are retained.
        """
        if not latest_only:
            return df.copy()

        if "unit" not in df.columns:
            LOGGER.warning(
                "No 'unit' column found; predicting all rows because "
                "latest-per-engine selection is not possible."
            )
            return df.copy()

        result = df.copy()

        if "cycle" in result.columns:
            result = result.sort_values(["unit", "cycle"])
            result = result.groupby("unit", sort=False).tail(1)
        else:
            LOGGER.warning(
                "No 'cycle' column found. Selecting the last row per unit; "
                "the input must already be ordered by cycle."
            )
            result = result.groupby("unit", sort=False).tail(1)

        return result.reset_index(drop=True)

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        latest_only: bool = True,
    ) -> pd.DataFrame:
        """Predict RUL for an already transformed DataFrame."""
        if df.empty:
            raise PredictionPipelineError("Cannot predict an empty DataFrame.")

        prediction_rows = self.select_latest_cycle(df, latest_only)

        missing_features = [
            feature for feature in self.features
            if feature not in prediction_rows.columns
        ]
        if missing_features:
            missing_text = ", ".join(missing_features)
            raise PredictionPipelineError(
                "Input is missing required model features: "
                f"{missing_text}. Use the same feature-engineering and "
                "transformation process as the training pipeline."
            )

        # Preserve the exact feature order recorded during model training.
        X = prediction_rows.loc[:, self.features].copy()

        for column in X.columns:
            X[column] = pd.to_numeric(X[column], errors="coerce")

        # Always reuse the imputer fitted on training data; never fit on input.
        if self.imputer is not None:
            X_ready = self.imputer.transform(X)
        else:
            X_ready = X

        predicted_rul = np.asarray(
            self.estimator.predict(X_ready)
        ).reshape(-1)

        if len(predicted_rul) != len(prediction_rows):
            raise PredictionPipelineError(
                "Prediction count does not match the number of input rows."
            )

        predicted_rul = np.clip(
            predicted_rul, self.min_rul, self.max_rul
        )

        output = prediction_rows.copy()
        output["predicted_RUL"] = predicted_rul

        # Illustrative dashboard labels, not certified maintenance thresholds.
        output["maintenance_status"] = pd.cut(
            output["predicted_RUL"],
            bins=[-np.inf, 20, 50, np.inf],
            labels=["Critical", "Warning", "Healthy"],
            right=True,
        ).astype(str)

        return output

    def predict_csv(
        self,
        input_path: str | Path = DEFAULT_INPUT_PATH,
        output_path: str | Path = DEFAULT_OUTPUT_PATH,
        latest_only: bool = True,
    ) -> pd.DataFrame:
        """Run prediction from CSV and save the resulting predictions."""
        input_df = self.read_input(input_path)
        result = self.predict_dataframe(input_df, latest_only=latest_only)

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_file, index=False)

        LOGGER.info("Saved predictions to %s", output_file.resolve())
        LOGGER.info("Generated %d predictions.", len(result))
        LOGGER.info(
            "Average predicted RUL: %.2f cycles",
            result["predicted_RUL"].mean(),
        )

        return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict remaining useful life (RUL) for FD004 engines."
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to production model.joblib.",
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_PATH),
        help="Path to an already transformed / feature-engineered CSV.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path for the output predictions CSV.",
    )
    parser.add_argument(
        "--all-cycles",
        action="store_true",
        help="Predict every row instead of only the latest cycle per engine.",
    )
    parser.add_argument("--min-rul", type=float, default=0.0)
    parser.add_argument("--max-rul", type=float, default=125.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    pipeline = TurbofanPredictionPipeline(
        model_path=args.model,
        min_rul=args.min_rul,
        max_rul=args.max_rul,
    )

    predictions = pipeline.predict_csv(
        input_path=args.input,
        output_path=args.output,
        latest_only=not args.all_cycles,
    )

    preview_columns = [
        col for col in
        ["unit", "cycle", "predicted_RUL", "maintenance_status"]
        if col in predictions.columns
    ]

    print("\nPrediction preview:")
    print(predictions[preview_columns].head(10).to_string(index=False))
    print(f"\nTotal predictions: {len(predictions)}")
    print(f"Output saved to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
