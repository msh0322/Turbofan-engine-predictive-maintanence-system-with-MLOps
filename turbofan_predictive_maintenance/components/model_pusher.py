"""Publish the best evaluated traditional FD004 model.

Training artifact formats:
  Linear Regression: {"imputer": ..., "features": [...], "pipeline": ...}
  RF/XGBoost/LightGBM: {"imputer": ..., "features": [...], "model": ...}

Selection defaults to lowest test RMSE. The complete fitted artifact is saved;
no fitting or preprocessing is performed on test data.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

LOGGER = logging.getLogger("fd004_model_pusher")

MODEL_FILES = {
    "Linear Regression": "linear_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
    "LightGBM": "lightgbm.joblib",
    "LSTM": "lstm_fd004.pt",
}


def load_results(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation results not found: {path}")
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    required = {"model", "MAE", "RMSE", "R2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Evaluation CSV missing columns: {sorted(missing)}")
    df["model"] = df["model"].astype(str).str.strip()
    for metric in ("MAE", "RMSE", "R2"):
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df.dropna(subset=["model", "MAE", "RMSE", "R2"])
    if df.empty:
        raise ValueError("No valid evaluation rows found.")
    if df["model"].duplicated().any():
        raise ValueError("Duplicate model names found in evaluation CSV.")
    return df


def validate_artifact(artifact: object, model_name: str) -> dict:
    if not isinstance(artifact, dict):
        raise TypeError(
            f"{model_name} artifact should be a dict, got {type(artifact).__name__}."
        )
    if artifact.get("imputer") is None:
        raise ValueError(f"{model_name} artifact is missing its fitted imputer.")
    features = artifact.get("features")
    if not isinstance(features, (list, tuple)) or not features:
        raise ValueError(f"{model_name} artifact has no valid feature list.")

    estimator = artifact.get("pipeline")
    if estimator is None:
        estimator = artifact.get("model")
    if estimator is None or not callable(getattr(estimator, "predict", None)):
        raise ValueError(f"{model_name} artifact has no usable predict() estimator.")
    return artifact


def push_model(
    artifacts_dir: Path,
    results_path: Path,
    output_dir: Path,
    metric: str = "RMSE",
) -> dict:
    if metric not in {"RMSE", "MAE"}:
        raise ValueError("Selection metric must be RMSE or MAE.")

    results = load_results(results_path)
    # Both are error metrics: lower is better.
    best = results.sort_values(metric, ascending=True).iloc[0]
    model_name = str(best["model"])

    if model_name == "LSTM":
        raise NotImplementedError(
            "LSTM requires a dedicated PyTorch inference bundle (network "
            "architecture, checkpoint, scaler, medians and sequence builder). "
            "This pusher currently publishes the four traditional estimators."
        )
    if model_name not in MODEL_FILES:
        raise ValueError(f"Unsupported model name in results: {model_name}")

    source_path = artifacts_dir / MODEL_FILES[model_name]
    if not source_path.is_file():
        raise FileNotFoundError(f"Selected model artifact not found: {source_path}")

    artifact = validate_artifact(joblib.load(source_path), model_name)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    joblib.dump(artifact, model_path)

    # Verify the saved production artifact can be loaded and used structurally.
    saved_artifact = validate_artifact(joblib.load(model_path), model_name)

    metadata = {
        "project": "Turbofan Engine Predictive Maintenance",
        "dataset": "NASA C-MAPSS FD004",
        "selected_model": model_name,
        "selection_metric": metric,
        "selection_rule": "lowest error metric",
        "test_metrics": {
            "MAE": float(best["MAE"]),
            "RMSE": float(best["RMSE"]),
            "R2": float(best["R2"]),
        },
        "artifact_file": "model.joblib",
        "source_artifact": str(source_path),
        "features": list(saved_artifact["features"]),
        "number_of_features": len(saved_artifact["features"]),
        "target": "RUL_capped_125",
        "prediction_clip": [0, 125],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "estimator_key": "pipeline" if "pipeline" in saved_artifact else "model",
    }

    with (output_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    best.to_frame().T.to_csv(output_dir / "selected_model_test_metrics.csv", index=False)
    results.to_csv(output_dir / "model_evaluation_results.csv", index=False)

    LOGGER.info("Published %s to %s", model_name, model_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Push the best FD004 model.")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/model_training"))
    parser.add_argument(
        "--results", type=Path,
        default=Path("artifacts/model_evaluation/model_evaluation_results.csv"),
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/production_model"))
    parser.add_argument("--metric", choices=["RMSE", "MAE"], default="RMSE")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    metadata = push_model(args.artifacts, args.results, args.output, args.metric)
    print("\\nModel successfully pushed.")
    print(f"Selected model: {metadata['selected_model']}")
    print(f"Test metrics: {metadata['test_metrics']}")
    print(f"Production directory: {args.output.resolve()}")


if __name__ == "__main__":
    main()