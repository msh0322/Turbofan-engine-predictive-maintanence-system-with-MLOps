"""
FD004 final test-set evaluation for the Turbofan Predictive Maintenance project.

Expected inputs
---------------
1) A FULL transformed FD004 test CSV (all cycles for all engines), with at least:
   - unit
   - cycle
   - the same engineered feature columns used during training
2) The FD004 RUL labels file (one RUL value per test engine; one- or two-column CSV).
3) Model artifacts created by model_trainer.py:
   - linear_regression.joblib
   - random_forest.joblib
   - xgboost.joblib
   - lightgbm.joblib
   - selected_features.csv
   - lstm_fd004.pt
   - lstm_scaler.joblib
   - lstm_feature_medians.csv

IMPORTANT
---------
NASA C-MAPSS test RUL labels correspond to the FINAL observed cycle of each test
engine. This module therefore evaluates one prediction per engine, not every row.

The model target used by the training script is RUL_capped_125, so actual and
predicted RUL values are clipped to [0, 125] before metrics are calculated.

If traditional-model test features contain missing values, this script requires
the training-set medians saved as feature_medians.csv in the model artifact
directory. Never calculate replacement medians from the test set.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

LOGGER = logging.getLogger("fd004_model_evaluation")
EXCLUDED_FEATURES = {
    "unit", "cycle", "RUL", "RUL_capped_125", "actual_RUL",
    "rul", "engine_id", "id", "_id"
}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def read_csv(path: Path, description: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(f"Could not read {description} at {path}: {exc}") from exc


def _normalise_name(value: object) -> str:
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def load_rul_labels(rul_path: Path) -> pd.DataFrame:
    """
    Return a two-column dataframe: unit, actual_RUL.

    Supports:
    - one-column NASA-style RUL file: rows map to unit IDs 1..N
    - two-column CSV with an engine/unit ID and an RUL value
    """
    raw = read_csv(rul_path, "FD004 RUL labels")
    if raw.empty:
        raise ValueError("The RUL labels file is empty.")

    normalised = {_normalise_name(col): col for col in raw.columns}
    unit_col = next(
        (normalised[name] for name in ("unit", "unit_id", "engine_id", "engine", "id")
         if name in normalised),
        None,
    )
    rul_col = next(
        (normalised[name] for name in ("rul", "actual_rul", "remaining_useful_life", "target")
         if name in normalised),
        None,
    )

    # If the file has no recognizable headers, use its last column as RUL.
    if rul_col is None:
        numeric_cols = [
            col for col in raw.columns
            if pd.to_numeric(raw[col], errors="coerce").notna().any()
        ]
        if not numeric_cols:
            raise ValueError("Could not identify a numeric RUL column in the labels file.")
        rul_col = numeric_cols[-1]

    if unit_col is not None and unit_col != rul_col:
        labels = raw[[unit_col, rul_col]].copy()
        labels.columns = ["unit", "actual_RUL"]
    else:
        # Standard NASA test_RUL files contain one RUL value per test engine,
        # ordered by engine ID starting at 1.
        labels = pd.DataFrame({
            "unit": np.arange(1, len(raw) + 1),
            "actual_RUL": raw[rul_col].to_numpy(),
        })

    labels["unit"] = pd.to_numeric(labels["unit"], errors="coerce")
    labels["actual_RUL"] = pd.to_numeric(labels["actual_RUL"], errors="coerce")
    labels = labels.dropna(subset=["unit", "actual_RUL"]).copy()
    labels["unit"] = labels["unit"].astype(int)

    if labels["unit"].duplicated().any():
        raise ValueError("The RUL labels file contains duplicate engine IDs.")
    if (labels["actual_RUL"] < 0).any():
        raise ValueError("RUL labels cannot be negative.")

    return labels.sort_values("unit").reset_index(drop=True)


def load_selected_features(artifact_dir: Path, test_df: pd.DataFrame) -> List[str]:
    feature_file = artifact_dir / "selected_features.csv"
    if not feature_file.exists():
        raise FileNotFoundError(
            f"Missing {feature_file}. The evaluator must use the exact feature list "
            "selected during training; do not independently select features on test data."
        )

    selected = pd.read_csv(feature_file)
    if selected.empty:
        raise ValueError("selected_features.csv is empty.")

    # Accept common formats: one column of names, or a column explicitly named feature.
    feature_col = next(
        (c for c in selected.columns if _normalise_name(c) in {"feature", "feature_name", "selected_feature"}),
        selected.columns[0],
    )
    features = [str(v).strip() for v in selected[feature_col].dropna().tolist()]
    features = [f for f in features if f and f not in EXCLUDED_FEATURES]

    # Some feature-selection exports store the names as the dataframe index.
    if not features and selected.index.name:
        features = [str(v) for v in selected.index.tolist()]

    if not features:
        raise ValueError("Could not read feature names from selected_features.csv.")

    missing = [f for f in features if f not in test_df.columns]
    if missing:
        raise ValueError(
            "The transformed test CSV is missing features used during training: "
            + ", ".join(missing[:20])
            + (f" (and {len(missing) - 20} more)" if len(missing) > 20 else "")
        )
    return features


def load_training_medians(artifact_dir: Path, features: List[str]) -> Optional[pd.Series]:
    """
    Load training-only medians if present. This is only needed if test values
    contain missing values. It deliberately never fits an imputer on test data.
    """
    candidates = [
        artifact_dir / "feature_medians.csv",
        artifact_dir / "training_feature_medians.csv",
    ]
    for path in candidates:
        if path.exists():
            med = pd.read_csv(path)
            if {"feature", "median"}.issubset(set(med.columns)):
                return med.set_index("feature")["median"].reindex(features)

            # Also accept a two-column export without standard column names.
            if med.shape[1] >= 2:
                return pd.Series(
                    pd.to_numeric(med.iloc[:, 1], errors="coerce").to_numpy(),
                    index=med.iloc[:, 0].astype(str),
                ).reindex(features)
    return None


def prepare_numeric_matrix(
    frame: pd.DataFrame,
    features: List[str],
    medians: Optional[pd.Series],
    context: str,
) -> pd.DataFrame:
    matrix = frame[features].apply(pd.to_numeric, errors="coerce").copy()
    if matrix.isna().any().any():
        if medians is None or medians.isna().any():
            missing_cols = matrix.columns[matrix.isna().any()].tolist()
            raise ValueError(
                f"{context} contains missing/non-numeric values in {missing_cols[:10]}. "
                "Save the training-set medians as artifacts/model_training/feature_medians.csv "
                "from model_trainer.py, then rerun evaluation. Do not fit medians on test data."
            )
        matrix = matrix.fillna(medians.to_dict())

    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError(f"{context} contains infinite values.")
    return matrix.astype(float)


def get_final_engine_rows(test_df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    required = {"unit", "cycle"}
    missing = required.difference(test_df.columns)
    if missing:
        raise ValueError(f"Transformed test data is missing required columns: {sorted(missing)}")

    data = test_df.copy()
    data["unit"] = pd.to_numeric(data["unit"], errors="coerce")
    data["cycle"] = pd.to_numeric(data["cycle"], errors="coerce")
    data = data.dropna(subset=["unit", "cycle"]).copy()
    data["unit"] = data["unit"].astype(int)
    data = data.sort_values(["unit", "cycle"])

    final_rows = data.groupby("unit", as_index=False, sort=True).tail(1)
    final_rows = final_rows.merge(labels, on="unit", how="inner", validate="one_to_one")

    missing_engines = sorted(set(labels["unit"]) - set(final_rows["unit"]))
    if missing_engines:
        raise ValueError(
            f"No final test row found for RUL-labelled engines: {missing_engines[:15]}"
        )
    if len(final_rows) != len(labels):
        raise ValueError(
            f"Engine count mismatch: {len(final_rows)} final rows vs {len(labels)} RUL labels. "
            "Check that the full transformed test dataset and RUL file belong to FD004."
        )

    final_rows["actual_RUL_capped_125"] = final_rows["actual_RUL"].clip(0, 125)
    return final_rows.sort_values("unit").reset_index(drop=True)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.clip(np.asarray(y_true, dtype=float), 0, 125)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, 125)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def load_lstm_medians(artifact_dir: Path, features: List[str]) -> pd.Series:
    path = artifact_dir / "lstm_feature_medians.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing LSTM training medians: {path}")
    raw = pd.read_csv(path)

    # Accept either feature/median columns or a two-column feature/value export.
    if {"feature", "median"}.issubset(raw.columns):
        medians = raw.set_index("feature")["median"]
    elif raw.shape[1] >= 2:
        medians = pd.Series(
            pd.to_numeric(raw.iloc[:, 1], errors="coerce").to_numpy(),
            index=raw.iloc[:, 0].astype(str),
        )
    else:
        raise ValueError("Unexpected format in lstm_feature_medians.csv.")

    medians = pd.to_numeric(medians, errors="coerce").reindex(features)
    if medians.isna().any():
        raise ValueError("LSTM medians do not cover every selected feature.")
    return medians


def build_lstm_sequences(
    full_test_df: pd.DataFrame,
    features: List[str],
    scaler,
    medians: pd.Series,
    sequence_length: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build one left-padded final sequence per engine, matching the training
    convention: each sequence ends at that engine's last observed cycle.
    """
    sequences = []
    engine_ids = []

    data = full_test_df.copy()
    data["unit"] = pd.to_numeric(data["unit"], errors="coerce")
    data["cycle"] = pd.to_numeric(data["cycle"], errors="coerce")
    data = data.dropna(subset=["unit", "cycle"]).sort_values(["unit", "cycle"])

    for unit, group in data.groupby("unit", sort=True):
        matrix = group[features].apply(pd.to_numeric, errors="coerce")
        matrix = matrix.fillna(medians.to_dict()).to_numpy(dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite values found in LSTM features for engine {unit}.")

        scaled = scaler.transform(matrix)
        window = scaled[-sequence_length:]
        if len(window) < sequence_length:
            # Repeat the first available row on the left, consistent with
            # left-padding a short engine history.
            pad = np.repeat(window[:1], sequence_length - len(window), axis=0)
            window = np.vstack([pad, window])

        sequences.append(window.astype(np.float32))
        engine_ids.append(int(unit))

    return np.stack(sequences), np.asarray(engine_ids, dtype=int)


def predict_lstm(
    full_test_df: pd.DataFrame,
    artifact_dir: Path,
    features: List[str],
    sequence_length: int,
    device_name: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError("PyTorch is required to evaluate the saved LSTM model.") from exc

    class LSTMRegressor(nn.Module):
        def __init__(self, input_size: int, hidden_size: int = 64,
                     num_layers: int = 2, dropout: float = 0.2):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.regressor = nn.Sequential(
                nn.Linear(hidden_size, 32),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            output, _ = self.lstm(x)
            return self.regressor(output[:, -1, :]).squeeze(-1)

    model_path = artifact_dir / "lstm_fd004.pt"
    scaler_path = artifact_dir / "lstm_scaler.joblib"
    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError("LSTM checkpoint or scaler is missing from the artifact directory.")

    scaler = joblib.load(scaler_path)
    features = list(scaler.feature_names_in_)
    medians = load_lstm_medians(artifact_dir, features)
    medians = load_lstm_medians(artifact_dir, features)
    X_seq, engine_ids = build_lstm_sequences(
        full_test_df, features, scaler, medians, sequence_length
    )

    device = torch.device(device_name if device_name == "cuda" and torch.cuda.is_available() else "cpu")
    model = LSTMRegressor(input_size=len(features)).to(device)

    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict):
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    else:
        state = checkpoint
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        tensor = torch.tensor(X_seq, dtype=torch.float32, device=device)
        predictions = model(tensor).cpu().numpy()

    return engine_ids, np.clip(predictions, 0, 125)


def save_prediction_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.75)
    ax.plot([0, 125], [0, 125], linestyle="--")
    ax.set_xlim(0, 125)
    ax.set_ylim(0, 125)
    ax.set_xlabel("Actual capped RUL")
    ax.set_ylabel("Predicted capped RUL")
    ax.set_title(f"{model_name}: Actual vs Predicted RUL")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / f"{_normalise_name(model_name)}_actual_vs_predicted.png", dpi=150)
    plt.close(fig)


def save_residual_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_dir: Path,
) -> None:
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_pred, residuals, alpha=0.75)
    ax.axhline(0, linestyle="--")
    ax.set_xlabel("Predicted capped RUL")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title(f"{model_name}: Residual Analysis")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / f"{_normalise_name(model_name)}_residuals.png", dpi=150)
    plt.close(fig)


def evaluate_models(
    test_path: Path,
    rul_path: Path,
    artifact_dir: Path,
    output_dir: Path,
    sequence_length: int = 30,
    device: str = "cpu",
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)

    full_test = read_csv(test_path, "Transformed FD004 test dataset")
    labels = load_rul_labels(rul_path)
    final_rows = get_final_engine_rows(full_test, labels)
    features = load_selected_features(artifact_dir, full_test)

    y_true = final_rows["actual_RUL_capped_125"].to_numpy(dtype=float)
    training_medians = load_training_medians(artifact_dir, features)
    X_final = prepare_numeric_matrix(final_rows, features, training_medians, "Final test rows")

    model_files = {
        "Linear Regression": "linear_regression.joblib",
        "Random Forest": "random_forest.joblib",
        "XGBoost": "xgboost.joblib",
        "LightGBM": "lightgbm.joblib",
    }

    metric_rows = []
    prediction_frames = []

    for model_name, filename in model_files.items():
        model_path = artifact_dir / filename
        if not model_path.exists():
            LOGGER.warning("Skipping %s: artifact not found (%s)", model_name, model_path)
            continue

        LOGGER.info("Evaluating %s", model_name)
        bundle = joblib.load(model_path)
        model = bundle["pipeline"] if "pipeline" in bundle else bundle["model"]
        cols = bundle["features"]
        X_model = final_rows[cols].apply(pd.to_numeric, errors="coerce")
        X_model = pd.DataFrame(bundle["imputer"].transform(X_model), columns=cols)
        predictions = np.asarray(model.predict(X_model), dtype=float).reshape(-1)
        predictions = np.clip(predictions, 0, 125)

        metrics = calculate_metrics(y_true, predictions)
        metric_rows.append({"model": model_name, **metrics})

        pred_frame = pd.DataFrame({
            "unit": final_rows["unit"].to_numpy(),
            "actual_RUL": y_true,
            "predicted_RUL": predictions,
            "residual": y_true - predictions,
        })
        pred_frame.to_csv(output_dir / f"{_normalise_name(model_name)}_predictions.csv", index=False)
        save_prediction_plot(y_true, predictions, model_name, output_dir)
        save_residual_plot(y_true, predictions, model_name, output_dir)
        prediction_frames.append((model_name, pred_frame))

    lstm_path = artifact_dir / "lstm_fd004.pt"
    if lstm_path.exists():
        LOGGER.info("Evaluating LSTM")
        lstm_engine_ids, lstm_predictions = predict_lstm(
            full_test, artifact_dir, features, sequence_length, device
        )
        lstm_pred = pd.DataFrame({
            "unit": lstm_engine_ids,
            "predicted_RUL": lstm_predictions,
        }).merge(
            final_rows[["unit", "actual_RUL_capped_125"]],
            on="unit",
            how="inner",
            validate="one_to_one",
        ).sort_values("unit")

        if len(lstm_pred) != len(labels):
            raise ValueError("LSTM predictions could not be matched to every labelled test engine.")

        lstm_y_true = lstm_pred["actual_RUL_capped_125"].to_numpy(dtype=float)
        lstm_y_pred = np.clip(lstm_pred["predicted_RUL"].to_numpy(dtype=float), 0, 125)
        metrics = calculate_metrics(lstm_y_true, lstm_y_pred)
        metric_rows.append({"model": "LSTM", **metrics})

        pred_frame = pd.DataFrame({
            "unit": lstm_pred["unit"].to_numpy(),
            "actual_RUL": lstm_y_true,
            "predicted_RUL": lstm_y_pred,
            "residual": lstm_y_true - lstm_y_pred,
        })
        pred_frame.to_csv(output_dir / "lstm_predictions.csv", index=False)
        save_prediction_plot(lstm_y_true, lstm_y_pred, "LSTM", output_dir)
        save_residual_plot(lstm_y_true, lstm_y_pred, "LSTM", output_dir)
    else:
        LOGGER.warning("Skipping LSTM: %s not found", lstm_path)

    if not metric_rows:
        raise RuntimeError("No model artifacts were found. Nothing was evaluated.")

    results = pd.DataFrame(metric_rows).sort_values("RMSE").reset_index(drop=True)
    results.to_csv(output_dir / "model_evaluation_results.csv", index=False)

    best = results.iloc[0].to_dict()
    report = {
        "dataset": "NASA C-MAPSS FD004 official test split",
        "evaluation_unit": "one final observed cycle per engine",
        "number_of_test_engines": int(len(labels)),
        "target": "RUL_capped_125",
        "prediction_clipping": [0, 125],
        "best_model_by_RMSE": str(best["model"]),
        "metrics": results.to_dict(orient="records"),
    }
    with open(output_dir / "evaluation_report.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # Combined comparison chart
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_data = results.sort_values("RMSE")
    ax.bar(plot_data["model"], plot_data["RMSE"])
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_title("FD004 Test-Set Model Comparison")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison_rmse.png", dpi=150)
    plt.close(fig)

    LOGGER.info("Evaluation completed. Results saved to %s", output_dir)
    LOGGER.info("\n%s", results.to_string(index=False))
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained FD004 regression models on the official test split."
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=Path("data/processed/test_fd004_transformed_all_cycles.csv"),
        help="FULL transformed test CSV containing all cycles and engineered features.",
    )
    parser.add_argument(
        "--rul",
        type=Path,
        default=Path("data/raw/RUL_FD004_1.csv"),
        help="FD004 RUL labels CSV (one label per test engine).",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path("artifacts/model_training"),
        help="Directory containing model_trainer.py outputs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/model_evaluation"),
        help="Directory for evaluation metrics, predictions, plots and report.",
    )
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    if args.sequence_length <= 0:
        raise ValueError("--sequence-length must be a positive integer.")

    evaluate_models(
        test_path=args.test,
        rul_path=args.rul,
        artifact_dir=args.artifacts,
        output_dir=args.output,
        sequence_length=args.sequence_length,
        device=args.device,
    )


if __name__ == "__main__":
    main()
