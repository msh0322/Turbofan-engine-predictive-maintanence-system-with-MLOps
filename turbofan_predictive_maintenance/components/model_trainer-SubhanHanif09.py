"""
Train and compare five models for NASA C-MAPSS FD004 Remaining Useful Life (RUL).

Models:
  1. Linear Regression
  2. Random Forest Regressor
  3. XGBoost Regressor
  4. LightGBM Regressor
  5. LSTM (PyTorch), using within-engine sequences

Run from the project root:
  python -m turbofan_predictive_maintenance.components.model_trainer \
      --train data/processed/train_fd004_transformed.csv \
      --output artifacts/model_training \
      --target RUL_capped_125 \
      --sequence-length 30

If your package directory has a different name, running the file directly also works:
  python turbofan_predictive_maintenance/components/model_trainer.py ...

Important:
- Split is by engine/unit using GroupShuffleSplit to prevent engine leakage.
- Feature selection is fitted only on the training engines.
- The NASA test set is NOT used here. Use it only for final benchmark evaluation.
- LSTM sequences never cross engine boundaries. Each sequence is labeled with
  the RUL at its final time step.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger("fd004_model_trainer")

RANDOM_STATE = 42
DEFAULT_TARGET = "RUL_capped_125"
NON_FEATURE_COLUMNS = {
    "unit", "RUL", "RUL_capped_125", "target", "label", "engine_id"
}


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate regression metrics, clipping negative RUL predictions to zero."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    y_pred = np.maximum(y_pred, 0.0)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def load_training_data(path: Path, target: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Training CSV not found: {path.resolve()}\n"
            "Check the --train path. Expected default: "
            "data/processed/train_fd004_transformed.csv"
        )

    df = pd.read_csv(path)
    required = {"unit", "cycle", target}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}. "
            f"Available columns include: {list(df.columns[:20])}"
        )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["unit", "cycle", target]).copy()
    df["unit"] = df["unit"].astype(int)
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)

    if df["unit"].nunique() < 5:
        raise ValueError("Too few distinct engines for a reliable grouped split.")

    return df


def get_numeric_feature_columns(df: pd.DataFrame, target: str) -> List[str]:
    excluded = set(NON_FEATURE_COLUMNS)
    excluded.add(target)
    candidates = [
        c for c in df.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not candidates:
        raise ValueError("No numeric predictor columns were found.")
    return candidates


def select_features_train_only(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    feature_names: List[str],
    top_k: int,
) -> Tuple[List[str], pd.DataFrame]:
    """
    Fit variance filtering and RandomForest importance on training rows only.
    This is intentionally self-contained; it does not refit on validation data.
    """
    numeric_train = x_train[feature_names].replace([np.inf, -np.inf], np.nan)
    imputer = SimpleImputer(strategy="median")
    x_imp = imputer.fit_transform(numeric_train)

    variance = VarianceThreshold(threshold=0.0)
    try:
        x_var = variance.fit_transform(x_imp)
        kept = [name for name, keep in zip(feature_names, variance.get_support()) if keep]
    except ValueError:
        raise ValueError("All candidate features have zero variance.")

    if not kept:
        raise ValueError("Feature selection removed every feature.")

    ranker = RandomForestRegressor(
        n_estimators=250,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    ranker.fit(x_var, y_train)

    importance = pd.DataFrame({
        "feature": kept,
        "importance": ranker.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    chosen = importance.head(min(top_k, len(importance)))["feature"].tolist()
    return chosen, importance


def build_sequence_arrays(
    frame: pd.DataFrame,
    feature_cols: List[str],
    target: str,
    sequence_length: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build rolling sequences independently per engine.
    A sequence is [t-seq_len+1 ... t], with target RUL(t).
    Engines shorter than sequence_length contribute one left-padded sequence.
    """
    xs, ys = [], []
    for _, group in frame.sort_values(["unit", "cycle"]).groupby("unit", sort=False):
        values = group[feature_cols].to_numpy(dtype=np.float32)
        targets = group[target].to_numpy(dtype=np.float32)

        if len(group) == 0:
            continue

        for end in range(len(group)):
            start = max(0, end - sequence_length + 1)
            seq = values[start:end + 1]
            if len(seq) < sequence_length:
                pad = np.repeat(seq[[0]], sequence_length - len(seq), axis=0)
                seq = np.concatenate([pad, seq], axis=0)
            xs.append(seq)
            ys.append(targets[end])

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def train_lstm(
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame,
    feature_cols: List[str],
    target: str,
    sequence_length: int,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
) -> Dict[str, float]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for the LSTM model. Install it with "
            "`pip install torch` (choose the suitable build for your machine)."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Training LSTM on device: %s", device)

    # Fit scaling on training-engine rows only.
    scaler = StandardScaler()
    train_rows = train_frame[feature_cols].replace([np.inf, -np.inf], np.nan)
    medians = train_rows.median().fillna(0.0)
    train_rows = train_rows.fillna(medians)
    scaler.fit(train_rows)

    def scaled_frame(frame: pd.DataFrame) -> pd.DataFrame:
        x = frame[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(medians)
        result = frame[["unit", "cycle", target]].copy()
        result[feature_cols] = scaler.transform(x)
        return result

    train_scaled = scaled_frame(train_frame)
    valid_scaled = scaled_frame(valid_frame)

    x_train, y_train = build_sequence_arrays(
        train_scaled, feature_cols, target, sequence_length
    )
    x_valid, y_valid = build_sequence_arrays(
        valid_scaled, feature_cols, target, sequence_length
    )

    if len(x_train) == 0 or len(x_valid) == 0:
        raise ValueError("Unable to create LSTM sequences for train/validation.")

    train_ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).view(-1, 1),
    )
    valid_x = torch.tensor(x_valid, dtype=torch.float32, device=device)
    valid_y = torch.tensor(y_valid, dtype=torch.float32, device=device).view(-1, 1)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    class RULLSTM(nn.Module):
        def __init__(self, input_size: int):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=64,
                num_layers=2,
                batch_first=True,
                dropout=0.2,
            )
            self.regressor = nn.Sequential(
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            sequence_output, _ = self.lstm(x)
            return self.regressor(sequence_output[:, -1, :])

    model = RULLSTM(input_size=len(feature_cols)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = loss_fn(predictions, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_prediction = model(valid_x)
            val_loss = loss_fn(val_prediction, valid_y).item()

        LOGGER.info(
            "LSTM epoch %d/%d | train_loss=%.4f | val_loss=%.4f",
            epoch, epochs, float(np.mean(train_losses)), val_loss
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                LOGGER.info("LSTM early stopping at epoch %d", epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        predictions = model(valid_x).detach().cpu().numpy().reshape(-1)

    metrics = calculate_metrics(y_valid, predictions)

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": len(feature_cols),
            "hidden_size": 64,
            "num_layers": 2,
            "sequence_length": sequence_length,
            "feature_columns": feature_cols,
            "target": target,
        },
        output_dir / "lstm_fd004.pt",
    )
    joblib.dump(scaler, output_dir / "lstm_scaler.joblib")
    medians.to_csv(output_dir / "lstm_feature_medians.csv", header=["median"])

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train FD004 RUL regression models.")
    parser.add_argument("--train", type=Path,
                        default=Path("data/processed/train_fd004_transformed.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/model_training"))
    parser.add_argument("--target", type=str, default=DEFAULT_TARGET,
                        choices=["RUL_capped_125", "RUL"])
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()

    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1.")
    if args.top_k < 1 or args.sequence_length < 1:
        raise ValueError("--top-k and --sequence-length must be positive.")

    args.output.mkdir(parents=True, exist_ok=True)
    df = load_training_data(args.train, args.target)
    feature_candidates = get_numeric_feature_columns(df, args.target)

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.test_size, random_state=RANDOM_STATE
    )
    train_idx, valid_idx = next(
        splitter.split(df[feature_candidates], df[args.target], groups=df["unit"])
    )
    train_df = df.iloc[train_idx].sort_values(["unit", "cycle"]).copy()
    valid_df = df.iloc[valid_idx].sort_values(["unit", "cycle"]).copy()

    LOGGER.info(
        "Loaded %d rows, %d engines | train: %d rows/%d engines | "
        "validation: %d rows/%d engines",
        len(df), df["unit"].nunique(),
        len(train_df), train_df["unit"].nunique(),
        len(valid_df), valid_df["unit"].nunique(),
    )

    # Feature selection fitted exclusively on training engines.
    selected_features, importance = select_features_train_only(
        train_df, train_df[args.target], feature_candidates, args.top_k
    )
    importance.to_csv(args.output / "feature_importance.csv", index=False)
    pd.Series(selected_features, name="feature").to_csv(
        args.output / "selected_features.csv", index=False
    )
    LOGGER.info("Selected %d features: %s", len(selected_features), selected_features)

    # Impute using training rows only. The same imputer is reused for validation.
    imputer = SimpleImputer(strategy="median")
    x_train = imputer.fit_transform(
        train_df[selected_features].replace([np.inf, -np.inf], np.nan)
    )
    x_valid = imputer.transform(
        valid_df[selected_features].replace([np.inf, -np.inf], np.nan)
    )
    y_train = train_df[args.target].to_numpy(dtype=float)
    y_valid = valid_df[args.target].to_numpy(dtype=float)

    results = []

    # Linear Regression: scaling is fit on training data only.
    linear_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    linear_pipeline.fit(x_train, y_train)
    pred = linear_pipeline.predict(x_valid)
    metrics = calculate_metrics(y_valid, pred)
    joblib.dump(
        {"imputer": imputer, "features": selected_features, "pipeline": linear_pipeline},
        args.output / "linear_regression.joblib",
    )
    results.append({"model": "Linear Regression", **metrics})

    # Random Forest.
    rf = RandomForestRegressor(
        n_estimators=400,
        max_features=0.8,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    rf.fit(x_train, y_train)
    pred = rf.predict(x_valid)
    metrics = calculate_metrics(y_valid, pred)
    joblib.dump(
        {"imputer": imputer, "features": selected_features, "model": rf},
        args.output / "random_forest.joblib",
    )
    results.append({"model": "Random Forest", **metrics})

    # XGBoost is optional; report a clear skip if not installed.
    try:
        from xgboost import XGBRegressor
        xgb = XGBRegressor(
            n_estimators=600,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        xgb.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
        pred = xgb.predict(x_valid)
        metrics = calculate_metrics(y_valid, pred)
        joblib.dump(
            {"imputer": imputer, "features": selected_features, "model": xgb},
            args.output / "xgboost.joblib",
        )
        results.append({"model": "XGBoost", **metrics})
    except ImportError:
        LOGGER.warning("XGBoost is not installed; skipping XGBoost.")

    # LightGBM is optional; report a clear skip if not installed.
    try:
        from lightgbm import LGBMRegressor
        lgbm = LGBMRegressor(
            n_estimators=600,
            learning_rate=0.04,
            num_leaves=31,
            max_depth=-1,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
        )
        lgbm.fit(x_train, y_train)
        pred = lgbm.predict(x_valid)
        metrics = calculate_metrics(y_valid, pred)
        joblib.dump(
            {"imputer": imputer, "features": selected_features, "model": lgbm},
            args.output / "lightgbm.joblib",
        )
        results.append({"model": "LightGBM", **metrics})
    except ImportError:
        LOGGER.warning("LightGBM is not installed; skipping LightGBM.")

    # LSTM receives temporal sequences and uses the same selected feature set.
    try:
        lstm_metrics = train_lstm(
            train_frame=train_df,
            valid_frame=valid_df,
            feature_cols=selected_features,
            target=args.target,
            sequence_length=args.sequence_length,
            output_dir=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            patience=args.patience,
        )
        results.append({"model": "LSTM", **lstm_metrics})
    except ImportError as exc:
        LOGGER.warning("%s LSTM was skipped.", exc)

    results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    results_df.to_csv(args.output / "model_comparison.csv", index=False)

    metadata = {
        "dataset": str(args.train),
        "target": args.target,
        "random_state": RANDOM_STATE,
        "validation_method": "GroupShuffleSplit by unit/engine",
        "train_engine_count": int(train_df["unit"].nunique()),
        "validation_engine_count": int(valid_df["unit"].nunique()),
        "selected_features": selected_features,
        "sequence_length_for_lstm": args.sequence_length,
        "models_trained": results_df["model"].tolist(),
    }
    (args.output / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    LOGGER.info("Model comparison (validation):\n%s", results_df.to_string(index=False))
    LOGGER.info("Saved outputs to: %s", args.output.resolve())


if __name__ == "__main__":
    main()
