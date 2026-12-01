"""
Data transformation for NASA C-MAPSS FD004.

Reproduces the feature definitions in FD004_EDA_Feature_Engineering.ipynb.
Training RUL is derived from run-to-failure training trajectories.
Test RUL is read from the supplied RUL label file and attached ONLY to each
engine's final observed test row for benchmark evaluation.

Example:
    from turbofan_predictive_maintenance.components.data_transformation import (
        TurbofanDataTransformer,
    )

    transformer = TurbofanDataTransformer()
    train_features = transformer.prepare_training_data("train_FD004_2.csv")
    test_features, test_final = transformer.prepare_test_data(
        "test_FD004_1.csv", "RUL_FD004_1.csv"
    )
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


ID_COLUMNS = ["unit", "cycle"]
TARGET_COLUMNS = ["RUL", "RUL_capped_125"]


class TurbofanDataTransformer:
    """Build consistent, engine-aware features for FD004 train and test data."""

    def __init__(self, rul_cap: int = 125):
        self.rul_cap = int(rul_cap)
        self.sensor_columns_: list[str] = []

    @staticmethod
    def _read_frame(data: str | Path | pd.DataFrame) -> pd.DataFrame:
        if isinstance(data, pd.DataFrame):
            frame = data.copy()
        else:
            frame = pd.read_csv(data)

        required = {"unit", "cycle"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

        frame["unit"] = pd.to_numeric(frame["unit"], errors="raise").astype(int)
        frame["cycle"] = pd.to_numeric(frame["cycle"], errors="raise")
        return frame.sort_values(["unit", "cycle"]).reset_index(drop=True)

    @staticmethod
    def _sensor_columns(frame: pd.DataFrame) -> list[str]:
        cols = [c for c in frame.columns if c.startswith("sensor_")]
        if not cols:
            raise ValueError("No sensor_* columns were found in the dataset.")
        return cols

    def engineer_features(self, data: str | Path | pd.DataFrame) -> pd.DataFrame:
        """
        Apply the notebook's temporal features independently per engine.

        Rolling windows include the current cycle. No future observation from
        another engine or later cycle is used.
        """
        frame = self._read_frame(data)
        # Drop any old target columns so they cannot leak into the features.
        frame = frame.drop(
            columns=["RUL", f"RUL_capped_{self.rul_cap}"], errors="ignore"
        )
        sensors = self._sensor_columns(frame)
        self.sensor_columns_ = sensors

        grouped = frame.groupby("unit", sort=False)
        feature_frames = []

        for sensor in sensors:
            values = grouped[sensor]
            features = pd.DataFrame(index=frame.index)
            features[f"{sensor}_lag1"] = values.shift(1).fillna(frame[sensor])
            features[f"{sensor}_lag2"] = values.shift(2).fillna(frame[sensor])
            features[f"{sensor}_diff1"] = values.diff(1).fillna(0)
            features[f"{sensor}_roll_mean5"] = values.transform(
                lambda s: s.rolling(window=5, min_periods=1).mean()
            )
            features[f"{sensor}_roll_mean10"] = values.transform(
                lambda s: s.rolling(window=10, min_periods=1).mean()
            )
            features[f"{sensor}_roll_std10"] = values.transform(
                lambda s: s.rolling(window=10, min_periods=2).std()
            ).fillna(0)
            feature_frames.append(features)

        engineered = pd.concat([frame] + feature_frames, axis=1)
        engineered = engineered.replace([np.inf, -np.inf], np.nan)

        # Fail visibly if any missing values remain.
        bad_columns = engineered.columns[engineered.isna().any()].tolist()
        if bad_columns:
            raise ValueError(f"Missing or infinite values in columns: {bad_columns}")

        return engineered

    def prepare_training_data(
        self, train_data: str | Path | pd.DataFrame
    ) -> pd.DataFrame:
        """Engineer features and derive RUL for run-to-failure engines."""
        frame = self.engineer_features(train_data)
        last_cycle = frame.groupby("unit")["cycle"].transform("max")
        rul = (last_cycle - frame["cycle"]).astype(int)
        targets = pd.DataFrame(
            {"RUL": rul, f"RUL_capped_{self.rul_cap}": rul.clip(upper=self.rul_cap)}
        )
        return pd.concat([frame, targets], axis=1)

    @staticmethod
    def _read_rul(rul_path: str | Path, units: np.ndarray) -> pd.Series:
        """Return one RUL value per test engine, indexed by unit number."""
        table = pd.read_csv(rul_path)

        # A numeric "header" means the file has no header row.
        header_is_data = all(
            str(c).strip().replace(".", "", 1).isdigit() for c in table.columns
        )
        if header_is_data:
            table = pd.read_csv(rul_path, header=None)

        names = {str(c).strip().lower(): c for c in table.columns}

        if "rul" in names:
            rul_column = names["rul"]
        else:
            candidates = [
                c
                for c in table.columns
                if str(c).strip().lower() != "unit"
                and not str(c).startswith("Unnamed")
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Cannot identify the RUL column. Found: {list(table.columns)}"
                )
            rul_column = candidates[0]

        values = pd.to_numeric(table[rul_column], errors="raise")

        if len(values) != len(units):
            raise ValueError(
                f"RUL file has {len(values)} rows, but the test data has "
                f"{len(units)} engines."
            )
        if values.isna().any() or (values < 0).any():
            raise ValueError("RUL values must be present and non-negative.")

        if "unit" in names:
            index = pd.to_numeric(table[names["unit"]], errors="raise").astype(int)
            if index.duplicated().any() or set(index) != set(units):
                raise ValueError("Unit numbers in the RUL file do not match test data.")
        else:
            # Row order follows ascending unit number.
            index = np.sort(units)

        return pd.Series(values.to_numpy(), index=np.asarray(index), name="RUL")

    def prepare_test_data(
        self, test_data: str | Path | pd.DataFrame, rul_path: str | Path
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Return (features for all cycles, final row per engine with RUL)."""
        features = self.engineer_features(test_data)
        final = features.groupby("unit", sort=False).tail(1).reset_index(drop=True)
        rul = self._read_rul(rul_path, final["unit"].to_numpy())
        final_rul = final["unit"].map(rul).astype(int)
        targets = pd.DataFrame(
            {
                "RUL": final_rul,
                f"RUL_capped_{self.rul_cap}": final_rul.clip(upper=self.rul_cap),
            }
        )
        return features, pd.concat([final, targets], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transform FD004 train and test data.")
    parser.add_argument("--train", required=True, help="Training CSV path")
    parser.add_argument("--test", required=True, help="Test CSV path")
    parser.add_argument("--rul", required=True, help="Test RUL label file path")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()

    transformer = TurbofanDataTransformer()
    train = transformer.prepare_training_data(args.train)
    test_all, test_final = transformer.prepare_test_data(args.test, args.rul)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "train_fd004_transformed.csv": train,
        "test_fd004_transformed_all_cycles.csv": test_all,
        "test_fd004_final_with_rul.csv": test_final,
    }
    for name, frame in outputs.items():
        path = output_dir / name
        frame.to_csv(path, index=False)
        print(f"Saved {path} | rows={frame.shape[0]}, columns={frame.shape[1]}")


if __name__ == "__main__":
    main()