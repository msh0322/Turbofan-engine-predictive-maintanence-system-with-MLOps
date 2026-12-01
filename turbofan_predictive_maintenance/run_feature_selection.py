"""
Run leakage-safe feature selection for FD004.

Run from the project root:
    python run_feature_selection.py
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from turbofan_predictive_maintenance.components.feature_selection import (
    TurbofanFeatureSelector,
)

TRAIN_PATH = Path("data/processed/train_fd004_transformed.csv")
TEST_FINAL_PATH = Path("data/processed/test_fd004_final_with_rul.csv")
ARTIFACTS_DIR = Path("artifacts")
TARGET_COL = "RUL_capped_125"
EXCLUDED = {"unit", "RUL", "RUL_capped_125"}


def main() -> None:
    # 1. Load transformed training data
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"{TRAIN_PATH} not found. Run data_transformation first and run "
            "this script from the project root."
        )
    train_df = pd.read_csv(TRAIN_PATH)
    feature_cols = [c for c in train_df.columns if c not in EXCLUDED]

    # 2. Split by engine so no engine appears in both partitions
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, valid_idx = next(
        splitter.split(train_df[feature_cols], train_df[TARGET_COL],
                       groups=train_df["unit"])
    )
    train_part = train_df.iloc[train_idx]
    valid_part = train_df.iloc[valid_idx]
    assert not set(train_part["unit"]) & set(valid_part["unit"]), "Engine leakage!"

    X_train, y_train = train_part[feature_cols], train_part[TARGET_COL]
    X_valid = valid_part[feature_cols]

    # 3. Fit the selector on training engines only
    selector = TurbofanFeatureSelector(top_k=40, random_state=42)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_valid_selected = selector.transform(X_valid)

    # 4. Save results
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    selector.save_feature_importance(ARTIFACTS_DIR / "feature_importance.csv")
    selector.save_selected_features(ARTIFACTS_DIR / "selected_features.csv")

    # 5. Apply the same features to the test benchmark (no refitting)
    if TEST_FINAL_PATH.exists():
        test_final = pd.read_csv(TEST_FINAL_PATH)
        X_test_selected = selector.transform(test_final)
        print("Test shape:", X_test_selected.shape,
              "| engines:", test_final["unit"].nunique())
    else:
        print(f"Skipped test check: {TEST_FINAL_PATH} not found.")

    # 6. Report
    print("Feature selection completed!")
    print("Training engines:", train_part["unit"].nunique(),
          "| validation engines:", valid_part["unit"].nunique())
    print("Original number of features:", X_train.shape[1])
    print("Selected number of features:", X_train_selected.shape[1])
    print("Training shape:", X_train_selected.shape)
    print("Validation shape:", X_valid_selected.shape)
    print("\nTop 10 important features:")
    print(selector.get_feature_importance().head(10).to_string(index=False))
    print(f"\nSaved to {ARTIFACTS_DIR.resolve()}")


if __name__ == "__main__":
    main()