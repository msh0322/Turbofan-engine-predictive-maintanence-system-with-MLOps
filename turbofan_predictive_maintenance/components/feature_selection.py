"""
Leakage-aware feature selection for the FD004 RUL regression task.

Fit this selector on the training partition only, then call transform() on
validation/test partitions. Keep `unit` for grouping and `RUL` for evaluation,
but neither is passed to the model as a feature.

Example:
    selector = TurbofanFeatureSelector(top_k=40)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_valid_selected = selector.transform(X_valid)
    X_test_selected = selector.transform(X_test)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold


DEFAULT_EXCLUDE = {
    "unit", "RUL", "RUL_capped_125", "target", "label"
}


class TurbofanFeatureSelector:
    """Remove constant features and rank remaining features with Random Forest."""

    def __init__(
        self,
        top_k: int = 40,
        variance_threshold: float = 0.0,
        n_estimators: int = 300,
        random_state: int = 42,
        n_jobs: int = -1,
        exclude_columns: Optional[Iterable[str]] = None,
    ):
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        self.top_k = int(top_k)
        self.variance_threshold = float(variance_threshold)
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)
        self.n_jobs = int(n_jobs)
        # Extra exclusions are added to the defaults, never replace them.
        self.exclude_columns = DEFAULT_EXCLUDE | set(exclude_columns or [])

        self.input_columns_: list[str] = []
        self.variance_columns_: list[str] = []
        self.selected_features_: list[str] = []
        self.importance_: Optional[pd.DataFrame] = None
        self.variance_selector_: Optional[VarianceThreshold] = None
        self.model_: Optional[RandomForestRegressor] = None

    def _model_matrix(self, X: pd.DataFrame, fitting: bool = False) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame to preserve feature names.")

        # Any RUL_* column is a target (e.g. a different cap value).
        excluded = [
            c for c in X.columns
            if c in self.exclude_columns or str(c).startswith("RUL_")
        ]
        matrix = X.drop(columns=excluded)

        if not fitting:
            missing = sorted(set(self.input_columns_) - set(matrix.columns))
            if missing:
                raise ValueError(f"Transform data is missing fitted columns: {missing[:15]}")
            matrix = matrix[self.input_columns_]

        non_numeric = matrix.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            raise ValueError(f"Non-numeric feature columns found: {non_numeric}")

        matrix = matrix.replace([np.inf, -np.inf], np.nan)
        if matrix.isna().any().any():
            bad_cols = matrix.columns[matrix.isna().any()].tolist()
            raise ValueError(
                "Missing/infinite values found. Impute them in the transformation "
                f"stage before feature selection. Affected columns: {bad_cols[:15]}"
            )

        if fitting:
            if matrix.shape[1] == 0:
                raise ValueError("No model features remain after excluding IDs/targets.")
            self.input_columns_ = matrix.columns.tolist()

        return matrix.astype(float)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit variance filter and feature ranking using training data only."""
        matrix = self._model_matrix(X, fitting=True)
        target = pd.Series(y).reset_index(drop=True)

        if len(matrix) != len(target):
            raise ValueError("X and y have different numbers of rows.")
        if target.isna().any():
            raise ValueError("y contains missing values.")

        self.variance_selector_ = VarianceThreshold(threshold=self.variance_threshold)
        self.variance_selector_.fit(matrix)
        mask = self.variance_selector_.get_support()
        self.variance_columns_ = matrix.columns[mask].tolist()

        self.model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.model_.fit(matrix[self.variance_columns_], target)

        self.importance_ = (
            pd.DataFrame(
                {
                    "feature": self.variance_columns_,
                    "importance": self.model_.feature_importances_,
                }
            )
            .sort_values("importance", ascending=False, kind="stable")
            .reset_index(drop=True)
        )
        self.selected_features_ = self.importance_["feature"].head(self.top_k).tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return only the selected features, in ranked order."""
        if not self.selected_features_:
            raise RuntimeError("Call fit() before transform().")
        return self._model_matrix(X)[self.selected_features_]

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def get_feature_importance(self) -> pd.DataFrame:
        """Return the ranked importance table (variance-filtered features)."""
        if self.importance_ is None:
            raise RuntimeError("Call fit() first.")
        return self.importance_.copy()

    def save_feature_importance(self, path: str | Path) -> Path:
        """Save the ranked importance table as CSV."""
        table = self.get_feature_importance()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        return path

    def save_selected_features(self, path: str | Path) -> Path:
        """Save the selected feature names as CSV (one column: feature)."""
        if not self.selected_features_:
            raise RuntimeError("Call fit() first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"feature": self.selected_features_}).to_csv(path, index=False)
        return path