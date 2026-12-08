"""Leak-free, production-ready Feature Engineering Scikit-Learn Transformer.

Fixes all critical ML flaws from the original notebook:
1. GeoAxis LinearRegression is fitted ONLY on training data (X_train, y_train_log) inside `fit()`.
2. Skewed columns (`skew > threshold`) are identified ONLY on training data inside `fit()`,
   preventing data leakage and Training-Serving Skew during single-row API inference.
3. Imputation medians for derived features are learned ONLY during `fit()`.
4. `Bedrooms_per_room` ratio is fixed to `AveBedrms / AveRooms` (instead of inverted).
5. The full preprocessing chain (HousingFeatureEngineer + StandardScaler) is encapsulated in a
   single serializable `sklearn.pipeline.Pipeline`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from housing_mlops.data import RAW_FEATURE_COLUMNS

EPSILON = 1e-8


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom leak-free feature engineering transformer for California Housing."""

    def __init__(
        self,
        skew_threshold: float = 1.0,
        sf_coords: tuple[float, float] = (37.77, -122.41),
        la_coords: tuple[float, float] = (34.05, -118.24),
    ) -> None:
        self.skew_threshold = skew_threshold
        self.sf_coords = sf_coords
        self.la_coords = la_coords

    def fit(
        self, X: pd.DataFrame, y: np.ndarray | pd.Series | None = None
    ) -> HousingFeatureEngineer:
        """Learn geographic projection, skewed columns, and imputation medians from training data.

        Args:
            X: Training features DataFrame with RAW_FEATURE_COLUMNS.
            y: Training target in log1p scale (`np.log1p(MedHouseVal)`). Required to fit GeoAxis.
        """
        if y is None:
            raise ValueError(
                "HousingFeatureEngineer.fit() requires `y` (log1p target) to fit GeoAxis "
                "without data leakage."
            )

        df = self._to_dataframe(X)

        # 1. Fit GeoAxis strictly on training split
        self.geo_regressor_ = LinearRegression()
        self.geo_regressor_.fit(df[["Latitude", "Longitude"]].to_numpy(dtype=float), np.asarray(y))

        # 2. Detect skewed columns strictly on training split (raw features only)
        skew_values = df[RAW_FEATURE_COLUMNS].skew()
        self.skewed_cols_: list[str] = skew_values[skew_values > self.skew_threshold].index.tolist()

        # 3. Compute derived features on training data to learn safe imputation medians
        enriched = self._compute_features(df)
        self.feature_names_out_: list[str] = list(enriched.columns)
        self.medians_: dict[str, float] = {
            col: float(enriched[col].median(skipna=True)) for col in self.feature_names_out_
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply frozen feature transformations to train, val, test, or single-row API payloads."""
        if not hasattr(self, "geo_regressor_"):
            raise RuntimeError("HousingFeatureEngineer must be fitted before calling transform().")

        df = self._to_dataframe(X)
        enriched = self._compute_features(df)

        # Impute NaN / Inf with training medians only
        for col in self.feature_names_out_:
            if enriched[col].isna().any():
                enriched[col] = enriched[col].fillna(self.medians_[col])

        return enriched[self.feature_names_out_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output feature names for scikit-learn compatibility."""
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("HousingFeatureEngineer is not fitted yet.")
        return np.asarray(self.feature_names_out_, dtype=object)

    def _to_dataframe(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            missing = [c for c in RAW_FEATURE_COLUMNS if c not in X.columns]
            if missing:
                raise ValueError(f"Missing expected raw feature columns: {missing}")
            return X[RAW_FEATURE_COLUMNS].copy()
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != len(RAW_FEATURE_COLUMNS):
            raise ValueError(f"Expected {len(RAW_FEATURE_COLUMNS)} features, got {arr.shape[1]}.")
        return pd.DataFrame(arr, columns=RAW_FEATURE_COLUMNS)

    def _compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        # 1. Geographic projection learned on train only
        out["GeoAxis"] = self.geo_regressor_.predict(
            out[["Latitude", "Longitude"]].to_numpy(dtype=float)
        )

        # 2. Log1p transform on frozen skewed columns (clipped >= 0 for safety in prod)
        for col in self.skewed_cols_:
            out[f"{col}_log1p"] = np.log1p(np.clip(out[col].to_numpy(dtype=float), 0.0, None))

        # 3. Structural ratios (bug fixed: Bedrooms_per_room = AveBedrms / AveRooms)
        out["Rooms_per_occupant"] = out["AveRooms"] / np.maximum(out["AveOccup"], EPSILON)
        out["Bedrooms_per_room"] = out["AveBedrms"] / np.maximum(out["AveRooms"], EPSILON)

        # 4. Distance to nearest major California city (SF or LA)
        sf_lat, sf_lon = self.sf_coords
        la_lat, la_lon = self.la_coords
        dist_sf = np.sqrt((out["Latitude"] - sf_lat) ** 2 + (out["Longitude"] - sf_lon) ** 2)
        dist_la = np.sqrt((out["Latitude"] - la_lat) ** 2 + (out["Longitude"] - la_lon) ** 2)
        out["Dist_Nearest_City"] = np.minimum(dist_sf, dist_la)

        # 5. Economic & geographic interactions
        out["Income_per_Occupant"] = out["MedInc"] / np.maximum(out["AveOccup"], EPSILON)
        out["MedInc_times_GeoAxis"] = out["MedInc"] * out["GeoAxis"]

        # Replace any +/-inf with NaN so transform() imputes cleanly with train medians
        out = out.replace([np.inf, -np.inf], np.nan)
        return out


def build_preprocessing_pipeline(config: dict[str, Any] | None = None) -> Pipeline:
    """Build the complete leak-free preprocessing pipeline (FE + StandardScaler)."""
    fe_cfg = (config or {}).get("features", {})
    cities = fe_cfg.get("cities", {})
    sf_coords = tuple(cities.get("san_francisco", [37.77, -122.41]))
    la_coords = tuple(cities.get("los_angeles", [34.05, -118.24]))
    skew_threshold = float(fe_cfg.get("skew_threshold", 1.0))

    return Pipeline(
        steps=[
            (
                "feature_engineer",
                HousingFeatureEngineer(
                    skew_threshold=skew_threshold,
                    sf_coords=(float(sf_coords[0]), float(sf_coords[1])),
                    la_coords=(float(la_coords[0]), float(la_coords[1])),
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
