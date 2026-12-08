"""Production inference engine loading the exact serialized preprocessing + MLP bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from housing_mlops.data import RAW_FEATURE_COLUMNS, validate_dataframe
from housing_mlops.model import HousingMLP, load_model_checkpoint, predict_log


class HousingPredictor:
    """Thread-safe inference wrapper that prevents Training-Serving Skew."""

    def __init__(self, model_dir: str | Path = "models") -> None:
        self.model_dir = Path(model_dir)
        preprocessor_path = self.model_dir / "preprocessor.joblib"
        model_path = self.model_dir / "mlp_model.joblib"
        metadata_path = self.model_dir / "model_metadata.json"

        if not preprocessor_path.exists() or not model_path.exists():
            raise FileNotFoundError(
                f"Model artifacts missing in {self.model_dir.resolve()}. "
                "Run `python -m housing_mlops.data && python -m housing_mlops.train` first."
            )

        self.preprocessor = joblib.load(preprocessor_path)
        self.model: HousingMLP = load_model_checkpoint(model_path)
        self.metadata: dict[str, Any] = (
            json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        )

    def predict_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """Validate raw DataFrame, apply frozen preprocessor, predict, and invert log1p."""
        validate_dataframe(df, require_target=False, min_rows=1)
        X_scaled = self.preprocessor.transform(df[RAW_FEATURE_COLUMNS])
        y_pred_log = predict_log(self.model, X_scaled)
        y_pred_raw = np.maximum(np.expm1(y_pred_log), 0.0)
        return y_pred_raw

    def predict_one(self, payload: dict[str, float]) -> dict[str, float]:
        """Predict price for a single California district payload."""
        df = pd.DataFrame([payload], columns=RAW_FEATURE_COLUMNS)
        pred_100k = float(self.predict_dataframe(df)[0])
        return {
            "predicted_med_house_val": round(pred_100k, 4),
            "predicted_price_usd": round(pred_100k * 100_000.0, 2),
        }

    def predict_batch(self, payloads: list[dict[str, float]]) -> list[dict[str, float]]:
        """Predict prices for a batch of California districts."""
        if not payloads:
            return []
        df = pd.DataFrame(payloads, columns=RAW_FEATURE_COLUMNS)
        preds = self.predict_dataframe(df)
        return [
            {
                "predicted_med_house_val": round(float(p), 4),
                "predicted_price_usd": round(float(p) * 100_000.0, 2),
            }
            for p in preds
        ]
