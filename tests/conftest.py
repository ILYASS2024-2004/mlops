"""Shared pytest fixtures for fast, deterministic MLOps tests."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from housing_mlops.data import RAW_FEATURE_COLUMNS, TARGET_COLUMN
from housing_mlops.features import build_preprocessing_pipeline
from housing_mlops.model import MLPConfig, save_model_checkpoint, train_mlp


@pytest.fixture()
def sample_housing_df() -> pd.DataFrame:
    """Create a realistic synthetic California Housing DataFrame (300 rows)."""
    rng = np.random.default_rng(42)
    n = 300
    lat = rng.uniform(32.5, 41.5, size=n)
    lon = rng.uniform(-124.0, -114.5, size=n)
    med_inc = rng.lognormal(mean=1.2, sigma=0.45, size=n).clip(0.5, 15.0)
    ave_rooms = rng.lognormal(mean=1.6, sigma=0.3, size=n).clip(1.5, 25.0)
    ave_bedrms = (ave_rooms * rng.uniform(0.15, 0.35, size=n)).clip(0.5, 8.0)
    population = rng.lognormal(mean=7.0, sigma=0.7, size=n).clip(50.0, 20000.0)
    ave_occup = rng.lognormal(mean=1.0, sigma=0.35, size=n).clip(1.0, 15.0)
    house_age = rng.uniform(1.0, 52.0, size=n)

    # Realistic target correlated with MedInc and Latitude/Longitude
    noise = rng.normal(0.0, 0.25, size=n)
    target = (0.4 * med_inc - 0.1 * (lat - 35.0) + 0.8 + noise).clip(0.2, 5.0)

    return pd.DataFrame(
        {
            "MedInc": med_inc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": lat,
            "Longitude": lon,
            TARGET_COLUMN: target,
        }
    )


@pytest.fixture()
def trained_model_dir(tmp_path: Path, sample_housing_df: pd.DataFrame) -> Path:
    """Persist a fast, valid model bundle (preprocessor + MLP + metadata) in tmp_path."""
    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    train_df = sample_housing_df.iloc[:240]
    val_df = sample_housing_df.iloc[240:]

    preprocessor = build_preprocessing_pipeline()
    X_train = preprocessor.fit_transform(
        train_df[RAW_FEATURE_COLUMNS], np.log1p(train_df[TARGET_COLUMN].to_numpy())
    )
    X_val = preprocessor.transform(val_df[RAW_FEATURE_COLUMNS])

    mlp_cfg = MLPConfig(n_inputs=X_train.shape[1], n_hidden=2, n_neurons=16, dropout_rate=0.0)
    model, _ = train_mlp(
        X_train,
        np.log1p(train_df[TARGET_COLUMN].to_numpy()),
        X_val,
        np.log1p(val_df[TARGET_COLUMN].to_numpy()),
        mlp_config=mlp_cfg,
        training_cfg={"epochs": 8, "batch_size": 32, "optimizer": "Adam", "learning_rate": 1e-2},
        seed=42,
    )

    joblib.dump(preprocessor, model_dir / "preprocessor.joblib")
    save_model_checkpoint(model, model_dir / "mlp_model.joblib")
    (model_dir / "model_metadata.json").write_text(
        json.dumps({"model_name": "TestMLP", "mlflow_run_id": "test-run-123"}),
        encoding="utf-8",
    )
    return model_dir
