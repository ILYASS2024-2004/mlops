"""Unit tests for HousingMLP model, training, checkpointing, and Quality Gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from housing_mlops.data import RAW_FEATURE_COLUMNS, TARGET_COLUMN
from housing_mlops.evaluate import check_quality_gates, compute_residual_analysis
from housing_mlops.features import build_preprocessing_pipeline
from housing_mlops.model import (
    MLPConfig,
    compute_rich_sample_weights,
    eval_predictions_raw,
    load_model_checkpoint,
    predict_log,
    save_model_checkpoint,
    train_mlp,
)


def test_mlp_train_save_load_roundtrip(tmp_path: Path, sample_housing_df: pd.DataFrame) -> None:
    train_df = sample_housing_df.iloc[:240]
    val_df = sample_housing_df.iloc[240:]

    pipe = build_preprocessing_pipeline()
    X_tr = pipe.fit_transform(train_df[RAW_FEATURE_COLUMNS], np.log1p(train_df[TARGET_COLUMN]))
    X_va = pipe.transform(val_df[RAW_FEATURE_COLUMNS])

    cfg = MLPConfig(
        n_inputs=X_tr.shape[1], n_hidden=2, n_neurons=32, dropout_rate=0.1, l2_lambda=1e-4
    )
    weights = compute_rich_sample_weights(
        train_df[TARGET_COLUMN].to_numpy(), n_quantiles=5, alpha=3.0
    )

    model, history = train_mlp(
        X_tr,
        np.log1p(train_df[TARGET_COLUMN].to_numpy()),
        X_va,
        np.log1p(val_df[TARGET_COLUMN].to_numpy()),
        mlp_config=cfg,
        training_cfg={"epochs": 10, "batch_size": 32, "optimizer": "RMSProp", "loss": "huber"},
        sample_weight_train=weights,
        seed=42,
    )
    assert len(history["val_loss"]) >= 1

    preds_before = predict_log(model, X_va)
    ckpt = tmp_path / "mlp.joblib"
    save_model_checkpoint(model, ckpt)
    reloaded = load_model_checkpoint(ckpt)
    preds_after = predict_log(reloaded, X_va)

    np.testing.assert_allclose(preds_before, preds_after, rtol=1e-6, atol=1e-6)

    metrics = eval_predictions_raw(val_df[TARGET_COLUMN].to_numpy(), preds_after)
    assert set(metrics.keys()) == {"RMSE", "MAE", "R2"}
    assert metrics["RMSE"] > 0.0


def test_quality_gates_pass_and_fail() -> None:
    thresholds = {"max_rmse": 0.52, "max_mae": 0.35, "min_r2": 0.79}

    ok, failures = check_quality_gates({"RMSE": 0.48, "MAE": 0.31, "R2": 0.82}, thresholds)
    assert ok is True
    assert failures == []

    bad, failures_bad = check_quality_gates({"RMSE": 0.65, "MAE": 0.42, "R2": 0.65}, thresholds)
    assert bad is False
    assert len(failures_bad) == 3


def test_residual_analysis_returns_quantile_bins() -> None:
    rng = np.random.default_rng(7)
    y_true = rng.uniform(0.5, 5.0, size=200)
    y_pred = y_true + rng.normal(0.0, 0.2, size=200)
    res = compute_residual_analysis(y_true, y_pred, n_quantiles=5)
    assert len(res) == 5
    assert sum(r["n_samples"] for r in res) == 200
