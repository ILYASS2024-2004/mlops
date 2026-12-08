"""End-to-end training pipeline with leak-free preprocessing, baselines, CV, and MLflow tracking."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from housing_mlops.config import load_config
from housing_mlops.data import RAW_FEATURE_COLUMNS, TARGET_COLUMN, validate_dataframe
from housing_mlops.features import build_preprocessing_pipeline
from housing_mlops.model import (
    MLPConfig,
    compute_rich_sample_weights,
    eval_predictions_raw,
    predict_log,
    save_model_checkpoint,
    set_seed,
    train_mlp,
)

logger = logging.getLogger(__name__)


def train_baselines(
    X_train_scaled: np.ndarray,
    y_train_raw: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val_raw: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Train DummyRegressor and LinearRegression baselines on scaled train data."""
    baselines = {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
    }
    results: dict[str, dict[str, float]] = {}

    for name, est in baselines.items():
        est.fit(X_train_scaled, y_train_raw)
        preds_val = est.predict(X_val_scaled)
        # Convert directly to log1p so we reuse the exact same evaluation function
        metrics = eval_predictions_raw(y_val_raw, np.log1p(np.maximum(preds_val, -0.999)))
        results[name] = metrics
        logger.info(
            "Baseline [%s] (val) -> RMSE=%.4f, MAE=%.4f, R2=%.4f",
            name,
            metrics["RMSE"],
            metrics["MAE"],
            metrics["R2"],
        )
    return results


def run_leak_free_kfold_cv(
    train_full_df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, float]:
    """Run leak-free K-Fold CV where preprocessing (GeoAxis + Skew + Scaler) is refit per fold."""
    n_splits = int(config["model"]["cross_validation"].get("n_splits", 5))
    seed = int(config["project"]["random_state"])
    arch_cfg = config["model"]["architecture"]
    train_cfg = config["model"]["training"]

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    X_all = train_full_df[RAW_FEATURE_COLUMNS]
    y_all_raw = train_full_df[TARGET_COLUMN].to_numpy(dtype=float)
    y_all_log = np.log1p(y_all_raw)

    fold_metrics: list[dict[str, float]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(X_all), start=1):
        pipeline = build_preprocessing_pipeline(config)
        X_tr = pipeline.fit_transform(X_all.iloc[tr_idx], y_all_log[tr_idx])
        X_va = pipeline.transform(X_all.iloc[va_idx])

        mlp_cfg = MLPConfig(
            n_inputs=X_tr.shape[1],
            n_hidden=int(arch_cfg["n_hidden"]),
            n_neurons=int(arch_cfg["n_neurons"]),
            dropout_rate=float(arch_cfg["dropout_rate"]),
            l2_lambda=float(arch_cfg["l2_lambda"]),
        )
        model, _ = train_mlp(
            X_tr,
            y_all_log[tr_idx],
            X_va,
            y_all_log[va_idx],
            mlp_config=mlp_cfg,
            training_cfg=train_cfg,
            seed=seed + fold_idx,
        )
        preds_log = predict_log(model, X_va)
        m = eval_predictions_raw(y_all_raw[va_idx], preds_log)
        fold_metrics.append(m)
        logger.info(
            "CV Fold %d/%d -> RMSE=%.4f, MAE=%.4f, R2=%.4f",
            fold_idx,
            n_splits,
            m["RMSE"],
            m["MAE"],
            m["R2"],
        )

    df_cv = pd.DataFrame(fold_metrics)
    return {
        "cv_rmse_mean": float(df_cv["RMSE"].mean()),
        "cv_rmse_std": float(df_cv["RMSE"].std()),
        "cv_mae_mean": float(df_cv["MAE"].mean()),
        "cv_mae_std": float(df_cv["MAE"].std()),
        "cv_r2_mean": float(df_cv["R2"].mean()),
        "cv_r2_std": float(df_cv["R2"].std()),
    }


def train_pipeline(config: dict[str, Any], enable_mlflow: bool = True) -> dict[str, Any]:
    """Execute full training workflow and persist serialized model + preprocessor artifacts."""
    seed = int(config["project"]["random_state"])
    set_seed(seed)

    train_path = Path(config["paths"]["train_data"])
    val_path = Path(config["paths"]["val_data"])
    model_dir = Path(config["paths"]["model_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    bounds = config["data"].get("bounds")
    validate_dataframe(train_df, require_target=True, bounds=bounds)
    validate_dataframe(val_df, require_target=True, bounds=bounds)

    X_train_raw = train_df[RAW_FEATURE_COLUMNS]
    y_train_raw = train_df[TARGET_COLUMN].to_numpy(dtype=float)
    y_train_log = np.log1p(y_train_raw)

    X_val_raw = val_df[RAW_FEATURE_COLUMNS]
    y_val_raw = val_df[TARGET_COLUMN].to_numpy(dtype=float)
    y_val_log = np.log1p(y_val_raw)

    # Fit leak-free preprocessing pipeline STRICTLY on training set
    logger.info("Fitting leak-free preprocessing pipeline on %d training rows...", len(train_df))
    preprocessor = build_preprocessing_pipeline(config)
    X_train_scaled = preprocessor.fit_transform(X_train_raw, y_train_log)
    X_val_scaled = preprocessor.transform(X_val_raw)

    feature_names_out = (
        preprocessor.named_steps["feature_engineer"].get_feature_names_out().tolist()
    )
    logger.info("Engineered & scaled %d features: %s", len(feature_names_out), feature_names_out)

    # Train baselines on validation set
    baseline_metrics = train_baselines(X_train_scaled, y_train_raw, X_val_scaled, y_val_raw)

    # Optional sample weighting for high-price houses (Section 19)
    weighted_cfg = config["model"].get("weighted_training", {})
    sample_weights = None
    if weighted_cfg.get("enabled", False):
        sample_weights = compute_rich_sample_weights(
            y_train_raw,
            n_quantiles=int(weighted_cfg.get("n_quantiles", 5)),
            alpha=float(weighted_cfg.get("rich_weight_alpha", 3.0)),
        )
        logger.info(
            "Weighted regression enabled (alpha=%.2f)",
            float(weighted_cfg.get("rich_weight_alpha", 3.0)),
        )

    arch_cfg = config["model"]["architecture"]
    train_cfg = config["model"]["training"]
    mlp_config = MLPConfig(
        n_inputs=X_train_scaled.shape[1],
        n_hidden=int(arch_cfg["n_hidden"]),
        n_neurons=int(arch_cfg["n_neurons"]),
        dropout_rate=float(arch_cfg["dropout_rate"]),
        l2_lambda=float(arch_cfg["l2_lambda"]),
    )

    logger.info(
        "Training HousingMLP (hidden=%d x %d)...", mlp_config.n_hidden, mlp_config.n_neurons
    )
    model, history = train_mlp(
        X_train=X_train_scaled,
        y_train_log=y_train_log,
        X_val=X_val_scaled,
        y_val_log=y_val_log,
        mlp_config=mlp_config,
        training_cfg=train_cfg,
        sample_weight_train=sample_weights,
        seed=seed,
    )

    val_pred_log = predict_log(model, X_val_scaled)
    val_metrics = eval_predictions_raw(y_val_raw, val_pred_log)
    logger.info(
        "MLP (val) -> RMSE=%.4f, MAE=%.4f, R2=%.4f (stopped after %d epochs)",
        val_metrics["RMSE"],
        val_metrics["MAE"],
        val_metrics["R2"],
        len(history["train_loss"]),
    )

    # Optional leak-free K-Fold CV
    cv_metrics: dict[str, float] = {}
    if config["model"].get("cross_validation", {}).get("enabled", False):
        logger.info("Running leak-free K-Fold Cross-Validation...")
        train_full_df = pd.concat([train_df, val_df], ignore_index=True)
        cv_metrics = run_leak_free_kfold_cv(train_full_df, config)

    # Persist production artifacts (preprocessor + model + metadata)
    preprocessor_path = model_dir / "preprocessor.joblib"
    model_path = model_dir / "mlp_model.joblib"
    metadata_path = model_dir / "model_metadata.json"
    history_path = reports_dir / "training_history.json"

    joblib.dump(preprocessor, preprocessor_path)
    save_model_checkpoint(model, model_path)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    metadata: dict[str, Any] = {
        "model_name": config["mlflow"]["registered_model_name"],
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "random_state": seed,
        "raw_features": RAW_FEATURE_COLUMNS,
        "engineered_features": feature_names_out,
        "skewed_columns_learned": preprocessor.named_steps["feature_engineer"].skewed_cols_,
        "architecture": arch_cfg,
        "training": train_cfg,
        "weighted_training": weighted_cfg,
        "epochs_trained": len(history["train_loss"]),
        "best_val_loss": float(min(history["val_loss"])),
        "val_metrics": val_metrics,
        "baseline_val_metrics": baseline_metrics,
        "cv_metrics": cv_metrics,
        "mlflow_run_id": None,
    }

    # Log everything to MLflow Experiment Tracking
    if enable_mlflow:
        mlflow_cfg = config["mlflow"]
        mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
        mlflow.set_experiment(mlflow_cfg["experiment_name"])

        with mlflow.start_run(run_name=f"mlp_{train_cfg['optimizer']}_{train_cfg['loss']}") as run:
            mlflow.log_params(
                {
                    "n_hidden": mlp_config.n_hidden,
                    "n_neurons": mlp_config.n_neurons,
                    "dropout_rate": mlp_config.dropout_rate,
                    "l2_lambda": mlp_config.l2_lambda,
                    "optimizer": train_cfg["optimizer"],
                    "learning_rate": train_cfg["learning_rate"],
                    "loss": train_cfg["loss"],
                    "batch_size": train_cfg["batch_size"],
                    "epochs_max": train_cfg["epochs"],
                    "epochs_trained": len(history["train_loss"]),
                    "weighted_training": bool(weighted_cfg.get("enabled", False)),
                    "random_state": seed,
                }
            )
            mlflow.log_metrics(
                {
                    "val_rmse": val_metrics["RMSE"],
                    "val_mae": val_metrics["MAE"],
                    "val_r2": val_metrics["R2"],
                    "best_val_loss": float(min(history["val_loss"])),
                    "baseline_dummy_val_rmse": baseline_metrics["dummy_mean"]["RMSE"],
                    "baseline_linreg_val_rmse": baseline_metrics["linear_regression"]["RMSE"],
                    "baseline_linreg_val_r2": baseline_metrics["linear_regression"]["R2"],
                    **cv_metrics,
                }
            )
            metadata["mlflow_run_id"] = run.info.run_id
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

            mlflow.log_artifact(str(preprocessor_path), artifact_path="model_bundle")
            mlflow.log_artifact(str(model_path), artifact_path="model_bundle")
            mlflow.log_artifact(str(metadata_path), artifact_path="model_bundle")
            mlflow.log_artifact(str(history_path), artifact_path="reports")
            logger.info("Logged run %s to MLflow (%s)", run.info.run_id, mlflow_cfg["tracking_uri"])
    else:
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Train California Housing MLP with MLflow tracking."
    )
    parser.add_argument("--config", type=str, default="params.yaml", help="Path to params.yaml")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    args = parser.parse_args()

    config = load_config(args.config)
    train_pipeline(config, enable_mlflow=not args.no_mlflow)


if __name__ == "__main__":
    main()
