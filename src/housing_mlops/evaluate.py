"""Final test-set evaluation, residual analysis by price quantile, and Model Quality Gates."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd

from housing_mlops.config import load_config
from housing_mlops.data import RAW_FEATURE_COLUMNS, TARGET_COLUMN, validate_dataframe
from housing_mlops.model import eval_predictions_raw, load_model_checkpoint, predict_log

logger = logging.getLogger(__name__)


def compute_residual_analysis(
    y_true_raw: np.ndarray,
    y_pred_raw: np.ndarray,
    n_quantiles: int = 5,
) -> list[dict[str, Any]]:
    """Compute MAE, RMSE, and mean residual per real price quantile (Lab 1 Section 18)."""
    df_res = pd.DataFrame({"y_true_raw": y_true_raw, "y_pred_raw": y_pred_raw})
    df_res["residual"] = df_res["y_true_raw"] - df_res["y_pred_raw"]
    df_res["abs_residual"] = np.abs(df_res["residual"])
    df_res["price_quantile"] = pd.qcut(df_res["y_true_raw"], q=n_quantiles, duplicates="drop")

    grouped = (
        df_res.groupby("price_quantile", observed=False)
        .agg(
            n_samples=("residual", "size"),
            mae=("abs_residual", "mean"),
            rmse=("residual", lambda s: float(np.sqrt(np.mean(s**2)))),
            mean_residual=("residual", "mean"),
        )
        .reset_index()
    )

    return [
        {
            "price_quantile": str(row["price_quantile"]),
            "n_samples": int(row["n_samples"]),
            "mae": round(float(row["mae"]), 4),
            "rmse": round(float(row["rmse"]), 4),
            "mean_residual": round(float(row["mean_residual"]), 4),
        }
        for _, row in grouped.iterrows()
    ]


def check_quality_gates(
    metrics: dict[str, float],
    eval_cfg: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Verify model test metrics meet production Quality Gate thresholds."""
    failures: list[str] = []
    max_rmse = float(eval_cfg.get("max_rmse", 0.52))
    max_mae = float(eval_cfg.get("max_mae", 0.35))
    min_r2 = float(eval_cfg.get("min_r2", 0.79))

    if metrics["RMSE"] > max_rmse:
        failures.append(f"RMSE {metrics['RMSE']:.4f} > max_rmse {max_rmse:.4f}")
    if metrics["MAE"] > max_mae:
        failures.append(f"MAE {metrics['MAE']:.4f} > max_mae {max_mae:.4f}")
    if metrics["R2"] < min_r2:
        failures.append(f"R2 {metrics['R2']:.4f} < min_r2 {min_r2:.4f}")

    return len(failures) == 0, failures


def evaluate_model(config: dict[str, Any], enable_mlflow: bool = True) -> dict[str, Any]:
    """Evaluate persisted model bundle on strictly held-out test set and enforce Quality Gates."""
    test_path = Path(config["paths"]["test_data"])
    model_dir = Path(config["paths"]["model_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(test_path)
    validate_dataframe(test_df, require_target=True, bounds=config["data"].get("bounds"))

    preprocessor = joblib.load(model_dir / "preprocessor.joblib")
    model = load_model_checkpoint(model_dir / "mlp_model.joblib")
    metadata_path = model_dir / "model_metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    )

    X_test_scaled = preprocessor.transform(test_df[RAW_FEATURE_COLUMNS])
    y_test_raw = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    y_pred_log = predict_log(model, X_test_scaled)
    y_pred_raw = np.expm1(y_pred_log)

    test_metrics = eval_predictions_raw(y_test_raw, y_pred_log)
    residuals_by_quantile = compute_residual_analysis(
        y_test_raw,
        y_pred_raw,
        n_quantiles=int(config["evaluation"].get("residual_quantiles", 5)),
    )

    passed, gate_failures = check_quality_gates(test_metrics, config["evaluation"])

    report = {
        "test_rows": int(len(test_df)),
        "test_metrics": test_metrics,
        "quality_gates": {
            "passed": passed,
            "thresholds": {
                "max_rmse": config["evaluation"]["max_rmse"],
                "max_mae": config["evaluation"]["max_mae"],
                "min_r2": config["evaluation"]["min_r2"],
            },
            "failures": gate_failures,
        },
        "residuals_by_price_quantile": residuals_by_quantile,
        "mlflow_run_id": metadata.get("mlflow_run_id"),
    }

    report_path = reports_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Also update metadata with final test metrics & gate status
    if metadata:
        metadata["test_metrics"] = test_metrics
        metadata["quality_gates_passed"] = passed
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Log test metrics to the same MLflow run if available
    if enable_mlflow and metadata.get("mlflow_run_id"):
        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        with mlflow.start_run(run_id=metadata["mlflow_run_id"]):
            mlflow.log_metrics(
                {
                    "test_rmse": test_metrics["RMSE"],
                    "test_mae": test_metrics["MAE"],
                    "test_r2": test_metrics["R2"],
                    "quality_gate_passed": float(passed),
                }
            )
            mlflow.log_artifact(str(report_path), artifact_path="reports")

    logger.info(
        "Test Evaluation -> RMSE=%.4f, MAE=%.4f, R2=%.4f | Quality Gate: %s",
        test_metrics["RMSE"],
        test_metrics["MAE"],
        test_metrics["R2"],
        "PASSED" if passed else f"FAILED ({'; '.join(gate_failures)})",
    )
    return report


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Evaluate trained MLP on test set with Quality Gates."
    )
    parser.add_argument("--config", type=str, default="params.yaml", help="Path to params.yaml")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    args = parser.parse_args()

    config = load_config(args.config)
    report = evaluate_model(config, enable_mlflow=not args.no_mlflow)
    if not report["quality_gates"]["passed"]:
        logger.error("Quality Gate FAILED! Blocking model promotion.")
        sys.exit(1)


if __name__ == "__main__":
    main()
