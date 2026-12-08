"""Data ingestion, schema/quality validation, and reproducible train/val/test splitting."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

from housing_mlops.config import load_config

logger = logging.getLogger(__name__)

RAW_FEATURE_COLUMNS: list[str] = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN: str = "MedHouseVal"


class DataValidationError(ValueError):
    """Raised when input or dataset validation fails a Data Quality Gate."""


def validate_dataframe(
    df: pd.DataFrame,
    require_target: bool = True,
    bounds: dict[str, list[float]] | None = None,
    min_rows: int = 1,
) -> None:
    """Validate schema, missing/infinite values, numeric types, and business bounds.

    Args:
        df: Input DataFrame to validate.
        require_target: Whether the target column (`MedHouseVal`) must be present.
        bounds: Optional mapping `{column: [min_val, max_val]}` for domain checks.
        min_rows: Minimum required number of rows.

    Raises:
        DataValidationError: If any validation check fails.
    """
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input must be a pandas DataFrame.")

    if len(df) < min_rows:
        raise DataValidationError(f"Expected at least {min_rows} rows, got {len(df)}.")

    expected_cols = list(RAW_FEATURE_COLUMNS) + ([TARGET_COLUMN] if require_target else [])
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    subset = df[expected_cols]

    # Numeric type checks
    non_numeric = [c for c in expected_cols if not pd.api.types.is_numeric_dtype(subset[c])]
    if non_numeric:
        raise DataValidationError(f"Columns must be numeric: {non_numeric}")

    # NaN / Inf checks
    nan_counts = subset.isna().sum()
    cols_with_nan = nan_counts[nan_counts > 0].to_dict()
    if cols_with_nan:
        raise DataValidationError(f"Dataset contains NaN values: {cols_with_nan}")

    arr = subset.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise DataValidationError("Dataset contains infinite values (+/-inf).")

    # Domain bounds checks
    if bounds:
        violations: list[str] = []
        for col in expected_cols:
            if col not in bounds:
                continue
            low, high = bounds[col]
            col_min = float(subset[col].min())
            col_max = float(subset[col].max())
            if col_min < low or col_max > high:
                violations.append(
                    f"{col}: observed [{col_min:.4f}, {col_max:.4f}] outside [{low}, {high}]"
                )
        if violations:
            raise DataValidationError("Domain bounds violation(s): " + "; ".join(violations))


def load_raw_california_housing() -> pd.DataFrame:
    """Fetch the California Housing dataset as a pandas DataFrame."""
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()
    return df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.20,
    val_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform a clean train / validation / test split BEFORE any feature fitting.

    Returns:
        (train_df, val_df, test_df)
    """
    train_full_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
    )
    train_df, val_df = train_test_split(
        train_full_df,
        test_size=val_size,
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def prepare_data(config: dict[str, Any]) -> dict[str, Any]:
    """Ingest, validate, split, and persist raw & processed datasets.

    Returns:
        Summary metadata dictionary saved to reports/data_summary.json.
    """
    raw_path = Path(config["paths"]["raw_data"])
    train_path = Path(config["paths"]["train_data"])
    val_path = Path(config["paths"]["val_data"])
    test_path = Path(config["paths"]["test_data"])
    reports_dir = Path(config["paths"]["reports_dir"])

    for p in (raw_path.parent, train_path.parent, reports_dir):
        p.mkdir(parents=True, exist_ok=True)

    logger.info("Fetching California Housing dataset...")
    df = load_raw_california_housing()

    logger.info("Running Data Quality Gate on raw dataset (%d rows)...", len(df))
    validate_dataframe(
        df,
        require_target=True,
        bounds=config["data"].get("bounds"),
        min_rows=100,
    )

    df.to_csv(raw_path, index=False)
    logger.info("Saved raw dataset to %s", raw_path)

    train_df, val_df, test_df = split_dataset(
        df,
        test_size=config["data"]["test_size"],
        val_size=config["data"]["val_size"],
        random_state=config["project"]["random_state"],
    )

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    summary = {
        "total_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "n_raw_features": len(RAW_FEATURE_COLUMNS),
        "raw_features": RAW_FEATURE_COLUMNS,
        "target_col": TARGET_COLUMN,
        "target_mean_train": float(train_df[TARGET_COLUMN].mean()),
        "target_std_train": float(train_df[TARGET_COLUMN].std()),
        "random_state": int(config["project"]["random_state"]),
    }

    summary_path = reports_dir / "data_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Data preparation complete: train=%d, val=%d, test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )
    return summary


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Prepare and validate California Housing data.")
    parser.add_argument("--config", type=str, default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    prepare_data(config)


if __name__ == "__main__":
    main()
