"""Unit tests for data validation (Data Quality Gates) and reproducible splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from housing_mlops.data import (
    RAW_FEATURE_COLUMNS,
    DataValidationError,
    split_dataset,
    validate_dataframe,
)


def test_validate_dataframe_accepts_valid_data(sample_housing_df: pd.DataFrame) -> None:
    validate_dataframe(sample_housing_df, require_target=True)
    validate_dataframe(sample_housing_df[RAW_FEATURE_COLUMNS], require_target=False)


def test_validate_dataframe_rejects_missing_column(sample_housing_df: pd.DataFrame) -> None:
    broken = sample_housing_df.drop(columns=["MedInc"])
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_dataframe(broken, require_target=True)


def test_validate_dataframe_rejects_nan_values(sample_housing_df: pd.DataFrame) -> None:
    broken = sample_housing_df.copy()
    broken.loc[0, "AveRooms"] = np.nan
    with pytest.raises(DataValidationError, match="NaN"):
        validate_dataframe(broken, require_target=True)


def test_validate_dataframe_rejects_inf_values(sample_housing_df: pd.DataFrame) -> None:
    broken = sample_housing_df.copy()
    broken.loc[0, "Population"] = np.inf
    with pytest.raises(DataValidationError, match="infinite"):
        validate_dataframe(broken, require_target=True)


def test_validate_dataframe_rejects_out_of_bounds(sample_housing_df: pd.DataFrame) -> None:
    broken = sample_housing_df.copy()
    broken.loc[0, "Latitude"] = 99.0  # Outside California
    bounds = {"Latitude": [32.0, 42.5]}
    with pytest.raises(DataValidationError, match="Domain bounds violation"):
        validate_dataframe(broken, require_target=True, bounds=bounds)


def test_split_dataset_is_reproducible_and_preserves_total_rows(
    sample_housing_df: pd.DataFrame,
) -> None:
    tr1, va1, te1 = split_dataset(sample_housing_df, test_size=0.2, val_size=0.2, random_state=42)
    tr2, va2, te2 = split_dataset(sample_housing_df, test_size=0.2, val_size=0.2, random_state=42)

    assert len(tr1) + len(va1) + len(te1) == len(sample_housing_df)
    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(va1, va2)
    pd.testing.assert_frame_equal(te1, te2)
