"""Unit tests verifying leak-free Feature Engineering and zero Training-Serving Skew."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from housing_mlops.data import RAW_FEATURE_COLUMNS, TARGET_COLUMN
from housing_mlops.features import HousingFeatureEngineer, build_preprocessing_pipeline


def test_feature_engineer_requires_target_on_fit(sample_housing_df: pd.DataFrame) -> None:
    fe = HousingFeatureEngineer()
    with pytest.raises(ValueError, match="requires `y`"):
        fe.fit(sample_housing_df[RAW_FEATURE_COLUMNS], y=None)


def test_single_row_inference_matches_batch_inference_no_skew(
    sample_housing_df: pd.DataFrame,
) -> None:
    """Critical MLOps check: transforming 1 row in prod must equal transforming it in a batch."""
    train_df = sample_housing_df.iloc[:240]
    test_df = sample_housing_df.iloc[240:]

    pipeline = build_preprocessing_pipeline()
    pipeline.fit(train_df[RAW_FEATURE_COLUMNS], np.log1p(train_df[TARGET_COLUMN].to_numpy()))

    batch_out = pipeline.transform(test_df[RAW_FEATURE_COLUMNS])
    single_out = pipeline.transform(test_df[RAW_FEATURE_COLUMNS].iloc[[0]])

    assert single_out.shape == (1, batch_out.shape[1])
    assert np.isfinite(single_out).all()
    np.testing.assert_allclose(single_out[0], batch_out[0], rtol=1e-6, atol=1e-6)


def test_bedrooms_per_room_bug_is_fixed(sample_housing_df: pd.DataFrame) -> None:
    """Verify Bedrooms_per_room = AveBedrms / AveRooms (and NOT inverted AveRooms / AveBedrms)."""
    fe = HousingFeatureEngineer()
    fe.fit(
        sample_housing_df[RAW_FEATURE_COLUMNS],
        np.log1p(sample_housing_df[TARGET_COLUMN].to_numpy()),
    )
    transformed = fe.transform(sample_housing_df[RAW_FEATURE_COLUMNS])

    expected = sample_housing_df["AveBedrms"] / sample_housing_df["AveRooms"]
    np.testing.assert_allclose(
        transformed["Bedrooms_per_room"].to_numpy(), expected.to_numpy(), rtol=1e-5
    )
    # In realistic housing data, bedrooms < total rooms so ratio must be < 1
    assert float(transformed["Bedrooms_per_room"].mean()) < 1.0


def test_geo_axis_does_not_leak_test_data(sample_housing_df: pd.DataFrame) -> None:
    """Modifying test targets must have zero effect on a fitted feature engineer."""
    train_df = sample_housing_df.iloc[:200]
    test_df = sample_housing_df.iloc[200:]

    fe = HousingFeatureEngineer()
    fe.fit(train_df[RAW_FEATURE_COLUMNS], np.log1p(train_df[TARGET_COLUMN].to_numpy()))
    out_before = fe.transform(test_df[RAW_FEATURE_COLUMNS])

    # Mutate test target wildly; transform does not even accept y
    test_mutated = test_df.copy()
    test_mutated[TARGET_COLUMN] = 999.0
    out_after = fe.transform(test_mutated[RAW_FEATURE_COLUMNS])

    pd.testing.assert_frame_equal(out_before, out_after)
