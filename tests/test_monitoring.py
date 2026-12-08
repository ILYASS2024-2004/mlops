"""Unit tests for statistical Data Drift detection (KS-test + PSI + HTML report)."""

from __future__ import annotations

import pandas as pd

from housing_mlops.monitoring import detect_data_drift, render_drift_html


def test_no_drift_on_same_distribution(sample_housing_df: pd.DataFrame) -> None:
    ref = sample_housing_df.iloc[:150]
    cur = sample_housing_df.iloc[150:]
    report = detect_data_drift(ref, cur)
    assert report["dataset_drift_detected"] is False
    assert report["recommended_action"] == "NO_ACTION_NEEDED"


def test_drift_alert_on_shifted_production_data(sample_housing_df: pd.DataFrame) -> None:
    ref = sample_housing_df.iloc[:150]
    shifted = sample_housing_df.iloc[150:].copy()
    # Simulate strong economic + demographic drift in production
    shifted["MedInc"] = shifted["MedInc"] * 3.0
    shifted["HouseAge"] = shifted["HouseAge"] + 35.0
    shifted["Population"] = shifted["Population"] * 4.0

    report = detect_data_drift(ref, shifted)
    assert report["dataset_drift_detected"] is True
    assert report["recommended_action"] == "RETRAIN_MODEL"
    assert "MedInc" in report["drifted_features"]

    html_doc = render_drift_html(report)
    assert "DRIFT DETECTED" in html_doc
    assert "MedInc" in html_doc
