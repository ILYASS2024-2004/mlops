"""Data Drift monitoring module using Kolmogorov-Smirnov test and PSI."""

from __future__ import annotations

import argparse
import html
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from housing_mlops.config import load_config
from housing_mlops.data import RAW_FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def calculate_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current distributions.

    Interpretation:
        - PSI < 0.10 : No significant population shift
        - 0.10 <= PSI < 0.20 : Moderate shift (warning)
        - PSI >= 0.20 : Significant shift (alert / retrain trigger)
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    bin_edges = np.unique(np.quantile(ref, quantiles))
    if len(bin_edges) < 3:
        return 0.0

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    cur_counts, _ = np.histogram(cur, bins=bin_edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, 1.0)

    psi_value = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(psi_value, 0.0)


def detect_data_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str] | None = None,
    ks_pvalue_threshold: float = 0.01,
    psi_warning_threshold: float = 0.10,
    psi_alert_threshold: float = 0.20,
    drifted_features_alert_ratio: float = 0.30,
) -> dict[str, Any]:
    """Compare reference (training) vs current (production/new) data across features."""
    cols = features or RAW_FEATURE_COLUMNS
    feature_reports: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []

    for col in cols:
        ref_vals = reference_df[col].dropna().to_numpy(dtype=float)
        cur_vals = current_df[col].dropna().to_numpy(dtype=float)

        ks_stat, ks_pvalue = ks_2samp(ref_vals, cur_vals)
        psi = calculate_psi(ref_vals, cur_vals)

        is_drifted = bool(
            psi >= psi_alert_threshold
            or (ks_pvalue < ks_pvalue_threshold and psi >= psi_warning_threshold)
        )
        if is_drifted:
            status = "ALERT"
            drifted_features.append(col)
        elif psi >= psi_warning_threshold or ks_pvalue < ks_pvalue_threshold:
            status = "WARNING"
        else:
            status = "OK"

        feature_reports[col] = {
            "reference_mean": round(float(np.mean(ref_vals)), 4),
            "current_mean": round(float(np.mean(cur_vals)), 4),
            "reference_std": round(float(np.std(ref_vals)), 4),
            "current_std": round(float(np.std(cur_vals)), 4),
            "ks_statistic": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_pvalue), 6),
            "psi": round(float(psi), 4),
            "drift_detected": is_drifted,
            "status": status,
        }

    drift_ratio = len(drifted_features) / max(len(cols), 1)
    dataset_drift_detected = bool(drift_ratio >= drifted_features_alert_ratio)

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "n_features_checked": len(cols),
        "n_features_drifted": len(drifted_features),
        "drifted_features": drifted_features,
        "drift_ratio": round(float(drift_ratio), 4),
        "dataset_drift_detected": dataset_drift_detected,
        "recommended_action": "RETRAIN_MODEL" if dataset_drift_detected else "NO_ACTION_NEEDED",
        "features": feature_reports,
    }


def render_drift_html(report: dict[str, Any]) -> str:
    """Render a clean standalone HTML dashboard for the drift report."""
    badge_color = "#dc2626" if report["dataset_drift_detected"] else "#16a34a"
    badge_text = (
        "DRIFT DETECTED - RETRAIN RECOMMENDED"
        if report["dataset_drift_detected"]
        else "HEALTHY - NO DRIFT"
    )

    rows_html = []
    for feat, stats in report["features"].items():
        status_color = {"OK": "#16a34a", "WARNING": "#d97706", "ALERT": "#dc2626"}[stats["status"]]
        rows_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(feat)}</strong></td>"
            f"<td>{stats['reference_mean']:.4f} &plusmn; {stats['reference_std']:.4f}</td>"
            f"<td>{stats['current_mean']:.4f} &plusmn; {stats['current_std']:.4f}</td>"
            f"<td>{stats['ks_statistic']:.4f}</td>"
            f"<td>{stats['ks_pvalue']:.6f}</td>"
            f"<td>{stats['psi']:.4f}</td>"
            f"<td style='color:{status_color};font-weight:bold'>{stats['status']}</td>"
            f"</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>California Housing MLOps - Data Drift Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 2rem; color: #1f2937; background: #f9fafb;
    }}
    .card {{
      background: #ffffff; border-radius: 10px; padding: 1.5rem;
      box-shadow: 0 2px 8px rgba(0,0,0,0.06); max-width: 1050px; margin: auto;
    }}
    .badge {{
      display: inline-block; padding: 0.4rem 0.9rem; border-radius: 999px;
      color: white; font-weight: bold; background: {badge_color};
    }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 1.5rem; font-size: 0.95rem; }}
    th, td {{ padding: 0.75rem; border-bottom: 1px solid #e5e7eb; text-align: left; }}
    th {{ background: #f3f4f6; }}
    .meta {{ color: #6b7280; font-size: 0.9rem; margin-top: 0.5rem; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Data Drift Monitoring Report</h1>
    <span class="badge">{badge_text}</span>
    <p class="meta">
      Generated: {html.escape(report["generated_at_utc"])} |
      Reference rows: {report["reference_rows"]} |
      Current rows: {report["current_rows"]} |
      Drifted features: {report["n_features_drifted"]}/{report["n_features_checked"]}
    </p>
    <table>
      <thead>
        <tr>
          <th>Feature</th>
          <th>Reference (mean &plusmn; std)</th>
          <th>Current (mean &plusmn; std)</th>
          <th>KS Stat</th>
          <th>KS p-value</th>
          <th>PSI</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </div>
</body>
</html>
"""


def run_drift_check(
    config: dict[str, Any],
    reference_path: str | Path | None = None,
    current_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run drift detection between reference and current datasets and save reports."""
    ref_csv = Path(reference_path or config["paths"]["train_data"])
    cur_csv = Path(current_path or config["paths"]["test_data"])
    reports_dir = Path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    ref_df = pd.read_csv(ref_csv)
    cur_df = pd.read_csv(cur_csv)

    mon_cfg = config.get("monitoring", {})
    report = detect_data_drift(
        reference_df=ref_df,
        current_df=cur_df,
        ks_pvalue_threshold=float(mon_cfg.get("ks_pvalue_threshold", 0.01)),
        psi_warning_threshold=float(mon_cfg.get("psi_warning_threshold", 0.10)),
        psi_alert_threshold=float(mon_cfg.get("psi_alert_threshold", 0.20)),
        drifted_features_alert_ratio=float(mon_cfg.get("drifted_features_alert_ratio", 0.30)),
    )

    json_path = reports_dir / "drift_report.json"
    html_path = reports_dir / "drift_report.html"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    html_path.write_text(render_drift_html(report), encoding="utf-8")

    logger.info(
        "Drift check complete -> drifted=%d/%d | action=%s | reports saved to %s",
        report["n_features_drifted"],
        report["n_features_checked"],
        report["recommended_action"],
        reports_dir,
    )
    return report


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Data Drift detection report.")
    parser.add_argument("--config", type=str, default="params.yaml", help="Path to params.yaml")
    parser.add_argument(
        "--reference", type=str, default=None, help="Reference CSV path (default: train)"
    )
    parser.add_argument(
        "--current", type=str, default=None, help="Current CSV path (default: test)"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    run_drift_check(config, reference_path=args.reference, current_path=args.current)


if __name__ == "__main__":
    main()
