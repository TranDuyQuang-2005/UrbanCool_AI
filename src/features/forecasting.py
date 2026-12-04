"""Leakage-safe one-month-ahead feature construction."""
from __future__ import annotations

import numpy as np
import pandas as pd

FORECAST_FEATURES = [
    "month_sin",
    "month_cos",
    "lst_lag1_c",
    "tree_prob_lag1",
    "built_prob_lag1",
    "log_population_lag1",
]


def build_t_plus_one_dataset(source: pd.DataFrame) -> pd.DataFrame:
    """Create rows issued at month t and targeted at exactly month t+1.

    The bundled pilot only contains January-April, so April-to-next-January
    rows are deliberately excluded instead of pretending the eight-month gap
    is a one-month forecast horizon.
    """
    required = {
        "cell_id", "year", "month", "lst_c", "tree_prob", "built_prob",
        "population", "qc_joint_pass_80",
    }
    missing = required.difference(source.columns)
    if missing:
        raise ValueError(f"Missing forecast columns: {sorted(missing)}")
    if source.duplicated(["cell_id", "year", "month"]).any():
        raise ValueError("Duplicate (cell_id, year, month) keys")

    current = source.copy()
    current["log_population_lag1"] = np.log1p(current["population"].clip(lower=0))
    current = current.rename(
        columns={
            "month": "issue_month",
            "lst_c": "lst_lag1_c",
            "tree_prob": "tree_prob_lag1",
            "built_prob": "built_prob_lag1",
            "qc_joint_pass_80": "issue_qc_joint",
        }
    )
    target = source[["cell_id", "year", "month", "lst_c", "qc_joint_pass_80"]].rename(
        columns={
            "month": "target_month",
            "lst_c": "lst_next_month_c",
            "qc_joint_pass_80": "target_qc_joint",
        }
    )
    current["target_month"] = current["issue_month"] + 1
    result = current.merge(target, on=["cell_id", "year", "target_month"], how="inner")
    result["month_sin"] = np.sin(2 * np.pi * result["target_month"] / 12)
    result["month_cos"] = np.cos(2 * np.pi * result["target_month"] / 12)
    result["forecast_issue"] = (
        result["year"].astype(str) + "-" + result["issue_month"].astype(str).str.zfill(2) + "-end"
    )
    result["horizon_months"] = 1
    result = result[(result["issue_qc_joint"] == 1) & (result["target_qc_joint"] == 1)].copy()
    keep = [
        "cell_id", "year", "issue_month", "target_month", "forecast_issue",
        "horizon_months", *FORECAST_FEATURES, "lst_next_month_c",
    ]
    return result[keep].sort_values(["year", "issue_month", "cell_id"]).reset_index(drop=True)


def assert_no_future_leakage(dataset: pd.DataFrame) -> None:
    """Fail on structural issue-time or target-as-feature violations."""
    if not (dataset["target_month"] == dataset["issue_month"] + 1).all():
        raise AssertionError("Forecast horizon is not exactly one month")
    if "lst_next_month_c" in FORECAST_FEATURES:
        raise AssertionError("Target appears in forecast features")
    if not dataset["horizon_months"].eq(1).all():
        raise AssertionError("Unexpected forecast horizon")

