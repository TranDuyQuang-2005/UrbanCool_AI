"""Strict-as-of feature eligibility and forecast-pair utilities."""

from __future__ import annotations

from enum import Enum
from typing import Iterable

import pandas as pd


class AvailabilityClass(str, Enum):
    STRICT_AS_OF_VERIFIED = "STRICT_AS_OF_VERIFIED"
    RETROSPECTIVE_ONLY = "RETROSPECTIVE_ONLY"
    STATIC_WITH_VERIFIED_PROVENANCE = "STATIC_WITH_VERIFIED_PROVENANCE"
    AVAILABILITY_UNKNOWN = "AVAILABILITY_UNKNOWN"
    PROHIBITED_LEAKAGE = "PROHIBITED_LEAKAGE"


def classify_availability(
    *,
    role: str,
    static: bool,
    provenance_verified: bool,
    publication_evidence: bool,
    available_at_issue: bool | None,
    target_derived: bool = False,
) -> AvailabilityClass:
    if target_derived or role.upper() in {"TARGET", "TARGET_QA", "OPERATIONAL_IDENTIFIER"}:
        return AvailabilityClass.PROHIBITED_LEAKAGE
    if static and provenance_verified:
        return AvailabilityClass.STATIC_WITH_VERIFIED_PROVENANCE
    if not publication_evidence or available_at_issue is None:
        return AvailabilityClass.AVAILABILITY_UNKNOWN
    if available_at_issue:
        return AvailabilityClass.STRICT_AS_OF_VERIFIED
    return AvailabilityClass.RETROSPECTIVE_ONLY


def validate_timestamp_order(frame: pd.DataFrame) -> pd.Series:
    """Return a row mask where acquisition/publication/ingestion order is valid."""

    required = ["observation_timestamp", "publication_timestamp", "ingestion_timestamp"]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Missing timestamp columns: {missing}")
    converted = frame[required].apply(pd.to_datetime, utc=True, errors="coerce")
    return (
        converted.notna().all(axis=1)
        & (converted["observation_timestamp"] <= converted["publication_timestamp"])
        & (converted["publication_timestamp"] <= converted["ingestion_timestamp"])
    )


def build_forecast_pairs(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    feature_columns: Iterable[str],
) -> pd.DataFrame:
    """Build t -> t+1 pairs using only features available by forecast_issue_time.

    Unknown publication time is an abstention, never silently treated as eligible.
    """

    feature_columns = list(feature_columns)
    feature_required = {
        "cell_id",
        "feature_month",
        "forecast_issue_time",
        "feature_available_time",
        *feature_columns,
    }
    target_required = {"cell_id", "target_month", "target_lst_c"}
    if missing := feature_required.difference(features.columns):
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    if missing := target_required.difference(targets.columns):
        raise ValueError(f"Missing target columns: {sorted(missing)}")

    left = features.copy()
    right = targets.copy()
    left["feature_month"] = pd.to_datetime(left["feature_month"]).dt.to_period("M")
    right["target_month"] = pd.to_datetime(right["target_month"]).dt.to_period("M")
    left["expected_target_month"] = left["feature_month"] + 1
    left["forecast_issue_time"] = pd.to_datetime(
        left["forecast_issue_time"], utc=True, errors="coerce", format="mixed"
    )
    left["feature_available_time"] = pd.to_datetime(
        left["feature_available_time"], utc=True, errors="coerce", format="mixed"
    )
    left["strict_asof_eligible"] = (
        left["forecast_issue_time"].notna()
        & left["feature_available_time"].notna()
        & (left["feature_available_time"] <= left["forecast_issue_time"])
    )
    eligible = left[left["strict_asof_eligible"]].copy()
    merged = eligible.merge(
        right,
        left_on=["cell_id", "expected_target_month"],
        right_on=["cell_id", "target_month"],
        how="inner",
        validate="one_to_one",
    )
    return merged[
        [
            "cell_id",
            "feature_month",
            "target_month",
            "forecast_issue_time",
            "feature_available_time",
            *feature_columns,
            "target_lst_c",
        ]
    ].reset_index(drop=True)
