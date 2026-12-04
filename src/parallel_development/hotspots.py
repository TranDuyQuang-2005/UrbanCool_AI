"""Observed-only hotspot computation with explicit support semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AnnualHotspotProtocol:
    quantile: float = 0.90
    minimum_eligible_months: int = 8
    minimum_dry_months: int = 2
    minimum_wet_months: int = 2
    frequency_threshold: float = 0.50
    dry_months: tuple[int, ...] = (12, 1, 2, 3, 4)
    wet_months: tuple[int, ...] = (5, 6, 7, 8, 9, 10, 11)


def monthly_relative_hotspot(
    frame: pd.DataFrame,
    *,
    value_column: str = "observed_lst_c",
    eligible_column: str = "eligible_observed_support",
    quantile: float = 0.90,
) -> pd.DataFrame:
    """Rank eligible observed LST by year-month; missing stays unclassified."""

    required = {"cell_id", "year", "month", value_column, eligible_column}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not 0 < quantile < 1:
        raise ValueError("quantile must lie in (0, 1)")
    result = frame.copy()
    valid = result[eligible_column].fillna(False) & result[value_column].notna()
    result["relative_hotspot"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result["monthly_threshold_c"] = np.nan
    for _, indexes in result[valid].groupby(["year", "month"], sort=True).groups.items():
        threshold = float(result.loc[indexes, value_column].quantile(quantile, interpolation="linear"))
        result.loc[indexes, "monthly_threshold_c"] = threshold
        result.loc[indexes, "relative_hotspot"] = result.loc[indexes, value_column] >= threshold
    return result


def annual_persistence(
    monthly: pd.DataFrame,
    *,
    protocol: AnnualHotspotProtocol = AnnualHotspotProtocol(),
) -> pd.DataFrame:
    required = {"cell_id", "year", "month", "relative_hotspot"}
    if missing := required.difference(monthly.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    records: list[dict[str, object]] = []
    for (cell_id, year), group in monthly.groupby(["cell_id", "year"], sort=True):
        eligible = group[group["relative_hotspot"].notna()]
        eligible_months = int(len(eligible))
        dry_count = int(eligible["month"].isin(protocol.dry_months).sum())
        wet_count = int(eligible["month"].isin(protocol.wet_months).sum())
        estimable = (
            eligible_months >= protocol.minimum_eligible_months
            and dry_count >= protocol.minimum_dry_months
            and wet_count >= protocol.minimum_wet_months
        )
        hotspot_months = int(eligible["relative_hotspot"].astype("boolean").fillna(False).sum())
        frequency = hotspot_months / eligible_months if eligible_months else np.nan
        records.append(
            {
                "cell_id": cell_id,
                "year": int(year),
                "eligible_months": eligible_months,
                "dry_eligible_months": dry_count,
                "wet_eligible_months": wet_count,
                "hotspot_months": hotspot_months,
                "hotspot_frequency": frequency,
                "annual_status": (
                    "PERSISTENT_HOTSPOT"
                    if estimable and frequency >= protocol.frequency_threshold
                    else "NOT_PERSISTENT"
                    if estimable
                    else "NOT_ESTIMABLE"
                ),
            }
        )
    return pd.DataFrame.from_records(records)


def multiyear_classification(
    annual: pd.DataFrame,
    *,
    minimum_eligible_years: int = 3,
    persistent_year_fraction: float = 0.5,
) -> pd.DataFrame:
    """Candidate research classification; thresholds are not production-approved."""

    required = {"cell_id", "year", "annual_status", "hotspot_frequency"}
    if missing := required.difference(annual.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    rows: list[dict[str, object]] = []
    for cell_id, group in annual.groupby("cell_id", sort=True):
        eligible = group[group["annual_status"] != "NOT_ESTIMABLE"].sort_values("year")
        if len(eligible) < minimum_eligible_years:
            status = "INSUFFICIENT_SUPPORT"
        else:
            flags = eligible["annual_status"].eq("PERSISTENT_HOTSPOT")
            fraction = float(flags.mean())
            frequencies = eligible["hotspot_frequency"].to_numpy(dtype=float)
            slope = float(np.polyfit(np.arange(len(frequencies)), frequencies, 1)[0]) if len(frequencies) > 1 else 0.0
            if fraction >= persistent_year_fraction:
                status = "MULTIYEAR_PERSISTENT"
            elif flags.any() and slope > 0.10:
                status = "EMERGING"
            elif flags.any() and slope < -0.10:
                status = "DECLINING"
            elif flags.any():
                status = "INTERMITTENT"
            else:
                status = "NOT_PERSISTENT"
        rows.append({"cell_id": cell_id, "eligible_years": int(len(eligible)), "multiyear_status": status})
    return pd.DataFrame(rows)
