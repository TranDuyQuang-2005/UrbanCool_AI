"""Deterministic local helpers for the Phase-17 targeted QA recovery.

The functions in this module do not call Earth Engine and do not mutate the
Phase-14 master.  They are deliberately reusable by the recovery report
builder, the independent validator, and regression tests.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


LOGICAL_KEY = ["cell_id", "year", "month"]


@dataclass(frozen=True)
class FallbackLevel:
    name: str
    columns: tuple[str, ...]


FALLBACK_HIERARCHY = (
    FallbackLevel("L0_EXACT_STRATA", ("year", "month", "former_region", "_valid_bin", "_obs_bin", "_boundary_bin", "_temp_bin")),
    FallbackLevel("L1_DROP_BOUNDARY", ("year", "month", "former_region", "_valid_bin", "_obs_bin", "_temp_bin")),
    FallbackLevel("L2_DROP_OBS", ("year", "month", "former_region", "_valid_bin", "_temp_bin")),
    FallbackLevel("L3_REGION_TEMP", ("year", "month", "former_region", "_temp_bin")),
    FallbackLevel("L4_REGION", ("year", "month", "former_region")),
    FallbackLevel("L5_PERIOD_TEMP", ("year", "month", "_temp_bin")),
    FallbackLevel("L6_PERIOD", ("year", "month")),
)


def logical_key_series(frame: pd.DataFrame) -> pd.Series:
    """Return a stable string representation of a cell-month logical key."""
    return (
        frame["cell_id"].astype(str)
        + "|"
        + frame["year"].astype(int).astype(str)
        + "|"
        + frame["month"].astype(int).astype(str).str.zfill(2)
    )


def logical_key_audit(frame: pd.DataFrame) -> dict:
    """Report row and unique-key counts without silently deduplicating."""
    duplicated = frame.duplicated(LOGICAL_KEY, keep=False)
    counts = frame.groupby(LOGICAL_KEY, dropna=False).size().sort_values(ascending=False)
    return {
        "row_count": int(len(frame)),
        "unique_key_count": int(frame[LOGICAL_KEY].drop_duplicates().shape[0]),
        "duplicate_row_count": int(duplicated.sum()),
        "duplicate_key_count": int((counts > 1).sum()),
        "max_multiplicity": int(counts.max()) if len(counts) else 0,
        "is_unique": bool(not duplicated.any()),
    }


def _rank_bin(values: pd.Series, bins: int) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    rank = numeric.rank(method="average", pct=True).fillna(0.5)
    return np.minimum((rank * bins).astype(int), bins - 1).astype("int8")


def _period_bins(candidates: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for _, group in candidates.groupby(["year", "month"], sort=True, dropna=False):
        part = group.copy()
        part["_temp_pct"] = pd.to_numeric(part["lst_median_c"], errors="coerce").rank(method="average", pct=True)
        part["_temp_bin"] = _rank_bin(part["lst_median_c"], 5)
        part["_valid_area_proxy"] = (
            pd.to_numeric(part["lst_valid_pixel"], errors="coerce").fillna(0)
            * pd.to_numeric(part["boundary_intersection_ratio"], errors="coerce").fillna(0)
        )
        part["_valid_bin"] = _rank_bin(part["_valid_area_proxy"], 4)
        part["_obs_bin"] = _rank_bin(part["lst_obs_count"], 4)
        ratio = pd.to_numeric(part["boundary_intersection_ratio"], errors="coerce").fillna(0)
        part["_boundary_bin"] = pd.cut(
            ratio, [-np.inf, 0.5, 0.95, np.inf], labels=False, include_lowest=True
        ).astype("int8")
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _anchor_quantile_bin(value: float, reference: pd.Series, bins: int) -> int:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) == 0 or not np.isfinite(value):
        return bins // 2
    return int(min(np.searchsorted(np.quantile(ref, np.arange(1, bins) / bins), value, side="right"), bins - 1))


def _stable_hash(seed: int, *values: object) -> str:
    payload = "|".join([str(seed), *(str(value) for value in values)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def select_unique_controls(
    source: pd.DataFrame,
    outliers: pd.DataFrame,
    *,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    """Select one unique normal-range control for each unique outlier.

    Matching is without replacement.  Candidate quality is not defined by any
    unvalidated QA threshold: valid-area and observation fields are used only
    as empirical strata.  Temperature quintiles are deliberately distributed
    across the normal range instead of collapsing around a global median.
    """
    required = set(LOGICAL_KEY + [
        "former_region", "lst_median_c", "lst_valid_pixel", "lst_obs_count",
        "boundary_intersection_ratio", "grid_col", "grid_row",
    ])
    missing_source = sorted(required - set(source.columns))
    missing_outlier = sorted(required - set(outliers.columns))
    if missing_source or missing_outlier:
        raise ValueError(f"Missing matching columns: source={missing_source}, outliers={missing_outlier}")
    if outliers.duplicated(LOGICAL_KEY).any():
        raise ValueError("Outlier cohort must contain unique cell-month logical keys")

    outlier_keys = set(logical_key_series(outliers))
    normal = source[
        pd.to_numeric(source["lst_median_c"], errors="coerce").between(-20, 70, inclusive="both")
    ].copy()
    normal = normal[~logical_key_series(normal).isin(outlier_keys)]
    normal = normal.drop_duplicates(LOGICAL_KEY, keep="first")
    normal = _period_bins(normal)
    normal["_key"] = logical_key_series(normal)

    anchors = outliers.copy().reset_index(drop=True)
    anchors["_valid_area_proxy"] = (
        pd.to_numeric(anchors["lst_valid_pixel"], errors="coerce").fillna(0)
        * pd.to_numeric(anchors["boundary_intersection_ratio"], errors="coerce").fillna(0)
    )
    anchors["_anchor_key"] = logical_key_series(anchors)
    anchors["_stable_order"] = [
        _stable_hash(seed, row.cell_id, row.year, row.month)
        for row in anchors.itertuples(index=False)
    ]
    anchors["_candidate_count"] = anchors.apply(
        lambda row: int(((normal.year == row.year) & (normal.month == row.month) &
                         (normal.former_region == row.former_region)).sum()), axis=1
    )
    anchors = anchors.sort_values(["_candidate_count", "year", "month", "former_region", "_stable_order"])

    # Balance desired temperature quintiles inside each period/region group.
    anchors["_temp_bin"] = -1
    for _, indexes in anchors.groupby(["year", "month", "former_region"], sort=True).groups.items():
        ordered = sorted(indexes, key=lambda idx: anchors.at[idx, "_stable_order"])
        for position, idx in enumerate(ordered):
            anchors.at[idx, "_temp_bin"] = position % 5

    for idx, row in anchors.iterrows():
        period = normal[(normal.year == row.year) & (normal.month == row.month)]
        anchors.at[idx, "_valid_bin"] = _anchor_quantile_bin(float(row["_valid_area_proxy"]), period._valid_area_proxy, 4)
        anchors.at[idx, "_obs_bin"] = _anchor_quantile_bin(float(row.lst_obs_count), period.lst_obs_count, 4)
        ratio = float(row.boundary_intersection_ratio)
        anchors.at[idx, "_boundary_bin"] = 0 if ratio <= 0.5 else (1 if ratio <= 0.95 else 2)
    anchors[["_temp_bin", "_valid_bin", "_obs_bin", "_boundary_bin"]] = anchors[
        ["_temp_bin", "_valid_bin", "_obs_bin", "_boundary_bin"]
    ].astype("int8")

    selected_keys: set[str] = set()
    selected: list[pd.Series] = []
    fallback_counts = {level.name: 0 for level in FALLBACK_HIERARCHY}
    for _, anchor in anchors.iterrows():
        available = normal[~normal._key.isin(selected_keys)]
        pool = pd.DataFrame()
        used_level: FallbackLevel | None = None
        for level in FALLBACK_HIERARCHY:
            mask = pd.Series(True, index=available.index)
            for column in level.columns:
                mask &= available[column].eq(anchor[column])
            pool = available[mask]
            if not pool.empty:
                used_level = level
                break
        if used_level is None:
            raise RuntimeError(f"Insufficient unique controls for {anchor['_anchor_key']}")

        valid_scale = max(float(pool.lst_valid_pixel.std(ddof=0)), 0.05)
        obs_scale = max(float(pool.lst_obs_count.std(ddof=0)), 1.0)
        x_scale = max(float(pool.grid_col.std(ddof=0)), 1.0)
        y_scale = max(float(pool.grid_row.std(ddof=0)), 1.0)
        desired_temp_pct = (int(anchor["_temp_bin"]) + 0.5) / 5
        scored = pool.assign(
            _score=(pd.to_numeric(pool.lst_valid_pixel, errors="coerce").fillna(0) - float(anchor["lst_valid_pixel"])).abs() / valid_scale
            + (pd.to_numeric(pool.lst_obs_count, errors="coerce").fillna(0) - float(anchor["lst_obs_count"])).abs() / obs_scale
            + (pd.to_numeric(pool.boundary_intersection_ratio, errors="coerce").fillna(0) - float(anchor["boundary_intersection_ratio"])).abs()
            + (pool._temp_pct.fillna(0.5) - desired_temp_pct).abs()
            + 0.05 * (pool.grid_col.astype(float) - float(anchor["grid_col"])).abs() / x_scale
            + 0.05 * (pool.grid_row.astype(float) - float(anchor["grid_row"])).abs() / y_scale,
            _tie=pool._key.map(lambda key: _stable_hash(seed, anchor["_anchor_key"], key)),
        ).sort_values(["_score", "_tie"])
        pick = scored.iloc[0].copy()
        selected_keys.add(str(pick._key))
        fallback_counts[used_level.name] += 1
        pick["matched_outlier_key"] = anchor["_anchor_key"]
        pick["matched_outlier_cell_id"] = anchor["cell_id"]
        pick["selection_fallback_level"] = used_level.name
        pick["selection_score"] = float(pick._score)
        pick["desired_temperature_quintile"] = int(anchor["_temp_bin"]) + 1
        selected.append(pick)

    result = pd.DataFrame(selected).drop(columns=["_score", "_tie"], errors="ignore")
    result = result.sort_values(["year", "month", "former_region", "cell_id"]).reset_index(drop=True)
    result_audit = logical_key_audit(result)
    if len(result) != len(outliers) or not result_audit["is_unique"]:
        raise RuntimeError(f"Corrected control selection invariant failed: {result_audit}")
    overlap = set(logical_key_series(result)) & outlier_keys
    if overlap:
        raise RuntimeError(f"Control/outlier overlap detected: {sorted(overlap)[:5]}")

    report = {
        **result_audit,
        "target_count": int(len(outliers)),
        "outlier_unique_key_count": int(outliers[LOGICAL_KEY].drop_duplicates().shape[0]),
        "control_outlier_overlap_count": 0,
        "seed": int(seed),
        "sampling": "WITHOUT_REPLACEMENT",
        "normal_range_filter_c": [-20, 70],
        "quality_claim": "NONE_CONTROLS_ARE_NOT_GROUND_TRUTH",
        "strata": ["year", "month", "former_region", "lst_valid_pixel_x_boundary_ratio_empirical_quartile", "lst_obs_count_empirical_quartile", "boundary_intersection_band", "lst_median_c_empirical_quintile"],
        "fallback_hierarchy": [{"name": level.name, "columns": list(level.columns)} for level in FALLBACK_HIERARCHY],
        "fallback_usage": fallback_counts,
        "temperature_quintile_counts": {
            str(int(key) + 1): int(value) for key, value in result._temp_bin.value_counts().sort_index().items()
        },
    }
    return result, report


def weighted_area_fractions(
    pixel_areas_m2: Iterable[float],
    scene_covered: Iterable[bool],
    valid_observation: Iterable[bool],
    *,
    analysis_geometry_area_m2: float,
) -> dict:
    """Reference implementation for explicit area denominators.

    ``pixel_areas_m2`` must already contain exact overlap areas between each
    raster pixel and the analysis geometry, so boundary pixels are weighted.
    """
    areas = np.asarray(list(pixel_areas_m2), dtype=float)
    covered = np.asarray(list(scene_covered), dtype=bool)
    valid = np.asarray(list(valid_observation), dtype=bool)
    if not (len(areas) == len(covered) == len(valid)):
        raise ValueError("Area and mask vectors must have equal length")
    if analysis_geometry_area_m2 < 0 or np.any(areas < 0):
        raise ValueError("Areas must be non-negative")
    valid &= covered
    covered_area = float(areas[covered].sum())
    valid_area = float(areas[valid].sum())
    analysis_fraction = valid_area / analysis_geometry_area_m2 if analysis_geometry_area_m2 > 0 else None
    covered_fraction = valid_area / covered_area if covered_area > 0 else None
    return {
        "analysis_geometry_area_m2": float(analysis_geometry_area_m2),
        "scene_covered_area_m2": covered_area,
        "valid_observation_area_m2": valid_area,
        "valid_fraction_of_analysis_geometry": analysis_fraction,
        "valid_fraction_of_scene_covered_area": covered_fraction,
    }
