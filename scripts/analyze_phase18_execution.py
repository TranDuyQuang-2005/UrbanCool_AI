"""Analyze real Phase 18 controlled-execution outputs without touching sources."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_execution"
PREP = ROOT / "reports" / "phase18_preparation"
RAW = OUT / "raw_tasks"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
PILOT_CELLS = ROOT / "data" / "pilot" / "phase17_data_recovery" / "pilot_cells_500.csv"
PERIODS = [(2025, 1), (2025, 4), (2025, 7), (2025, 10)]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean(item):
    if isinstance(item, dict):
        return {str(k): clean(v) for k, v in item.items()}
    if isinstance(item, (list, tuple)):
        return [clean(v) for v in item]
    if isinstance(item, np.integer):
        return int(item)
    if isinstance(item, np.floating):
        item = float(item)
    if isinstance(item, float) and not math.isfinite(item):
        return None
    if isinstance(item, np.bool_):
        return bool(item)
    return item


def write_json(path: Path, payload):
    path.write_text(json.dumps(clean(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def observed_analysis():
    files = [RAW / f"P18_OBS_QA5_{year:04d}{month:02d}.parquet" for year, month in PERIODS]
    if not all(x.exists() for x in files):
        raise RuntimeError("Observed canary outputs are incomplete")
    observed = pd.concat([pd.read_parquet(x) for x in files], ignore_index=True)
    observed["cell_id"] = observed.cell_id.astype(str)
    key = ["cell_id", "year", "month"]
    if len(observed) != 2000 or observed.duplicated(key).any():
        raise RuntimeError("Observed canary key/cardinality failure")

    numeric = [
        "observed_lst_qa5_c", "previous_reducer_mean_c", "valid_pixel_area_m2",
        "scene_covered_area_m2", "rasterized_support_area_m2", "valid_fraction_analysis_geometry",
        "scene_coverage_fraction_analysis_geometry", "raster_support_fraction_analysis_geometry",
        "valid_observation_count_area_mean", "analysis_geometry_area_m2",
    ]
    for col in numeric:
        observed[col] = pd.to_numeric(observed[col], errors="coerce")
    observed["qa5_accepted"] = observed.observed_lst_qa5_c.notna()
    observed["missingness_reason"] = np.select(
        [
            observed.qa5_accepted,
            pd.to_numeric(observed.scene_count_l2sp, errors="coerce").fillna(0).eq(0),
            observed.scene_covered_area_m2.fillna(0).le(0),
            observed.valid_pixel_area_m2.fillna(0).le(0),
        ],
        ["ACCEPTED_QA5", "NO_L2SP_SCENE", "NO_SCENE_COVERAGE", "NO_QA5_VALID_PIXEL"],
        default="MISSING_OTHER",
    )
    observed["explicit_minus_previous_mean_c"] = observed.observed_lst_qa5_c - observed.previous_reducer_mean_c

    pilot = pd.read_csv(PILOT_CELLS, dtype={"cell_id": str})[
        ["cell_id", "surface_proxy", "quality_band", "availability_band", "missing_months"]
    ]
    observed = observed.merge(pilot, on="cell_id", how="left", validate="many_to_one")
    master_cols = ["cell_id", "year", "month", "lst_median_c", "lst_missing", "lst_obs_count"]
    master = pd.read_parquet(MASTER, columns=master_cols)
    master["cell_id"] = master.cell_id.astype(str)
    all_support = master.groupby("cell_id").lst_median_c.count().rename("historical_observed_months").reset_index()
    current = master[
        master.cell_id.isin(set(observed.cell_id))
        & master.year.eq(2025)
        & master.month.isin([1, 4, 7, 10])
    ].copy()
    observed = observed.merge(current, on=key, how="left", validate="one_to_one", indicator=True)
    if not observed._merge.eq("both").all():
        raise RuntimeError("Master comparison contains unmatched keys")
    observed = observed.drop(columns="_merge").merge(all_support, on="cell_id", how="left", validate="many_to_one")
    observed["historical_support_band"] = pd.cut(
        observed.historical_observed_months,
        bins=[-1, 0, 12, 24, 36, 48],
        labels=["ZERO", "LOW_1_12", "MEDIUM_13_24", "HIGH_25_36", "VERY_HIGH_37_48"],
    ).astype(str)
    master_observed = observed.lst_median_c.notna()
    observed["target_transition"] = np.select(
        [
            master_observed & observed.qa5_accepted,
            master_observed & ~observed.qa5_accepted,
            ~master_observed & observed.qa5_accepted,
            ~master_observed & ~observed.qa5_accepted,
        ],
        ["OBSERVED_TO_ACCEPTED", "OBSERVED_TO_REJECTED", "MISSING_TO_RECOVERED", "MISSING_TO_STILL_MISSING"],
        default="UNMATCHED_ERROR",
    )
    observed.drop(columns=["geometry"], errors="ignore").to_parquet(OUT / "observed_canary_monthly.parquet", index=False)

    rows = []

    def add_dimension(name, column=None):
        groups = [("ALL", observed)] if column is None else observed.groupby(column, dropna=False)
        for value, frame in groups:
            accepted = frame.qa5_accepted
            rows.append({
                "dimension": name,
                "group": str(value),
                "rows": len(frame),
                "unique_cells": frame.cell_id.nunique(),
                "accepted_rows": int(accepted.sum()),
                "missing_rows": int((~accepted).sum()),
                "qa5_coverage": float(accepted.mean()),
                "median_valid_fraction": float(frame.valid_fraction_analysis_geometry.median()),
                "median_observation_count_area_mean": float(frame.valid_observation_count_area_mean.median()),
                "median_lst_c": float(frame.observed_lst_qa5_c.median()),
            })

    add_dimension("OVERALL")
    for name, col in [
        ("MONTH", "month"), ("FORMER_REGION", "former_region"), ("SPATIAL_BLOCK", "spatial_block_id"),
        ("BOUNDARY", "is_boundary_cell"), ("SURFACE_PROXY", "surface_proxy"),
        ("HISTORICAL_SUPPORT", "historical_support_band"), ("MISSING_REASON", "missingness_reason"),
    ]:
        add_dimension(name, col)
    coverage = pd.DataFrame(rows)
    coverage.to_csv(OUT / "observed_canary_coverage.csv", index=False)

    transition = (
        observed.groupby("target_transition", dropna=False)
        .agg(rows=("cell_id", "size"), unique_cells=("cell_id", "nunique"))
        .reset_index()
    )
    transition["fraction"] = transition.rows / len(observed)
    transition.to_csv(OUT / "observed_canary_target_transition_matrix.csv", index=False)

    registry = load_json(OUT / "phase18_task_registry.json")
    tasks = [x for x in registry["tasks"] if x["source"] == "OBSERVED_MONTHLY"]
    usage = {
        "status": "MEASURED_COMPLETE",
        "logical_tasks": len(tasks),
        "qc_completed": sum(x["status"] == "QC_COMPLETED" for x in tasks),
        "task_ids": [x["task_id"] for x in tasks],
        "attempts": sum(int(x["attempts"]) for x in tasks),
        "batch_eecu_usage_seconds_reported": sum(float(x.get("batch_eecu_usage_seconds") or 0) for x in tasks),
        "duration_ms_sum_nonparallel": sum(int(x.get("duration_ms") or 0) for x in tasks),
        "download_bytes": sum(int(x.get("download_bytes") or 0) for x in tasks),
        "parquet_bytes": sum(int(x.get("parquet_bytes") or 0) for x in tasks),
        "rows": sum(int(x.get("row_count") or 0) for x in tasks),
        "peak_local_rss": "NOT_INSTRUMENTED_BY_RUNNER",
        "gpu_usage": 0,
        "per_task": [{k: x.get(k) for k in ["task_key", "task_id", "attempts", "duration_ms", "batch_eecu_usage_seconds", "download_bytes", "row_count"]} for x in tasks],
    }
    write_json(OUT / "observed_canary_resource_usage.json", usage)

    original_manifest = load_json(PREP / "observed_lst_tranche_manifest.json")
    first_chunk = [str(x["cell_id"]) for x in original_manifest["representative_tranche"]["records"][:500]]
    canary_ids = [str(x["cell_id"]) for x in original_manifest["canary"]["records"]]
    exact_reuse = (
        set(first_chunk) == set(canary_ids)
        and observed.analysis_geometry_hash.nunique() == 500
        and observed.qa_profile.eq("qa_5").all()
        and observed.aggregation.eq("PIXEL_TEMPORAL_MEDIAN_THEN_EXPLICIT_PIXEL_AREA_WEIGHTED_SPATIAL_MEAN").all()
    )
    updated_manifest = load_json(OUT / "updated_observed_lst_tranche_manifest.json")
    updated_manifest["canary_execution"] = {
        "status": "COMPLETED_QC_PASS",
        "task_keys": [x["task_key"] for x in tasks],
        "cell_month_rows": len(observed),
        "reuse_exact_chunk_0_four_periods": bool(exact_reuse),
        "gross_planned_tasks": 48,
        "completed_reusable_tasks": 4 if exact_reuse else 0,
        "remaining_tasks_if_separately_approved": 44 if exact_reuse else 48,
        "not_submitted": True,
    }
    write_json(OUT / "updated_observed_lst_tranche_manifest.json", updated_manifest)

    max_delta = float(observed.explicit_minus_previous_mean_c.abs().max())
    technical_pass = (
        len(observed) == 2000
        and observed.cell_id.nunique() == 500
        and usage["qc_completed"] == 4
        and not observed.target_transition.eq("UNMATCHED_ERROR").any()
        and max_delta < 0.05
    )
    readiness = {
        "status": "OBSERVED_TRANCHE_READY_FOR_APPROVAL" if technical_pass else "OBSERVED_CANARY_DATA_LIMITATION",
        "technical_pass": technical_pass,
        "scientific_representativeness": "LIMITED_CANARY_DOES_NOT_PROVE_ALL_27962_CELLS",
        "rows": len(observed),
        "accepted_rows": int(observed.qa5_accepted.sum()),
        "coverage": float(observed.qa5_accepted.mean()),
        "temperature_c": observed.observed_lst_qa5_c.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_dict(),
        "valid_fraction": observed.valid_fraction_analysis_geometry.describe(percentiles=[0.05, 0.5, 0.95]).to_dict(),
        "raster_support_disclosure": {
            "rows_valid_fraction_above_one": int(observed.valid_fraction_analysis_geometry.gt(1.000001).sum()),
            "maximum_valid_fraction": float(observed.valid_fraction_analysis_geometry.max()),
            "interpretation": "Full raster pixelArea is counted for center-in-geometry pixels; rasterized support may exceed vector area for boundary geometries. Values are retained and not clamped.",
        },
        "transition_counts": transition.set_index("target_transition").rows.to_dict(),
        "explicit_area_weighted_vs_previous_reducer_max_abs_delta_c": max_delta,
        "exact_reuse_verified": bool(exact_reuse),
        "remaining_tranche_tasks_if_approved": 44 if exact_reuse else 48,
        "blockers": [
            "Canary is not full-city representativeness proof.",
            "Dynamic World proxies are sampling metadata, not verified land-cover truth.",
            "Full 2,000-cell tranche still requires separate approval.",
            "Rasterized support exceeds vector area in some boundary rows and must remain explicitly disclosed.",
        ],
    }
    write_json(OUT / "observed_canary_readiness.json", readiness)

    mean_task_eecu = usage["batch_eecu_usage_seconds_reported"] / max(usage["logical_tasks"], 1)
    mean_download = usage["download_bytes"] / max(usage["logical_tasks"], 1)
    remaining_tasks = 44 if exact_reuse else 48
    updated_resource = {
        "status": "UPDATED_FROM_REAL_CANARY_NOT_A_QUOTA_RESERVATION",
        "actual_canary": usage,
        "remaining_if_separately_approved": {
            "logical_tasks": remaining_tasks,
            "exact_canary_chunk_reuse_verified": bool(exact_reuse),
            "eecu_seconds_linear_central": mean_task_eecu * remaining_tasks,
            "eecu_seconds_high_safety_5x": mean_task_eecu * remaining_tasks * 5,
            "download_bytes_linear_central": int(mean_download * remaining_tasks),
            "download_bytes_high_safety_3x": int(mean_download * remaining_tasks * 3),
        },
        "warning": "Linear estimates do not inspect future graph density and are not guaranteed limits.",
        "submitted_remaining_tasks": 0,
    }
    write_json(OUT / "updated_observed_lst_resource_estimate.json", updated_resource)
    return readiness


def main():
    readiness = observed_analysis()
    print(json.dumps(clean(readiness), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
