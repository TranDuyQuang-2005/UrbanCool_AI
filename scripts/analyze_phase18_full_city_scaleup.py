"""Finalize the authorized Feb/Sep 2025 full-city observed-LST scale-up."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_scaleup"
RAW = OUT / "raw_tasks"
MANIFEST = OUT / "full_city_two_period_execution_manifest.json"
REGISTRY = OUT / "full_city_two_period_task_registry.json"
REUSE = ROOT / "reports" / "phase18_continuation" / "observed_tranche_monthly.parquet"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
GRID = ROOT / "data" / "spatial" / "hcm_2025_grid_500m.parquet"
FIG = OUT / "figures"
EXPECTED = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def maps(frame: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    grid = gpd.read_parquet(GRID).to_crs(32648)
    grid["cell_id"] = grid.cell_id.astype(str)
    for month in [2, 9]:
        values = frame[frame.month.eq(month)][["cell_id", "observed_lst_qa5_c", "relative_hotspot", "observed_status"]]
        geo = grid.merge(values, on="cell_id", how="left", validate="one_to_one")
        ax = geo.plot(column="observed_lst_qa5_c", cmap="inferno", legend=True, figsize=(9, 9), missing_kwds={"color": "lightgrey"})
        ax.set_axis_off(); ax.set_title(f"Observed qa_5 LST — 2025-{month:02d} (missing grey)")
        plt.tight_layout(); plt.savefig(FIG / f"observed_lst_2025{month:02d}_full_city.png", dpi=180); plt.close()
        colors = geo.relative_hotspot.map({True: 1.0, False: 0.0})
        ax = geo.assign(hotspot_value=colors).plot(column="hotspot_value", cmap="coolwarm", vmin=0, vmax=1, legend=True, figsize=(9, 9), missing_kwds={"color": "lightgrey"})
        ax.set_axis_off(); ax.set_title(f"Observed relative top-10% hotspot — 2025-{month:02d}")
        plt.tight_layout(); plt.savefig(FIG / f"observed_relative_hotspot_2025{month:02d}_full_city.png", dpi=180); plt.close()
        ax = geo.assign(observed_missing=geo.observed_status.ne("OBSERVED").astype(float)).plot(
            column="observed_missing", cmap="Greys", vmin=0, vmax=1, legend=True,
            figsize=(9, 9), missing_kwds={"color": "lightgrey"})
        ax.set_axis_off(); ax.set_title(f"Observed qa_5 missingness — 2025-{month:02d}")
        plt.tight_layout(); plt.savefig(FIG / f"observed_missingness_2025{month:02d}_full_city.png", dpi=180); plt.close()


def missing_components(frame: pd.DataFrame) -> pd.DataFrame:
    """Measure 4-neighbour clusters of genuinely missing cell-month slots."""
    rows = []
    for month in [2, 9]:
        missing = frame[(frame.month == month) & ~frame.accepted_qa5][["cell_id"]].copy()
        coords = {
            tuple(map(int, cell_id.split("_"))): cell_id
            for cell_id in missing.cell_id.astype(str)
        }
        unseen = set(coords)
        component_sizes = []
        while unseen:
            seed = unseen.pop()
            stack = [seed]
            size = 0
            while stack:
                col, row = stack.pop()
                size += 1
                for neighbour in ((col - 1, row), (col + 1, row), (col, row - 1), (col, row + 1)):
                    if neighbour in unseen:
                        unseen.remove(neighbour)
                        stack.append(neighbour)
            component_sizes.append(size)
        component_sizes.sort(reverse=True)
        for rank, size in enumerate(component_sizes, start=1):
            rows.append({
                "month": month,
                "component_rank": rank,
                "missing_cell_count": size,
                "share_of_month_missing": size / len(missing) if len(missing) else 0.0,
            })
    return pd.DataFrame(rows)


def main() -> None:
    if sha256(MASTER) != EXPECTED:
        raise RuntimeError("Master checksum changed")
    manifest, registry = load(MANIFEST), load(REGISTRY)
    tasks = registry["tasks"]
    if len(tasks) != 104 or any(x["status"] != "QC_COMPLETED" for x in tasks):
        raise RuntimeError("All 104 scale-up tasks must be QC-completed before finalization")
    parts = []
    for task in tasks:
        path = ROOT / task["download_path"]
        part = pd.read_parquet(path)
        part["cell_id"] = part.cell_id.astype(str)
        part["scaleup_row_source"] = "NEW_FULL_CITY_EXPORT"
        part["scaleup_task_key"] = task["task_key"]
        parts.append(part)
    new = pd.concat(parts, ignore_index=True, sort=False)
    reuse = pd.read_parquet(REUSE)
    reuse = reuse[(reuse.year == 2025) & reuse.month.isin([2, 9])].copy()
    reuse["cell_id"] = reuse.cell_id.astype(str)
    reuse["scaleup_row_source"] = "EXACT_2000_CELL_REUSE"
    reuse["scaleup_task_key"] = pd.NA
    frame = pd.concat([new, reuse], ignore_index=True, sort=False)
    if len(frame) != 55924 or frame.duplicated(["cell_id", "year", "month"]).any() or frame.cell_id.nunique() != 27962:
        raise RuntimeError("Final 55,924-key full-city contract failed")
    if set(frame.month.unique()) != {2, 9} or set(frame.qa_profile.dropna().unique()) != {"qa_5"}:
        raise RuntimeError("Period/QA contract failed")

    frame["accepted_qa5"] = frame.observed_lst_qa5_c.notna()
    scene_count = pd.to_numeric(frame.scene_count_l2sp, errors="coerce").fillna(0)
    source_fraction = pd.to_numeric(frame.scene_coverage_fraction_analysis_geometry, errors="coerce").fillna(0)
    valid_area = pd.to_numeric(frame.valid_pixel_area_m2, errors="coerce").fillna(0)
    frame["missingness_reason"] = np.select(
        [frame.accepted_qa5, (scene_count <= 0) | (source_fraction <= 0), valid_area <= 0],
        ["ACCEPTED_QA5", "NO_L2SP_SOURCE_FOOTPRINT", "SOURCE_PRESENT_NO_QA5_VALID_PIXEL"],
        default="SOURCE_PRESENT_TARGET_REJECTED_OR_MISSING",
    )
    values = pd.to_numeric(frame.observed_lst_qa5_c, errors="coerce")
    valid_fraction = pd.to_numeric(frame.valid_fraction_analysis_geometry, errors="coerce")
    frame["temperature_quality_flag"] = np.select(
        [values.lt(-20) | values.gt(70), values.gt(60) & valid_fraction.lt(.02), values.gt(60)],
        ["OUTSIDE_PLAUSIBLE_RANGE_PRESERVED", "ABOVE_60C_LOW_SUPPORT_PRESERVED", "ABOVE_60C_PRESERVED"],
        default=np.where(values.notna(), "NO_EXTREME_FLAG", "MISSING"),
    )

    # The exact 2,000-cell reuse tranche was already reconciled to the master
    # during the continuation run.  Remove those prior enrichment/derived
    # columns before performing the single canonical full-city reconciliation;
    # otherwise pandas can create duplicate ``*_master`` column names.
    prior_master_or_derived = [
        "lst_missing", "former_region", "spatial_block_id", "is_boundary_cell",
        "worldcover_2021_mode", "dw_missing", "former_region_master",
        "spatial_block_id_master", "is_boundary_cell_master", "dw_water_prob",
        "dw_trees_prob", "dw_bare_prob", "_master_join",
        "original_target_missing",
    ]
    frame = frame.drop(columns=[c for c in prior_master_or_derived if c in frame.columns])
    master_cols = ["cell_id", "year", "month", "lst_missing", "former_region", "spatial_block_id", "is_boundary_cell", "worldcover_2021_mode", "dw_missing"]
    master = pd.read_parquet(MASTER, columns=master_cols)
    master["cell_id"] = master.cell_id.astype(str)
    frame = frame.merge(master, on=["cell_id", "year", "month"], how="left", validate="one_to_one", indicator="_master_join_scaleup")
    if not frame._master_join_scaleup.eq("both").all():
        raise RuntimeError("Master exact-key reconciliation failed")
    original_missing = frame.lst_missing.fillna(True).astype(bool)
    frame["target_transition"] = np.select(
        [~original_missing & frame.accepted_qa5, ~original_missing & ~frame.accepted_qa5, original_missing & frame.accepted_qa5],
        ["OBSERVED_TO_ACCEPTED", "OBSERVED_TO_REJECTED", "MISSING_TO_RECOVERED"],
        default="MISSING_TO_STILL_MISSING",
    )

    thresholds = {}
    frame["relative_hotspot"] = pd.Series(pd.NA, index=frame.index, dtype="boolean")
    frame["observed_rank_percentile"] = np.nan
    for month in [2, 9]:
        idx = frame.index[(frame.month == month) & frame.accepted_qa5]
        threshold = float(frame.loc[idx, "observed_lst_qa5_c"].quantile(.90)) if len(idx) else math.nan
        frame.loc[idx, "relative_hotspot"] = frame.loc[idx, "observed_lst_qa5_c"].ge(threshold).to_numpy()
        frame.loc[idx, "observed_rank_percentile"] = frame.loc[idx, "observed_lst_qa5_c"].rank(pct=True, method="max")
        thresholds[str(month)] = {"eligible": len(idx), "threshold_c": threshold, "ties_retained": int(frame.loc[idx, "relative_hotspot"].sum())}
    frame["observed_status"] = np.where(frame.accepted_qa5, "OBSERVED", "INSUFFICIENT_SUPPORT")
    frame.sort_values(["month", "cell_id"]).to_parquet(OUT / "full_city_two_period_observed_lst.parquet", index=False)
    hotspot_columns = ["cell_id", "year", "month", "observed_lst_qa5_c", "relative_hotspot", "observed_rank_percentile", "observed_status", "temperature_quality_flag"]
    frame[hotspot_columns].to_parquet(OUT / "full_city_observed_hotspot_monthly.parquet", index=False)

    dimensions = {
        "MONTH": ["month"], "FORMER_REGION": ["former_region"], "SPATIAL_BLOCK": ["spatial_block_id"],
        "BOUNDARY": ["is_boundary_cell"], "SURFACE_PROXY": ["worldcover_2021_mode"],
        "DYNAMIC_WORLD_PROXY_AVAILABILITY": ["dw_missing"], "HISTORICAL_MISSINGNESS": ["lst_missing"],
    }
    coverage = []
    for dimension, cols in dimensions.items():
        part = frame.groupby(cols, dropna=False).agg(slots=("cell_id", "size"), accepted=("accepted_qa5", "sum"), cells=("cell_id", "nunique")).reset_index()
        part["dimension"] = dimension
        part["group"] = part[cols].astype(str).agg("|".join, axis=1)
        part["coverage"] = part.accepted / part.slots
        coverage.append(part[["dimension", "group", "slots", "accepted", "cells", "coverage"]])
    pd.concat(coverage, ignore_index=True).to_csv(OUT / "full_city_two_period_coverage.csv", index=False)
    transitions = frame.groupby("target_transition").size().reindex(["OBSERVED_TO_ACCEPTED", "OBSERVED_TO_REJECTED", "MISSING_TO_RECOVERED", "MISSING_TO_STILL_MISSING"], fill_value=0).rename("cell_month_count").reset_index()
    transitions["share"] = transitions.cell_month_count / len(frame)
    transitions.to_csv(OUT / "full_city_two_period_transition_matrix.csv", index=False)
    missingness = frame.groupby(
        ["month", "former_region", "spatial_block_id", "is_boundary_cell", "missingness_reason"],
        dropna=False,
    ).agg(slots=("cell_id", "size"), cells=("cell_id", "nunique")).reset_index()
    missingness["share_within_month"] = missingness.slots / missingness.groupby("month").slots.transform("sum")
    missingness.to_csv(OUT / "full_city_missingness_audit.csv", index=False)
    missing_components(frame).to_csv(OUT / "full_city_missingness_cluster_audit.csv", index=False)

    tranche = reuse.copy()
    tranche["accepted_qa5"] = tranche.observed_lst_qa5_c.notna()
    comparison_rows = []
    for label, table in [("FULL_CITY", frame), ("EXISTING_2000_CELL_TRANCHE", tranche)]:
        for month in [2, 9]:
            subset = table[table.month.eq(month)]
            comparison_rows.append({
                "support": label,
                "month": month,
                "slots": len(subset),
                "accepted": int(subset.accepted_qa5.sum()),
                "missing": int((~subset.accepted_qa5).sum()),
                "coverage": float(subset.accepted_qa5.mean()),
            })
    pd.DataFrame(comparison_rows).to_csv(OUT / "full_city_vs_2000_tranche_coverage.csv", index=False)

    eecu = [float(x.get("batch_eecu_usage_seconds") or 0) for x in tasks]
    per_month_resource = {}
    for month in [2, 9]:
        month_values = [float(x.get("batch_eecu_usage_seconds") or 0) for x in tasks if int(x["month"]) == month]
        per_month_resource[str(month)] = {
            "task_count": len(month_values),
            "sum_eecu_s": sum(month_values),
            "min_eecu_s": min(month_values),
            "median_eecu_s": float(np.median(month_values)),
            "p95_eecu_s": float(np.quantile(month_values, .95)),
            "max_eecu_s": max(month_values),
        }
    resource = {
        "status": "MEASURED_FROM_104_QC_COMPLETED_TASKS", "task_count": 104,
        "batch_eecu_usage_seconds": sum(eecu), "per_task_min": min(eecu), "per_task_median": float(np.median(eecu)), "per_task_max": max(eecu),
        "duration_ms_sum": sum(int(x.get("duration_ms") or 0) for x in tasks),
        "download_bytes": sum(int(x.get("download_bytes") or 0) for x in tasks),
        "new_rows": len(new), "exact_reused_rows": len(reuse),
        "per_month_distribution": per_month_resource,
        "per_chunk_measurements": [
            {
                "task_key": x["task_key"], "month": int(x["month"]),
                "chunk_index": int(x["chunk_index"]),
                "rows": int(x["row_count"]),
                "eecu_s": float(x.get("batch_eecu_usage_seconds") or 0),
                "duration_ms": int(x.get("duration_ms") or 0),
                "download_bytes": int(x.get("download_bytes") or 0),
            }
            for x in tasks
        ],
    }
    dump(OUT / "full_city_two_period_resource_usage.json", resource)
    boundary_ratio = pd.to_numeric(frame.raster_support_fraction_analysis_geometry, errors="coerce")
    audit = {
        "status": "PASS_TWO_PERIOD_SCALEUP_NOT_FULL_HISTORY",
        "generated_at_utc": now(), "master_sha256": EXPECTED,
        "rows": len(frame), "cells": int(frame.cell_id.nunique()), "months": [2, 9],
        "accepted": int(frame.accepted_qa5.sum()), "missing": int((~frame.accepted_qa5).sum()),
        "coverage": float(frame.accepted_qa5.mean()), "thresholds": thresholds,
        "missingness_reasons": dict(Counter(frame.missingness_reason)),
        "temperature_quality_flags": dict(Counter(frame.temperature_quality_flag)),
        "raster_support_ratio_above_one": int(boundary_ratio.gt(1.000001).sum()),
        "ratios_clipped": False, "temperatures_winsorized": False,
        "persistent_hotspot_claim_allowed": False,
    }
    dump(OUT / "full_city_two_period_audit.json", audit)
    maps(frame)

    # Resource roadmap only; no additional task submission.
    per_task = float(np.median(eecu))
    periods_remaining_2025 = 10
    periods_2022_2024 = 36
    tasks_per_period = math.ceil(27962 / 500)
    remaining_resource = {
        "status": "ROADMAP_ONLY_NOT_AUTHORIZED_FOR_EXECUTION",
        "measured_two_period_tasks": 104, "measured_two_period_eecu_s": sum(eecu),
        "tasks_per_full_period_without_reuse": tasks_per_period,
        "complete_2025_additional_periods": periods_remaining_2025,
        "complete_2025_estimated_tasks": periods_remaining_2025 * tasks_per_period,
        "historical_2022_2024_periods": periods_2022_2024,
        "historical_estimated_tasks": periods_2022_2024 * tasks_per_period,
        "central_eecu_s_scenario_from_measured_task_median": {
            "remaining_2025": per_task * periods_remaining_2025 * tasks_per_period,
            "historical_2022_2024": per_task * periods_2022_2024 * tasks_per_period,
        },
        "requirements": ["separate authorization", "seasonal canaries", "quota refresh", "staged cost ceilings", "no blind 2026"],
    }
    dump(OUT / "remaining_46_months_resource_estimate.json", remaining_resource)
    dump(OUT / "model_a_full_city_evaluation_protocol.json", {
        "status": "FROZEN_PROTOCOL_ONLY_NO_MODEL_TRAINING_IN_THIS_EXECUTION",
        "generated_at_utc": now(),
        "data_support": "COMPLETED_FULL_CITY_OBSERVED_QA5_FEBRUARY_SEPTEMBER_2025",
        "not_project_blind": True,
        "hidden_target_excluded_from_all_neighbor_features": True,
        "scenarios": [
            "SMALL_ISOLATED_MISSING_GAPS", "CONTIGUOUS_MISSING_BLOCKS",
            "LARGE_MISSING_REGIONS", "SPARSE_NEIGHBOR_CONDITIONS",
            "NEAR_ZERO_NEIGHBOR_SUPPORT", "WET_VS_DRY_SEASON",
            "DISTANCE_TO_NEAREST_VALID_OBSERVATION", "UNCERTAINTY_AND_ABSTENTION",
        ],
        "evaluation_rules": [
            "construct support only from unmasked observed cells",
            "fit preprocessing only on training support",
            "report identical-mask IDW and climatology baselines",
            "stratify errors by gap geometry, season, region and neighbor distance",
            "abstain when calibrated uncertainty or support gate fails",
        ],
        "preserved_results_c": {
            "model_a1_mae": 5.051, "seasonal_baseline_mae": 4.644,
            "model_a2_mae": 1.874, "idw_mae": 1.862,
            "model_a2_large_gap_mae": 4.645,
        },
    })
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
