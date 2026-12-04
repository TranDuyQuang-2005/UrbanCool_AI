"""Freeze the authorized Phase 18 full-city 2025 annual observation manifest.

This is a local-only preparation step.  It verifies the exact 2,000-cell reuse
contract for the ten newly authorized months and never creates an Earth Engine
task.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
GRID = ROOT / "data" / "spatial" / "hcm_2025_grid_500m.parquet"
BOUNDARY = ROOT / "data" / "spatial" / "hcm_2025_boundary.parquet"
TRANCHE = ROOT / "reports" / "phase18_continuation" / "observed_tranche_monthly.parquet"
TWO_PERIOD = ROOT / "reports" / "phase18_scaleup" / "full_city_two_period_observed_lst.parquet"
CONTROLLED_SOURCE = ROOT / "scripts" / "run_phase18_controlled.py"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
AUTHORIZED_MONTHS = (1, 3, 4, 5, 6, 7, 8, 10, 11, 12)
ALL_MONTHS = tuple(range(1, 13))
MAX_TASKS = 520
EXPECTED_AGGREGATION = "PIXEL_TEMPORAL_MEDIAN_THEN_EXPLICIT_PIXEL_AREA_WEIGHTED_SPATIAL_MEAN"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def hash_values(values) -> str:
    return hashlib.sha256("\n".join(str(v) for v in values).encode("utf-8")).hexdigest().upper()


def dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def clipped_geometry(cell_ids: list[str]) -> pd.DataFrame:
    grid = gpd.read_parquet(GRID)
    grid["cell_id"] = grid.cell_id.astype(str)
    order = {cell_id: i for i, cell_id in enumerate(cell_ids)}
    subset = grid[grid.cell_id.isin(cell_ids)].copy().to_crs(32648)
    boundary = gpd.read_parquet(BOUNDARY).to_crs(32648).geometry.union_all()
    subset["geometry"] = subset.geometry.intersection(boundary)
    subset["geometry_area_check"] = subset.geometry.area
    subset["geometry_hash_check"] = subset.geometry.apply(
        lambda geometry: hashlib.sha256(geometry.wkb).hexdigest().upper()
    )
    subset["_order"] = subset.cell_id.map(order)
    return subset.sort_values("_order")[["cell_id", "geometry_area_check", "geometry_hash_check"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    master_sha = sha256(MASTER)
    if master_sha != EXPECTED_MASTER:
        raise RuntimeError(f"Master checksum changed: {master_sha}")

    master_ids = sorted(pd.read_parquet(MASTER, columns=["cell_id"]).cell_id.astype(str).unique())
    grid_ids = sorted(pd.read_parquet(GRID, columns=["cell_id"]).cell_id.astype(str).unique())
    if len(master_ids) != 27962 or master_ids != grid_ids:
        raise RuntimeError("Official 27,962-cell universe mismatch")

    tranche = pd.read_parquet(TRANCHE)
    reuse = tranche[(tranche.year == 2025) & tranche.month.isin(AUTHORIZED_MONTHS)].copy()
    reuse["cell_id"] = reuse.cell_id.astype(str)
    reuse_ids = sorted(reuse.cell_id.unique())
    per_month = reuse.groupby("month").size().to_dict()
    if (
        len(reuse) != 20000
        or len(reuse_ids) != 2000
        or set(per_month) != set(AUTHORIZED_MONTHS)
        or any(int(per_month[m]) != 2000 for m in AUTHORIZED_MONTHS)
        or reuse.duplicated(["cell_id", "year", "month"]).any()
    ):
        raise RuntimeError("Exact 2,000-cell x ten-month reuse key contract failed")
    if set(reuse.qa_profile.dropna().unique()) != {"qa_5"}:
        raise RuntimeError("Reuse QA profile is not frozen qa_5")
    if set(reuse.aggregation.dropna().unique()) != {EXPECTED_AGGREGATION}:
        raise RuntimeError("Reuse temporal/spatial reducer contract mismatch")

    canonical = clipped_geometry(reuse_ids)
    geometry = reuse[["cell_id", "analysis_geometry_hash", "analysis_geometry_area_m2"]].drop_duplicates()
    if geometry.cell_id.duplicated().any() or len(geometry) != 2000:
        raise RuntimeError("Reuse geometry is not stable across all ten months")
    checked = geometry.merge(canonical, on="cell_id", validate="one_to_one")
    area_delta = (checked.analysis_geometry_area_m2 - checked.geometry_area_check).abs()
    if not checked.analysis_geometry_hash.eq(checked.geometry_hash_check).all() or float(area_delta.max()) > 1e-6:
        raise RuntimeError("Reuse geometry is not byte-identical to the clipped official grid")

    required_columns = {
        "analysis_geometry_area_m2", "analysis_geometry_hash", "rasterized_support_area_m2",
        "valid_pixel_area_m2", "scene_ids", "product_ids", "processing_versions",
        "scene_count_l2sp", "valid_observation_count_area_mean", "observed_lst_qa5_c",
    }
    missing_columns = sorted(required_columns - set(reuse.columns))
    if missing_columns:
        raise RuntimeError(f"Reuse lineage/support columns missing: {missing_columns}")

    two_period = pd.read_parquet(TWO_PERIOD, columns=["cell_id", "year", "month"])
    if len(two_period) != 55924 or two_period.cell_id.astype(str).nunique() != 27962:
        raise RuntimeError("Completed February/September full-city contract is unavailable")
    if two_period.duplicated(["cell_id", "year", "month"]).any() or set(two_period.month) != {2, 9}:
        raise RuntimeError("Completed two-period output failed exact-key verification")

    new_ids = [cell_id for cell_id in master_ids if cell_id not in set(reuse_ids)]
    chunks = [new_ids[index:index + 500] for index in range(0, len(new_ids), 500)]
    if len(new_ids) != 25962 or len(chunks) != 52 or len(chunks[-1]) != 462:
        raise RuntimeError("Expected 25,962 new cells and 52 chunks per month")

    tasks = []
    for month in AUTHORIZED_MONTHS:
        for chunk_index, cell_ids in enumerate(chunks):
            tasks.append({
                "task_key": f"P18AN_OBS_2025{month:02d}_C{chunk_index:03d}",
                "source": "OBSERVED_MONTHLY",
                "year": 2025,
                "month": month,
                "chunk_index": chunk_index,
                "cell_count_contract": len(cell_ids),
                "cell_ids": cell_ids,
                "cell_ids_sha256": hash_values(cell_ids),
                "status": "PENDING",
            })
    if len(tasks) != MAX_TASKS or len({task["task_key"] for task in tasks}) != MAX_TASKS:
        raise RuntimeError("Frozen 520-task annual manifest contract failed")

    canary_keys = [
        f"P18AN_OBS_2025{month:02d}_C{chunk_index:03d}"
        for month in AUTHORIZED_MONTHS for chunk_index in (0, 51)
    ]
    if len(canary_keys) != 20:
        raise RuntimeError("Annual canary selection must contain exactly 20 tasks")

    task_contract_sha = hash_values(
        f"{task['task_key']}|{task['cell_ids_sha256']}|{task['cell_count_contract']}"
        for task in tasks
    )
    manifest = {
        "status": "FROZEN_BEFORE_SUBMISSION",
        "generated_at_utc": now(),
        "phase": 18,
        "workstream": "FULL_CITY_2025_OBSERVED_LST",
        "master_sha256": master_sha,
        "official_cell_count": 27962,
        "official_cell_ids_sha256": hash_values(master_ids),
        "authorized_year": 2025,
        "authorized_new_months": list(AUTHORIZED_MONTHS),
        "completed_reused_full_city_months": [2, 9],
        "all_final_months": list(ALL_MONTHS),
        "reuse_cells_per_new_month": 2000,
        "additional_reuse_rows": 20000,
        "new_cells_per_new_month": 25962,
        "additional_new_rows": 259620,
        "existing_full_city_rows": 55924,
        "expected_final_rows": 335544,
        "maximum_batch_size": 500,
        "maximum_new_logical_tasks": MAX_TASKS,
        "qa_profile": "qa_5",
        "estimand": EXPECTED_AGGREGATION,
        "source_collections": ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"],
        "raster_contract": {"crs": "EPSG:32648", "scale_m": 30, "pixel_area_weighted": True},
        "units": "degrees_Celsius",
        "reuse_source": str(TRANCHE.relative_to(ROOT)),
        "reuse_cell_ids_sha256": hash_values(reuse_ids),
        "two_period_source": str(TWO_PERIOD.relative_to(ROOT)),
        "controlled_source_sha256": sha256(CONTROLLED_SOURCE),
        "task_contract_sha256": task_contract_sha,
        "canary_selection": {
            "method": "two spatially separated edge chunks (0 and 51) per authorized month; selected without target outcomes",
            "task_keys": canary_keys,
        },
        "tasks": tasks,
        "submitted": False,
        "prohibited": [
            "blind 2026", "2022-2024 retrieval", "non-LST new sources", "qa change",
            "master mutation", "Phase 19", "operational checkpoint replacement",
        ],
    }
    manifest_path = OUT / "full_city_2025_execution_manifest.json"
    dump(manifest_path, manifest)
    manifest_sha = sha256(manifest_path)

    reuse_audit = {
        "status": "PASS_EXACT_REUSE",
        "generated_at_utc": now(),
        "manifest_sha256_frozen": manifest_sha,
        "reuse_rows": len(reuse),
        "reuse_cells": len(reuse_ids),
        "reuse_months": list(AUTHORIZED_MONTHS),
        "per_month_rows": {str(k): int(v) for k, v in per_month.items()},
        "logical_key_duplicates": 0,
        "geometry_hash_match_all": True,
        "maximum_area_delta_m2": float(area_delta.max()),
        "source_collections": manifest["source_collections"],
        "scene_lineage_columns_present": True,
        "processing_versions_nonnull_rows": int(reuse.processing_versions.notna().sum()),
        "qa_profile": "qa_5",
        "temporal_reducer": "pixel temporal median",
        "spatial_reducer": "explicit pixel-area-weighted mean",
        "raster_alignment": manifest["raster_contract"],
        "units": "degrees_Celsius",
        "null_targets_preserved": True,
        "two_period_full_city_rows_verified": len(two_period),
    }
    dump(OUT / "exact_reuse_audit.json", reuse_audit)
    dump(OUT / "annual_resource_policy.json", {
        "status": "APPROVED_AND_FROZEN",
        "generated_at_utc": now(),
        "manifest_sha256": manifest_sha,
        "maximum_new_logical_tasks": 520,
        "per_attempt_eecu_warning_s": 5.0,
        "per_attempt_eecu_stop_submission_s": 10.0,
        "first_stage_task_count": 20,
        "first_stage_budget_eecu_s": 200.0,
        "total_additional_budget_eecu_s": 1500.0,
        "maximum_attempts_per_logical_task": 3,
        "maximum_concurrency": 3,
        "canaries_sequential": True,
        "all_attempts_count_toward_budget": True,
        "threshold_semantics": "STOP_NEW_SUBMISSIONS_NOT_PROVIDER_HARD_KILL",
    })
    print(json.dumps({
        "status": manifest["status"],
        "manifest_sha256": manifest_sha,
        "tasks": len(tasks),
        "canaries": len(canary_keys),
        "reuse_rows": len(reuse),
        "new_rows": sum(task["cell_count_contract"] for task in tasks),
        "expected_final_rows": manifest["expected_final_rows"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
