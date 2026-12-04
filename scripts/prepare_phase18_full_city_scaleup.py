"""Freeze the authorized February/September 2025 full-city observed-LST scale-up.

Local-only preparation: no Earth Engine task is created or submitted.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_scaleup"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
GRID = ROOT / "data" / "spatial" / "hcm_2025_grid_500m.parquet"
BOUNDARY = ROOT / "data" / "spatial" / "hcm_2025_boundary.parquet"
TRANCHE = ROOT / "reports" / "phase18_continuation" / "observed_tranche_monthly.parquet"
PRIOR_REGISTRY = ROOT / "reports" / "phase18_continuation" / "continuation_task_registry.json"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
MONTHS = (2, 9)
MAX_TASKS = 104


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def hash_values(values) -> str:
    return hashlib.sha256("\n".join(str(x) for x in values).encode("utf-8")).hexdigest().upper()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def clipped_hashes(cell_ids: list[str]) -> pd.DataFrame:
    grid = gpd.read_parquet(GRID)
    grid["cell_id"] = grid.cell_id.astype(str)
    order = {x: i for i, x in enumerate(cell_ids)}
    frame = grid[grid.cell_id.isin(cell_ids)].copy().to_crs(32648)
    boundary = gpd.read_parquet(BOUNDARY).to_crs(32648).geometry.union_all()
    frame["geometry"] = frame.geometry.intersection(boundary)
    frame["analysis_geometry_area_m2_check"] = frame.geometry.area
    frame["analysis_geometry_hash_check"] = frame.geometry.apply(lambda x: hashlib.sha256(x.wkb).hexdigest().upper())
    frame["_order"] = frame.cell_id.map(order)
    return frame.sort_values("_order")[["cell_id", "analysis_geometry_area_m2_check", "analysis_geometry_hash_check"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    master = pd.read_parquet(MASTER, columns=["cell_id"])
    official_ids = sorted(master.cell_id.astype(str).unique().tolist())
    grid = pd.read_parquet(GRID, columns=["cell_id"])
    grid_ids = sorted(grid.cell_id.astype(str).unique().tolist())
    if len(official_ids) != 27962 or official_ids != grid_ids:
        raise RuntimeError("Official 27,962-cell universe mismatch")

    tranche = pd.read_parquet(TRANCHE)
    reuse = tranche[(tranche.year == 2025) & tranche.month.isin(MONTHS)].copy()
    reuse["cell_id"] = reuse.cell_id.astype(str)
    reuse_ids = sorted(reuse.cell_id.unique().tolist())
    if len(reuse) != 4000 or len(reuse_ids) != 2000 or reuse.duplicated(["cell_id", "year", "month"]).any():
        raise RuntimeError("Exact 2,000-cell x two-month reuse contract failed")
    if set(reuse.qa_profile.dropna().unique()) != {"qa_5"}:
        raise RuntimeError("Reuse QA contract is not frozen qa_5")
    expected_aggregation = "PIXEL_TEMPORAL_MEDIAN_THEN_EXPLICIT_PIXEL_AREA_WEIGHTED_SPATIAL_MEAN"
    if set(reuse.aggregation.dropna().unique()) != {expected_aggregation}:
        raise RuntimeError("Reuse target reducer contract mismatch")
    hashes = clipped_hashes(reuse_ids)
    geometry = reuse[["cell_id", "analysis_geometry_hash", "analysis_geometry_area_m2"]].drop_duplicates("cell_id")
    checked = geometry.merge(hashes, on="cell_id", validate="one_to_one")
    area_delta = (checked.analysis_geometry_area_m2 - checked.analysis_geometry_area_m2_check).abs()
    if not checked.analysis_geometry_hash.eq(checked.analysis_geometry_hash_check).all() or float(area_delta.max()) > 1e-6:
        raise RuntimeError("Reuse geometry is not byte-identical to current clipped official grid")

    new_ids = [x for x in official_ids if x not in set(reuse_ids)]
    if len(new_ids) != 25962:
        raise RuntimeError("Expected exactly 25,962 new cells per period")
    chunks = [new_ids[i:i + 500] for i in range(0, len(new_ids), 500)]
    if len(chunks) != 52 or len(chunks[-1]) != 462:
        raise RuntimeError("Expected 52 chunks with final size 462")

    tasks = []
    for month in MONTHS:
        for index, ids in enumerate(chunks):
            tasks.append({
                "task_key": f"P18FC_OBS_2025{month:02d}_C{index:03d}",
                "source": "OBSERVED_MONTHLY",
                "year": 2025,
                "month": month,
                "chunk_index": index,
                "cell_count_contract": len(ids),
                "cell_ids": ids,
                "cell_ids_sha256": hash_values(ids),
                "stage": f"MONTH_{month:02d}",
                "status": "PENDING",
            })
    if len(tasks) != MAX_TASKS or len({x["task_key"] for x in tasks}) != MAX_TASKS:
        raise RuntimeError("Frozen 104-task contract failed")

    prior = load_json(PRIOR_REGISTRY)
    prior_observed = [x for x in prior["tasks"] if x["source"] == "OBSERVED_MONTHLY" and x["status"] == "QC_COMPLETED"]
    eecu = np.asarray([float(x["batch_eecu_usage_seconds"]) for x in prior_observed], dtype=float)
    runtime = np.asarray([float(x["duration_ms"]) / 1000 for x in prior_observed], dtype=float)
    low = float(np.quantile(eecu, .10) * MAX_TASKS)
    central = float(np.quantile(eecu, .50) * MAX_TASKS)
    high = float(np.quantile(eecu, .90) * MAX_TASKS)
    eecu_ceiling = float(max(high * 1.5, eecu.max() * MAX_TASKS * 1.10))
    runtime_high_s = float(np.quantile(runtime, .90) * MAX_TASKS)
    runtime_ceiling_s = float(max(runtime_high_s * 1.5, runtime.max() * MAX_TASKS * 1.10))

    canaries = []
    for month in MONTHS:
        key = f"P18C_OBS_C0_2025{month:02d}"
        task = next(x for x in prior["tasks"] if x["task_key"] == key)
        month_rows = reuse[reuse.month == month]
        canaries.append({
            "month": month,
            "existing_task_key": key,
            "status": task["status"],
            "batch_eecu_usage_seconds": task["batch_eecu_usage_seconds"],
            "duration_ms": task["duration_ms"],
            "reconstructed_month_rows": len(month_rows),
            "accepted_rows": int(month_rows.observed_lst_qa5_c.notna().sum()),
            "coverage": float(month_rows.observed_lst_qa5_c.notna().mean()),
            "gate_pass": task["status"] == "QC_COMPLETED" and len(month_rows) == 2000,
        })
    if not all(x["gate_pass"] for x in canaries):
        raise RuntimeError("Existing authorized canary gate failed")

    manifest = {
        "status": "FROZEN_BEFORE_SUBMISSION",
        "generated_at_utc": now(),
        "master_sha256": EXPECTED_MASTER,
        "official_cell_count": 27962,
        "official_cell_ids_sha256": hash_values(official_ids),
        "authorized_months": [2, 9],
        "authorized_year": 2025,
        "reuse_cells_per_month": 2000,
        "reuse_rows_total": 4000,
        "new_cells_per_month": 25962,
        "new_rows_total": 51924,
        "expected_final_rows": 55924,
        "maximum_batch_size": 500,
        "maximum_new_logical_tasks": MAX_TASKS,
        "qa_profile": "qa_5",
        "estimand": expected_aggregation,
        "reuse_source": str(TRANCHE.relative_to(ROOT)),
        "reuse_cell_ids_sha256": hash_values(reuse_ids),
        "tasks": tasks,
        "submitted": False,
        "prohibited": ["other periods", "extra predictors", "blind 2026", "full 48-month extraction"],
    }
    dump(OUT / "full_city_two_period_execution_manifest.json", manifest)
    dump(OUT / "full_city_two_period_reuse_audit.json", {
        "status": "PASS_EXACT_REUSE",
        "reuse_rows": len(reuse), "reuse_cells": len(reuse_ids),
        "geometry_hash_match_all": True, "maximum_area_delta_m2": float(area_delta.max()),
        "qa_profile": "qa_5", "estimand": expected_aggregation,
        "canaries": canaries,
    })
    dump(OUT / "full_city_two_period_resource_preflight.json", {
        "status": "FROZEN_EMPIRICAL_SCENARIOS_BEFORE_SUBMISSION",
        "basis_task_count": len(prior_observed),
        "unit": "batch_eecu_usage_seconds",
        "low_total_eecu_s": low,
        "central_total_eecu_s": central,
        "high_total_eecu_s": high,
        "hard_pause_total_eecu_s": eecu_ceiling,
        "high_total_runtime_s": runtime_high_s,
        "hard_pause_total_runtime_s": runtime_ceiling_s,
        "per_task_eecu_material_exceedance_s": float(eecu.max() * 1.5),
        "per_task_runtime_material_exceedance_s": float(runtime.max() * 1.5),
        "policy": "Pause before further submission if cumulative or per-task ceilings are exceeded, QC fails, quota is unavailable, or remote task uniqueness fails.",
        "not_a_quota_promise": True,
    })
    print(json.dumps({
        "status": manifest["status"], "tasks": len(tasks), "official_cells": len(official_ids),
        "reuse_rows": len(reuse), "new_rows": 51924, "expected_final_rows": 55924,
        "resource": {"low": low, "central": central, "high": high, "hard_pause": eecu_ceiling},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
