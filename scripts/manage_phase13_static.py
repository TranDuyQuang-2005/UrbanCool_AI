"""Resumable full-city DEM/LCZ extraction in tested 300-cell chunks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd

from scripts.ee_fixed_grid import projected_ee_grid
from src.data.atomic_parquet import atomic_write_parquet, classify_parquet, ensure_disk_space


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data/processed/grid_static_features.parquet"
MANIFEST = ROOT / "data/outputs/phase13_static_manifest.json"
PARTS = ROOT / "data/full_city/static_parts"
REPORT = ROOT / "reports/phase13_static_coverage.json"
AUDIT = ROOT / "reports/phase13_static_artifact_audit.json"
QUARANTINE = ROOT / "data/quarantine/static"
CHUNK_SIZE = 300


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def save(payload: dict) -> None:
    payload["updated_at_utc"] = now()
    write_json(MANIFEST, payload)


def prepare() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    master = pd.read_parquet(MASTER)
    pending = set(master.loc[master.static_export_status.eq("FULL_CITY_EXPORT_PENDING"), "cell_id"].astype(str))
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    grid["cell_id"] = grid.cell_id.astype(str)
    grid["export_tile_id"] = "T" + (grid.grid_col // 40).astype(str) + "_" + (grid.grid_row // 40).astype(str)
    tasks = []
    for tile, group in grid[grid.cell_id.isin(pending)].sort_values(["grid_row", "grid_col", "cell_id"]).groupby("export_tile_id", sort=True):
        ids = group.cell_id.tolist()
        for offset in range(0, len(ids), CHUNK_SIZE):
            chunk = ids[offset:offset + CHUNK_SIZE]
            chunk_index = offset // CHUNK_SIZE + 1
            batch_id = f"phase13_static_{tile}_C{chunk_index:02d}"
            tasks.append({
                "batch_id": batch_id, "export_tile_id": tile, "chunk_index": chunk_index,
                "cell_ids": chunk, "expected_rows": len(chunk), "status": "PENDING",
                "attempts": 0, "output_path": f"data/full_city/static_parts/{batch_id}.parquet",
                "error_message": None, "completed_at_utc": None,
            })
    payload = {
        "phase": 13, "status": "READY", "chunk_size": CHUNK_SIZE,
        "source_master": str(MASTER.relative_to(ROOT)), "initial_pending_cells": len(pending),
        "dem_source": "COPERNICUS/DEM/GLO30_2024_1",
        "lcz_source": "RUB/RUBCLIM/LCZ/global_lcz_map/latest", "lcz_nominal_year": 2018,
        "tasks": tasks, "created_at_utc": now(),
    }
    save(payload)
    return payload


def remote_frame(collection: ee.FeatureCollection) -> pd.DataFrame:
    return pd.DataFrame([feature["properties"] for feature in collection.getInfo()["features"]])


def extract(task: dict) -> pd.DataFrame:
    grid = projected_ee_grid(cell_ids=set(task["cell_ids"]))
    dem_collection = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1")
    dem = dem_collection.select("DEM").mosaic().reproject(crs="EPSG:32648", scale=30).rename("elevation_m")
    hem = dem_collection.select("HEM").mosaic().reproject(crs="EPSG:32648", scale=30).rename("dem_height_error_m")
    dem_image = dem.addBands(hem).addBands(ee.Terrain.slope(dem).rename("slope_deg"))
    lcz = ee.ImageCollection("RUB/RUBCLIM/LCZ/global_lcz_map/latest").mosaic().select("LCZ_Filter")
    dem_stats = remote_frame(dem_image.reduceRegions(
        grid, ee.Reducer.mean().combine(ee.Reducer.median(), sharedInputs=True)
        .combine(ee.Reducer.stdDev(), sharedInputs=True).combine(ee.Reducer.count(), sharedInputs=True),
        30, "EPSG:32648", tileScale=4,
    ))
    dem_coverage = remote_frame(dem.mask().unmask(0).rename("dem_coverage").reduceRegions(
        grid, ee.Reducer.mean(), 30, "EPSG:32648", tileScale=4,
    ))
    if "mean" in dem_coverage and "dem_coverage" not in dem_coverage:
        dem_coverage.rename(columns={"mean": "dem_coverage"}, inplace=True)
    lcz_stats = remote_frame(lcz.reduceRegions(
        grid, ee.Reducer.mode().combine(ee.Reducer.frequencyHistogram(), sharedInputs=True),
        100, tileScale=4,
    ))
    if "mode" in lcz_stats and "LCZ_Filter_mode" not in lcz_stats:
        lcz_stats.rename(columns={"mode": "LCZ_Filter_mode"}, inplace=True)
    if "histogram" in lcz_stats and "LCZ_Filter_histogram" not in lcz_stats:
        lcz_stats.rename(columns={"histogram": "LCZ_Filter_histogram"}, inplace=True)
    lcz_coverage = remote_frame(lcz.mask().unmask(0).rename("lcz_coverage").reduceRegions(
        grid, ee.Reducer.mean(), 100, tileScale=4,
    ))
    if "mean" in lcz_coverage and "lcz_coverage" not in lcz_coverage:
        lcz_coverage.rename(columns={"mean": "lcz_coverage"}, inplace=True)
    keep_dem = [column for column in dem_stats if column == "cell_id" or column.startswith(("elevation_m_", "dem_height_error_m_", "slope_deg_"))]
    keep_lcz = [column for column in lcz_stats if column == "cell_id" or column.startswith("LCZ_Filter_")]
    result = dem_stats[keep_dem].merge(dem_coverage[["cell_id", "dem_coverage"]], on="cell_id", how="left")
    result = result.merge(lcz_stats[keep_lcz], on="cell_id", how="left").merge(lcz_coverage[["cell_id", "lcz_coverage"]], on="cell_id", how="left")
    result["cell_id"] = result.cell_id.astype(str)
    if len(result) != task["expected_rows"] or set(result.cell_id) != set(task["cell_ids"]) or result.cell_id.duplicated().any():
        raise ValueError("Static chunk cell-set/row QC failed")
    result["export_tile_id"] = task["export_tile_id"]
    result["dem_source"] = "COPERNICUS/DEM/GLO30_2024_1"
    result["dem_native_resolution_m"] = 30
    result["dem_missing"] = result.elevation_m_count.fillna(0).eq(0)
    result["lcz_source"] = "RUB/RUBCLIM/LCZ/global_lcz_map/latest"
    result["lcz_source_year"] = 2018
    result["lcz_missing"] = result.LCZ_Filter_mode.isna()
    result["static_export_status"] = "PHASE13_FULL_CITY_VERIFIED"
    if "LCZ_Filter_histogram" in result:
        def histogram_json(value):
            if isinstance(value, dict):
                normalized = {str(key): float(count) for key, count in value.items()}
                return json.dumps(normalized, sort_keys=True, separators=(",", ":"))
            return None if pd.isna(value) else str(value)
        result["LCZ_Filter_histogram"] = result.LCZ_Filter_histogram.map(
            histogram_json
        ).astype("string")
        def fractions(value):
            if not value:
                return None
            counts = json.loads(value)
            total = sum(float(count) for count in counts.values())
            return json.dumps({key: float(count) / total for key, count in counts.items()}, sort_keys=True, separators=(",", ":")) if total else None
        result["LCZ_Filter_fractions"] = result.LCZ_Filter_histogram.map(fractions).astype("string")
    return result


def merge_part(frame: pd.DataFrame) -> None:
    ensure_disk_space(MASTER)
    master = pd.read_parquet(MASTER).set_index("cell_id")
    if "LCZ_Filter_histogram" in master:
        master["LCZ_Filter_histogram"] = master.LCZ_Filter_histogram.map(
            lambda value: json.dumps(value, sort_keys=True) if isinstance(value, dict) else (None if pd.isna(value) else str(value))
        ).astype("string")
    update = frame.set_index("cell_id")
    if not set(update.index).issubset(master.index):
        raise ValueError("Static output contains cell outside master grid")
    for column in frame.columns:
        if column in {"cell_id", "export_tile_id"}:
            continue
        if column not in master.columns:
            master[column] = pd.NA
        # A number of legacy all-null columns were inferred as float64.  Promote
        # them before assigning JSON/source strings so pandas does not silently
        # rely on its deprecated incompatible-dtype coercion.
        if (pd.api.types.is_string_dtype(update[column].dtype)
                or pd.api.types.is_object_dtype(update[column].dtype)):
            master[column] = master[column].astype("object")
        master.loc[update.index, column] = update[column]
    master.loc[update.index, "dem_verified"] = ~update.dem_missing.astype(bool)
    master.loc[update.index, "lcz_verified"] = ~update.lcz_missing.astype(bool)
    master.loc[update.index, "static_export_status"] = "PHASE13_FULL_CITY_VERIFIED"
    output = master.reset_index()
    expected_master_ids = set(pd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet", columns=["cell_id"]).cell_id.astype(str))
    atomic_write_parquet(
        output, MASTER, expected_rows=27962,
        expected_cell_ids=expected_master_ids, key_columns=["cell_id"],
        required_columns=["cell_id", "static_export_status", "dem_verified", "lcz_verified"],
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quarantine_artifact(path: Path, task: dict, classification: str, details: dict) -> str:
    QUARANTINE.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = QUARANTINE / f"{path.stem}.{classification}.{stamp}{path.suffix}"
    os.replace(path, destination)
    record = {
        "quarantined_at_utc": now(), "classification": classification,
        "chunk_id": task["batch_id"], "expected_cell_ids": task["cell_ids"],
        "manifest_status_before": task["status"], "source_path": str(path.relative_to(ROOT)),
        "quarantine_path": str(destination.relative_to(ROOT)), "details": details,
        "recoverability": "REEXTRACT_REQUIRED" if classification in {"ZERO_BYTE", "CORRUPTED", "INCOMPLETE_WRITE"} else "REVIEW_REQUIRED",
    }
    write_json(destination.with_suffix(destination.suffix + ".json"), record)
    return str(destination.relative_to(ROOT))


def reconcile(payload: dict) -> list[dict]:
    audit_rows = []
    for task in payload["tasks"]:
        path = ROOT / task["output_path"]
        classification, details = classify_parquet(
            path, expected_rows=task["expected_rows"], expected_cell_ids=set(task["cell_ids"]),
            key_columns=["cell_id"], required_columns=["cell_id", "elevation_m_count", "LCZ_Filter_mode", "LCZ_Filter_histogram"],
        )
        row = {
            "chunk_id": task["batch_id"], "path": task["output_path"],
            "manifest_status": task["status"], "classification": classification,
            "expected_rows": task["expected_rows"], "remote_task_id": task.get("remote_task_id"),
            "raw_output_path": task.get("raw_output_path"), "details": details,
        }
        if path.exists() and path.stat().st_size > 0:
            row["sha256"] = _sha256(path)
        audit_rows.append(row)
        if classification == "MISSING":
            continue
        if classification != "VALID":
            row["quarantine_path"] = quarantine_artifact(path, task, classification, details)
            task["artifact_classification"] = classification
            task["quarantine_path"] = row["quarantine_path"]
            task["status"] = "FAILED_RECOVERABLE"
            task["error_message"] = f"{classification}: artifact quarantined before retry"
            continue
        if task["status"] != "COMPLETED":
            frame = pd.read_parquet(path)
            merge_part(frame)
            task["status"] = "COMPLETED"
            task["completed_at_utc"] = now()
            task["artifact_classification"] = "VALID"
            task["sha256"] = row.get("sha256")
    audit_payload = {
        "generated_at_utc": now(), "artifacts": audit_rows,
        "counts": {str(key): int(value) for key, value in pd.Series([row["classification"] for row in audit_rows]).value_counts().items()},
    }
    write_json(AUDIT, audit_payload)
    save(payload)
    return audit_rows


def report(payload: dict) -> dict:
    master = pd.read_parquet(MASTER)
    counts = master.static_export_status.value_counts(dropna=False).to_dict()
    result = {
        "generated_at_utc": now(), "status": payload["status"], "tasks_total": len(payload["tasks"]),
        "tasks_completed": sum(task["status"] == "COMPLETED" for task in payload["tasks"]),
        "tasks_failed": sum(task["status"] in {"FAILED", "FAILED_RECOVERABLE"} for task in payload["tasks"]),
        "verified_cells": int(master.static_export_status.ne("FULL_CITY_EXPORT_PENDING").sum()),
        "pending_cells": int(master.static_export_status.eq("FULL_CITY_EXPORT_PENDING").sum()),
        "dem_valid": int(master.dem_verified.fillna(False).sum()),
        "lcz_valid": int(master.lcz_verified.fillna(False).sum()),
        "status_counts": {str(key): int(value) for key, value in counts.items()},
    }
    write_json(REPORT, result)
    return result


def run(payload: dict, max_tasks: int) -> None:
    payload["status"] = "RUNNING"
    reconcile(payload)
    save(payload)
    completed_now = 0
    for task in payload["tasks"]:
        latest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else payload
        if latest.get("status") in {"PAUSED_SAFE", "STOPPED_SAFE"}:
            payload.update(latest)
            return
        if task["status"] == "COMPLETED":
            continue
        if task["status"] in {"FAILED", "FAILED_RECOVERABLE"} and task["attempts"] >= 3:
            payload["status"] = "PAUSED_FAILED_MAX_ATTEMPTS"
            break
        if max_tasks and completed_now >= max_tasks:
            payload["status"] = "PAUSED_TASK_LIMIT"
            break
        try:
            task["attempts"] += 1
            frame = extract(task)
            path = ROOT / task["output_path"]
            atomic_write_parquet(
                frame, path, expected_rows=task["expected_rows"],
                expected_cell_ids=set(task["cell_ids"]), key_columns=["cell_id"],
                required_columns=["cell_id", "elevation_m_count", "LCZ_Filter_mode", "LCZ_Filter_histogram", "LCZ_Filter_fractions"],
            )
            merge_part(frame)
            task.update(status="COMPLETED", completed_at_utc=now(), error_message=None,
                        artifact_classification="VALID", sha256=_sha256(path))
            completed_now += 1
            save(payload)
            print(json.dumps(report(payload), ensure_ascii=False), flush=True)
        except Exception as exc:
            task.update(status="FAILED", error_message=str(exc))
            payload["status"] = "PAUSED_FAILED"
            save(payload)
            raise
    else:
        payload["status"] = "FULL_CITY_STATIC_COMPLETED"
    save(payload)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "audit", "status", "run", "resume", "pause", "stop"])
    parser.add_argument("--project", default="urbancool-ai-huit-2026")
    parser.add_argument("--max-tasks", type=int, default=0)
    args = parser.parse_args()
    payload = prepare()
    if args.action in {"pause", "stop"}:
        payload["status"] = "PAUSED_SAFE" if args.action == "pause" else "STOPPED_SAFE"
        save(payload)
    elif args.action == "audit":
        reconcile(payload)
    elif args.action in {"run", "resume"}:
        ee.Initialize(project=args.project)
        run(payload, args.max_tasks)
    result = report(payload)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
