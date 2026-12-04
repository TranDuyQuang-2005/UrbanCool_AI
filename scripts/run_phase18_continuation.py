"""Controlled Phase 18 continuation runner (maximum 55 new logical tasks).

The runner is intentionally separate from the original Phase 18 registry.  It
only executes the frozen continuation manifest, uses one active task at a time,
and refuses S1/S2, full-city, or 2026 work.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import ee
import geopandas as gpd
import numpy as np
import pandas as pd

from run_phase18_controlled import (
    era5_scene_wide_rows,
    observed_monthly_task,
    scene_target_wide_rows,
)


ROOT = Path(__file__).resolve().parents[1]
PROJECT = "urbancool-ai-huit-2026"
OUT = ROOT / "reports" / "phase18_continuation"
RAW = OUT / "raw_tasks"
MANIFEST_PATH = OUT / "phase18_continuation_execution_manifest.json"
HIST_PATH = OUT / "historical_era5_alignment_manifest.json"
OLD_OUT = ROOT / "reports" / "phase18_execution"
OLD_REGISTRY = OLD_OUT / "phase18_task_registry.json"
OLD_ENUMERATION = OLD_OUT / "scene_enumeration.json"
PREP_OBSERVED = ROOT / "reports" / "phase18_preparation" / "observed_lst_tranche_manifest.json"
GRID_PATH = ROOT / "data" / "spatial" / "hcm_2025_grid_500m.parquet"
BOUNDARY_PATH = ROOT / "data" / "spatial" / "hcm_2025_boundary.parquet"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
REGISTRY = OUT / "continuation_task_registry.json"
STATE = OUT / "continuation_execution_state.json"
ASSET_FOLDER = f"projects/{PROJECT}/assets/phase18_continuation"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
MAX_TASKS = 55
MAX_ACTIVE = 1
MAX_ATTEMPTS = 3
TERMINAL = {"QC_COMPLETED", "FAILED_BLOCKED"}
OBSERVED_A1_HIGH_EECU_SECONDS = 14444.925
OBSERVED_TOTAL_HIGH_EECU_SECONDS = 57779.700


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def hash_ids(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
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

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    temp.replace(path)


def initialize() -> None:
    ee.Initialize(project=PROJECT)


def asset_exists(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except Exception:
        return False


def ensure_asset_folder() -> None:
    if not asset_exists(ASSET_FOLDER):
        ee.data.createAsset({"type": "FOLDER"}, ASSET_FOLDER)


def frozen_inputs() -> tuple[dict, dict]:
    manifest = read_json(MANIFEST_PATH)
    historical = read_json(HIST_PATH)
    checks = {
        "manifest_frozen": manifest.get("status") == "FROZEN_BEFORE_CONTINUATION_SUBMISSION",
        "manifest_not_submitted_at_freeze": manifest.get("submitted") is False,
        "task_count_55": len(manifest.get("tasks", [])) == MAX_TASKS,
        "unique_task_keys_55": len({x["task_key"] for x in manifest["tasks"]}) == MAX_TASKS,
        "master_sha256": sha256(MASTER) == EXPECTED_MASTER == manifest.get("master_sha256"),
        "cells_2000": manifest.get("cells") == 2000,
        "no_s1_s2": not any(x.get("source") in {"SCENE_S1", "SCENE_S2"} for x in manifest["tasks"]),
        "no_2026": not any(int(x.get("year", 0)) >= 2026 for x in manifest["tasks"]),
        "historical_59_scenes": len(historical.get("scene_records", [])) == 59,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Frozen continuation lock failed: {checks}")
    return manifest, historical


def planned_tasks() -> list[dict]:
    manifest, _ = frozen_inputs()
    tasks = []
    for source in manifest["tasks"]:
        task = dict(source)
        task.update({
            "asset_id": f"{ASSET_FOLDER}/{source['task_key']}",
            "description": source["task_key"],
            "status": "PENDING",
            "attempts": 0,
            "max_attempts": MAX_ATTEMPTS,
            "task_id": None,
            "remote_state": None,
            "error": None,
            "download_path": None,
            "batch_eecu_usage_seconds": None,
            "authorized": True,
        })
        tasks.append(task)
    return tasks


def load_registry() -> dict:
    planned = planned_tasks()
    keys = {x["task_key"] for x in planned}
    if not REGISTRY.exists():
        write_json(REGISTRY, {
            "phase": 18,
            "continuation": True,
            "project": PROJECT,
            "asset_folder": ASSET_FOLDER,
            "created_at_utc": now(),
            "authorized_task_count": MAX_TASKS,
            "max_active": MAX_ACTIVE,
            "original_registry_preserved": str(OLD_REGISTRY.relative_to(ROOT)),
            "tasks": planned,
        })
    registry = read_json(REGISTRY)
    if len(registry.get("tasks", [])) != MAX_TASKS or {x["task_key"] for x in registry["tasks"]} != keys:
        raise RuntimeError("Continuation registry diverged from frozen 55-task manifest")
    for task in registry["tasks"]:
        task.setdefault("active_description", task["description"])
    return registry


def save_registry(registry: dict, state: dict | None = None) -> None:
    registry["updated_at_utc"] = now()
    write_json(REGISTRY, registry)
    if state is not None:
        state["updated_at_utc"] = now()
        write_json(STATE, state)


def all_grid() -> gpd.GeoDataFrame:
    grid = gpd.read_parquet(GRID_PATH)
    grid["cell_id"] = grid.cell_id.astype(str)
    return grid


def clipped_grid(cell_ids: list[str]) -> gpd.GeoDataFrame:
    base = all_grid()
    order = {cell_id: index for index, cell_id in enumerate(cell_ids)}
    frame = base[base.cell_id.isin(cell_ids)].copy().to_crs(32648)
    boundary = gpd.read_parquet(BOUNDARY_PATH).to_crs(32648).geometry.union_all()
    frame["full_geometry"] = frame.geometry
    frame["geometry"] = frame.geometry.intersection(boundary)
    frame["analysis_geometry_area_m2"] = frame.geometry.area
    frame["actual_boundary_ratio"] = frame.analysis_geometry_area_m2 / frame.cell_area_m2
    frame["full_geometry_hash"] = frame.full_geometry.apply(lambda g: hashlib.sha256(g.wkb).hexdigest().upper())
    frame["analysis_geometry_hash"] = frame.geometry.apply(lambda g: hashlib.sha256(g.wkb).hexdigest().upper())
    frame["_order"] = frame.cell_id.map(order)
    frame = frame.sort_values("_order")
    if len(frame) != len(cell_ids) or frame.cell_id.nunique() != len(cell_ids):
        raise RuntimeError(f"Grid subset mismatch: {len(frame)} rows for {len(cell_ids)} IDs")
    if frame.geometry.is_empty.any() or not frame.geometry.is_valid.all():
        raise RuntimeError("Invalid/empty clipped continuation geometry")
    return frame


def ee_grids(cell_ids: list[str]):
    frame = clipped_grid(cell_ids).to_crs(4326)
    polygons, centroids = [], []
    for row in frame.itertuples(index=False):
        props = {
            "cell_id": row.cell_id,
            "former_region": str(row.former_region),
            "spatial_block_id": str(row.spatial_block_id),
            "is_boundary_cell": bool(row.is_boundary_cell),
            "full_cell_area_m2": float(row.cell_area_m2),
            "analysis_geometry_area_m2": float(row.analysis_geometry_area_m2),
            "boundary_intersection_ratio": float(row.actual_boundary_ratio),
            "full_geometry_hash": row.full_geometry_hash,
            "analysis_geometry_hash": row.analysis_geometry_hash,
        }
        geom = ee.Geometry(row.geometry.__geo_interface__, proj="EPSG:4326", geodesic=False)
        polygons.append(ee.Feature(geom, props))
        centroids.append(ee.Feature(geom.centroid(1), props))
    return ee.FeatureCollection(polygons), ee.FeatureCollection(centroids)


def canary_ids() -> list[str]:
    payload = read_json(PREP_OBSERVED)
    return [str(x["cell_id"]) for x in payload["canary"]["records"]]


def observed_export_ids(task: dict) -> list[str]:
    manifest, _ = frozen_inputs()
    chunk_ids = [str(x) for x in manifest["chunks"][task["chunk"]]["cell_ids"]]
    if int(task["reused_cell_count"]) == 0:
        export_ids = chunk_ids
    else:
        old = set(canary_ids())
        export_ids = [x for x in chunk_ids if x not in old]
    if len(export_ids) != int(task["new_export_cell_count"]):
        raise RuntimeError(f"Observed export IDs mismatch for {task['task_key']}")
    if hash_ids(export_ids) != task["new_export_cell_ids_sha256"]:
        raise RuntimeError(f"Observed export ID hash mismatch for {task['task_key']}")
    return export_ids


def scenes_2025(year: int, month: int) -> list[str]:
    enumeration = read_json(OLD_ENUMERATION)
    key = f"{year:04d}-{month:02d}"
    return [x["scene_id"] for x in enumeration["periods"][key]["usable_l2sp_scenes"]]


def historical_scenes(year: int) -> list[str]:
    _, historical = frozen_inputs()
    values = [x["scene_id"] for x in historical["scene_records"] if int(str(x["acquisition_datetime_utc"])[:4]) == year]
    task = next(x for x in planned_tasks() if x["source"] == "HISTORICAL_ERA5" and int(x["year"]) == year)
    if len(values) != int(task["scene_count"]) or hash_ids(values) != task["scene_ids_sha256"]:
        raise RuntimeError(f"Historical scene lock mismatch for {year}")
    return values


def collection_for(task: dict):
    source = task["source"]
    if source == "OBSERVED_MONTHLY":
        ids = observed_export_ids(task)
        grid, _ = ee_grids(ids)
        return observed_monthly_task(grid, int(task["year"]), int(task["month"]))
    ids = canary_ids()
    grid, centroids = ee_grids(ids)
    if source == "SCENE_TARGET":
        scenes = scenes_2025(int(task["year"]), int(task["month"]))
        return scene_target_wide_rows(grid, scenes, int(task["year"]), int(task["month"]))
    if source == "SCENE_ERA5":
        scenes = scenes_2025(int(task["year"]), int(task["month"]))
        return era5_scene_wide_rows(centroids, scenes, int(task["year"]), int(task["month"]))
    if source == "HISTORICAL_ERA5":
        scenes = historical_scenes(int(task["year"]))
        return era5_scene_wide_rows(centroids, scenes, int(task["year"]), 0)
    raise RuntimeError(f"Prohibited/unknown source: {source}")


def active_count(registry: dict) -> int:
    return sum(x["status"] in {"SUBMITTED", "READY", "RUNNING"} for x in registry["tasks"])


def refresh(registry: dict) -> None:
    remote = ee.data.getTaskList()
    for task in registry["tasks"]:
        if task["status"] in TERMINAL:
            continue
        if not task.get("task_id"):
            matches = [x for x in remote if x.get("description") == task.get("active_description")]
            if matches:
                task["task_id"] = matches[0].get("id")
        if not task.get("task_id"):
            if asset_exists(task["asset_id"]):
                task["status"] = "REMOTE_COMPLETED"
            continue
        status = ee.data.getTaskStatus(task["task_id"])[0]
        state = status.get("state")
        task["remote_state"] = state
        task["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
        task["duration_ms"] = (
            status.get("update_timestamp_ms", 0) - status.get("creation_timestamp_ms", 0)
            if status.get("update_timestamp_ms") and status.get("creation_timestamp_ms") else None
        )
        if state in {"READY", "RUNNING"}:
            task["status"] = state
        elif state == "COMPLETED" or asset_exists(task["asset_id"]):
            task["status"] = "REMOTE_COMPLETED"
            task["completed_at_utc"] = task.get("completed_at_utc") or now()
        elif state in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
            task["error"] = status.get("error_message")
            retryable = any(x in str(task["error"]).lower() for x in ["internal", "timeout", "429", "quota", "unavailable"])
            task["status"] = "FAILED_RETRYABLE" if retryable and int(task["attempts"]) < MAX_ATTEMPTS else "FAILED_BLOCKED"


def expected_rows(task: dict) -> int:
    return int(task["new_export_cell_count"]) if task["source"] == "OBSERVED_MONTHLY" else 500


def expected_scene_count(task: dict) -> int | None:
    if task["source"] == "OBSERVED_MONTHLY":
        return None
    if task["source"] == "HISTORICAL_ERA5":
        return int(task["scene_count"])
    return len(scenes_2025(int(task["year"]), int(task["month"])))


def qc_frame(task: dict, frame: pd.DataFrame) -> tuple[bool, str]:
    expected = expected_rows(task)
    if len(frame) != expected or frame.cell_id.astype(str).nunique() != expected:
        return False, f"row/cell count mismatch: rows={len(frame)} unique={frame.cell_id.astype(str).nunique()} expected={expected}"
    if task["source"] != "OBSERVED_MONTHLY":
        count = expected_scene_count(task)
        expected_prefixes = {f"s{i:03d}" for i in range(count)}
        found = {str(c).split("_")[0] for c in frame.columns if re.match(r"^s\d{3}_", str(c))}
        if found != expected_prefixes:
            return False, f"wide scene index mismatch: {len(found)} != {count}"
    if task["source"] in {"SCENE_ERA5", "HISTORICAL_ERA5"}:
        if not frame.accumulation_semantics.eq("CATALOG_HOURLY_INTERVALS_ENDING_NO_LATER_THAN_CUTOFF").all():
            return False, "ERA5 accumulation semantics mismatch"
    area = pd.to_numeric(frame.analysis_geometry_area_m2, errors="coerce")
    if area.isna().any() or (area <= 0).any():
        return False, "invalid analysis geometry area"
    return True, "PASS"


def download_completed(registry: dict) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for task in registry["tasks"]:
        if task["status"] not in {"REMOTE_COMPLETED", "DOWNLOAD_RETRY_PENDING"}:
            continue
        csv_path = RAW / f"{task['task_key']}.csv"
        if not csv_path.exists():
            part = csv_path.with_suffix(".csv.part")
            try:
                url = ee.FeatureCollection(task["asset_id"]).getDownloadURL(filetype="CSV")
                with urlopen(url, timeout=900) as response, part.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                part.replace(csv_path)
                task["download_error"] = None
            except (HTTPError, URLError, TimeoutError, ConnectionError, OSError) as exc:
                part.unlink(missing_ok=True)
                attempts = int(task.get("download_attempts") or 0) + 1
                task.update(download_attempts=attempts, download_error=f"{type(exc).__name__}: {exc}")
                task["status"] = "FAILED_BLOCKED" if attempts >= 6 else "DOWNLOAD_RETRY_PENDING"
                continue
        frame = pd.read_csv(csv_path)
        passed, reason = qc_frame(task, frame)
        if not passed:
            task.update(status="FAILED_BLOCKED", error=f"QC failed: {reason}")
            continue
        parquet = RAW / f"{task['task_key']}.parquet"
        frame.to_parquet(parquet, index=False)
        task.update(
            status="QC_COMPLETED",
            download_path=str(parquet.relative_to(ROOT)),
            download_bytes=csv_path.stat().st_size,
            parquet_bytes=parquet.stat().st_size,
            sha256=sha256(parquet),
            row_count=len(frame),
            qc_status=reason,
            qc_completed_at_utc=now(),
        )


def select_scope(registry: dict, scope: str) -> list[dict]:
    if scope == "stage-a1":
        return [x for x in registry["tasks"] if x["stage"] == "A1"]
    if scope == "stage-a2":
        return [x for x in registry["tasks"] if x["stage"] == "A2"]
    if scope == "target-first":
        return [x for x in registry["tasks"] if x["stage"] == "B_TARGET_FIRST"]
    if scope == "era5-2025":
        return [x for x in registry["tasks"] if x["stage"] == "B_ERA5_2025"]
    if scope == "era5-historical":
        return [x for x in registry["tasks"] if x["stage"] == "B_ERA5_HISTORICAL"]
    raise ValueError(scope)


def a1_gate(registry: dict) -> tuple[bool, str]:
    tasks = select_scope(registry, "stage-a1")
    if not all(x["status"] == "QC_COMPLETED" for x in tasks):
        return False, "Stage A1 has not completed 12/12 QC tasks"
    eecu = sum(float(x.get("batch_eecu_usage_seconds") or 0) for x in tasks)
    if eecu <= 0:
        return False, "Stage A1 actual EECU metadata unavailable"
    if eecu > OBSERVED_A1_HIGH_EECU_SECONDS:
        return False, f"Stage A1 EECU {eecu:.3f} exceeds frozen high gate {OBSERVED_A1_HIGH_EECU_SECONDS:.3f}"
    projected = eecu * 4
    if projected > OBSERVED_TOTAL_HIGH_EECU_SECONDS:
        return False, f"Observed projection {projected:.3f} exceeds total high gate {OBSERVED_TOTAL_HIGH_EECU_SECONDS:.3f}"
    return True, f"PASS actual_a1_eecu={eecu:.3f} projected_four_chunks={projected:.3f}"


def dependency_gate(registry: dict, scope: str) -> tuple[bool, str]:
    if scope == "stage-a2":
        cost_pass, cost_reason = a1_gate(registry)
        audit_path = OUT / "observed_stage_a1_audit.json"
        if not audit_path.exists():
            return False, f"{cost_reason}; Stage A1 structural audit is missing"
        audit = read_json(audit_path)
        data_pass = audit.get("status") == "PASS_STAGE_GATE"
        return cost_pass and data_pass, f"cost={cost_reason}; data={audit.get('status')}"
    if scope == "era5-2025":
        required = select_scope(registry, "target-first")
        return (all(x["status"] == "QC_COMPLETED" for x in required), "Target-first 2025 tasks must pass before ERA5 2025")
    return True, "PASS"


def submit_one(registry: dict, targets: list[dict]) -> int:
    if active_count(registry):
        return 0
    ensure_asset_folder()
    keys = {x["task_key"] for x in targets}
    for task in registry["tasks"]:
        if task["task_key"] not in keys or task["status"] not in {"PENDING", "FAILED_RETRYABLE"}:
            continue
        if task["source"] in {"SCENE_S1", "SCENE_S2"} or int(task["year"]) >= 2026:
            raise RuntimeError(f"Prohibited task rejected: {task['task_key']}")
        if asset_exists(task["asset_id"]):
            task["status"] = "REMOTE_COMPLETED"
            return 0
        collection = collection_for(task)
        attempt = int(task["attempts"]) + 1
        description = task["description"] if attempt == 1 else f"{task['description']}_a{attempt}"
        export = ee.batch.Export.table.toAsset(collection=collection, description=description, assetId=task["asset_id"])
        export.start()
        task.update(
            status="SUBMITTED", remote_state="READY", task_id=export.id,
            attempts=attempt, active_description=description,
            submitted_at_utc=now(), error=None,
        )
        return 1
    return 0


def summary(registry: dict) -> dict:
    statuses = pd.Series([x["status"] for x in registry["tasks"]]).value_counts().to_dict()
    return {
        "planned": MAX_TASKS,
        "statuses": statuses,
        "submitted_unique": sum(bool(x.get("task_id")) for x in registry["tasks"]),
        "qc_completed": sum(x["status"] == "QC_COMPLETED" for x in registry["tasks"]),
        "failed_blocked": sum(x["status"] == "FAILED_BLOCKED" for x in registry["tasks"]),
        "eecu_seconds": sum(float(x.get("batch_eecu_usage_seconds") or 0) for x in registry["tasks"]),
        "download_bytes": sum(int(x.get("download_bytes") or 0) for x in registry["tasks"]),
    }


def run_scope(scope: str, max_runtime_minutes: int, poll_seconds: int) -> dict:
    initialize()
    frozen_inputs()
    registry = load_registry()
    allowed, reason = dependency_gate(registry, scope)
    if not allowed:
        return summary(registry) | {"status": "BLOCKED_DEPENDENCY_GATE", "scope": scope, "blocker": reason}
    targets = select_scope(registry, scope)
    state = read_json(STATE) if STATE.exists() else {"phase": 18, "continuation": True, "created_at_utc": now()}
    deadline = time.monotonic() + max_runtime_minutes * 60 if max_runtime_minutes else None
    while True:
        refresh(registry)
        download_completed(registry)
        blocked = [x for x in targets if x["status"] == "FAILED_BLOCKED"]
        if blocked:
            state.update(status="PAUSED_BLOCKED", scope=scope, blocker=[{"task_key": x["task_key"], "error": x.get("error")} for x in blocked])
            save_registry(registry, state)
            return summary(registry) | {"status": state["status"], "blocker": state["blocker"]}
        if all(x["status"] == "QC_COMPLETED" for x in targets):
            state.update(status=f"{scope.upper()}_COMPLETED", scope=scope, completed_at_utc=now())
            save_registry(registry, state)
            result = summary(registry) | {"status": state["status"]}
            if scope == "stage-a1":
                result["stage_a1_gate"] = a1_gate(registry)
            return result
        submit_one(registry, targets)
        state.update(status="RUNNING", scope=scope)
        save_registry(registry, state)
        print(json.dumps(summary(registry)), flush=True)
        if deadline and time.monotonic() >= deadline:
            state["status"] = "PAUSED_RUNTIME_LIMIT"
            save_registry(registry, state)
            return summary(registry) | {"status": state["status"]}
        time.sleep(max(10, poll_seconds))


def remote_preflight() -> dict:
    initialize()
    manifest, historical = frozen_inputs()
    registry = load_registry()
    old = read_json(OLD_REGISTRY)
    remote_tasks = ee.data.getTaskList()
    remote_descriptions = {x.get("description") for x in remote_tasks}
    duplicate_descriptions = sorted({x["description"] for x in registry["tasks"]} & remote_descriptions)
    duplicate_assets = [x["asset_id"] for x in registry["tasks"] if asset_exists(x["asset_id"])]
    active = [x for x in remote_tasks if x.get("state") in {"READY", "RUNNING"}]
    old_resource = []
    for task in old["tasks"]:
        if task.get("task_id") and task.get("status") == "QC_COMPLETED":
            raw = ee.data.getTaskStatus(task["task_id"])[0]
            old_resource.append({
                "task_key": task["task_key"], "task_id": task["task_id"],
                "state": raw.get("state"),
                "batch_eecu_usage_seconds": raw.get("batch_eecu_usage_seconds"),
                "batch_eecu_field_present": "batch_eecu_usage_seconds" in raw,
                "duration_ms": raw.get("update_timestamp_ms", 0) - raw.get("creation_timestamp_ms", 0)
                    if raw.get("update_timestamp_ms") and raw.get("creation_timestamp_ms") else None,
            })
    checks = {
        "authentication": True,
        "project": PROJECT,
        "master_sha256": sha256(MASTER) == EXPECTED_MASTER,
        "task_ceiling": len(registry["tasks"]) == MAX_TASKS,
        "active_remote_tasks_zero": len(active) == 0,
        "duplicate_descriptions_zero": len(duplicate_descriptions) == 0,
        "duplicate_assets_zero": len(duplicate_assets) == 0,
        "asset_root_visible": asset_exists(f"projects/{PROJECT}/assets"),
        "no_s1_s2": not any(x["source"] in {"SCENE_S1", "SCENE_S2"} for x in registry["tasks"]),
        "no_2026": not any(int(x["year"]) >= 2026 for x in registry["tasks"]),
        "historical_59": len(historical["scene_records"]) == 59,
        "not_submitted": sum(bool(x.get("task_id")) for x in registry["tasks"]) == 0,
    }
    status = "PASS_READY_TO_EXECUTE_SEQUENTIALLY" if all(v is True or isinstance(v, str) for v in checks.values()) and not duplicate_assets and not duplicate_descriptions and not active else "FAIL_STOP"
    payload = {
        "status": status,
        "generated_at_utc": now(),
        "checks": checks,
        "remote_active_tasks": active,
        "duplicate_descriptions": duplicate_descriptions,
        "duplicate_assets": duplicate_assets,
        "old_completed_task_resource_metadata": old_resource,
        "resource_accounting": {
            "units": "batch_eecu_usage_seconds as returned by Earth Engine task metadata",
            "observed_stage_a1_high_gate": OBSERVED_A1_HIGH_EECU_SECONDS,
            "observed_total_high_gate": OBSERVED_TOTAL_HIGH_EECU_SECONDS,
            "warning": "Prior canary actual EECU and Phase17 planning bounds are reported separately; heterogeneous task costs are not treated as interchangeable.",
            "historical_era5_high_before_first_task": "NOT_ESTIMABLE",
        },
        "manifest_sha256": sha256(MANIFEST_PATH),
        "new_tasks_submitted": 0,
    }
    write_json(OUT / "continuation_remote_preflight.json", payload)
    write_json(OUT / "prior_task_resource_metadata.json", {"records": old_resource, "generated_at_utc": now()})
    return payload


def status() -> dict:
    initialize()
    registry = load_registry()
    refresh(registry)
    download_completed(registry)
    save_registry(registry, read_json(STATE) if STATE.exists() else {"phase": 18, "continuation": True, "status": "STATUS"})
    return summary(registry)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preflight", "stage-a1", "stage-a2", "target-first", "era5-2025", "era5-historical", "status"])
    parser.add_argument("--max-runtime-minutes", type=int, default=60)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    if args.action == "preflight":
        result = remote_preflight()
    elif args.action == "status":
        result = status()
    else:
        result = run_scope(args.action, args.max_runtime_minutes, args.poll_seconds)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("status") not in {"FAIL_STOP", "PAUSED_BLOCKED"} and not result.get("failed_blocked") else 2


if __name__ == "__main__":
    raise SystemExit(main())
