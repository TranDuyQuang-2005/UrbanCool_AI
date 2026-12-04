"""Execute exactly the 12 approved Phase-17 held-out predictor tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import ee
import numpy as np
import pandas as pd

from scripts.resume_phase17_gee_pilot import (
    PROJECT, load_grid, month_bounds, null_geometry, s1_task, era5_task,
)


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
RAW = ROOT / "data" / "pilot" / "phase17_data_recovery" / "holdout_predictor_raw_tasks"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
PROPOSAL = REPORT / "supplemental_predictor_manifest.json"
FROZEN = REPORT / "frozen_candidate_contract.json"
EXECUTION = REPORT / "supplemental_predictor_execution_manifest.json"
REGISTRY = REPORT / "supplemental_predictor_task_registry.json"
STATE = REPORT / "supplemental_predictor_execution_state.json"
PREFLIGHT = REPORT / "supplemental_predictor_preflight.json"
RESOURCE = REPORT / "supplemental_predictor_resource_usage.json"
ASSET_FOLDER = f"projects/{PROJECT}/assets/phase17_holdout_predictors"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
MONTHS = [1, 4, 7, 10]
SOURCES = ["SENTINEL1", "SENTINEL2_SR", "ERA5LAND_HOURLY"]
MAX_ACTIVE = 2
MAX_ATTEMPTS = 3
TERMINAL = {"QC_COMPLETED", "FAILED_BLOCKED"}
NUMERIC_FIELDS = {
    "SENTINEL1": ["asc_scene_count", "desc_scene_count", "s1_vv_asc_db", "s1_vh_asc_db", "s1_vv_minus_vh_asc_db", "s1_angle_asc_deg", "s1_obs_asc", "s1_vv_desc_db", "s1_vh_desc_db", "s1_vv_minus_vh_desc_db", "s1_angle_desc_deg", "s1_obs_desc"],
    "SENTINEL2_SR": ["s2_scene_count", "s2_ndvi", "s2_ndbi", "s2_ndmi", "s2_mndwi", "s2_clear_obs"],
    "ERA5LAND_HOURLY": ["image_count", "era5_air2m_c", "era5_dewpoint2m_c", "era5_skin_c", "era5_soil_water_l1", "era5_solar_month_j_m2", "era5_wind10m_ms", "era5_precip_month_m", "era5_hour_count", "era5_pixel_x", "era5_pixel_y"],
}


def now(): return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(b)
    return h.hexdigest().upper()


def read_json(path: Path): return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    tmp.replace(path)


def initialize(): ee.Initialize(project=PROJECT)


def asset_exists(asset_id: str) -> bool:
    try: ee.data.getAsset(asset_id); return True
    except Exception: return False


def verify_scope() -> dict:
    if sha(MASTER) != EXPECTED_MASTER: raise RuntimeError("Master checksum changed")
    proposal = read_json(PROPOSAL); frozen = read_json(FROZEN)
    checks = {
        "proposal_not_previously_submitted": proposal["submission_performed"] is False,
        "proposal_exact_12": proposal["logical_task_count"] == 12,
        "proposal_sources": proposal["minimum_required_sources"] == SOURCES,
        "proposal_periods": proposal["periods"] == ["2024-01", "2024-04", "2024-07", "2024-10"],
        "candidate_frozen": frozen["status"] == "FROZEN_BEFORE_HELDOUT_PREDICTOR_RETRIEVAL",
        "master_unchanged": True,
    }
    if not all(checks.values()): raise RuntimeError(f"Scope lock failed: {checks}")
    return checks


def s2_only_task(grid: ee.FeatureCollection, year: int, month: int) -> ee.FeatureCollection:
    start, end = month_bounds(year, month)
    raw = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(grid.geometry()).filterDate(start, end)
    def prep(image):
        scl = image.select("SCL")
        clear = (scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11)))
        green = image.select("B3").multiply(.0001); red = image.select("B4").multiply(.0001)
        nir = image.select("B8").multiply(.0001); swir1 = image.select("B11").multiply(.0001)
        return ee.Image.cat([
            nir.subtract(red).divide(nir.add(red)).rename("s2_ndvi"),
            swir1.subtract(nir).divide(swir1.add(nir)).rename("s2_ndbi"),
            nir.subtract(swir1).divide(nir.add(swir1)).rename("s2_ndmi"),
            green.subtract(swir1).divide(green.add(swir1)).rename("s2_mndwi"),
        ]).updateMask(clear)
    p = raw.map(prep)
    image = p.median().addBands(p.select("s2_ndvi").count().rename("s2_clear_obs"))
    reduced = image.reduceRegions(grid, ee.Reducer.mean(), 20, "EPSG:32648", tileScale=4)
    return null_geometry(reduced, source="SENTINEL2_SR", row_kind="MONTHLY", year=year, month=month, s2_scene_count=raw.size(), dynamic_world_included=False)


def stable_numeric_schema(fc: ee.FeatureCollection, source: str) -> ee.FeatureCollection:
    """Preserve null columns in EE table exports without inventing measurements."""
    fields = NUMERIC_FIELDS[source]
    def normalize(feature):
        feature = ee.Feature(feature); names = feature.propertyNames(); out = feature
        for field in fields:
            out = out.set(field, ee.Algorithms.If(names.contains(field), feature.get(field), -9999))
        return out
    return fc.map(normalize)


def collection(source: str, grid, year: int, month: int):
    if source == "SENTINEL1": fc = s1_task(grid, year, month)
    elif source == "SENTINEL2_SR": fc = s2_only_task(grid, year, month)
    elif source == "ERA5LAND_HOURLY": fc = era5_task(grid, year, month)
    else: raise ValueError(source)
    return stable_numeric_schema(fc, source)


def task_key(source: str, month: int) -> str:
    short = {"SENTINEL1": "S1", "SENTINEL2_SR": "S2", "ERA5LAND_HOURLY": "ERA5"}[source]
    return f"P17HP_{short}_2024{month:02d}"


def initial_registry():
    verify_scope(); tasks = []
    for source in SOURCES:
        for month in MONTHS:
            key = task_key(source, month)
            tasks.append({"task_key": key, "source": source, "year": 2024, "month": month, "asset_id": f"{ASSET_FOLDER}/{key}", "description": key,
                          "status": "PENDING", "attempts": 0, "max_attempts": MAX_ATTEMPTS, "task_id": None, "remote_state": None, "error": None,
                          "canary": month == 1, "submitted_at_utc": None, "completed_at_utc": None, "download_path": None, "sha256": None,
                          "row_count": None, "batch_eecu_usage_seconds": None, "duration_ms": None, "download_bytes": None})
    return {"phase": 17, "scope": "APPROVED_HELDOUT_PREDICTORS_12_ONLY", "project": PROJECT, "asset_folder": ASSET_FOLDER,
            "created_at_utc": now(), "max_active": MAX_ACTIVE, "max_attempts": MAX_ATTEMPTS, "tasks": tasks}


def load_registry():
    if not REGISTRY.exists(): write_json(REGISTRY, initial_registry())
    r = read_json(REGISTRY); expected = {task_key(s, m) for s in SOURCES for m in MONTHS}
    if len(r["tasks"]) != 12 or {x["task_key"] for x in r["tasks"]} != expected: raise RuntimeError("Registry exceeds or differs from approved 12-task scope")
    return r


def save(r, state=None):
    r["updated_at_utc"] = now(); write_json(REGISTRY, r)
    if state is not None: state["updated_at_utc"] = now(); write_json(STATE, state)


def ensure_folder():
    if not asset_exists(ASSET_FOLDER): ee.data.createAsset({"type": "FOLDER"}, ASSET_FOLDER)


def preflight():
    initialize(); checks = verify_scope(); grid = load_grid(limit=2)
    config = ee.data.getProjectConfig(); quota = ee.data.getAssetRootQuota(f"projects/{PROJECT}/assets"); remote = ee.data.getTaskList()
    active = [x for x in remote if x.get("state") in {"READY", "RUNNING"}]
    schemas = {}; scene_counts = {}
    for source in SOURCES:
        fc = collection(source, grid, 2024, 1).limit(2); info = fc.getInfo()["features"]
        props = sorted({k for f in info for k, v in f.get("properties", {}).items() if v is not None})
        schemas[source] = props; scene_counts[source] = {k: info[0]["properties"].get(k) for k in props if "scene_count" in k or "image_count" in k}
    required = {
        "SENTINEL1": set(["s1_vv_asc_db", "s1_vh_asc_db", "s1_vv_minus_vh_asc_db", "s1_angle_asc_deg", "s1_vv_desc_db", "s1_vh_desc_db", "s1_vv_minus_vh_desc_db", "s1_angle_desc_deg"]),
        "SENTINEL2_SR": set(["s2_ndvi", "s2_ndbi", "s2_ndmi", "s2_mndwi", "s2_clear_obs"]),
        "ERA5LAND_HOURLY": set(["era5_air2m_c", "era5_dewpoint2m_c", "era5_skin_c", "era5_soil_water_l1", "era5_solar_month_j_m2", "era5_wind10m_ms", "era5_precip_month_m"]),
    }
    schema_ok = {s: required[s].issubset(schemas[s]) for s in SOURCES}
    payload = {"status": "PASS" if all(schema_ok.values()) and config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY" and not active else "FAIL",
               "checked_at_utc": now(), "project": PROJECT, "registration_state": config.get("registrationState"), "quota": quota,
               "active_remote_tasks": [{"id": x.get("id"), "description": x.get("description"), "state": x.get("state")} for x in active],
               "scope_checks": checks, "schemas": schemas, "schema_checks": schema_ok, "scene_counts_sample": scene_counts,
               "asset_export_permission_prior_evidence": True, "local_free_bytes": shutil.disk_usage(ROOT).free,
               "proposal_sha256": sha(PROPOSAL), "frozen_candidate_sha256": sha(FROZEN), "master_sha256": sha(MASTER),
               "credential_material_logged": False}
    write_json(PREFLIGHT, payload)
    if payload["status"] != "PASS": raise RuntimeError(f"Preflight failed: {payload}")
    write_json(EXECUTION, {"status": "APPROVED_SCOPE_LOCKED_PREFLIGHT_PASS", "created_at_utc": now(), "logical_tasks": 12, "sources": SOURCES, "months": [f"2024-{m:02d}" for m in MONTHS], "cells": 500,
                           "proposal_sha256": sha(PROPOSAL), "frozen_candidate_sha256": sha(FROZEN), "preflight_sha256": sha(PREFLIGHT), "submission_authorized_by_user": True})
    return payload


def refresh(r):
    remote = {x.get("id"): x for x in ee.data.getTaskList()}
    for t in r["tasks"]:
        if t["status"] in TERMINAL: continue
        if not t.get("task_id"):
            match = [x for x in remote.values() if x.get("description") == t.get("active_description", t["description"])]
            if match: t["task_id"] = match[0]["id"]
        if not t.get("task_id"):
            if asset_exists(t["asset_id"]): t["status"] = "REMOTE_COMPLETED"
            continue
        s = ee.data.getTaskStatus(t["task_id"])[0]; state = s.get("state"); t["remote_state"] = state
        t["batch_eecu_usage_seconds"] = s.get("batch_eecu_usage_seconds"); t["duration_ms"] = s.get("duration_ms")
        if state in {"READY", "RUNNING"}: t["status"] = state
        elif state == "COMPLETED" or asset_exists(t["asset_id"]): t["status"] = "REMOTE_COMPLETED"; t["completed_at_utc"] = t.get("completed_at_utc") or now()
        elif state in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
            t["error"] = s.get("error_message"); retryable = any(x in str(t["error"]).lower() for x in ["internal", "timeout", "429", "quota", "unavailable"])
            t["status"] = "FAILED_RETRYABLE" if retryable and t["attempts"] < MAX_ATTEMPTS else "FAILED_BLOCKED"


def download(r):
    RAW.mkdir(parents=True, exist_ok=True)
    for t in r["tasks"]:
        if t["status"] != "REMOTE_COMPLETED": continue
        csv = RAW / f"{t['task_key']}.csv"
        if not csv.exists():
            part = csv.with_suffix(".csv.part"); url = ee.FeatureCollection(t["asset_id"]).getDownloadURL(filetype="CSV")
            with urlopen(url, timeout=600) as response, part.open("wb") as stream: shutil.copyfileobj(response, stream)
            part.replace(csv)
        frame = pd.read_csv(csv, dtype={"cell_id": str}).replace(-9999, np.nan)
        if len(frame) != 500 or frame.cell_id.nunique() != 500 or not frame.row_kind.eq("MONTHLY").all():
            t["status"] = "FAILED_BLOCKED"; t["error"] = f"Output QC failed rows={len(frame)} cells={frame.cell_id.nunique()}"; continue
        parquet = RAW / f"{t['task_key']}.parquet"; frame.to_parquet(parquet, index=False)
        t.update(status="QC_COMPLETED", download_path=str(parquet.relative_to(ROOT)), sha256=sha(parquet), row_count=len(frame), download_bytes=csv.stat().st_size, qc_completed_at_utc=now())


def submit(r, canary_only):
    ensure_folder(); capacity = MAX_ACTIVE - sum(t["status"] in {"SUBMITTED", "READY", "RUNNING"} for t in r["tasks"])
    if capacity <= 0: return 0
    grid = None; n = 0
    for t in r["tasks"]:
        if n >= capacity: break
        if canary_only and not t["canary"]: continue
        if t["status"] not in {"PENDING", "FAILED_RETRYABLE"}: continue
        if asset_exists(t["asset_id"]): t["status"] = "REMOTE_COMPLETED"; continue
        grid = grid or load_grid(); attempt = t["attempts"] + 1
        desc = t["description"] if attempt == 1 else f"{t['description']}_a{attempt}"
        export = ee.batch.Export.table.toAsset(collection=collection(t["source"], grid, t["year"], t["month"]), description=desc, assetId=t["asset_id"])
        export.start(); t.update(status="SUBMITTED", task_id=export.id, remote_state="READY", attempts=attempt, active_description=desc, submitted_at_utc=now(), error=None); n += 1
    return n


def summary(r):
    counts = pd.Series([t["status"] for t in r["tasks"]]).value_counts().to_dict()
    return {"planned": 12, "statuses": counts, "submitted": sum(t["attempts"] > 0 for t in r["tasks"]), "completed": sum(t["status"] == "QC_COMPLETED" for t in r["tasks"]), "failed": sum(t["status"] == "FAILED_BLOCKED" for t in r["tasks"]), "eecu_seconds": sum(float(t.get("batch_eecu_usage_seconds") or 0) for t in r["tasks"]), "download_bytes": sum(int(t.get("download_bytes") or 0) for t in r["tasks"])}


def resource_report(r):
    rows = [{k: t.get(k) for k in ["task_key", "source", "year", "month", "task_id", "status", "attempts", "batch_eecu_usage_seconds", "duration_ms", "download_bytes", "row_count", "sha256"]} for t in r["tasks"]]
    payload = {"status": "COMPLETE" if all(t["status"] == "QC_COMPLETED" for t in r["tasks"]) else "PARTIAL", "generated_at_utc": now(), **summary(r), "tasks": rows,
               "historical_estimate_eecu_seconds": read_json(PROPOSAL)["estimated_eecu_seconds"], "local_peak_ram_bytes": None, "note": "Peak local RAM is captured by the wrapper/reporting process when instrumented; remote RAM is unavailable."}
    write_json(RESOURCE, payload)


def run(canary_only, max_minutes, poll):
    initialize(); verify_scope(); r = load_registry(); state = read_json(STATE) if STATE.exists() else {"status": "STARTED", "created_at_utc": now()}
    deadline = time.monotonic() + max_minutes * 60
    while True:
        refresh(r); download(r); resource_report(r)
        target = [t for t in r["tasks"] if t["canary"]] if canary_only else r["tasks"]
        blocked = [t for t in target if t["status"] == "FAILED_BLOCKED"]
        if blocked: state["status"] = "PAUSED_BLOCKED"; state["blockers"] = blocked; save(r, state); return summary(r) | {"scheduler_status": state["status"]}
        if all(t["status"] == "QC_COMPLETED" for t in target): state["status"] = "CANARY_COMPLETED" if canary_only else "ALL_COMPLETED"; save(r, state); resource_report(r); return summary(r) | {"scheduler_status": state["status"]}
        submit(r, canary_only); state["status"] = "RUNNING_CANARY" if canary_only else "RUNNING_ALL"; save(r, state); print(json.dumps(summary(r)), flush=True)
        if time.monotonic() >= deadline: state["status"] = "PAUSED_RUNTIME_LIMIT"; save(r, state); return summary(r) | {"scheduler_status": state["status"]}
        time.sleep(max(10, poll))


def main():
    p = argparse.ArgumentParser(); p.add_argument("action", choices=["preflight", "canary", "run", "status"]); p.add_argument("--max-runtime-minutes", type=int, default=30); p.add_argument("--poll-seconds", type=int, default=20); a = p.parse_args()
    if a.action == "preflight": result = preflight()
    elif a.action in {"canary", "run"}: result = run(a.action == "canary", a.max_runtime_minutes, a.poll_seconds)
    else:
        initialize(); r = load_registry(); refresh(r); download(r); save(r); resource_report(r); result = summary(r)
    print(json.dumps(result, ensure_ascii=False, indent=2)); return 0 if result.get("status", "PASS") != "FAIL" and not result.get("failed") else 2


if __name__ == "__main__": raise SystemExit(main())
