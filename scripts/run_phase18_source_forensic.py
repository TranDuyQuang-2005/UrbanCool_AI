"""Bounded five-target Phase 18 Landsat source-forensic execution.

This runner is intentionally isolated from the completed annual registry.  It
can only submit the five targets frozen in ``source_forensic_manifest.json``;
it uses one active task, never overwrites an asset, and accounts every remote
attempt against a separate 25 EECU-s ceiling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import ee
import geopandas as gpd
import pandas as pd

from run_phase18_continuation import clipped_grid
from run_phase18_controlled import qa5_image, scene_target_rows


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
PROJECT = "urbancool-ai-huit-2026"
PROPOSAL = OUT / "lst_remote_forensic_proposal.json"
MANIFEST = OUT / "source_forensic_manifest.json"
STATE = OUT / "source_forensic_execution_state.json"
USAGE = OUT / "source_forensic_resource_usage.json"
RAW = OUT / "source_forensic_raw"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
ASSET_FOLDER = f"projects/{PROJECT}/assets/phase18_source_forensic_20261128"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
CANARY = ("1367_1915", 2025, 10)
EXPECTED_TARGETS = {
    ("1367_1915", 2025, 10), ("1493_2327", 2025, 5),
    ("1494_2328", 2025, 5), ("1490_2357", 2025, 6),
    ("1444_2334", 2025, 7),
}
BANDS = ["ST_B10", "QA_PIXEL", "QA_RADSAT", "ST_QA", "ST_EMIS", "ST_EMSD", "ST_CDIST"]
MAX_TASKS = 5
MAX_ATTEMPTS = 1
MAX_ACTIVE = 1
TOTAL_EECU = 25.0
PER_ATTEMPT_EECU = 5.0
PREFIX = "p18srcforensic_"
FILL = -999999


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    os.replace(temp, path)


def initialize() -> None:
    ee.Initialize(project=PROJECT)


def asset_exists(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except ee.EEException as exc:
        if "not found" in str(exc).lower() or "does not exist" in str(exc).lower():
            return False
        raise


def task_key(cell_id: str, year: int, month: int) -> str:
    return f"{PREFIX}{cell_id}_{year}{month:02d}"


def prepare() -> dict:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master SHA-256 changed")
    # Once frozen, the manifest is immutable so its checksum remains a stable
    # registry foreign key across preflight/reconcile/resume invocations.
    if MANIFEST.exists():
        frozen = read_json(MANIFEST)
        frozen_targets = {(str(x["cell_id"]), int(x["year"]), int(x["month"])) for x in frozen.get("tasks", [])}
        if (frozen.get("master_sha256") != EXPECTED_MASTER or frozen_targets != EXPECTED_TARGETS
                or len(frozen.get("tasks", [])) != MAX_TASKS):
            raise RuntimeError("Existing forensic manifest failed immutable scope validation")
        if STATE.exists() and read_json(STATE).get("manifest_sha256") != sha256(MANIFEST):
            raise RuntimeError("Existing forensic state belongs to a different manifest")
        return frozen
    proposal = read_json(PROPOSAL)
    if len(proposal.get("tasks", [])) != MAX_TASKS:
        raise RuntimeError("Proposal is not exactly five tasks")
    actual = {(str(x["cell_id"]), int(x["year"]), int(x["month"])) for x in proposal["tasks"]}
    if actual != EXPECTED_TARGETS:
        raise RuntimeError(f"Forensic scope changed: {sorted(actual)}")
    tasks = []
    for source in proposal["tasks"]:
        cell = str(source["cell_id"]); year = int(source["year"]); month = int(source["month"])
        frame = clipped_grid([cell]).to_crs(32648).iloc[0]
        scenes = [str(x) for x in source["scene_ids"]]
        key = task_key(cell, year, month)
        tasks.append({
            "task_key": key, "cell_id": cell, "year": year, "month": month,
            "priority": 0 if (cell, year, month) == CANARY else 1,
            "scene_ids": scenes, "scene_count": len(scenes), "bands": BANDS,
            "analysis_geometry_source": "hcm_2025_grid_500m.parquet intersection hcm_2025_boundary.parquet",
            "analysis_geometry_crs": "EPSG:32648",
            "analysis_geometry_hash": hashlib.sha256(frame.geometry.wkb).hexdigest().upper(),
            "analysis_geometry_area_m2": float(frame.geometry.area),
            "asset_id": f"{ASSET_FOLDER}/{key}",
            "output_schema": {
                "row_kinds": ["SOURCE_PIXEL", "MONTHLY_MEDIAN_PIXEL", "SCENE_TARGET_QA5"],
                "raw_bands": BANDS,
                "derived": ["lst_c", "qa5_valid", "pixel_x", "pixel_y", "pixel_area_m2", "projection_crs", "projection_transform"],
            },
        })
    tasks.sort(key=lambda x: (x["priority"], x["cell_id"]))
    manifest = {
        "status": "FROZEN_BEFORE_FORENSIC_SUBMISSION", "created_at_utc": now(),
        "project": PROJECT, "master_sha256": EXPECTED_MASTER,
        "scope": "five 2025 flagged cell-months only; no blind 2026; no historical tasks",
        "logical_task_limit": MAX_TASKS, "attempt_limit_per_task": MAX_ATTEMPTS,
        "concurrency": MAX_ACTIVE, "total_eecu_ceiling_s": TOTAL_EECU,
        "per_attempt_eecu_ceiling_s": PER_ATTEMPT_EECU,
        "canary_task_key": task_key(*CANARY), "tasks": tasks,
    }
    write_json(MANIFEST, manifest)
    if not STATE.exists():
        write_json(STATE, {
            "status": "PREPARED_NOT_SUBMITTED", "created_at_utc": now(), "updated_at_utc": now(),
            "manifest_sha256": sha256(MANIFEST), "project": PROJECT,
            "tasks": [{
                **{k: t[k] for k in ("task_key", "cell_id", "year", "month", "priority", "asset_id")},
                "status": "PENDING", "attempts": 0, "task_id": None, "remote_state": None,
                "batch_eecu_usage_seconds": None, "error": None, "attempt_history": [],
                "download_path": None, "download_sha256": None, "row_count": None,
            } for t in tasks],
        })
    elif read_json(STATE).get("manifest_sha256") != sha256(MANIFEST):
        raise RuntimeError("Existing forensic state belongs to a different manifest")
    save_usage(read_json(STATE))
    return manifest


def remote_tasks() -> list[dict]:
    values = []
    for item in ee.data.getTaskList():
        description = str(item.get("description") or "")
        if description.startswith(PREFIX):
            values.append(item)
    return values


def preflight() -> dict:
    manifest = prepare(); initialize()
    unique_scenes = sorted({scene for task in manifest["tasks"] for scene in task["scene_ids"]})
    scene_checks = []
    for scene_id in unique_scenes:
        image = ee.Image(scene_id)
        info = image.toDictionary(["system:id", "system:time_start", "PROCESSING_LEVEL", "LANDSAT_PRODUCT_ID"]).getInfo()
        bands = set(image.bandNames().getInfo())
        scene_checks.append({
            "scene_id": scene_id, "system_id": info.get("system:id"),
            "acquisition_time_ms": info.get("system:time_start"),
            "processing_level": info.get("PROCESSING_LEVEL"),
            "product_id": info.get("LANDSAT_PRODUCT_ID"),
            "required_bands_present": set(BANDS).issubset(bands),
        })
    local_state = read_json(STATE)
    status_by_key = {x["task_key"]: x for x in local_state["tasks"]}
    existing_assets = [t["asset_id"] for t in manifest["tasks"] if asset_exists(t["asset_id"])]
    collisions = [
        t["asset_id"] for t in manifest["tasks"]
        if t["asset_id"] in existing_assets and status_by_key[t["task_key"]].get("status") != "QC_COMPLETED"
    ]
    remotes = remote_tasks()
    recorded = {h.get("task_id") for t in read_json(STATE)["tasks"] for h in t.get("attempt_history", [])}
    hidden = [x for x in remotes if x.get("id") not in recorded]
    checks = {
        "master_sha": sha256(MASTER) == EXPECTED_MASTER,
        "exactly_five_tasks": len(manifest["tasks"]) == 5,
        "exact_targets": {(t["cell_id"], t["year"], t["month"]) for t in manifest["tasks"]} == EXPECTED_TARGETS,
        "all_2025_no_blind": all(t["year"] == 2025 for t in manifest["tasks"]),
        "unique_assets": len({t["asset_id"] for t in manifest["tasks"]}) == 5,
        "no_asset_collisions": not collisions,
        "no_hidden_forensic_remote_tasks": not hidden,
        "required_bands": all(t["bands"] == BANDS for t in manifest["tasks"]),
        "all_scenes_exist_l2sp_with_required_bands": all(
            x["system_id"] and x["processing_level"] == "L2SP" and x["required_bands_present"] for x in scene_checks
        ),
        "positive_geometry": all(t["analysis_geometry_area_m2"] > 0 for t in manifest["tasks"]),
    }
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL", "checked_at_utc": now(),
        "checks": checks, "asset_collisions": collisions,
        "recorded_completed_assets": [
            t["asset_id"] for t in manifest["tasks"]
            if t["asset_id"] in existing_assets and status_by_key[t["task_key"]].get("status") == "QC_COMPLETED"
        ],
        "forensic_remote_task_count": len(remotes), "hidden_remote_tasks": hidden,
        "unique_scene_count": len(unique_scenes), "scene_checks": scene_checks,
        "manifest_sha256": sha256(MANIFEST),
    }
    write_json(OUT / "source_forensic_remote_preflight.json", result)
    if result["status"] != "PASS":
        raise RuntimeError(f"Forensic preflight failed: {result}")
    return result


def task_definition(key: str) -> dict:
    return next(x for x in read_json(MANIFEST)["tasks"] if x["task_key"] == key)


def geometry_for(task: dict):
    frame = clipped_grid([task["cell_id"]]).to_crs(4326).iloc[0]
    feature = ee.Feature(
        ee.Geometry(frame.geometry.__geo_interface__, proj="EPSG:4326", geodesic=False),
        {"cell_id": task["cell_id"], "analysis_geometry_hash": task["analysis_geometry_hash"],
         "analysis_geometry_area_m2": task["analysis_geometry_area_m2"]},
    )
    return feature


def source_pixel_rows(task: dict) -> ee.FeatureCollection:
    feature = geometry_for(task)
    sample_region = feature.geometry().bounds(1).buffer(50)
    rows = ee.FeatureCollection([])
    for scene_id in task["scene_ids"]:
        image = ee.Image(scene_id); projection = image.select("ST_B10").projection()
        raw = image.select(BANDS)
        raw_filled = raw.unmask(FILL, False)
        masks = raw.mask().unmask(0, False).rename([f"source_mask_{b}" for b in BANDS])
        qa = image.select("QA_PIXEL")
        base = qa.bitwiseAnd(63).eq(0).And(image.select("QA_RADSAT").eq(0)).And(image.select("ST_B10").gt(0))
        qa5 = base.And(image.select("ST_QA").multiply(0.01).lte(5))
        coords = ee.Image.pixelCoordinates(projection).rename(["pixel_x", "pixel_y"])
        stack = ee.Image.cat([
            raw_filled, masks, base.unmask(0).rename("base_valid"), qa5.unmask(0).rename("qa5_valid"),
            image.select("ST_B10").multiply(0.00341802).add(149).subtract(273.15).unmask(FILL).rename("lst_c"),
            ee.Image.pixelArea().rename("pixel_area_m2"), coords,
        ])
        sampled = stack.sample(region=sample_region, projection=projection, scale=30, geometries=True, tileScale=4)
        def tag(raw_feature, sid=scene_id, img=image, proj=projection):
            return ee.Feature(raw_feature).set({
                "row_kind": "SOURCE_PIXEL", "cell_id": task["cell_id"], "year": task["year"], "month": task["month"],
                "scene_id": sid, "acquisition_time_ms": img.get("system:time_start"),
                "processing_level": img.get("PROCESSING_LEVEL"), "product_id": img.get("LANDSAT_PRODUCT_ID"),
                "spacecraft": img.get("SPACECRAFT_ID"), "projection_crs": proj.crs(),
                "projection_transform": proj.transform(), "fill_value": FILL,
                "st_b10_scale": 0.00341802, "st_b10_offset_k": 149.0, "kelvin_to_c": -273.15,
                "analysis_geometry_hash": task["analysis_geometry_hash"],
            })
        rows = rows.merge(sampled.map(tag))
    return rows


def monthly_pixel_rows(task: dict) -> ee.FeatureCollection:
    feature = geometry_for(task); region = feature.geometry().bounds(1).buffer(50)
    images = ee.ImageCollection.fromImages([qa5_image(ee.Image(x)) for x in task["scene_ids"]])
    median = images.select("qa5_lst_c").median()
    count = images.select("qa5_lst_c").count().rename("valid_observation_count")
    projection = ee.Projection("EPSG:32648").atScale(30)
    coords = ee.Image.pixelCoordinates(projection).rename(["pixel_x", "pixel_y"])
    stack = ee.Image.cat([
        median.unmask(FILL).rename("monthly_median_lst_c"), median.mask().unmask(0).rename("monthly_valid"),
        count.unmask(0), ee.Image.pixelArea().rename("pixel_area_m2"), coords,
    ])
    sampled = stack.sample(region=region, projection=projection, scale=30, geometries=True, tileScale=4)
    def tag(raw_feature):
        return ee.Feature(raw_feature).set({
            "row_kind": "MONTHLY_MEDIAN_PIXEL", "cell_id": task["cell_id"], "year": task["year"], "month": task["month"],
            "scene_ids": "|".join(task["scene_ids"]), "scene_count": len(task["scene_ids"]),
            "projection_crs": "EPSG:32648", "projection_transform": projection.transform(),
            "aggregation": "PIXEL_TEMPORAL_MEDIAN_THEN_EXACT_LOCAL_POLYGON_INTERSECTION_WEIGHTED_SPATIAL_MEAN",
            "analysis_geometry_hash": task["analysis_geometry_hash"], "fill_value": FILL,
        })
    return sampled.map(tag)


def collection_for(task: dict) -> ee.FeatureCollection:
    feature = geometry_for(task)
    grid = ee.FeatureCollection([feature])
    return source_pixel_rows(task).merge(monthly_pixel_rows(task)).merge(
        scene_target_rows(grid, task["scene_ids"], task["year"], task["month"])
    )


def attempts(state: dict) -> list[dict]:
    return [h for t in state["tasks"] for h in t.get("attempt_history", [])]


def usage_summary(state: dict) -> dict:
    history = attempts(state); terminal = [h for h in history if h.get("remote_state") in {"COMPLETED", "FAILED", "CANCELLED"}]
    values = [float(h["batch_eecu_usage_seconds"]) for h in terminal if h.get("batch_eecu_usage_seconds") is not None]
    result = {
        "status": "FORENSIC_RESOURCE_ACCOUNTING", "updated_at_utc": now(),
        "logical_tasks": len(state["tasks"]), "attempts_submitted": len(history), "terminal_attempts": len(terminal),
        "task_status_counts": dict(Counter(t["status"] for t in state["tasks"])),
        "cumulative_eecu_s": sum(values), "remaining_eecu_s": TOTAL_EECU - sum(values),
        "maximum_attempt_eecu_s": max(values) if values else 0.0,
        "missing_terminal_eecu_attempts": sum(h.get("batch_eecu_usage_seconds") is None for h in terminal),
        "total_ceiling_eecu_s": TOTAL_EECU, "per_attempt_ceiling_eecu_s": PER_ATTEMPT_EECU,
    }
    return result


def save_usage(state: dict) -> dict:
    state["updated_at_utc"] = now(); write_json(STATE, state)
    result = usage_summary(state); write_json(USAGE, result); return result


def refresh(state: dict) -> None:
    for task in state["tasks"]:
        if not task.get("task_id") or task["status"] in {"QC_COMPLETED", "FAILED_BLOCKED"}:
            continue
        status = ee.data.getTaskStatus(task["task_id"])[0]
        remote = status.get("state"); eecu = status.get("batch_eecu_usage_seconds")
        task.update(remote_state=remote, batch_eecu_usage_seconds=eecu, error=status.get("error_message"))
        history = task.get("attempt_history", [])
        if history and history[-1].get("task_id") == task["task_id"]:
            history[-1].update(remote_state=remote, batch_eecu_usage_seconds=eecu,
                               error=status.get("error_message"), reconciled_at_utc=now())
        if remote in {"READY", "RUNNING"}: task["status"] = remote
        elif remote == "COMPLETED": task["status"] = "REMOTE_COMPLETED"
        elif remote in {"FAILED", "CANCELLED"}: task["status"] = "FAILED_BLOCKED"
    save_usage(state)


def download_and_qc(state: dict, record: dict) -> None:
    task = task_definition(record["task_key"])
    RAW.mkdir(parents=True, exist_ok=True)
    target = RAW / f"{task['task_key']}.csv"
    if not target.exists():
        url = ee.FeatureCollection(task["asset_id"]).getDownloadURL(filetype="CSV")
        with urlopen(url, timeout=300) as response, target.open("wb") as stream:
            stream.write(response.read())
    frame = pd.read_csv(target, low_memory=False)
    required = {"row_kind", "cell_id", "year", "month"} | set(BANDS)
    source = frame[frame.row_kind == "SOURCE_PIXEL"]
    monthly = frame[frame.row_kind == "MONTHLY_MEDIAN_PIXEL"]
    failures = []
    if not required.issubset(frame.columns): failures.append(f"missing columns {sorted(required-set(frame.columns))}")
    if source.empty or monthly.empty: failures.append("source or monthly pixel rows absent")
    expected_scenes = set(task["scene_ids"])
    all_scenes = set(frame.scene_id.dropna().astype(str))
    source_scenes = set(source.scene_id.dropna().astype(str))
    if all_scenes != expected_scenes:
        failures.append("scene lineage mismatch")
    if not source_scenes.issubset(expected_scenes):
        failures.append("unexpected source-pixel scene lineage")
    # A catalog scene in the frozen month may not overlap this boundary cell.
    # It must still have an explicit scene-target lineage row proving zero
    # intersection; absence of SOURCE_PIXEL rows is then correct, not data loss.
    scene_rows = frame[frame.row_kind == "SCENE_TARGET_QA5"].copy()
    for scene_id in expected_scenes - source_scenes:
        evidence = scene_rows[scene_rows.scene_id.astype(str) == scene_id]
        if evidence.empty or not pd.to_numeric(evidence.source_intersects_cell, errors="coerce").fillna(1).eq(0).all():
            failures.append(f"missing zero-intersection evidence for {scene_id}")
    if frame.cell_id.astype(str).nunique() != 1 or str(frame.cell_id.astype(str).iloc[0]) != task["cell_id"]: failures.append("cell mismatch")
    if len(frame) == 0: failures.append("zero rows")
    if failures:
        record.update(status="FAILED_BLOCKED", error="; ".join(failures)); save_usage(state); return
    record.update(status="QC_COMPLETED", download_path=str(target.relative_to(ROOT)),
                  download_sha256=sha256(target), row_count=len(frame), error=None)
    save_usage(state)


def submit_one(state: dict, record: dict, stage: str) -> None:
    usage = usage_summary(state)
    if usage["cumulative_eecu_s"] >= TOTAL_EECU or usage["maximum_attempt_eecu_s"] > PER_ATTEMPT_EECU:
        raise RuntimeError(f"Forensic resource gate blocks submission: {usage}")
    task = task_definition(record["task_key"])
    if not asset_exists(ASSET_FOLDER):
        ee.data.createAsset({"type": "FOLDER"}, ASSET_FOLDER)
    if asset_exists(task["asset_id"]): raise RuntimeError(f"Asset collision: {task['asset_id']}")
    if record["attempts"] >= MAX_ATTEMPTS: raise RuntimeError("Forensic attempt limit exhausted")
    description = task["task_key"]
    export = ee.batch.Export.table.toAsset(collection=collection_for(task), description=description, assetId=task["asset_id"])
    export.start()
    record["attempts"] += 1; record["task_id"] = export.id; record["status"] = "SUBMITTED"
    record["attempt_history"].append({
        "attempt_number": record["attempts"], "task_id": export.id, "description": description,
        "asset_id": task["asset_id"], "stage": stage, "submitted_at_utc": now(),
        "remote_state": "SUBMITTED", "batch_eecu_usage_seconds": None,
    })
    state["status"] = f"{stage}_SUBMITTED"; save_usage(state)


def wait_terminal(state: dict, record: dict, timeout_minutes: int = 90) -> None:
    deadline = time.time() + timeout_minutes * 60
    while time.time() < deadline:
        refresh(state)
        if record["status"] == "REMOTE_COMPLETED":
            usage = usage_summary(state)
            if usage["missing_terminal_eecu_attempts"] or float(record.get("batch_eecu_usage_seconds") or 0) > PER_ATTEMPT_EECU:
                record.update(status="FAILED_BLOCKED", error="Resource accounting gate failed")
                save_usage(state); return
            download_and_qc(state, record); return
        if record["status"] == "FAILED_BLOCKED": return
        time.sleep(20)
    raise TimeoutError(f"Timed out waiting for {record['task_key']}")


def run(stage: str) -> dict:
    preflight(); state = read_json(STATE); initialize(); refresh(state)
    active = [t for t in state["tasks"] if t["status"] in {"SUBMITTED", "READY", "RUNNING", "REMOTE_COMPLETED"}]
    if len(active) > 1: raise RuntimeError("Concurrency contract violated")
    for record in active: wait_terminal(state, record)
    canary_key = read_json(MANIFEST)["canary_task_key"]
    canary = next(t for t in state["tasks"] if t["task_key"] == canary_key)
    if stage == "canary":
        if canary["status"] == "PENDING": submit_one(state, canary, "STAGE1_CANARY")
        if canary["status"] != "QC_COMPLETED": wait_terminal(state, canary)
    else:
        if canary["status"] != "QC_COMPLETED": raise RuntimeError("Canary has not passed")
        canary_eecu = float(canary.get("batch_eecu_usage_seconds") or 0)
        remaining = sum(t["status"] == "PENDING" for t in state["tasks"])
        if usage_summary(state)["cumulative_eecu_s"] + canary_eecu * remaining > TOTAL_EECU:
            raise RuntimeError("Canary resource projection exceeds forensic budget")
        for record in state["tasks"]:
            if record["status"] != "PENDING": continue
            submit_one(state, record, "STAGE2_REMAINING"); wait_terminal(state, record)
            if record["status"] != "QC_COMPLETED": break
    state["status"] = "COMPLETE" if all(t["status"] == "QC_COMPLETED" for t in state["tasks"]) else state["status"]
    save_usage(state); return usage_summary(state)


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("command", choices=["prepare", "preflight", "reconcile", "revalidate-local", "run-canary", "run-remaining"])
    args = parser.parse_args()
    if args.command == "prepare": result = prepare()
    elif args.command == "preflight": result = preflight()
    elif args.command == "reconcile":
        initialize(); state = read_json(STATE); refresh(state); result = usage_summary(state)
    elif args.command == "revalidate-local":
        state = read_json(STATE)
        for record in state["tasks"]:
            if record.get("remote_state") == "COMPLETED" and record.get("status") != "QC_COMPLETED":
                record.setdefault("qc_history", []).append({
                    "checked_at_utc": now(), "status": record.get("status"), "error": record.get("error"),
                    "disposition": "PRESERVED_BEFORE_LOCAL_QC_RULE_CORRECTION",
                })
                download_and_qc(state, record)
        result = usage_summary(state)
    elif args.command == "run-canary": result = run("canary")
    else: result = run("remaining")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
