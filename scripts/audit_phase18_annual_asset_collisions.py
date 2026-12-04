"""Read-only Earth Engine asset/task reconciliation for Phase 18 Annual.

The default mode never submits, cancels, deletes, overwrites, or mutates the
annual registry.  It inventories all 520 frozen logical tasks, validates every
available local QC artifact, and performs a content-level forensic check of the
known C043 collision asset.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import ee
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MANIFEST_PATH = OUT / "full_city_2025_execution_manifest.json"
REGISTRY_PATH = OUT / "full_city_2025_task_registry.json"
AUDIT_PATH = OUT / "full_city_2025_asset_collision_audit.json"
RECONCILIATION_PATH = OUT / "full_city_2025_asset_reconciliation.csv"
FORENSICS = OUT / "asset_collision_forensics"
PROJECT = "urbancool-ai-huit-2026"
ASSET_FOLDER = f"projects/{PROJECT}/assets/phase18_annual_2025"
COLLISION_KEY = "P18AN_OBS_202504_C043"
EXPECTED_AGGREGATION = (
    "PIXEL_TEMPORAL_MEDIAN_THEN_EXPLICIT_PIXEL_AREA_WEIGHTED_SPATIAL_MEAN"
)
REQUIRED_COLUMNS = {
    "cell_id", "year", "month", "qa_profile", "aggregation",
    "analysis_geometry_area_m2", "analysis_geometry_hash",
    "rasterized_support_area_m2", "valid_pixel_area_m2", "row_kind",
    "scene_ids", "product_ids", "processing_versions",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def list_all_assets() -> list[dict]:
    assets: list[dict] = []
    token = None
    while True:
        request = {"parent": ASSET_FOLDER, "pageSize": 1000}
        if token:
            request["pageToken"] = token
        response = ee.data.listAssets(request)
        assets.extend(response.get("assets", []))
        token = response.get("nextPageToken")
        if not token:
            return assets


def status_batches(task_ids: list[str]) -> dict[str, dict]:
    statuses: list[dict] = []
    for offset in range(0, len(task_ids), 50):
        statuses.extend(ee.data.getTaskStatus(task_ids[offset:offset + 50]))
    return {item.get("id"): item for item in statuses if item.get("id")}


def description_matches(task_key: str, description: str | None) -> bool:
    description = str(description or "")
    return description == task_key or description.startswith(task_key + "_a")


def validate_frame(task: dict, frame: pd.DataFrame) -> dict:
    failures: list[str] = []
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        failures.append(f"required columns missing: {missing}")
    expected_ids = {str(value) for value in task["cell_ids"]}
    actual_ids = frame.get("cell_id", pd.Series(dtype=str)).astype(str)
    expected_count = int(task["cell_count_contract"])
    if len(frame) != expected_count or actual_ids.nunique() != expected_count:
        failures.append(
            f"row/cell mismatch rows={len(frame)} unique={actual_ids.nunique()} "
            f"expected={expected_count}"
        )
    if set(actual_ids) != expected_ids:
        failures.append("cell universe mismatch")
    if "qa_profile" in frame and not frame.qa_profile.eq("qa_5").all():
        failures.append("qa_5 contract mismatch")
    if "aggregation" in frame and not frame.aggregation.eq(EXPECTED_AGGREGATION).all():
        failures.append("target reducer contract mismatch")
    if "year" in frame and not pd.to_numeric(frame.year, errors="coerce").eq(2025).all():
        failures.append("year mismatch")
    if "month" in frame and not pd.to_numeric(frame.month, errors="coerce").eq(int(task["month"])).all():
        failures.append("month mismatch")
    if "row_kind" in frame and not frame.row_kind.eq("OBSERVED_MONTHLY_QA5").all():
        failures.append("row_kind mismatch")
    if {"analysis_geometry_area_m2", "analysis_geometry_hash"} <= set(frame.columns):
        area = pd.to_numeric(frame.analysis_geometry_area_m2, errors="coerce")
        if area.isna().any() or area.le(0).any() or frame.analysis_geometry_hash.isna().any():
            failures.append("invalid analysis geometry")
    if {"rasterized_support_area_m2", "valid_pixel_area_m2"} <= set(frame.columns):
        raster = pd.to_numeric(frame.rasterized_support_area_m2, errors="coerce").fillna(0)
        valid = pd.to_numeric(frame.valid_pixel_area_m2, errors="coerce").fillna(0)
        if (valid < 0).any() or (raster < 0).any() or (valid > raster * 1.000001).any():
            failures.append("invalid raster support/valid-area relation")
    products = frame.get("product_ids", pd.Series(dtype=str)).dropna().astype(str)
    scenes = frame.get("scene_ids", pd.Series(dtype=str)).dropna().astype(str)
    versions = frame.get("processing_versions", pd.Series(dtype=str)).dropna().astype(str)
    if products.empty or not products.str.split("|").explode().str.contains("_L2SP_").all():
        failures.append("product lineage is not exclusively Landsat L2SP")
    allowed_scene = r"^LANDSAT/LC0[89]/C02/T1_L2/LC0[89]_"
    if scenes.empty or not scenes.str.split("|").explode().str.match(allowed_scene).all():
        failures.append("scene lineage is outside frozen Landsat 8/9 C02 T1 L2 sources")
    if versions.empty or versions.str.strip().eq("").any():
        failures.append("processing version lineage missing")
    return {
        "pass": not failures,
        "failures": failures,
        "rows": int(len(frame)),
        "unique_cells": int(actual_ids.nunique()),
        "accepted_count": int(
            pd.to_numeric(
                frame.get("observed_lst_qa5_c", pd.Series(index=frame.index, dtype=float)),
                errors="coerce",
            ).notna().sum()
        ),
        "source_collections_verified_from_rows": bool(not products.empty and not scenes.empty),
        "crs_scale_directly_encoded_in_rows": False,
        "crs_scale_evidence": (
            "Frozen manifest specifies EPSG:32648 at 30 m; exported rows provide area/geometry "
            "contract evidence but do not independently encode export CRS/scale."
        ),
    }


def download_collision_asset(task: dict) -> tuple[Path, Path, dict]:
    FORENSICS.mkdir(parents=True, exist_ok=True)
    csv_path = FORENSICS / f"{task['task_key']}.csv"
    partial = csv_path.with_suffix(".csv.part")
    url = ee.FeatureCollection(task["asset_id"]).getDownloadURL(filetype="CSV")
    with urlopen(url, timeout=900) as response, partial.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    os.replace(partial, csv_path)
    frame = pd.read_csv(csv_path)
    result = validate_frame(task, frame)
    parquet_path = FORENSICS / f"{task['task_key']}.parquet"
    frame.to_parquet(parquet_path, index=False)
    result.update(
        csv_path=str(csv_path.relative_to(ROOT)),
        csv_sha256=sha256(csv_path),
        parquet_path=str(parquet_path.relative_to(ROOT)),
        parquet_sha256=sha256(parquet_path),
        csv_bytes=csv_path.stat().st_size,
        parquet_bytes=parquet_path.stat().st_size,
    )
    return csv_path, parquet_path, result


def task_remote_records(task: dict, task_list: list[dict], statuses: dict[str, dict]) -> list[dict]:
    known_ids = {entry.get("task_id") for entry in task.get("attempt_history", [])}
    records = [
        dict(item, registry_known=item.get("id") in known_ids)
        for item in task_list
        if description_matches(task["task_key"], item.get("description"))
    ]
    for task_id in known_ids:
        if task_id and task_id in statuses and not any(item.get("id") == task_id for item in records):
            records.append(dict(statuses[task_id], registry_known=True))
    return sorted(records, key=lambda item: int(item.get("creation_timestamp_ms") or 0))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-collision-download", action="store_true",
        help="Inventory only; do not download C043 for content validation.",
    )
    args = parser.parse_args()
    manifest = load(MANIFEST_PATH)
    registry = load(REGISTRY_PATH)
    if len(registry.get("tasks", [])) != 520 or len(manifest.get("tasks", [])) != 520:
        raise RuntimeError("Frozen 520-task scope is not intact")

    ee.Initialize(project=PROJECT)
    assets = list_all_assets()
    assets_by_name = {item["name"]: item for item in assets}
    task_list = ee.data.getTaskList()
    history_ids = sorted({
        entry.get("task_id")
        for task in registry["tasks"]
        for entry in task.get("attempt_history", [])
        if entry.get("task_id")
    })
    statuses = status_batches(history_ids)

    collision_task = next(task for task in registry["tasks"] if task["task_key"] == COLLISION_KEY)
    collision_asset = assets_by_name.get(collision_task["asset_id"])
    collision_metadata = ee.data.getAsset(collision_task["asset_id"]) if collision_asset else None
    collision_records = task_remote_records(collision_task, task_list, statuses)
    collision_content = None
    if collision_asset and not args.skip_collision_download:
        _, _, collision_content = download_collision_asset(collision_task)

    rows: list[dict] = []
    orphan_candidates = set(assets_by_name)
    local_qc_failures = []
    for task in registry["tasks"]:
        key = task["task_key"]
        asset = assets_by_name.get(task["asset_id"])
        orphan_candidates.discard(task["asset_id"])
        remote_records = task_remote_records(task, task_list, statuses)
        remote_states = collections.Counter(str(item.get("state", "UNKNOWN")) for item in remote_records)
        local_path = ROOT / str(task.get("download_path") or "")
        local_contract = None
        local_hash_match = None
        if task.get("status") == "QC_COMPLETED":
            if local_path.is_file():
                local_contract = validate_frame(task, pd.read_parquet(local_path))
                local_hash_match = sha256(local_path) == str(task.get("sha256") or "").upper()
                if not local_contract["pass"] or not local_hash_match:
                    local_qc_failures.append(key)
            else:
                local_contract = {"pass": False, "failures": ["local QC artifact missing"]}
                local_hash_match = False
                local_qc_failures.append(key)

        completed_remote = any(item.get("state") == "COMPLETED" for item in remote_records)
        active_remote = any(item.get("state") in {"READY", "RUNNING"} for item in remote_records)
        if key == COLLISION_KEY and asset:
            if collision_content and collision_content["pass"] and completed_remote:
                category = "VALID_REUSABLE_ASSET"
            else:
                category = "RECONCILIATION_REQUIRED"
        elif task.get("status") == "QC_COMPLETED":
            category = (
                "VALID_REUSABLE_ASSET"
                if asset and completed_remote and local_contract and local_contract["pass"] and local_hash_match
                else "RECONCILIATION_REQUIRED"
            )
        elif active_remote:
            category = "ACTIVE_REMOTE_TASK"
        elif asset:
            category = "COLLISION_RISK"
        elif task.get("status") == "PENDING" and not remote_records:
            category = "SAFE_TO_SUBMIT"
        else:
            category = "RECONCILIATION_REQUIRED"
        rows.append({
            "task_key": key,
            "local_status": task.get("status"),
            "attempts_recorded": task.get("attempts", 0),
            "asset_exists": bool(asset),
            "asset_type": (asset or {}).get("type"),
            "asset_create_time": (asset or {}).get("createTime"),
            "asset_update_time": (asset or {}).get("updateTime"),
            "remote_records": len(remote_records),
            "remote_completed": remote_states.get("COMPLETED", 0),
            "remote_active": remote_states.get("READY", 0) + remote_states.get("RUNNING", 0),
            "remote_failed": remote_states.get("FAILED", 0),
            "local_artifact_exists": bool(local_path.is_file()) if task.get("download_path") else False,
            "local_contract_pass": None if local_contract is None else local_contract["pass"],
            "local_hash_match": local_hash_match,
            "classification": category,
        })

    for name in sorted(orphan_candidates):
        asset = assets_by_name[name]
        rows.append({
            "task_key": "", "local_status": "NO_FROZEN_LOGICAL_TASK", "attempts_recorded": 0,
            "asset_exists": True, "asset_type": asset.get("type"),
            "asset_create_time": asset.get("createTime"), "asset_update_time": asset.get("updateTime"),
            "remote_records": 0, "remote_completed": 0, "remote_active": 0, "remote_failed": 0,
            "local_artifact_exists": False, "local_contract_pass": None,
            "local_hash_match": None, "classification": "STALE_ORPHANED_ASSET",
        })

    with RECONCILIATION_PATH.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    collision_completed = [item for item in collision_records if item.get("state") == "COMPLETED"]
    collision_failed = [item for item in collision_records if item.get("state") == "FAILED"]
    audit = {
        "status": "PASS_READ_ONLY_AUDIT" if not local_qc_failures else "FAIL_LOCAL_QC_INCONSISTENCY",
        "mode": "READ_ONLY_NO_SUBMIT_NO_CANCEL_NO_DELETE_NO_ASSET_OVERWRITE_NO_REGISTRY_WRITE",
        "generated_at_utc": now(),
        "project": PROJECT,
        "asset_folder": ASSET_FOLDER,
        "frozen_scope": {
            "logical_tasks": len(registry["tasks"]),
            "manifest_tasks": len(manifest["tasks"]),
            "manifest_status": manifest.get("status"),
            "master_sha256": manifest.get("master_sha256"),
            "qa_profile": manifest.get("qa_profile"),
            "estimand": manifest.get("estimand"),
            "source_collections": manifest.get("source_collections"),
            "raster_contract": manifest.get("raster_contract"),
        },
        "inventory": {
            "folder_asset_count": len(assets),
            "registry_attempt_ids_queried": len(history_ids),
            "remote_task_list_records": len(task_list),
            "classifications": dict(collections.Counter(row["classification"] for row in rows)),
            "local_qc_failures": local_qc_failures,
            "orphan_assets_outside_frozen_manifest": sorted(orphan_candidates),
        },
        "collision_forensics": {
            "task_key": COLLISION_KEY,
            "asset_id": collision_task["asset_id"],
            "asset_exists": bool(collision_asset),
            "asset_listing": collision_asset,
            "asset_metadata": collision_metadata,
            "remote_records": collision_records,
            "completed_records": len(collision_completed),
            "failed_collision_records": len(collision_failed),
            "registry_current_task_id": collision_task.get("task_id"),
            "registry_current_status": collision_task.get("status"),
            "content_validation": collision_content,
            "reuse_decision": (
                "VALID_REUSABLE_ASSET"
                if collision_asset and collision_content and collision_content["pass"] and collision_completed
                else "RECONCILIATION_REQUIRED_DO_NOT_REUSE"
            ),
            "important_limit": (
                "CRS/scale are frozen in the manifest and supported by area/geometry output fields, "
                "but are not independently encoded as columns in the table asset."
            ),
        },
        "outputs": {
            "audit_json": str(AUDIT_PATH.relative_to(ROOT)),
            "reconciliation_csv": str(RECONCILIATION_PATH.relative_to(ROOT)),
        },
    }
    dump(AUDIT_PATH, audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2, default=str))
    return 0 if audit["status"].startswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
