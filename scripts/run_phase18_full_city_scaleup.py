"""Crash-safe runner for the authorized Phase 18 Feb/Sep 2025 scale-up."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import ee
import numpy as np
import pandas as pd

from run_phase18_continuation import ee_grids
from run_phase18_controlled import observed_monthly_task


ROOT = Path(__file__).resolve().parents[1]
PROJECT = "urbancool-ai-huit-2026"
OUT = ROOT / "reports" / "phase18_scaleup"
RAW = OUT / "raw_tasks"
MANIFEST_PATH = OUT / "full_city_two_period_execution_manifest.json"
RESOURCE_PATH = OUT / "full_city_two_period_resource_preflight.json"
REUSE_AUDIT = OUT / "full_city_two_period_reuse_audit.json"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
REGISTRY = OUT / "full_city_two_period_task_registry.json"
STATE = OUT / "full_city_two_period_execution_state.json"
ASSET_FOLDER = f"projects/{PROJECT}/assets/phase18_scaleup"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
MAX_TASKS = 104
MAX_ACTIVE = 1
MAX_ATTEMPTS = 3
TERMINAL = {"QC_COMPLETED", "FAILED_BLOCKED"}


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


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    def clean(item):
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(x) for x in item]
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
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    tmp.replace(path)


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


def frozen_manifest() -> dict:
    manifest = read_json(MANIFEST_PATH)
    checks = {
        "status": manifest.get("status") == "FROZEN_BEFORE_SUBMISSION",
        "master": sha256(MASTER) == EXPECTED_MASTER == manifest.get("master_sha256"),
        "tasks": len(manifest.get("tasks", [])) == MAX_TASKS,
        "unique": len({x["task_key"] for x in manifest["tasks"]}) == MAX_TASKS,
        "months": set(int(x["month"]) for x in manifest["tasks"]) == {2, 9},
        "year": set(int(x["year"]) for x in manifest["tasks"]) == {2025},
        "cells": manifest.get("official_cell_count") == 27962,
        "new_rows": sum(int(x["cell_count_contract"]) for x in manifest["tasks"]) == 51924,
        "qa": manifest.get("qa_profile") == "qa_5",
    }
    if not all(checks.values()):
        raise RuntimeError(f"Frozen scale-up lock failed: {checks}")
    return manifest


def planned_tasks() -> list[dict]:
    tasks = []
    for source in frozen_manifest()["tasks"]:
        task = dict(source)
        task.update({
            "asset_id": f"{ASSET_FOLDER}/{source['task_key']}",
            "description": source["task_key"], "active_description": source["task_key"],
            "status": "PENDING", "attempts": 0, "max_attempts": MAX_ATTEMPTS,
            "task_id": None, "remote_state": None, "error": None,
            "download_path": None, "batch_eecu_usage_seconds": None, "authorized": True,
        })
        tasks.append(task)
    return tasks


def load_registry() -> dict:
    planned = planned_tasks()
    keys = {x["task_key"] for x in planned}
    if not REGISTRY.exists():
        write_json(REGISTRY, {
            "phase": 18, "workstream": "FULL_CITY_TWO_PERIOD_OBSERVED_LST",
            "project": PROJECT, "asset_folder": ASSET_FOLDER,
            "created_at_utc": now(), "authorized_task_count": MAX_TASKS,
            "max_active": MAX_ACTIVE,
            "prior_registries_preserved": [
                "reports/phase18_execution/phase18_task_registry.json",
                "reports/phase18_continuation/continuation_task_registry.json",
            ],
            "tasks": planned,
        })
    registry = read_json(REGISTRY)
    if len(registry.get("tasks", [])) != MAX_TASKS or {x["task_key"] for x in registry["tasks"]} != keys:
        raise RuntimeError("Scale-up registry diverged from frozen 104-task manifest")
    return registry


def save_registry(registry: dict, state: dict | None = None) -> None:
    registry["updated_at_utc"] = now()
    write_json(REGISTRY, registry)
    if state is not None:
        state["updated_at_utc"] = now()
        write_json(STATE, state)


def collection_for(task: dict):
    ids = [str(x) for x in task["cell_ids"]]
    if len(ids) != int(task["cell_count_contract"]) or hash_values(ids) != task["cell_ids_sha256"]:
        raise RuntimeError(f"Cell lock mismatch: {task['task_key']}")
    grid, _ = ee_grids(ids)
    return observed_monthly_task(grid, int(task["year"]), int(task["month"]))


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


def qc_frame(task: dict, frame: pd.DataFrame) -> tuple[bool, str]:
    expected = int(task["cell_count_contract"])
    if len(frame) != expected or frame.cell_id.astype(str).nunique() != expected:
        return False, f"row/cell count mismatch rows={len(frame)} unique={frame.cell_id.astype(str).nunique()} expected={expected}"
    if set(frame.cell_id.astype(str)) != set(str(x) for x in task["cell_ids"]):
        return False, "cell universe mismatch"
    if "qa_profile" not in frame or not frame.qa_profile.eq("qa_5").all():
        return False, "qa_5 contract mismatch"
    expected_aggregation = "PIXEL_TEMPORAL_MEDIAN_THEN_EXPLICIT_PIXEL_AREA_WEIGHTED_SPATIAL_MEAN"
    if "aggregation" not in frame or not frame.aggregation.eq(expected_aggregation).all():
        return False, "target reducer contract mismatch"
    area = pd.to_numeric(frame.analysis_geometry_area_m2, errors="coerce")
    if area.isna().any() or area.le(0).any():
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
            status="QC_COMPLETED", download_path=str(parquet.relative_to(ROOT)),
            download_bytes=csv_path.stat().st_size, parquet_bytes=parquet.stat().st_size,
            sha256=sha256(parquet), row_count=len(frame), qc_status=reason, qc_completed_at_utc=now(),
        )


def resource_gate(registry: dict) -> tuple[bool, str]:
    limits = read_json(RESOURCE_PATH)
    completed = [x for x in registry["tasks"] if x["status"] == "QC_COMPLETED"]
    eecu = sum(float(x.get("batch_eecu_usage_seconds") or 0) for x in completed)
    runtime = sum(float(x.get("duration_ms") or 0) / 1000 for x in completed)
    max_runtime = max([float(x.get("duration_ms") or 0) / 1000 for x in completed] or [0])
    max_eecu = max([float(x.get("batch_eecu_usage_seconds") or 0) for x in completed] or [0])
    if eecu > float(limits["hard_pause_total_eecu_s"]):
        return False, f"cumulative EECU {eecu:.3f} exceeds hard pause {limits['hard_pause_total_eecu_s']:.3f}"
    if runtime > float(limits["hard_pause_total_runtime_s"]):
        return False, f"cumulative runtime {runtime:.1f}s exceeds hard pause {limits['hard_pause_total_runtime_s']:.1f}s"
    if max_eecu > float(limits["per_task_eecu_material_exceedance_s"]):
        return False, f"single-task EECU {max_eecu:.3f} materially exceeds ceiling {limits['per_task_eecu_material_exceedance_s']:.3f}"
    if max_runtime > float(limits["per_task_runtime_material_exceedance_s"]):
        return False, f"single-task runtime {max_runtime:.1f}s materially exceeds ceiling {limits['per_task_runtime_material_exceedance_s']:.1f}s"
    return True, f"PASS completed={len(completed)} eecu={eecu:.3f} runtime_s={runtime:.1f}"


def submit_one(registry: dict, targets: list[dict]) -> int:
    if active_count(registry):
        return 0
    ensure_asset_folder()
    keys = {x["task_key"] for x in targets}
    for task in registry["tasks"]:
        if task["task_key"] not in keys or task["status"] not in {"PENDING", "FAILED_RETRYABLE"}:
            continue
        if int(task["year"]) != 2025 or int(task["month"]) not in {2, 9}:
            raise RuntimeError(f"Unauthorized scope rejected: {task['task_key']}")
        if asset_exists(task["asset_id"]):
            task["status"] = "REMOTE_COMPLETED"
            return 0
        attempt = int(task["attempts"]) + 1
        description = task["description"] if attempt == 1 else f"{task['description']}_a{attempt}"
        export = ee.batch.Export.table.toAsset(
            collection=collection_for(task), description=description, assetId=task["asset_id"]
        )
        export.start()
        task.update(
            status="SUBMITTED", remote_state="READY", task_id=export.id,
            attempts=attempt, active_description=description, submitted_at_utc=now(), error=None,
        )
        return 1
    return 0


def summary(registry: dict) -> dict:
    return {
        "planned": MAX_TASKS,
        "statuses": dict(Counter(x["status"] for x in registry["tasks"])),
        "submitted_unique": sum(bool(x.get("task_id")) for x in registry["tasks"]),
        "qc_completed": sum(x["status"] == "QC_COMPLETED" for x in registry["tasks"]),
        "failed_blocked": sum(x["status"] == "FAILED_BLOCKED" for x in registry["tasks"]),
        "eecu_seconds": sum(float(x.get("batch_eecu_usage_seconds") or 0) for x in registry["tasks"]),
        "download_bytes": sum(int(x.get("download_bytes") or 0) for x in registry["tasks"]),
    }


def select_scope(registry: dict, scope: str) -> list[dict]:
    if scope == "month-02":
        return [x for x in registry["tasks"] if int(x["month"]) == 2]
    if scope == "month-09":
        return [x for x in registry["tasks"] if int(x["month"]) == 9]
    if scope == "all":
        return registry["tasks"]
    raise ValueError(scope)


def run_scope(scope: str, max_runtime_minutes: int, poll_seconds: int) -> dict:
    initialize()
    frozen_manifest()
    registry = load_registry()
    if scope in {"month-09", "all"}:
        feb = select_scope(registry, "month-02")
        if not all(x["status"] == "QC_COMPLETED" for x in feb) and scope == "month-09":
            return summary(registry) | {"status": "BLOCKED_DEPENDENCY_GATE", "blocker": "February must complete before September"}
    targets = select_scope(registry, scope)
    state = read_json(STATE) if STATE.exists() else {"phase": 18, "workstream": "FULL_CITY_TWO_PERIOD_OBSERVED_LST", "created_at_utc": now()}
    deadline = time.monotonic() + max_runtime_minutes * 60 if max_runtime_minutes else None
    while True:
        refresh(registry)
        download_completed(registry)
        allowed, reason = resource_gate(registry)
        if not allowed:
            state.update(status="PAUSED_RESOURCE_GATE", scope=scope, blocker=reason)
            save_registry(registry, state)
            return summary(registry) | {"status": state["status"], "blocker": reason}
        blocked = [x for x in targets if x["status"] == "FAILED_BLOCKED"]
        if blocked:
            state.update(status="PAUSED_BLOCKED", scope=scope, blocker=[{"task_key": x["task_key"], "error": x.get("error")} for x in blocked])
            save_registry(registry, state)
            return summary(registry) | {"status": state["status"], "blocker": state["blocker"]}
        if all(x["status"] == "QC_COMPLETED" for x in targets):
            state.update(status=f"{scope.upper()}_COMPLETED", scope=scope, completed_at_utc=now())
            save_registry(registry, state)
            return summary(registry) | {"status": state["status"], "resource_gate": reason}
        submit_one(registry, targets)
        state.update(status="RUNNING", scope=scope, resource_gate=reason)
        save_registry(registry, state)
        print(json.dumps(summary(registry)), flush=True)
        if deadline and time.monotonic() >= deadline:
            state["status"] = "PAUSED_RUNTIME_LIMIT"
            save_registry(registry, state)
            return summary(registry) | {"status": state["status"]}
        time.sleep(max(10, poll_seconds))


def remote_preflight() -> dict:
    initialize()
    manifest = frozen_manifest()
    registry = load_registry()
    ensure_asset_folder()
    remote = ee.data.getTaskList()
    active = [x for x in remote if x.get("state") in {"READY", "RUNNING"}]
    descriptions = {x.get("description") for x in remote}
    duplicate_descriptions = sorted({x["description"] for x in registry["tasks"]} & descriptions)
    duplicate_assets = [x["asset_id"] for x in registry["tasks"] if asset_exists(x["asset_id"])]
    config = ee.data.getProjectConfig()
    quota = ee.data.getAssetRootQuota(f"projects/{PROJECT}/assets")
    prior_20 = read_json(ROOT / "reports" / "phase18_execution" / "phase18_task_registry.json")
    prior_55 = read_json(ROOT / "reports" / "phase18_continuation" / "continuation_task_registry.json")
    canary = read_json(REUSE_AUDIT)
    checks = {
        "authentication": True,
        "project": PROJECT,
        "noncommercial_registration": config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
        "master_sha256": sha256(MASTER) == EXPECTED_MASTER,
        "task_ceiling": len(registry["tasks"]) == MAX_TASKS,
        "only_feb_sep_2025": all(int(x["year"]) == 2025 and int(x["month"]) in {2, 9} for x in registry["tasks"]),
        "active_remote_tasks_zero": len(active) == 0,
        "duplicate_descriptions_zero": len(duplicate_descriptions) == 0,
        "duplicate_assets_zero": len(duplicate_assets) == 0,
        "asset_storage_count_capacity": int(quota["asset_count"]["limit"] - quota["asset_count"]["usage"]) >= MAX_TASKS,
        "asset_storage_bytes_available": int(quota["asset_size"]["limit"] - quota["asset_size"]["usage"]) > 1_000_000_000,
        "existing_canaries_pass": all(x["gate_pass"] for x in canary["canaries"]),
        "prior_20_preserved": len(prior_20["tasks"]) == 20,
        "prior_55_preserved": len(prior_55["tasks"]) == 55 and all(x["status"] == "QC_COMPLETED" for x in prior_55["tasks"]),
        "not_submitted": sum(bool(x.get("task_id")) for x in registry["tasks"]) == 0,
    }
    status = "PASS_READY_TO_EXECUTE_SEQUENTIALLY" if all(v is True or isinstance(v, str) for v in checks.values()) else "FAIL_STOP"
    payload = {
        "status": status, "generated_at_utc": now(), "checks": checks,
        "project_config": config, "asset_quota": quota,
        "remote_active_tasks": active, "duplicate_descriptions": duplicate_descriptions,
        "duplicate_assets": duplicate_assets,
        "manifest_sha256": sha256(MANIFEST_PATH), "new_tasks_submitted": 0,
        "resource_ceiling": read_json(RESOURCE_PATH),
        "manifest_summary": {k: manifest[k] for k in ["official_cell_count", "authorized_months", "new_rows_total", "expected_final_rows", "maximum_new_logical_tasks"]},
    }
    write_json(OUT / "full_city_two_period_remote_preflight.json", payload)
    return payload


def status() -> dict:
    initialize()
    registry = load_registry()
    refresh(registry)
    download_completed(registry)
    save_registry(registry, read_json(STATE) if STATE.exists() else {"phase": 18, "status": "STATUS"})
    return summary(registry) | {"resource_gate": resource_gate(registry)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preflight", "month-02", "month-09", "all", "status"])
    parser.add_argument("--max-runtime-minutes", type=int, default=180)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    if args.action == "preflight":
        result = remote_preflight()
    elif args.action == "status":
        result = status()
    else:
        result = run_scope(args.action, args.max_runtime_minutes, args.poll_seconds)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("status") not in {"FAIL_STOP", "PAUSED_BLOCKED", "PAUSED_RESOURCE_GATE"} and not result.get("failed_blocked") else 2


if __name__ == "__main__":
    raise SystemExit(main())
