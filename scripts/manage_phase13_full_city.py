"""Resumable Phase-13 full-city Earth Engine export scheduler.

One wave contains at most 24 official tile-month partitions.  At most two
project tasks are READY/RUNNING at a time.  A tile-month counts as covered only
after download, checksum, exact cell/period validation and partition write.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

import ee
import geopandas as gpd
import pandas as pd

from scripts.ee_fixed_grid import projected_ee_grid
from src.data.phase11_export_safe import build_exportable_observations
from src.data.phase12_task_control import classify_failure, recover_task_id, retry_not_before
from src.data.phase13_scheduler import (
    ACTIVE_STATES,
    TERMINAL_COVERAGE_STATES,
    checks_pass,
    choose_wave,
    coverage_frame,
    logical_key,
    sha256_file,
    validate_observation_partition, begin_resume,
)
from src.data.atomic_parquet import atomic_write_parquet, ensure_disk_space


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = ROOT / "data/outputs/task_manifest.csv"
MANIFEST = ROOT / "data/outputs/phase13_full_city_manifest.json"
STATE = ROOT / "data/outputs/phase13_scheduler_state.json"
COVERAGE_CSV = ROOT / "data/outputs/full_city_coverage_matrix.csv"
COVERAGE_PARQUET = ROOT / "data/outputs/full_city_coverage_matrix.parquet"
GRID_PATH = ROOT / "data/spatial/hcm_2025_grid_500m.parquet"
REFERENCE_PATH = ROOT / "data/processed/phase12_core_wave_observations.parquet"
PHASE12_CORE = ROOT / "data/outputs/core_wave_manifest.json"
ASSET_FOLDER = "projects/urbancool-ai-huit-2026/assets/urbancool_phase13_full_city"
SCHEMA_VERSION = "phase13-observations-1"
SOURCE_VERSION = "phase11-null-safe-graph-phase13-freeze-2026-11-22"
MISSING_POLICY_VERSION = "2026-11-22"
REMOTE_TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "CANCEL_REQUESTED"}


class DownloadTransient(RuntimeError):
    """A completed remote asset could not be downloaded yet."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def grid_with_tiles() -> gpd.GeoDataFrame:
    grid = gpd.read_parquet(GRID_PATH)
    grid["export_tile_id"] = "T" + (grid.grid_col // 40).astype(str) + "_" + (grid.grid_row // 40).astype(str)
    return grid


def canonical_columns() -> list[str]:
    return list(pd.read_parquet(REFERENCE_PATH).columns)


def partition_path(task: dict) -> Path:
    return ROOT / "data/full_city/observations" / f"year={task['year']}" / f"month={int(task['month']):02d}" / f"export_tile_id={task['export_tile_id']}" / "part.parquet"


def initial_state() -> dict:
    return {
        "phase": 13, "scheduler_status": "READY", "pause_requested": False,
        "stop_requested": False, "active_wave": None, "completed_waves": [],
        "next_wave_number": 1, "max_active_tasks": 2, "wave_size": 24,
        "created_at_utc": now(), "updated_at_utc": now(),
    }


def save_all(manifest: dict, state: dict) -> None:
    manifest["updated_at_utc"] = now()
    state["updated_at_utc"] = now()
    write_json(MANIFEST, manifest)
    write_json(STATE, state)
    coverage = coverage_frame(manifest["tasks"])
    coverage.to_csv(COVERAGE_CSV, index=False, encoding="utf-8-sig")
    coverage.to_parquet(COVERAGE_PARQUET, index=False)


def _restore_and_validate(frame: pd.DataFrame, task: dict, expected_ids: set[str]) -> tuple[pd.DataFrame, dict]:
    restored = []
    for column in canonical_columns():
        if column not in frame.columns and column not in {"remote_task_id", "export_tile_id"}:
            frame[column] = pd.NA
            restored.append(column)
    checks = validate_observation_partition(
        frame, expected_cell_ids=expected_ids, year=int(task["year"]), month=int(task["month"])
    )
    checks["restored_optional_columns"] = restored
    checks["schema_version"] = SCHEMA_VERSION
    return frame, checks


def _write_partition(frame: pd.DataFrame, task: dict, expected_cell_ids: set[str]) -> str:
    frame = frame.copy()
    frame["export_tile_id"] = task["export_tile_id"]
    frame["remote_task_id"] = task.get("task_id")
    path = partition_path(task)
    atomic_write_parquet(
        frame, path, expected_rows=int(task["expected_rows"]),
        expected_cell_ids=expected_cell_ids,
        key_columns=["cell_id", "year", "month"],
        required_columns=["cell_id", "year", "month", "lst_missing"],
    )
    return str(path.relative_to(ROOT))


def _reuse_phase12(manifest: dict, slices: dict[str, list[str]]) -> int:
    if not PHASE12_CORE.exists():
        return 0
    prior = read_json(PHASE12_CORE)
    by_key = {logical_key(task): task for task in manifest["tasks"]}
    reused = 0
    for old in prior.get("tasks", []):
        key = logical_key(old)
        task = by_key.get(key)
        output = ROOT / str(old.get("output_csv") or "")
        if not task or not output.is_file() or not old.get("sha256"):
            continue
        actual_sha = sha256_file(output)
        if actual_sha != old["sha256"]:
            continue
        frame = pd.read_csv(output)
        frame, checks = _restore_and_validate(frame, task, set(slices[task["export_tile_id"]]))
        if not checks_pass({key: value for key, value in checks.items() if key not in {"restored_optional_columns", "schema_version"}}):
            continue
        task.update({
            "status": "MERGED", "source_type": "REUSED_PHASE12_FULL_TILE",
            "task_id": old.get("task_id"), "asset_id": old.get("asset_id"),
            "output_csv": str(output.relative_to(ROOT)), "sha256": actual_sha,
            "partition_path": _write_partition(frame, task, set(slices[task["export_tile_id"]])), "qc": checks,
            "qc_passed_at_utc": now(), "completed_at_utc": old.get("completed_at_utc"),
            "attempts": int(old.get("attempts", 1)),
            "attempt_history": old.get("attempt_history", []),
            "batch_eecu_usage_seconds": old.get("batch_eecu_usage_seconds"),
        })
        reused += 1
    return reused


def prepare() -> tuple[dict, dict]:
    if MANIFEST.exists():
        manifest = read_json(MANIFEST)
        state = read_json(STATE) if STATE.exists() else initial_state()
        if manifest.get("phase") != 13 or len(manifest.get("tasks", [])) != 1872:
            raise RuntimeError("Refusing to reuse an invalid Phase-13 manifest")
        save_all(manifest, state)
        return manifest, state
    source = pd.read_csv(SOURCE_MANIFEST)
    if len(source) != 1872 or source[["export_tile_id", "year", "month"]].duplicated().any():
        raise ValueError("Source manifest is not the expected unique 1,872-task matrix")
    grid = grid_with_tiles()
    slices = {
        tile: group.cell_id.astype(str).tolist()
        for tile, group in grid.groupby("export_tile_id", sort=True)
    }
    tasks = []
    for row in source.itertuples(index=False):
        batch_id = f"phase13_{row.export_tile_id}_{int(row.year)}_{int(row.month):02d}"
        tasks.append({
            "batch_id": batch_id, "export_tile_id": row.export_tile_id,
            "year": int(row.year), "month": int(row.month),
            "expected_rows": int(row.cell_count), "status": "PENDING",
            "asset_id": f"{ASSET_FOLDER}/{batch_id}", "schema_version": SCHEMA_VERSION,
            "source_version": SOURCE_VERSION, "missing_policy_version": MISSING_POLICY_VERSION,
            "attempts": 0, "max_attempts": 3, "attempt_history": [],
            "task_id": None, "remote_state": None, "wave_id": None,
            "submitted_at_utc": None, "completed_at_utc": None,
            "batch_eecu_usage_seconds": None, "error_message": None,
            "failure_classification": None, "retry_not_before_utc": None,
            "output_csv": None, "partition_path": None, "sha256": None,
            "qc": None, "qc_passed_at_utc": None, "source_type": "PHASE13_EXPORT",
        })
    manifest = {
        "phase": 13, "project": "urbancool-ai-huit-2026", "asset_folder": ASSET_FOLDER,
        "schema_version": SCHEMA_VERSION, "source_version": SOURCE_VERSION,
        "missing_policy_version": MISSING_POLICY_VERSION, "expected_cells": 27962,
        "expected_periods": 48, "expected_rows": 1342176,
        "tile_count": len(slices), "task_count": len(tasks),
        "source_manifest": str(SOURCE_MANIFEST.relative_to(ROOT)),
        "grid_path": str(GRID_PATH.relative_to(ROOT)), "slices": slices,
        "created_at_utc": now(), "tasks": tasks,
    }
    state = initial_state()
    reused = _reuse_phase12(manifest, slices)
    manifest["reused_full_tile_partitions"] = reused
    save_all(manifest, state)
    return manifest, state


def asset_exists(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except Exception:
        return False


def ensure_asset_folder() -> None:
    if not asset_exists(ASSET_FOLDER):
        ee.data.createAsset({"type": "FOLDER"}, ASSET_FOLDER)


def remote_tasks() -> list[dict]:
    return ee.data.getTaskList()


def _remote_state(item: dict) -> str | None:
    return item.get("state") or item.get("status", {}).get("state")


def project_active_count(remote: list[dict]) -> int:
    return sum(_remote_state(item) in {"READY", "RUNNING"} for item in remote)


def recover_missing_task_ids(manifest: dict, remote: list[dict]) -> int:
    count = 0
    for task in manifest["tasks"]:
        if task.get("task_id") or task["status"] in TERMINAL_COVERAGE_STATES:
            continue
        recovered = recover_task_id(task, remote)
        if recovered:
            task["task_id"] = recovered
            task["status"] = "SUBMITTED"
            task["recovered_at_utc"] = now()
            count += 1
    return count


def _archive_attempt(task: dict, status: dict) -> None:
    task_id = task.get("task_id")
    if not task_id or any(item.get("task_id") == task_id for item in task["attempt_history"]):
        return
    state = status.get("state")
    task["attempt_history"].append({
        "attempt": task["attempts"], "task_id": task_id, "remote_state": state,
        "duration_ms": status.get("duration_ms"),
        "batch_eecu_usage_seconds": status.get("batch_eecu_usage_seconds"),
        "error_message": status.get("error_message"), "recorded_at_utc": now(),
    })


def refresh_remote(manifest: dict) -> None:
    remote = remote_tasks()
    recover_missing_task_ids(manifest, remote)
    for task in manifest["tasks"]:
        if task["status"] in TERMINAL_COVERAGE_STATES or not task.get("task_id"):
            continue
        status = ee.data.getTaskStatus(task["task_id"])[0]
        state = status.get("state")
        task["remote_state"] = state
        task["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
        task["error_message"] = status.get("error_message")
        if state in {"READY", "RUNNING"}:
            task["status"] = state
        elif state == "COMPLETED" or asset_exists(task["asset_id"]):
            _archive_attempt(task, status)
            task["status"] = "REMOTE_COMPLETED"
            task["completed_at_utc"] = task.get("completed_at_utc") or now()
        elif state in REMOTE_TERMINAL:
            _archive_attempt(task, status)
            classification = classify_failure(task.get("error_message"))
            task["failure_classification"] = classification
            if classification["retryable"] and task["attempts"] < task["max_attempts"]:
                task["status"] = "FAILED_RETRYABLE"
                task["retry_not_before_utc"] = retry_not_before(now(), task["attempts"])
            else:
                task["status"] = "FAILED_BLOCKED"


def download_and_qc(manifest: dict) -> int:
    slices = manifest["slices"]
    completed = 0
    for task in manifest["tasks"]:
        if task["status"] != "REMOTE_COMPLETED":
            continue
        target = ROOT / "data/raw/earth_engine" / str(task["year"]) / f"{int(task['month']):02d}" / f"{task['batch_id']}.csv"
        ensure_disk_space(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            partial = target.with_suffix(target.suffix + ".part")
            last_error = None
            for download_attempt in range(1, 4):
                try:
                    url = ee.FeatureCollection(task["asset_id"]).getDownloadURL(filetype="CSV")
                    with urlopen(url, timeout=600) as response, partial.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                    partial.replace(target)
                    task["download_attempts"] = int(task.get("download_attempts", 0)) + download_attempt
                    task["download_error"] = None
                    break
                except (HTTPError, URLError, TimeoutError, ConnectionError, OSError) as exc:
                    last_error = exc
                    partial.unlink(missing_ok=True)
                    if download_attempt < 3:
                        time.sleep(5 * (2 ** (download_attempt - 1)))
            else:
                task["download_attempts"] = int(task.get("download_attempts", 0)) + 3
                task["download_error"] = f"{type(last_error).__name__}: {last_error}"
                task["download_last_failed_at_utc"] = now()
                raise DownloadTransient(f"Download retry exhausted for {task['batch_id']}: {last_error}")
        digest = sha256_file(target)
        frame = pd.read_csv(target)
        frame, checks = _restore_and_validate(frame, task, set(slices[task["export_tile_id"]]))
        qc_checks = {key: value for key, value in checks.items() if key not in {"restored_optional_columns", "schema_version"}}
        if not checks_pass(qc_checks):
            task.update(status="QC_FAILED_BLOCKED", output_csv=str(target.relative_to(ROOT)), sha256=digest, qc=checks)
            raise ValueError(f"QC failed for {task['batch_id']}: {checks}")
        task.update({
            "status": "MERGED", "output_csv": str(target.relative_to(ROOT)),
            "sha256": digest, "partition_path": _write_partition(frame, task, set(slices[task["export_tile_id"]])),
            "qc": checks, "qc_passed_at_utc": now(),
        })
        completed += 1
    return completed


def task_map(manifest: dict) -> dict[str, dict]:
    return {logical_key(task): task for task in manifest["tasks"]}


def wave_complete(state: dict, manifest: dict) -> bool:
    active = state.get("active_wave")
    if not active:
        return False
    lookup = task_map(manifest)
    return all(lookup[key]["status"] in TERMINAL_COVERAGE_STATES for key in active["task_keys"])


def close_wave(state: dict, manifest: dict) -> None:
    active = state["active_wave"]
    lookup = task_map(manifest)
    active["completed_at_utc"] = now()
    active["rows"] = sum(lookup[key]["expected_rows"] for key in active["task_keys"])
    active["successful_eecu_seconds"] = sum(float(lookup[key].get("batch_eecu_usage_seconds") or 0) for key in active["task_keys"])
    state["completed_waves"].append(active)
    state["active_wave"] = None


def create_wave(state: dict, manifest: dict, wave_size: int) -> bool:
    ensure_disk_space(COVERAGE_PARQUET)
    keys = choose_wave(manifest["tasks"], wave_size)
    if not keys:
        return False
    wave_id = f"W{int(state['next_wave_number']):04d}"
    lookup = task_map(manifest)
    for key in keys:
        lookup[key]["wave_id"] = wave_id
    state["active_wave"] = {"wave_id": wave_id, "task_keys": keys, "created_at_utc": now()}
    state["next_wave_number"] += 1
    state["wave_size"] = wave_size
    return True


def retry_ready(task: dict) -> bool:
    threshold = task.get("retry_not_before_utc")
    if not threshold:
        return True
    return datetime.fromisoformat(threshold.replace("Z", "+00:00")) <= datetime.now(timezone.utc)


def submit_available(manifest: dict, state: dict) -> int:
    ensure_disk_space(COVERAGE_PARQUET)
    ensure_asset_folder()
    remote = remote_tasks()
    # Remote listings and per-task status calls are not an atomic snapshot.
    # Use the more conservative count so a just-finished remote task cannot
    # open a third slot while its local status is still active (or vice versa).
    local_active = sum(task["status"] in ACTIVE_STATES for task in manifest["tasks"])
    observed_active = max(project_active_count(remote), local_active)
    capacity = max(0, int(state["max_active_tasks"]) - observed_active)
    if capacity == 0 or not state.get("active_wave"):
        return 0
    lookup = task_map(manifest)
    submitted = 0
    for key in state["active_wave"]["task_keys"]:
        if submitted >= capacity:
            break
        task = lookup[key]
        if task["status"] not in {"PENDING", "FAILED_RETRYABLE"} or not retry_ready(task):
            continue
        if asset_exists(task["asset_id"]):
            task["status"] = "REMOTE_COMPLETED"
            continue
        collection = build_exportable_observations(projected_ee_grid(tile_id=task["export_tile_id"]), task["year"], task["month"])
        export = ee.batch.Export.table.toAsset(
            collection=collection, description=task["batch_id"], assetId=task["asset_id"]
        )
        export.start()
        task.update({
            "task_id": export.id, "status": "SUBMITTED", "remote_state": "READY",
            "attempts": int(task["attempts"]) + 1, "submitted_at_utc": now(),
            "error_message": None, "failure_classification": None, "retry_not_before_utc": None,
        })
        submitted += 1
    return submitted


def blocked_tasks(manifest: dict) -> list[dict]:
    return [task for task in manifest["tasks"] if task["status"] in {"FAILED_BLOCKED", "QC_FAILED_BLOCKED"}]


def summary(manifest: dict, state: dict) -> dict:
    statuses: dict[str, int] = {}
    for task in manifest["tasks"]:
        statuses[task["status"]] = statuses.get(task["status"], 0) + 1
    covered = sum(task["status"] in TERMINAL_COVERAGE_STATES for task in manifest["tasks"])
    rows = sum(task["expected_rows"] for task in manifest["tasks"] if task["status"] in TERMINAL_COVERAGE_STATES)
    attempts = [attempt for task in manifest["tasks"] for attempt in task.get("attempt_history", [])]
    return {
        "scheduler_status": state["scheduler_status"], "active_wave": state.get("active_wave"),
        "completed_waves": len(state.get("completed_waves", [])), "task_statuses": statuses,
        "covered_tasks": covered, "total_tasks": len(manifest["tasks"]),
        "covered_rows": rows, "expected_rows": manifest["expected_rows"],
        "coverage_percent": round(100 * covered / len(manifest["tasks"]), 4),
        "reused_full_tile_partitions": manifest.get("reused_full_tile_partitions", 0),
        "successful_eecu_seconds": sum(float(item.get("batch_eecu_usage_seconds") or 0) for item in attempts if item.get("remote_state") == "COMPLETED"),
        "failed_eecu_seconds": sum(float(item.get("batch_eecu_usage_seconds") or 0) for item in attempts if item.get("remote_state") != "COMPLETED"),
        "blocked_tasks": [{"batch_id": task["batch_id"], "status": task["status"], "error": task.get("error_message")} for task in blocked_tasks(manifest)],
        "disk_free_gb": round(shutil.disk_usage(ROOT).free / 1024**3, 3),
    }


def sync(manifest: dict, state: dict) -> None:
    refresh_remote(manifest)
    # Persist remote completion before network download so a client/network
    # interruption can resume without recovering or resubmitting the task.
    save_all(manifest, state)
    download_and_qc(manifest)
    if wave_complete(state, manifest):
        close_wave(state, manifest)
    save_all(manifest, state)


def run(manifest: dict, state: dict, *, wave_size: int, max_waves: int, poll_seconds: int, max_runtime_minutes: int) -> None:
    state.update(begin_resume(state))
    state["resume_started_at_utc"] = now()
    # Critical: persist released control flags before the loop reads STATE.
    # Otherwise a prior pause is immediately reloaded and resume exits.
    save_all(manifest, state)
    starting_completed = len(state["completed_waves"])
    deadline = time.monotonic() + max_runtime_minutes * 60 if max_runtime_minutes else None
    while True:
        latest_state = read_json(STATE) if STATE.exists() else state
        if latest_state.get("pause_requested") or latest_state.get("stop_requested"):
            state.update(latest_state)
            state["scheduler_status"] = "PAUSED" if state.get("pause_requested") else "STOPPED_SAFE"
            save_all(manifest, state)
            return
        try:
            sync(manifest, state)
        except DownloadTransient as exc:
            state["last_transient_error"] = str(exc)
            state["last_transient_error_at_utc"] = now()
            save_all(manifest, state)
            print(json.dumps({"scheduler_status": "RUNNING_DOWNLOAD_BACKOFF", "error": str(exc)}, ensure_ascii=False), flush=True)
            time.sleep(max(15, poll_seconds))
            continue
        if blocked_tasks(manifest):
            state["scheduler_status"] = "PAUSED_BLOCKED"
            state["stop_reason"] = "NON_RETRYABLE_REMOTE_OR_QC_BLOCKER"
            state["required_user_action"] = "Inspect blocked_tasks, remediate cause, then run resume with the same manifest"
            save_all(manifest, state)
            return
        if not state.get("active_wave"):
            waves_done = len(state["completed_waves"]) - starting_completed
            if max_waves and waves_done >= max_waves:
                state["scheduler_status"] = "PAUSED_WAVE_LIMIT"
                state["stop_reason"] = "REQUESTED_MAX_WAVES_REACHED"
                state["required_user_action"] = "Run resume to continue the preserved checkpoint"
                save_all(manifest, state)
                return
            if not create_wave(state, manifest, wave_size):
                state["scheduler_status"] = "FULL_CITY_COMPLETED" if summary(manifest, state)["covered_tasks"] == len(manifest["tasks"]) else "PAUSED_NO_ELIGIBLE_TASKS"
                state["stop_reason"] = None if state["scheduler_status"] == "FULL_CITY_COMPLETED" else "NO_ELIGIBLE_TASKS_WITH_INCOMPLETE_COVERAGE"
                save_all(manifest, state)
                return
        submit_available(manifest, state)
        save_all(manifest, state)
        print(json.dumps(summary(manifest, state), ensure_ascii=False), flush=True)
        if shutil.disk_usage(ROOT).free < 5 * 1024**3:
            state["scheduler_status"] = "PAUSED_LOW_DISK"
            state["stop_reason"] = "DISK_SPACE_SAFETY_GATE"
            state["required_user_action"] = "Provide at least 5 GiB free space; do not delete raw data automatically"
            save_all(manifest, state)
            return
        if deadline and time.monotonic() >= deadline:
            state["scheduler_status"] = "PAUSED_RUNTIME_LIMIT"
            state["stop_reason"] = "REQUESTED_RUNTIME_LIMIT_REACHED"
            save_all(manifest, state)
            return
        time.sleep(max(5, poll_seconds))


def request_control(action: str) -> tuple[dict, dict]:
    manifest, state = prepare()
    if action == "pause":
        state.update(pause_requested=True, scheduler_status="PAUSE_REQUESTED")
    elif action == "stop":
        state.update(stop_requested=True, scheduler_status="STOP_REQUESTED_SAFE")
    save_all(manifest, state)
    return manifest, state


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "dry-run", "run", "status", "resume", "pause", "stop"])
    parser.add_argument("--project", default="urbancool-ai-huit-2026")
    parser.add_argument("--wave-size", type=int, default=24)
    parser.add_argument("--max-waves", type=int, default=0, help="0 means continue until a safety gate stops the scheduler")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--max-runtime-minutes", type=int, default=0, help="0 means no runtime limit")
    args = parser.parse_args()
    if not 1 <= args.wave_size <= 24:
        parser.error("--wave-size must be between 1 and 24")
    if args.action in {"pause", "stop"}:
        manifest, state = request_control(args.action)
    else:
        manifest, state = prepare()
        if args.action == "dry-run":
            preview = choose_wave(manifest["tasks"], args.wave_size)
            payload = summary(manifest, state) | {"next_wave_preview": preview}
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        if args.action in {"status", "run", "resume"}:
            ee.Initialize(project=args.project)
        if args.action == "status":
            sync(manifest, state)
        elif args.action in {"run", "resume"}:
            run(manifest, state, wave_size=args.wave_size, max_waves=args.max_waves, poll_seconds=args.poll_seconds, max_runtime_minutes=args.max_runtime_minutes)
    print(json.dumps(summary(manifest, state), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
