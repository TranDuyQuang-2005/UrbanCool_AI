"""Crash-safe runner for the authorized Phase 18 full-city 2025 annual LST work.

Only the 520 tasks in the frozen annual manifest can be submitted.  The first
20 representative tasks run sequentially; later work is bounded to three
concurrent tasks.  Every remote attempt counts against the approved budget.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import ee
import numpy as np
import pandas as pd
from google.auth.exceptions import TransportError
from googleapiclient.errors import HttpError as GoogleHttpError
from urllib3.exceptions import HTTPError as Urllib3HttpError

from run_phase18_continuation import ee_grids
from run_phase18_controlled import observed_monthly_task


ROOT = Path(__file__).resolve().parents[1]
PROJECT = "urbancool-ai-huit-2026"
OUT = ROOT / "reports" / "phase18_annual"
RAW = OUT / "raw_tasks"
MANIFEST_PATH = OUT / "full_city_2025_execution_manifest.json"
POLICY_PATH = OUT / "annual_resource_policy.json"
REGISTRY_PATH = OUT / "full_city_2025_task_registry.json"
STATE_PATH = OUT / "full_city_2025_execution_state.json"
USAGE_PATH = OUT / "full_city_2025_resource_usage.json"
PREFLIGHT_PATH = OUT / "full_city_2025_remote_preflight.json"
CANARY_PATH = OUT / "annual_canary_resource_audit.json"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
ASSET_FOLDER = f"projects/{PROJECT}/assets/phase18_annual_2025"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_MANIFEST = "4C2D2DF512A1BF2B51E6833ADE12914183E39DBA66192FDBE198507CD2ABE956"
AUTHORIZED_MONTHS = {1, 3, 4, 5, 6, 7, 8, 10, 11, 12}
MAX_TASKS = 520
MAX_ATTEMPTS = 3
MAX_CONCURRENCY = 3
WARNING_EECU = 5.0
STOP_EECU = 10.0
STAGE1_BUDGET = 200.0
TOTAL_BUDGET = 1500.0
REVISION_ID = "PHASE18_ANNUAL_2025_2026_11_26"
EXPECTED_AGGREGATION = "PIXEL_TEMPORAL_MEDIAN_THEN_EXPLICIT_PIXEL_AREA_WEIGHTED_SPATIAL_MEAN"
ACTIVE = {"SUBMISSION_INTENT", "SUBMISSION_AMBIGUOUS", "SUBMITTED", "READY", "RUNNING"}
TERMINAL_REMOTE = {"COMPLETED", "FAILED", "CANCELLED"}
TERMINAL_LOGICAL = {"QC_COMPLETED", "FAILED_BLOCKED", "ASSET_RECONCILIATION_REQUIRED"}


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


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    def clean(item):
        if isinstance(item, dict):
            return {str(key): clean(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(val) for val in item]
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
    # A fixed ``.tmp`` name is unsafe when a prior interrupted write remains or
    # when Windows briefly holds a file handle (for example an indexer/AV scan).
    # A process-unique temporary preserves atomic promotion without allowing
    # concurrent writers to trample each other's staging file.
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    temporary.write_text(
        json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    # Replacing an existing file can fail transiently with WinError 5 while a
    # reader has the destination open.  Retry only this local atomic promotion;
    # this is deliberately unrelated to GEE task submission/retry policy.
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 7:
                # Keep the unique temporary as forensic/recovery evidence.
                raise
            time.sleep(min(0.05 * (2 ** attempt), 1.0))


def initialize() -> None:
    ee.Initialize(project=PROJECT)


def asset_exists(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except ee.EEException as exc:
        message = str(exc).lower()
        if "not found" in message or "does not exist" in message:
            return False
        raise


def ensure_asset_folder() -> None:
    if not asset_exists(ASSET_FOLDER):
        ee.data.createAsset({"type": "FOLDER"}, ASSET_FOLDER)


def frozen_manifest() -> dict:
    manifest = read_json(MANIFEST_PATH)
    policy = read_json(POLICY_PATH)
    actual_manifest_sha = sha256(MANIFEST_PATH)
    checks = {
        "manifest_sha": actual_manifest_sha == EXPECTED_MANIFEST == policy.get("manifest_sha256"),
        "master_sha": sha256(MASTER) == EXPECTED_MASTER == manifest.get("master_sha256"),
        "status": manifest.get("status") == "FROZEN_BEFORE_SUBMISSION",
        "tasks": len(manifest.get("tasks", [])) == MAX_TASKS,
        "unique_tasks": len({task["task_key"] for task in manifest["tasks"]}) == MAX_TASKS,
        "months": {int(task["month"]) for task in manifest["tasks"]} == AUTHORIZED_MONTHS,
        "year": {int(task["year"]) for task in manifest["tasks"]} == {2025},
        "rows": sum(int(task["cell_count_contract"]) for task in manifest["tasks"]) == 259620,
        "qa": manifest.get("qa_profile") == "qa_5",
        "task_ceiling": manifest.get("maximum_new_logical_tasks") == 520,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Frozen annual manifest lock failed: {checks}")
    return manifest


def planned_tasks() -> list[dict]:
    tasks = []
    for source in frozen_manifest()["tasks"]:
        task = dict(source)
        task.update({
            "asset_id": f"{ASSET_FOLDER}/{source['task_key']}",
            "description": source["task_key"],
            "active_description": source["task_key"],
            "status": "PENDING",
            "attempts": 0,
            "max_attempts": MAX_ATTEMPTS,
            "task_id": None,
            "remote_state": None,
            "error": None,
            "download_path": None,
            "batch_eecu_usage_seconds": None,
            "authorized": True,
            "revision_id": REVISION_ID,
        })
        tasks.append(task)
    return tasks


def load_registry() -> dict:
    planned = planned_tasks()
    planned_keys = [task["task_key"] for task in planned]
    if not REGISTRY_PATH.exists():
        write_json(REGISTRY_PATH, {
            "phase": 18,
            "workstream": "FULL_CITY_2025_OBSERVED_LST",
            "project": PROJECT,
            "asset_folder": ASSET_FOLDER,
            "manifest_sha256": sha256(MANIFEST_PATH),
            "created_at_utc": now(),
            "authorized_task_count": MAX_TASKS,
            "max_active": MAX_CONCURRENCY,
            "tasks": planned,
        })
    registry = read_json(REGISTRY_PATH)
    actual_keys = [task["task_key"] for task in registry.get("tasks", [])]
    if actual_keys != planned_keys or len(actual_keys) != MAX_TASKS:
        raise RuntimeError("Annual registry diverged from frozen 520-task manifest")
    for actual, frozen in zip(registry["tasks"], planned):
        if (
            actual["cell_ids_sha256"] != frozen["cell_ids_sha256"]
            or int(actual["cell_count_contract"]) != int(frozen["cell_count_contract"])
        ):
            raise RuntimeError(f"Annual registry cell contract changed: {actual['task_key']}")
    return registry


def save_registry(registry: dict, state: dict | None = None) -> None:
    registry["updated_at_utc"] = now()
    write_json(REGISTRY_PATH, registry)
    if state is not None:
        state["updated_at_utc"] = now()
        write_json(STATE_PATH, state)


def attempts(registry: dict) -> list[dict]:
    return [attempt for task in registry["tasks"] for attempt in task.get("attempt_history", [])]


def canary_keys() -> list[str]:
    return list(frozen_manifest()["canary_selection"]["task_keys"])


def collection_for(task: dict):
    cell_ids = [str(value) for value in task["cell_ids"]]
    if len(cell_ids) != int(task["cell_count_contract"]) or hash_values(cell_ids) != task["cell_ids_sha256"]:
        raise RuntimeError(f"Cell lock mismatch: {task['task_key']}")
    grid, _ = ee_grids(cell_ids)
    return observed_monthly_task(grid, int(task["year"]), int(task["month"]))


def status_with_retry(task_id: str, maximum_calls: int = 6) -> dict:
    last_error = None
    for call_number in range(1, maximum_calls + 1):
        try:
            return ee.data.getTaskStatus(task_id)[0]
        except Exception as exc:
            if not retryable_status_query_exception(exc):
                raise
            last_error = exc
            if call_number == maximum_calls:
                break
            delay_seconds = min(30, 2 ** call_number)
            print(json.dumps({
                "event": "EARTH_ENGINE_STATUS_QUERY_RETRY",
                "task_id": task_id,
                "call_number": call_number,
                "maximum_calls": maximum_calls,
                "delay_seconds": delay_seconds,
                "exception_type": type(exc).__name__,
                "message": str(exc),
            }, ensure_ascii=False), file=sys.stderr, flush=True)
            time.sleep(delay_seconds)
    raise ConnectionError(f"Earth Engine status unavailable after {maximum_calls} calls: {last_error}") from last_error


def retryable_status_query_exception(exc: Exception) -> bool:
    """Retry only transient read/query failures; never retry auth, QC, or submission."""
    if isinstance(exc, (ConnectionError, OSError, TimeoutError, TransportError, Urllib3HttpError)):
        return True
    if isinstance(exc, GoogleHttpError):
        status = getattr(getattr(exc, "resp", None), "status", None)
        return status in {408, 429, 500, 502, 503, 504}
    if isinstance(exc, ee.EEException):
        message = str(exc).lower()
        permanent_tokens = (
            "authentication", "unauthenticated", "permission", "forbidden",
            "not authorized", "invalid credential", "does not exist",
        )
        if any(token in message for token in permanent_tokens):
            return False
        transient_tokens = (
            "internal error", "temporarily unavailable", "service unavailable",
            "deadline exceeded", "timed out", "timeout", "connection",
            "rate limit", "too many requests", "http 429", "http 500",
            "http 502", "http 503", "http 504",
        )
        return any(token in message for token in transient_tokens)
    return False


def refresh(registry: dict) -> None:
    for task in registry["tasks"]:
        if task["status"] in TERMINAL_LOGICAL or not task.get("task_id"):
            continue
        status = status_with_retry(task["task_id"])
        remote_state = status.get("state")
        eecu = status.get("batch_eecu_usage_seconds")
        duration = (
            status.get("update_timestamp_ms", 0) - status.get("creation_timestamp_ms", 0)
            if status.get("update_timestamp_ms") and status.get("creation_timestamp_ms") else None
        )
        task.update(remote_state=remote_state, batch_eecu_usage_seconds=eecu, duration_ms=duration)
        history = task.get("attempt_history", [])
        if history and history[-1].get("task_id") == task.get("task_id"):
            history[-1].update(
                remote_state=remote_state,
                batch_eecu_usage_seconds=eecu,
                duration_ms=duration,
                error=status.get("error_message"),
                reconciled_at_utc=now(),
            )
        if remote_state in {"READY", "RUNNING"}:
            task["status"] = remote_state
        elif remote_state == "COMPLETED":
            task["status"] = "REMOTE_COMPLETED"
            task["completed_at_utc"] = task.get("completed_at_utc") or now()
        elif remote_state in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
            task["error"] = status.get("error_message")
            retryable = any(
                token in str(task["error"]).lower()
                for token in ("internal", "timeout", "429", "quota", "unavailable")
            )
            task["status"] = (
                "FAILED_RETRYABLE"
                if retryable and int(task["attempts"]) < MAX_ATTEMPTS
                else "FAILED_BLOCKED"
            )


def qc_frame(task: dict, frame: pd.DataFrame) -> tuple[bool, str]:
    required = {
        "cell_id", "year", "month", "qa_profile", "aggregation",
        "analysis_geometry_area_m2", "analysis_geometry_hash",
        "rasterized_support_area_m2", "valid_pixel_area_m2",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        return False, f"required columns missing: {missing}"
    expected = int(task["cell_count_contract"])
    actual_ids = frame.cell_id.astype(str)
    if len(frame) != expected or actual_ids.nunique() != expected:
        return False, f"row/cell mismatch rows={len(frame)} unique={actual_ids.nunique()} expected={expected}"
    if set(actual_ids) != set(str(value) for value in task["cell_ids"]):
        return False, "cell universe mismatch"
    if not frame.qa_profile.eq("qa_5").all():
        return False, "qa_5 contract mismatch"
    if not frame.aggregation.eq(EXPECTED_AGGREGATION).all():
        return False, "target reducer contract mismatch"
    if not pd.to_numeric(frame.year, errors="coerce").eq(2025).all():
        return False, "year mismatch"
    if not pd.to_numeric(frame.month, errors="coerce").eq(int(task["month"])).all():
        return False, "month mismatch"
    analysis_area = pd.to_numeric(frame.analysis_geometry_area_m2, errors="coerce")
    raster_area = pd.to_numeric(frame.rasterized_support_area_m2, errors="coerce").fillna(0)
    valid_area = pd.to_numeric(frame.valid_pixel_area_m2, errors="coerce").fillna(0)
    if analysis_area.isna().any() or analysis_area.le(0).any() or frame.analysis_geometry_hash.isna().any():
        return False, "invalid analysis geometry"
    if (valid_area < 0).any() or (raster_area < 0).any() or (valid_area > raster_area * 1.000001).any():
        return False, "invalid raster support/valid area relation"
    return True, "PASS"


def download_completed(registry: dict) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for task in registry["tasks"]:
        if task["status"] not in {"REMOTE_COMPLETED", "DOWNLOAD_RETRY_PENDING"}:
            continue
        csv_path = RAW / f"{task['task_key']}.csv"
        if not csv_path.exists():
            partial = csv_path.with_suffix(".csv.part")
            try:
                url = ee.FeatureCollection(task["asset_id"]).getDownloadURL(filetype="CSV")
                with urlopen(url, timeout=900) as response, partial.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                partial.replace(csv_path)
                task["download_error"] = None
            except (HTTPError, URLError, TimeoutError, ConnectionError, OSError) as exc:
                partial.unlink(missing_ok=True)
                count = int(task.get("download_attempts") or 0) + 1
                task.update(download_attempts=count, download_error=f"{type(exc).__name__}: {exc}")
                task["status"] = "FAILED_BLOCKED" if count >= 6 else "DOWNLOAD_RETRY_PENDING"
                continue
        frame = pd.read_csv(csv_path)
        passed, reason = qc_frame(task, frame)
        if not passed:
            task.update(status="FAILED_BLOCKED", error=f"QC failed: {reason}")
            continue
        parquet_path = RAW / f"{task['task_key']}.parquet"
        frame.to_parquet(parquet_path, index=False)
        task.update(
            status="QC_COMPLETED",
            download_path=str(parquet_path.relative_to(ROOT)),
            download_bytes=csv_path.stat().st_size,
            parquet_bytes=parquet_path.stat().st_size,
            sha256=sha256(parquet_path),
            row_count=len(frame),
            accepted_count=int(frame.get("observed_lst_qa5_c", pd.Series(index=frame.index, dtype=float)).notna().sum()),
            qc_status=reason,
            qc_completed_at_utc=now(),
        )


def reconcile(registry: dict) -> None:
    refresh(registry)
    download_completed(registry)


def usage_summary(registry: dict) -> dict:
    history = attempts(registry)
    terminal = [attempt for attempt in history if attempt.get("remote_state") in TERMINAL_REMOTE]
    reported = [float(a["batch_eecu_usage_seconds"]) for a in terminal if a.get("batch_eecu_usage_seconds") is not None]
    missing_eecu = [a for a in terminal if a.get("batch_eecu_usage_seconds") is None]
    stage1 = [a for a in terminal if a.get("stage") == "CANARY"]
    stage1_eecu = [float(a["batch_eecu_usage_seconds"]) for a in stage1 if a.get("batch_eecu_usage_seconds") is not None]
    active = [a for a in history if a.get("remote_state") in {"READY", "RUNNING"}]
    warnings = [a for a in terminal if a.get("batch_eecu_usage_seconds") is not None and float(a["batch_eecu_usage_seconds"]) > WARNING_EECU]
    return {
        "generated_at_utc": now(),
        "revision_id": REVISION_ID,
        "planned_logical_tasks": MAX_TASKS,
        "attempts_submitted": len(history),
        "terminal_attempts": len(terminal),
        "active_attempts": len(active),
        "terminal_attempts_missing_eecu": len(missing_eecu),
        "reported_additional_eecu_s": sum(reported),
        "remaining_additional_budget_eecu_s": TOTAL_BUDGET - sum(reported),
        "maximum_attempt_eecu_s": max(reported, default=0.0),
        "warning_attempts_above_5s": len(warnings),
        "canary_terminal_attempts": len(stage1),
        "canary_reported_eecu_s": sum(stage1_eecu),
        "canary_budget_remaining_eecu_s": STAGE1_BUDGET - sum(stage1_eecu),
        "download_bytes": sum(int(task.get("download_bytes") or 0) for task in registry["tasks"]),
        "logical_statuses": dict(Counter(task["status"] for task in registry["tasks"])),
        "qc_completed": sum(task["status"] == "QC_COMPLETED" for task in registry["tasks"]),
        "pending": sum(task["status"] == "PENDING" for task in registry["tasks"]),
    }


def gate(registry: dict, stage: str, prospective_submissions: int = 0) -> tuple[bool, str]:
    info = usage_summary(registry)
    terminal = [attempt for attempt in attempts(registry) if attempt.get("remote_state") in TERMINAL_REMOTE]
    if info["terminal_attempts_missing_eecu"]:
        return False, f"{info['terminal_attempts_missing_eecu']} terminal attempts lack EECU metadata"
    excessive = [
        attempt for attempt in terminal
        if float(attempt.get("batch_eecu_usage_seconds") or 0) > STOP_EECU
    ]
    if excessive:
        item = excessive[-1]
        return False, f"attempt {item['description']} reported {item['batch_eecu_usage_seconds']:.6f} EECU-s > {STOP_EECU:.3f}"
    if stage == "CANARY" and info["canary_reported_eecu_s"] > STAGE1_BUDGET:
        return False, f"canary EECU {info['canary_reported_eecu_s']:.6f} exceeds {STAGE1_BUDGET:.3f}"
    reserved = (info["active_attempts"] + prospective_submissions) * STOP_EECU
    if info["reported_additional_eecu_s"] + reserved > TOTAL_BUDGET:
        return False, "reported usage plus maximum in-flight exposure exceeds annual budget"
    return True, "PASS"


def feasibility(registry: dict) -> dict:
    sample = [
        float(attempt["batch_eecu_usage_seconds"])
        for attempt in attempts(registry)
        if attempt.get("stage") == "CANARY"
        and attempt.get("remote_state") == "COMPLETED"
        and attempt.get("batch_eecu_usage_seconds") is not None
    ]
    remaining = sum(task["status"] != "QC_COMPLETED" for task in registry["tasks"])
    ordered = sorted(sample)
    quantile = lambda q: float(np.quantile(ordered, q)) if ordered else math.nan
    used = usage_summary(registry)["reported_additional_eecu_s"]
    low_unit, central_unit, high_unit = quantile(.10), quantile(.50), quantile(.90)
    conservative_unit = min(STOP_EECU, max(high_unit, statistics.mean(ordered) + 2 * statistics.stdev(ordered))) if len(ordered) > 1 else (ordered[0] if ordered else STOP_EECU)
    canary_measurements = []
    for task in registry["tasks"]:
        if not any(attempt.get("stage") == "CANARY" for attempt in task.get("attempt_history", [])):
            continue
        measurement = {
            "task_key": task["task_key"],
            "month": int(task["month"]),
            "chunk_index": int(task["chunk_index"]),
            "status": task["status"],
            "export_row_count": task.get("row_count"),
            "valid_target_count": task.get("accepted_count"),
            "download_bytes": task.get("download_bytes"),
        }
        task_xy = np.asarray([tuple(map(int, str(cell).split("_"))) for cell in task["cell_ids"]], dtype=float) * 500.0
        measurement["grid_centroid_x_m"] = float(task_xy[:, 0].mean())
        measurement["grid_centroid_y_m"] = float(task_xy[:, 1].mean())
        completed_attempts = [
            attempt for attempt in task.get("attempt_history", [])
            if attempt.get("stage") == "CANARY" and attempt.get("remote_state") == "COMPLETED"
        ]
        if completed_attempts:
            attempt = completed_attempts[-1]
            measurement.update(
                actual_eecu_s=attempt.get("batch_eecu_usage_seconds"),
                runtime_ms=attempt.get("duration_ms"),
            )
        path = ROOT / str(task.get("download_path") or "")
        if task.get("status") == "QC_COMPLETED" and path.is_file():
            frame = pd.read_parquet(path)
            scene_raw = (
                frame["scene_count_l2sp"]
                if "scene_count_l2sp" in frame.columns
                else pd.Series(0, index=frame.index, dtype="float64")
            )
            target_raw = (
                frame["observed_lst_qa5_c"]
                if "observed_lst_qa5_c" in frame.columns
                else pd.Series(np.nan, index=frame.index, dtype="float64")
            )
            scene_count = pd.to_numeric(scene_raw, errors="coerce").fillna(0)
            accepted = pd.to_numeric(target_raw, errors="coerce").notna()
            products = frame.get("product_ids", pd.Series(index=frame.index, dtype=str)).dropna().astype(str)
            measurement.update(
                scene_count_min=float(scene_count.min()),
                scene_count_mean=float(scene_count.mean()),
                scene_count_max=float(scene_count.max()),
                source_present_cells=int(scene_count.gt(0).sum()),
                no_l2sp_source_cells=int(scene_count.le(0).sum()),
                source_present_no_qa5_valid_target=int((scene_count.gt(0) & ~accepted).sum()),
                processing_versions=sorted(frame.get("processing_versions", pd.Series(index=frame.index, dtype=str)).dropna().astype(str).unique().tolist()),
                source_processing_level="LANDSAT_COLLECTION_2_LEVEL_2_L2SP",
                all_nonempty_product_ids_l2sp=bool(products.str.contains("_L2SP_").all()) if len(products) else None,
            )
        canary_measurements.append(measurement)

    separation_by_month = {}
    for month in AUTHORIZED_MONTHS:
        pair = [item for item in canary_measurements if int(item["month"]) == month]
        if len(pair) == 2:
            separation_by_month[str(month)] = float(math.hypot(
                pair[0]["grid_centroid_x_m"] - pair[1]["grid_centroid_x_m"],
                pair[0]["grid_centroid_y_m"] - pair[1]["grid_centroid_y_m"],
            ))

    result = {
        "status": "PASS_CONTINUE" if ordered and used + remaining * conservative_unit <= TOTAL_BUDGET and max(ordered) <= STOP_EECU else "FAIL_PAUSE",
        "generated_at_utc": now(),
        "canary_attempts": len(ordered),
        "warning_attempts": sum(value > WARNING_EECU for value in ordered),
        "minimum_eecu_s": min(ordered, default=None),
        "maximum_eecu_s": max(ordered, default=None),
        "mean_eecu_s": statistics.mean(ordered) if ordered else None,
        "low_unit_eecu_s": low_unit,
        "central_unit_eecu_s": central_unit,
        "high_unit_eecu_s": high_unit,
        "conservative_unit_eecu_s": conservative_unit,
        "remaining_logical_tasks": remaining,
        "reported_eecu_s": used,
        "projected_low_remaining_eecu_s": remaining * low_unit,
        "projected_central_remaining_eecu_s": remaining * central_unit,
        "projected_high_remaining_eecu_s": remaining * high_unit,
        "projected_conservative_remaining_eecu_s": remaining * conservative_unit,
        "approved_remaining_budget_eecu_s": TOTAL_BUDGET - used,
        "feasible": bool(ordered and used + remaining * conservative_unit <= TOTAL_BUDGET and max(ordered) <= STOP_EECU),
        "canary_measurements": canary_measurements,
        "spatial_pair_separation_m_by_month": separation_by_month,
    }
    write_json(CANARY_PATH, result)
    return result


def remote_records_for(task: dict) -> list[dict]:
    """Find task records that may belong to this logical task.

    This query is deliberately separate from export submission.  A query error
    is never interpreted as permission to submit.
    """
    records = []
    prefix = task["description"]
    for record in ee.data.getTaskList():
        description = str(record.get("description") or "")
        if description == prefix or description.startswith(prefix + "_a"):
            records.append(record)
    return sorted(records, key=lambda item: int(item.get("creation_timestamp_ms") or 0))


def reconcile_unrecorded_remote_attempts(registry: dict, task: dict, stage: str) -> bool:
    """Attach remotely visible attempts that survived a local interruption."""
    known = {entry.get("task_id") for entry in task.get("attempt_history", [])}
    unrecorded = [item for item in remote_records_for(task) if item.get("id") not in known]
    if not unrecorded:
        return False
    for record in unrecorded:
        attempt_number = int(task.get("attempts") or 0) + 1
        entry = {
            "revision_id": REVISION_ID,
            "stage": stage,
            "logical_task_key": task["task_key"],
            "attempt_number": attempt_number,
            "description": record.get("description"),
            "task_id": record.get("id"),
            "submitted_at_utc": datetime.fromtimestamp(
                float(record.get("creation_timestamp_ms") or 0) / 1000,
                tz=timezone.utc,
            ).isoformat() if record.get("creation_timestamp_ms") else None,
            "remote_state": record.get("state"),
            "batch_eecu_usage_seconds": record.get("batch_eecu_usage_seconds"),
            "duration_ms": (
                int(record.get("update_timestamp_ms")) - int(record.get("creation_timestamp_ms"))
                if record.get("update_timestamp_ms") and record.get("creation_timestamp_ms") else None
            ),
            "error": record.get("error_message"),
            "recovered_from_remote_after_ambiguous_submission": True,
            "reconciled_at_utc": now(),
        }
        task.setdefault("attempt_history", []).append(entry)
        task["attempts"] = attempt_number
    latest = unrecorded[-1]
    remote_state = latest.get("state")
    task.update(
        task_id=latest.get("id"),
        active_description=latest.get("description"),
        remote_state=remote_state,
        batch_eecu_usage_seconds=latest.get("batch_eecu_usage_seconds"),
        error=latest.get("error_message"),
    )
    if remote_state in {"READY", "RUNNING"}:
        task["status"] = remote_state
    elif remote_state == "COMPLETED":
        task["status"] = "REMOTE_COMPLETED"
    else:
        retryable = any(
            token in str(task.get("error") or "").lower()
            for token in ("internal", "timeout", "429", "quota", "unavailable")
        )
        task["status"] = (
            "FAILED_RETRYABLE"
            if retryable and int(task["attempts"]) < MAX_ATTEMPTS
            else "FAILED_BLOCKED"
        )
    task.pop("submission_intent", None)
    save_registry(registry, usage_summary(registry) | {
        "status": "REMOTE_SUBMISSION_RECONCILED",
        "reconciled_task": task["task_key"],
    })
    return True


def submit(registry: dict, task: dict, stage: str) -> bool:
    if task["status"] not in {"PENDING", "FAILED_RETRYABLE"}:
        raise RuntimeError(f"Task not submit-ready: {task['task_key']} {task['status']}")
    if int(task["attempts"]) >= MAX_ATTEMPTS:
        task.update(status="FAILED_BLOCKED", error="Maximum three attempts exhausted")
        return False
    if int(task["year"]) != 2025 or int(task["month"]) not in AUTHORIZED_MONTHS:
        raise RuntimeError(f"Unauthorized scope rejected: {task['task_key']}")
    if asset_exists(task["asset_id"]):
        task.update(
            status="ASSET_RECONCILIATION_REQUIRED",
            error=f"Existing destination asset requires validated reconciliation: {task['asset_id']}",
        )
        save_registry(registry, usage_summary(registry) | {
            "status": "PAUSED_ASSET_COLLISION",
            "blocked": [{"task_key": task["task_key"], "error": task["error"]}],
        })
        return False
    if reconcile_unrecorded_remote_attempts(registry, task, stage):
        return False
    attempt_number = int(task["attempts"]) + 1
    description = task["description"] if attempt_number == 1 else f"{task['description']}_a{attempt_number}"
    export = ee.batch.Export.table.toAsset(
        collection=collection_for(task), description=description, assetId=task["asset_id"]
    )
    task["submission_intent"] = {
        "revision_id": REVISION_ID,
        "stage": stage,
        "logical_task_key": task["task_key"],
        "attempt_number": attempt_number,
        "description": description,
        "asset_id": task["asset_id"],
        "created_at_utc": now(),
    }
    task["status"] = "SUBMISSION_INTENT"
    save_registry(registry, usage_summary(registry) | {
        "status": "SUBMISSION_INTENT_DURABLY_RECORDED",
        "intent_task": task["task_key"],
    })
    try:
        export.start()
    except Exception as exc:
        # A start() response can be lost after Earth Engine accepted the task.
        # Reconcile by description before deciding that nothing was submitted.
        try:
            if reconcile_unrecorded_remote_attempts(registry, task, stage):
                return False
        except Exception as reconcile_exc:
            task.update(
                status="SUBMISSION_AMBIGUOUS",
                error=(
                    f"Export start raised {type(exc).__name__}: {exc}; remote reconciliation "
                    f"also failed with {type(reconcile_exc).__name__}: {reconcile_exc}"
                ),
            )
            save_registry(registry, usage_summary(registry) | {
                "status": "PAUSED_SUBMISSION_RECONCILIATION",
                "blocked": [{"task_key": task["task_key"], "error": task["error"]}],
            })
            return False
        task.update(
            status="SUBMISSION_AMBIGUOUS",
            error=(
                f"Export start raised {type(exc).__name__}: {exc}; no matching remote task "
                "was visible, so automatic retry is prohibited"
            ),
        )
        save_registry(registry, usage_summary(registry) | {
            "status": "PAUSED_SUBMISSION_RECONCILIATION",
            "blocked": [{"task_key": task["task_key"], "error": task["error"]}],
        })
        return False
    entry = {
        "revision_id": REVISION_ID,
        "stage": stage,
        "logical_task_key": task["task_key"],
        "attempt_number": attempt_number,
        "description": description,
        "task_id": export.id,
        "submitted_at_utc": now(),
        "remote_state": "READY",
        "batch_eecu_usage_seconds": None,
    }
    task.setdefault("attempt_history", []).append(entry)
    task.update(
        status="SUBMITTED", remote_state="READY", task_id=export.id,
        attempts=attempt_number, active_description=description,
        submitted_at_utc=entry["submitted_at_utc"], error=None,
        execution_stage=stage,
    )
    task.pop("submission_intent", None)
    # Persist the task id immediately; do not wait for the outer polling loop.
    save_registry(registry, usage_summary(registry) | {
        "status": "SUBMISSION_RECORDED",
        "submitted_task": task["task_key"],
    })
    return True


def preflight() -> dict:
    initialize()
    manifest = frozen_manifest()
    registry = load_registry()
    ensure_asset_folder()
    reconcile(registry)
    remote = ee.data.getTaskList()
    active = [task for task in remote if task.get("state") in {"READY", "RUNNING"}]
    remote_descriptions = {task.get("description") for task in remote}
    pending_descriptions = {task["description"] for task in registry["tasks"] if task["status"] == "PENDING"}
    duplicate_descriptions = sorted(pending_descriptions & remote_descriptions)
    listed = ee.data.listAssets({"parent": ASSET_FOLDER, "pageSize": 1000}).get("assets", [])
    folder_assets = {asset["name"] for asset in listed}
    duplicate_assets = sorted(
        task["asset_id"] for task in registry["tasks"]
        if task["status"] == "PENDING" and task["asset_id"] in folder_assets
    )
    config = ee.data.getProjectConfig()
    quota = ee.data.getAssetRootQuota(f"projects/{PROJECT}/assets")
    disk = shutil.disk_usage(ROOT)
    checks = {
        "authentication": True,
        "project": PROJECT,
        "noncommercial_registration": config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
        "master_sha256": sha256(MASTER) == EXPECTED_MASTER,
        "manifest_sha256": sha256(MANIFEST_PATH) == EXPECTED_MANIFEST,
        "task_scope": len(registry["tasks"]) == 520 and all(int(task["year"]) == 2025 and int(task["month"]) in AUTHORIZED_MONTHS for task in registry["tasks"]),
        "remote_active_zero": len(active) == 0,
        "pending_description_duplicates_zero": len(duplicate_descriptions) == 0,
        "pending_asset_duplicates_zero": len(duplicate_assets) == 0,
        "asset_count_capacity": int(quota["asset_count"]["limit"] - quota["asset_count"]["usage"]) >= 520,
        "asset_byte_capacity": int(quota["asset_size"]["limit"] - quota["asset_size"]["usage"]) > 2_000_000_000,
        "local_free_bytes": int(disk.free),
        "existing_submission_count": sum(bool(task.get("task_id")) for task in registry["tasks"]),
    }
    boolean_checks = [
        checks[key] for key in (
            "authentication", "noncommercial_registration", "master_sha256", "manifest_sha256",
            "task_scope", "remote_active_zero", "pending_description_duplicates_zero",
            "pending_asset_duplicates_zero", "asset_count_capacity", "asset_byte_capacity",
        )
    ]
    status = "PASS_READY_FOR_CANARIES" if all(boolean_checks) and checks["existing_submission_count"] == 0 else "FAIL_STOP"
    result = {
        "status": status,
        "generated_at_utc": now(),
        "checks": checks,
        "project_config": config,
        "asset_quota": quota,
        "remote_active": active,
        "duplicate_descriptions": duplicate_descriptions,
        "duplicate_assets": duplicate_assets,
        "manifest_summary": {
            "tasks": len(manifest["tasks"]),
            "months": manifest["authorized_new_months"],
            "new_rows": manifest["additional_new_rows"],
            "expected_final_rows": manifest["expected_final_rows"],
        },
    }
    write_json(PREFLIGHT_PATH, result)
    save_registry(registry, {"phase": 18, "status": status, "stage": "PREFLIGHT"})
    write_json(USAGE_PATH, usage_summary(registry) | {"status": status})
    return result


def target_tasks(registry: dict, stage: str) -> list[dict]:
    if stage == "CANARY":
        lookup = {task["task_key"]: task for task in registry["tasks"]}
        return [lookup[key] for key in canary_keys()]
    return [task for task in registry["tasks"] if task["status"] != "QC_COMPLETED"]


def canaries_complete(registry: dict) -> bool:
    lookup = {task["task_key"]: task for task in registry["tasks"]}
    return all(lookup[key]["status"] == "QC_COMPLETED" for key in canary_keys())


def write_partial_checkpoint(registry: dict, status: str, blocker: str | None = None) -> None:
    rows = [{
        "task_key": task["task_key"], "year": task["year"], "month": task["month"],
        "chunk_index": task["chunk_index"], "status": task["status"],
        "row_count": task.get("row_count"), "accepted_count": task.get("accepted_count"),
        "download_path": task.get("download_path"), "attempts": task.get("attempts"),
    } for task in registry["tasks"]]
    pd.DataFrame(rows).to_csv(OUT / "full_city_2025_partial_task_index.csv", index=False)
    write_json(OUT / "full_city_2025_partial_status.json", {
        "status": status, "blocker": blocker, "generated_at_utc": now(),
        "qc_completed_tasks": sum(task["status"] == "QC_COMPLETED" for task in registry["tasks"]),
        "logical_rows_downloaded": sum(int(task.get("row_count") or 0) for task in registry["tasks"]),
        "interpretation": "Explicitly partial execution checkpoint; not a complete annual observation dataset.",
    })


def execute(stage: str, runtime_minutes: int, poll_seconds: int) -> dict:
    initialize()
    preflight_result = read_json(PREFLIGHT_PATH) if PREFLIGHT_PATH.exists() else {}
    if preflight_result.get("status") != "PASS_READY_FOR_CANARIES":
        raise RuntimeError("Annual preflight has not passed")
    registry = load_registry()
    targets = target_tasks(registry, stage)
    if stage == "ANNUAL" and not canaries_complete(registry):
        return usage_summary(registry) | {"status": "BLOCKED_CANARIES_INCOMPLETE"}
    if stage == "ANNUAL" and not feasibility(registry)["feasible"]:
        return usage_summary(registry) | {"status": "PAUSED_RESOURCE_FEASIBILITY"}
    deadline = time.monotonic() + runtime_minutes * 60 if runtime_minutes else None
    while True:
        reconcile(registry)
        allowed, reason = gate(registry, stage)
        if not allowed:
            payload = usage_summary(registry) | {"status": "PAUSED_ANNUAL_RESOURCE_GATE", "blocker": reason}
            save_registry(registry, payload)
            write_json(USAGE_PATH, payload)
            write_partial_checkpoint(registry, payload["status"], reason)
            return payload
        collision_blocked = [task for task in targets if task["status"] == "ASSET_RECONCILIATION_REQUIRED"]
        if collision_blocked:
            payload = usage_summary(registry) | {
                "status": "PAUSED_ASSET_COLLISION",
                "blocked": [{"task_key": task["task_key"], "error": task.get("error")} for task in collision_blocked],
            }
            save_registry(registry, payload)
            write_json(USAGE_PATH, payload)
            write_partial_checkpoint(registry, payload["status"], "existing asset requires content-validated reconciliation")
            return payload
        ambiguous = [task for task in targets if task["status"] == "SUBMISSION_AMBIGUOUS"]
        if ambiguous:
            payload = usage_summary(registry) | {
                "status": "PAUSED_SUBMISSION_RECONCILIATION",
                "blocked": [{"task_key": task["task_key"], "error": task.get("error")} for task in ambiguous],
            }
            save_registry(registry, payload)
            write_json(USAGE_PATH, payload)
            write_partial_checkpoint(registry, payload["status"], "ambiguous export submission requires remote reconciliation")
            return payload
        blocked = [task for task in targets if task["status"] == "FAILED_BLOCKED"]
        if blocked:
            payload = usage_summary(registry) | {
                "status": "PAUSED_TASK_FAILURE",
                "blocked": [{"task_key": task["task_key"], "error": task.get("error")} for task in blocked],
            }
            save_registry(registry, payload)
            write_json(USAGE_PATH, payload)
            write_partial_checkpoint(registry, payload["status"], "one or more logical tasks exhausted retries or failed QC")
            return payload
        if all(task["status"] == "QC_COMPLETED" for task in targets):
            payload = usage_summary(registry) | {"status": f"{stage}_COMPLETED"}
            if stage == "CANARY":
                payload["feasibility"] = feasibility(registry)
            save_registry(registry, payload)
            write_json(USAGE_PATH, payload)
            write_partial_checkpoint(registry, payload["status"], "target set fully QC-complete")
            return payload
        active = [task for task in registry["tasks"] if task["status"] in ACTIVE]
        capacity = (1 if stage == "CANARY" else MAX_CONCURRENCY) - len(active)
        ready = [task for task in targets if task["status"] in {"PENDING", "FAILED_RETRYABLE"}]
        for task in ready[:max(0, capacity)]:
            allowed, reason = gate(registry, stage, prospective_submissions=1)
            if not allowed:
                break
            submitted = submit(registry, task, stage)
            if not submitted and task["status"] in {
                "ASSET_RECONCILIATION_REQUIRED", "SUBMISSION_AMBIGUOUS", "FAILED_BLOCKED",
            }:
                break
        payload = usage_summary(registry) | {"status": f"{stage}_RUNNING", "resource_gate": reason}
        save_registry(registry, payload)
        write_json(USAGE_PATH, payload)
        print(json.dumps(payload, ensure_ascii=False), flush=True)
        if deadline and time.monotonic() >= deadline:
            payload = usage_summary(registry) | {"status": "PAUSED_RUNTIME_LIMIT"}
            save_registry(registry, payload)
            write_json(USAGE_PATH, payload)
            return payload
        time.sleep(max(10, poll_seconds))


def status() -> dict:
    initialize()
    registry = load_registry()
    reconcile(registry)
    allowed, reason = gate(registry, "ANNUAL")
    payload = usage_summary(registry) | {"status": "READY" if allowed else "PAUSED", "gate": reason}
    save_registry(registry, payload)
    write_json(USAGE_PATH, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preflight", "canary", "annual", "status"])
    parser.add_argument("--max-runtime-minutes", type=int, default=720)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    if args.action == "preflight":
        result = preflight()
    elif args.action == "canary":
        result = execute("CANARY", args.max_runtime_minutes, args.poll_seconds)
    elif args.action == "annual":
        result = execute("ANNUAL", args.max_runtime_minutes, args.poll_seconds)
    else:
        result = status()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if not str(result.get("status", "")).startswith(("FAIL", "PAUSED", "BLOCKED")) else 2


if __name__ == "__main__":
    raise SystemExit(main())
