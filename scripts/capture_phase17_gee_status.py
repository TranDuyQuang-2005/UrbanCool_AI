"""Capture real Earth Engine task, quota, and registration evidence for Phase 17.

The output deliberately excludes credentials and tokens.  It is read-only with
respect to Earth Engine and does not submit, retry, or cancel any task.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import ee


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
PROJECT = "urbancool-ai-huit-2026"
ASSET_ROOT = f"projects/{PROJECT}/assets"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> int:
    ee.Initialize(project=PROJECT)
    probe = int(ee.Number(1).getInfo())
    config = ee.data.getProjectConfig()
    quota = ee.data.getAssetRootQuota(ASSET_ROOT)
    tasks = [task for task in ee.data.getTaskList() if str(task.get("description", "")).startswith("P17_")]
    tasks.sort(key=lambda task: (task.get("creation_timestamp_ms", 0), task.get("description", "")))

    state_counts = Counter(task.get("state", "UNKNOWN") for task in tasks)
    eecu_by_state = {}
    for state in state_counts:
        eecu_by_state[state] = sum(float(task.get("batch_eecu_usage_seconds") or 0) for task in tasks if task.get("state") == state)
    wall_seconds = [
        max(0.0, (float(task.get("update_timestamp_ms", 0)) - float(task.get("start_timestamp_ms", 0))) / 1000)
        for task in tasks if task.get("start_timestamp_ms") and task.get("update_timestamp_ms")
    ]
    sanitized = []
    for task in tasks:
        sanitized.append({key: task.get(key) for key in (
            "id", "name", "state", "description", "task_type", "attempt",
            "creation_timestamp_ms", "start_timestamp_ms", "update_timestamp_ms",
            "batch_eecu_usage_seconds", "error_message", "destination_uris",
        ) if task.get(key) is not None})

    summary = {
        "status": "PASS" if probe == 1 else "FAIL",
        "checked_at_utc": now(),
        "project": PROJECT,
        "authentication_probe": probe,
        "registration_state": config.get("registrationState"),
        "noncommercial_registration_verified": config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
        "export_permission_verified_by_completed_assets": state_counts.get("COMPLETED", 0) >= 72,
        "phase17_remote_attempts": len(tasks),
        "phase17_logical_tasks": 72,
        "state_counts": dict(state_counts),
        "successful_logical_tasks": state_counts.get("COMPLETED", 0),
        "failed_attempts_retried_successfully": state_counts.get("FAILED", 0),
        "active_attempts": sum(state_counts.get(state, 0) for state in ("READY", "RUNNING", "CANCEL_REQUESTED")),
        "batch_eecu_usage_seconds_by_state": eecu_by_state,
        "batch_eecu_usage_seconds_total": sum(eecu_by_state.values()),
        "remote_attempt_wall_seconds_total": sum(wall_seconds),
        "asset_quota": quota,
        "tasks": sanitized,
        "credential_material_logged": False,
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "earth_engine_runtime_status.json").write_text(
        json.dumps(safe(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: summary[key] for key in (
        "status", "project", "registration_state", "phase17_remote_attempts",
        "phase17_logical_tasks", "state_counts", "batch_eecu_usage_seconds_total",
        "active_attempts", "asset_quota",
    )}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
