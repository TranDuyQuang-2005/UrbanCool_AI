"""Read-only Earth Engine reconciliation for the Phase 18 Stage 2 interruption.

This script never starts, retries, cancels, or deletes an Earth Engine task.  It
compares the frozen Stage 1/2 registry with the live operation list and asset
folder, then writes a local audit artifact on E:.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import ee

import run_phase18_historical_full as runner


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
REGISTRY = OUT / "historical_full_task_registry.json"
MANIFEST = OUT / "historical_full_execution_manifest.json"
REPORT = OUT / "historical_stage2_interruption_remote_reconciliation.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    registry = load(REGISTRY)
    manifest = load(MANIFEST)
    tasks = [task for task in registry["tasks"] if int(task["stage"]) <= 2]
    descriptions = {task["description"] for task in tasks}
    expected_assets = {task["asset_id"] for task in tasks}
    attempted = [task for task in tasks if int(task.get("attempts") or 0) > 0]

    runner.initialize()
    remote_list = runner.read_only_retry(ee.data.getTaskList)
    matching = [record for record in remote_list if record.get("description") in descriptions]
    by_description: dict[str, list[dict]] = defaultdict(list)
    for record in matching:
        by_description[str(record.get("description"))].append(record)

    duplicates = {
        description: [record.get("id") for record in records]
        for description, records in by_description.items()
        if len(records) > 1
    }
    known_ids = {
        str(attempt.get("task_id"))
        for task in tasks
        for attempt in task.get("attempt_history", [])
        if attempt.get("task_id")
    }
    hidden = [
        {key: record.get(key) for key in ("id", "description", "state", "error_message")}
        for record in matching
        if str(record.get("id")) not in known_ids
    ]

    recorded_statuses = []
    missing_remote_ids = []
    identity_mismatches = []
    for task in attempted:
        task_id = task.get("task_id")
        if not task_id:
            missing_remote_ids.append(task["task_key"])
            continue
        values = runner.read_only_retry(ee.data.getTaskStatus, task_id)
        if not values:
            missing_remote_ids.append(task["task_key"])
            continue
        remote = values[0]
        entry = {
            "task_key": task["task_key"],
            "recorded_task_id": task_id,
            "remote_task_id": remote.get("id"),
            "remote_description": remote.get("description"),
            "remote_state": remote.get("state"),
            "batch_eecu_usage_seconds": remote.get("batch_eecu_usage_seconds"),
            "error_message": remote.get("error_message"),
        }
        recorded_statuses.append(entry)
        if remote.get("id") != task_id or remote.get("description") != task["description"]:
            identity_mismatches.append(entry)

    folder_assets = runner.read_only_retry(
        ee.data.listAssets,
        {"parent": manifest["asset_folder"], "pageSize": 5000},
    ).get("assets", [])
    actual_assets = {asset.get("name") for asset in folder_assets}
    stage12_assets = sorted(expected_assets & actual_assets)
    completed_expected_assets = {
        task["asset_id"]
        for task in attempted
        if task.get("remote_state") == "COMPLETED"
    }

    focus = next(task for task in tasks if task["task_key"] == "P18HIST_OBS_202210_C041")
    focus_asset = runner.read_only_retry(ee.data.getAsset, focus["asset_id"])
    focus_collection = ee.FeatureCollection(focus["asset_id"])
    focus_size = runner.read_only_retry(focus_collection.size().getInfo)
    focus_properties = runner.read_only_retry(
        ee.Feature(focus_collection.first()).propertyNames().getInfo
    )

    remote_counts = Counter(str(item.get("remote_state")) for item in recorded_statuses)
    result = {
        "status": "PASS" if not duplicates and not hidden and not missing_remote_ids and not identity_mismatches else "FAIL",
        "checked_at_utc": now(),
        "project": runner.PROJECT,
        "scope": {
            "stage1_stage2_tasks": len(tasks),
            "attempted_tasks": len(attempted),
            "registry_status_counts": dict(Counter(task.get("status") for task in tasks)),
        },
        "remote": {
            "matching_operations_in_task_list": len(matching),
            "recorded_operation_state_counts": dict(remote_counts),
            "active_recorded_operations": [item for item in recorded_statuses if item["remote_state"] in runner.ACTIVE],
            "failed_recorded_operations": [item for item in recorded_statuses if item["remote_state"] in {"FAILED", "CANCELLED"}],
            "duplicate_descriptions": duplicates,
            "hidden_operations": hidden,
            "missing_recorded_operation_ids": missing_remote_ids,
            "identity_mismatches": identity_mismatches,
        },
        "assets": {
            "stage1_stage2_expected_present": len(stage12_assets),
            "completed_remote_assets_missing": sorted(completed_expected_assets - actual_assets),
            "unexpected_stage1_stage2_asset_names": sorted((actual_assets & expected_assets) - set(stage12_assets)),
        },
        "focus_task": {
            "task_key": focus["task_key"],
            "registry_status": focus.get("status"),
            "task_id": focus.get("task_id"),
            "remote_state": focus.get("remote_state"),
            "batch_eecu_usage_seconds": focus.get("batch_eecu_usage_seconds"),
            "asset_id": focus["asset_id"],
            "asset_type": focus_asset.get("type"),
            "asset_size_rows": focus_size,
            "first_feature_properties": sorted(str(name) for name in focus_properties),
        },
        "submission_side_effects": False,
        "blind_2026_accessed": False,
    }
    write_atomic(REPORT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
