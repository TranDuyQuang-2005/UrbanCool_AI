"""Controlled Phase-12 temporal expansion for April--June 2024.

This manager reuses the exact 1,066 Phase-11 cell ids.  It is resumable,
recovers interrupted client submissions, prevents duplicate destinations and
only retries failures classified as transient.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import ee

from scripts.ee_fixed_grid import projected_ee_grid
from src.data.phase11_export_safe import build_exportable_observations
from src.data.phase12_task_control import (
    assert_unique_outputs,
    classify_failure,
    may_submit,
    recover_task_id,
    retry_not_before,
    submission_fingerprint,
)


ROOT = Path(__file__).resolve().parents[1]
PHASE11_QUEUE = ROOT / "data/outputs/phase11_tranche_tasks.json"
QUEUE = ROOT / "data/outputs/task_manifest.json"
ASSET_FOLDER = "projects/urbancool-ai-huit-2026/assets/urbancool_phase12_temporal"
PERIODS = [(2024, 4), (2024, 5), (2024, 6)]
TERMINAL_REMOTE = {"COMPLETED", "FAILED", "CANCELLED", "CANCEL_REQUESTED"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load(path: Path | None = None) -> dict:
    path = path or QUEUE
    if not path.exists():
        raise FileNotFoundError(f"Missing manifest: {path}. Run prepare first.")
    return json.loads(path.read_text(encoding="utf-8"))


def save(queue: dict) -> None:
    queue["updated_at_utc"] = now()
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")


def asset_exists(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except Exception:
        return False


def prepare() -> dict:
    if QUEUE.exists():
        existing = load()
        if existing.get("phase") == 12 and existing.get("tasks"):
            assert_unique_outputs(existing["tasks"])
            return existing
        raise RuntimeError(f"Refusing to overwrite unrelated manifest: {QUEUE}")
    prior = load(PHASE11_QUEUE)
    slices = prior["slices"]
    tasks = []
    for region, spec in slices.items():
        for year, month in PERIODS:
            batch_id = f"phase12_{region}_{spec['export_tile_id']}_{year}_{month:02d}"
            task = {
                "batch_id": batch_id,
                "representative_region": region,
                "export_tile_id": spec["export_tile_id"],
                "year": year,
                "month": month,
                "expected_rows": spec["cell_count"],
                "asset_id": f"{ASSET_FOLDER}/{batch_id}",
                "schema_version": "phase12-core-1",
                "local_status": "PENDING",
                "remote_state": None,
                "task_id": None,
                "attempts": 0,
                "max_attempts": 3,
                "attempt_history": [],
                "submitted_at_utc": None,
                "completed_at_utc": None,
                "duration_ms": None,
                "batch_eecu_usage_seconds": None,
                "error_message": None,
                "failure_classification": None,
                "retry_not_before_utc": None,
                "output_csv": None,
                "sha256": None,
            }
            task["submission_fingerprint"] = submission_fingerprint(task)
            tasks.append(task)
    assert_unique_outputs(tasks)
    queue = {
        "phase": 12,
        "project": "urbancool-ai-huit-2026",
        "asset_folder": ASSET_FOLDER,
        "status": "PREPARED_NOT_SUBMITTED",
        "max_active_tasks": 2,
        "max_total_tasks": 12,
        "periods": ["2024-04", "2024-05", "2024-06"],
        "source_cell_manifest": str(PHASE11_QUEUE.relative_to(ROOT)),
        "slices": slices,
        "tasks": tasks,
    }
    save(queue)
    return queue


def ensure_folder() -> None:
    try:
        ee.data.getAsset(ASSET_FOLDER)
    except Exception:
        ee.data.createAsset({"type": "FOLDER"}, ASSET_FOLDER)


def recover_missing_ids(queue: dict) -> int:
    remote = ee.data.getTaskList()
    recovered = 0
    for item in queue["tasks"]:
        if item.get("task_id") or item["local_status"] in {"COMPLETED", "VALIDATED", "DOWNLOADED"}:
            continue
        task_id = recover_task_id(item, remote)
        if task_id:
            item["task_id"] = task_id
            item["local_status"] = "ACTIVE"
            item["recovered_at_utc"] = now()
            recovered += 1
    if recovered:
        save(queue)
    return recovered


def _archive_terminal_attempt(item: dict, status: dict) -> None:
    task_id = item.get("task_id")
    if not task_id or any(a.get("task_id") == task_id for a in item["attempt_history"]):
        return
    classification = classify_failure(status.get("error_message")) if status.get("state") != "COMPLETED" else None
    item["attempt_history"].append({
        "attempt": item["attempts"],
        "task_id": task_id,
        "remote_state": status.get("state"),
        "duration_ms": status.get("duration_ms"),
        "batch_eecu_usage_seconds": status.get("batch_eecu_usage_seconds"),
        "error_message": status.get("error_message"),
        "failure_classification": classification,
        "recorded_at_utc": now(),
    })


def refresh(queue: dict) -> dict:
    recover_missing_ids(queue)
    for item in queue["tasks"]:
        if asset_exists(item["asset_id"]):
            if item.get("task_id"):
                status = ee.data.getTaskStatus(item["task_id"])[0]
                item["duration_ms"] = status.get("duration_ms")
                item["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
                item["error_message"] = status.get("error_message")
                _archive_terminal_attempt(item, status)
            item["local_status"] = "COMPLETED"
            item["remote_state"] = "COMPLETED"
            item["completed_at_utc"] = item.get("completed_at_utc") or now()
            continue
        if not item.get("task_id"):
            continue
        status = ee.data.getTaskStatus(item["task_id"])[0]
        state = status.get("state")
        item["remote_state"] = state
        item["duration_ms"] = status.get("duration_ms")
        item["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
        item["error_message"] = status.get("error_message")
        if state in {"READY", "RUNNING"}:
            item["local_status"] = "ACTIVE"
        elif state == "COMPLETED":
            _archive_terminal_attempt(item, status)
            item["local_status"] = "COMPLETED"
            item["completed_at_utc"] = item.get("completed_at_utc") or now()
        elif state in TERMINAL_REMOTE:
            _archive_terminal_attempt(item, status)
            item["local_status"] = "FAILED"
            item["failure_classification"] = classify_failure(item["error_message"])
            if item["failure_classification"]["retryable"]:
                item["retry_not_before_utc"] = retry_not_before(now(), item["attempts"])
    counts = {state: sum(t["local_status"] == state for t in queue["tasks"]) for state in {t["local_status"] for t in queue["tasks"]}}
    queue["status"] = "COMPLETED" if counts.get("COMPLETED", 0) == len(queue["tasks"]) else ("ACTIVE" if counts.get("ACTIVE") else "READY_TO_RESUME")
    save(queue)
    return queue


def submit(queue: dict, max_new: int) -> dict:
    if max_new < 0 or max_new > queue["max_total_tasks"]:
        raise ValueError("max-new exceeds controlled tranche limit")
    ensure_folder()
    queue = refresh(queue)
    active = sum(t["local_status"] == "ACTIVE" for t in queue["tasks"])
    submitted = 0
    for item in queue["tasks"]:
        if submitted >= max_new or active >= queue["max_active_tasks"]:
            break
        allowed, reason = may_submit(item, asset_exists=asset_exists(item["asset_id"]))
        item["last_submission_decision"] = reason
        if not allowed:
            continue
        ids = set(queue["slices"][item["representative_region"]]["cell_ids"])
        collection = build_exportable_observations(projected_ee_grid(cell_ids=ids), item["year"], item["month"])
        task = ee.batch.Export.table.toAsset(collection=collection, description=item["batch_id"], assetId=item["asset_id"])
        task.start()
        item.update(
            task_id=task.id,
            local_status="ACTIVE",
            remote_state="READY",
            attempts=item["attempts"] + 1,
            submitted_at_utc=now(),
            error_message=None,
            failure_classification=None,
            retry_not_before_utc=None,
            last_submission_decision="SUBMITTED",
        )
        submitted += 1
        active += 1
        save(queue)
    queue["status"] = "ACTIVE" if active else queue["status"]
    save(queue)
    return queue


def download(queue: dict) -> dict:
    out_dir = ROOT / queue.get("output_dir", "data/outputs/phase12_temporal_exports")
    out_dir.mkdir(parents=True, exist_ok=True)
    queue = refresh(queue)
    for item in queue["tasks"]:
        if item["local_status"] != "COMPLETED" or item.get("output_csv"):
            continue
        target = out_dir / f"{item['batch_id']}.csv"
        url = ee.FeatureCollection(item["asset_id"]).getDownloadURL(filetype="CSV")
        with urlopen(url, timeout=300) as response, target.open("wb") as stream:
            stream.write(response.read())
        item["output_csv"] = str(target.relative_to(ROOT))
        item["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        item["downloaded_at_utc"] = now()
        save(queue)
    return queue


def summary(queue: dict) -> dict:
    states = {}
    for item in queue["tasks"]:
        states[item["local_status"]] = states.get(item["local_status"], 0) + 1
    attempts = [a for item in queue["tasks"] for a in item["attempt_history"]]
    return {
        "status": queue["status"],
        "task_count": len(queue["tasks"]),
        "states": states,
        "submitted": sum(bool(item.get("task_id")) for item in queue["tasks"]),
        "downloaded": sum(bool(item.get("output_csv")) for item in queue["tasks"]),
        "recorded_attempts": len(attempts),
        "successful_eecu_seconds": sum(float(a.get("batch_eecu_usage_seconds") or 0) for a in attempts if a.get("remote_state") == "COMPLETED"),
        "failed_eecu_seconds": sum(float(a.get("batch_eecu_usage_seconds") or 0) for a in attempts if a.get("remote_state") != "COMPLETED"),
        "tasks": queue["tasks"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "submit", "status", "download"])
    parser.add_argument("--project", default="urbancool-ai-huit-2026")
    parser.add_argument("--max-new", type=int, default=2)
    args = parser.parse_args()
    if args.action == "prepare":
        queue = prepare()
    else:
        ee.Initialize(project=args.project)
        queue = load()
        if args.action == "submit":
            queue = submit(queue, args.max_new)
        elif args.action == "status":
            queue = refresh(queue)
        else:
            queue = download(queue)
    print(json.dumps(summary(queue), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
