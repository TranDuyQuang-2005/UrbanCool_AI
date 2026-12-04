"""Apply a narrowly scoped recovery for a content-validated annual asset.

This script never submits, deletes, cancels, or overwrites an Earth Engine
asset.  It only reattaches the already completed C043 operation and its
validated download to the local registry after the read-only collision audit
has proved the frozen scientific contract.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
AUDIT_PATH = OUT / "full_city_2025_asset_collision_audit.json"
REGISTRY_PATH = OUT / "full_city_2025_task_registry.json"
STATE_PATH = OUT / "full_city_2025_execution_state.json"
USAGE_PATH = OUT / "full_city_2025_resource_usage.json"
RAW = OUT / "raw_tasks"
KEY = "P18AN_OBS_202504_C043"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def safe_copy(source: Path, destination: Path, sha256) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(destination) != sha256(source):
            raise RuntimeError(f"Refusing to overwrite different local artifact: {destination}")
        return
    temporary = destination.with_suffix(destination.suffix + ".recovery.part")
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply-validated-c043", action="store_true",
        help="Required acknowledgement for the already-audited C043 recovery.",
    )
    args = parser.parse_args()
    if not args.apply_validated_c043:
        raise RuntimeError("No changes made; pass --apply-validated-c043 after reviewing the audit")

    audit = load(AUDIT_PATH)
    forensic = audit.get("collision_forensics", {})
    validation = forensic.get("content_validation") or {}
    if (
        audit.get("status") != "PASS_READ_ONLY_AUDIT"
        or forensic.get("task_key") != KEY
        or forensic.get("reuse_decision") != "VALID_REUSABLE_ASSET"
        or not validation.get("pass")
        or forensic.get("completed_records") != 1
    ):
        raise RuntimeError("C043 audit does not uniquely prove a valid reusable asset")

    runner = load_module("phase18_annual_runner_recovery", ROOT / "scripts" / "run_phase18_annual.py")
    audit_module = load_module(
        "phase18_annual_collision_audit_recovery",
        ROOT / "scripts" / "audit_phase18_annual_asset_collisions.py",
    )
    registry = load(REGISTRY_PATH)
    task = next(item for item in registry["tasks"] if item["task_key"] == KEY)
    if task.get("status") == "QC_COMPLETED":
        print(json.dumps({"status": "NOOP_ALREADY_RECOVERED", "task_key": KEY}, indent=2))
        return 0
    if task.get("status") not in {"FAILED_BLOCKED", "ASSET_RECONCILIATION_REQUIRED"}:
        raise RuntimeError(f"Unexpected C043 status for controlled recovery: {task.get('status')}")

    records = forensic["remote_records"]
    completed = next(item for item in records if item.get("state") == "COMPLETED")
    failed = [item for item in records if item.get("state") == "FAILED"]
    completed_id = completed["id"]
    history = task.setdefault("attempt_history", [])
    known = {entry.get("task_id") for entry in history}
    if completed_id not in known:
        original = {
            "revision_id": task["revision_id"],
            "stage": "ANNUAL",
            "logical_task_key": KEY,
            "attempt_number": 1,
            "description": completed.get("description"),
            "task_id": completed_id,
            "submitted_at_utc": datetime.fromtimestamp(
                completed["creation_timestamp_ms"] / 1000, tz=timezone.utc
            ).isoformat(),
            "remote_state": "COMPLETED",
            "batch_eecu_usage_seconds": completed.get("batch_eecu_usage_seconds"),
            "duration_ms": completed.get("update_timestamp_ms", 0) - completed.get("creation_timestamp_ms", 0),
            "error": None,
            "recovered_from_remote_after_local_interruption": True,
            "reconciled_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        for entry in history:
            old_number = int(entry.get("attempt_number") or 0)
            entry["original_attempt_number_before_collision_recovery"] = old_number
            entry["attempt_number"] = max(2, old_number + 1)
            entry["collision_attempt_preserved"] = True
        history.insert(0, original)

    forensic_csv = ROOT / validation["csv_path"]
    forensic_parquet = ROOT / validation["parquet_path"]
    frame = pd.read_parquet(forensic_parquet)
    current_validation = audit_module.validate_frame(task, frame)
    if not current_validation["pass"]:
        raise RuntimeError(f"Forensic artifact no longer passes contract: {current_validation['failures']}")
    if runner.sha256(forensic_csv) != validation["csv_sha256"]:
        raise RuntimeError("C043 forensic CSV checksum changed after audit")
    if runner.sha256(forensic_parquet) != validation["parquet_sha256"]:
        raise RuntimeError("C043 forensic Parquet checksum changed after audit")

    raw_csv = RAW / f"{KEY}.csv"
    raw_parquet = RAW / f"{KEY}.parquet"
    safe_copy(forensic_csv, raw_csv, runner.sha256)
    safe_copy(forensic_parquet, raw_parquet, runner.sha256)
    task.update(
        status="QC_COMPLETED",
        attempts=len(history),
        task_id=completed_id,
        remote_state="COMPLETED",
        error=None,
        active_description=completed.get("description"),
        batch_eecu_usage_seconds=completed.get("batch_eecu_usage_seconds"),
        completed_at_utc=datetime.fromtimestamp(
            completed["update_timestamp_ms"] / 1000, tz=timezone.utc
        ).isoformat(),
        download_path=str(raw_parquet.relative_to(ROOT)),
        download_bytes=raw_csv.stat().st_size,
        parquet_bytes=raw_parquet.stat().st_size,
        sha256=runner.sha256(raw_parquet),
        row_count=len(frame),
        accepted_count=current_validation["accepted_count"],
        qc_status="PASS_CONTENT_VALIDATED_EXISTING_ASSET",
        qc_completed_at_utc=datetime.now(timezone.utc).isoformat(),
        asset_collision_recovery={
            "audit_path": str(AUDIT_PATH.relative_to(ROOT)),
            "reused_existing_asset_without_overwrite": True,
            "completed_remote_task_id": completed_id,
            "failed_collision_task_ids": [item.get("id") for item in failed],
            "recovered_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    task.pop("submission_intent", None)

    summary = runner.usage_summary(registry) | {
        "status": "READY",
        "recovery": "VALIDATED_C043_EXISTING_ASSET_REATTACHED",
        "resume_allowed_after_remote_reconciliation": True,
        "complete_package_allowed": False,
    }
    runner.save_registry(registry, summary)
    runner.write_json(USAGE_PATH, summary)
    runner.write_partial_checkpoint(
        registry, "READY", "C043 asset collision recovered; runner not started by recovery"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
