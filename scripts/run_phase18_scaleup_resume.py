"""Resume the frozen Phase 18 Feb/Sep scale-up under the approved revised gate.

This runner reuses the existing 104-task manifest and registry.  It never changes
the cell universe or target contract, and accounts for every post-revision remote
attempt (including failed attempts and retries).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import ee

import run_phase18_full_city_scaleup as base


ROOT = base.ROOT
OUT = base.OUT
POLICY = OUT / "revised_resource_policy.json"
AUDIT = OUT / "resource_gate_revision_audit.json"
USAGE = OUT / "staged_execution_resource_usage.json"
PREFLIGHT = OUT / "resume_remote_preflight.json"
OLD_GATE = OUT / "full_city_two_period_resource_gate_audit.json"
REVISION_ID = "PHASE18_FULL_CITY_RESUME_2026_11_26"
PER_TASK_EECU = 5.0
STAGE1_BUDGET = 50.0
ADDITIONAL_BUDGET = 505.0
MAX_ATTEMPTS = 3
MAX_CONCURRENCY = 3
STAGE1_KEYS = [
    "P18FC_OBS_202502_C003", "P18FC_OBS_202502_C015",
    "P18FC_OBS_202502_C027", "P18FC_OBS_202502_C039",
    "P18FC_OBS_202502_C051", "P18FC_OBS_202509_C000",
    "P18FC_OBS_202509_C013", "P18FC_OBS_202509_C026",
    "P18FC_OBS_202509_C039", "P18FC_OBS_202509_C051",
]
ACTIVE = {"SUBMITTED", "READY", "RUNNING"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest().upper()


def write_json(path: Path, value) -> None:
    base.write_json(path, value)


def load() -> dict:
    return base.read_json(base.REGISTRY)


def attempts(registry: dict) -> list[dict]:
    return [a for task in registry["tasks"] for a in task.get("revision_attempt_history", [])]


def sync_attempts(registry: dict) -> None:
    """Reconcile every post-revision attempt directly from its immutable task id."""
    for task in registry["tasks"]:
        history = task.get("revision_attempt_history", [])
        for attempt in history:
            task_id = attempt.get("task_id")
            if not task_id or attempt.get("remote_state") in {"COMPLETED", "FAILED", "CANCELLED"}:
                continue
            status = ee.data.getTaskStatus(task_id)[0]
            attempt["remote_state"] = status.get("state")
            attempt["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
            attempt["duration_ms"] = (
                status.get("update_timestamp_ms", 0) - status.get("creation_timestamp_ms", 0)
                if status.get("update_timestamp_ms") and status.get("creation_timestamp_ms") else None
            )
            attempt["error"] = status.get("error_message")
            attempt["last_reconciled_at_utc"] = now()
        if history:
            latest = history[-1]
            if latest.get("task_id") == task.get("task_id"):
                task["batch_eecu_usage_seconds"] = latest.get("batch_eecu_usage_seconds")
                task["duration_ms"] = latest.get("duration_ms")


def task_status_with_retry(task_id: str, maximum_calls: int = 6) -> dict:
    """Bound transient status/API failures without creating a new EE task."""
    last_error = None
    for call_number in range(1, maximum_calls + 1):
        try:
            return ee.data.getTaskStatus(task_id)[0]
        except (ConnectionError, OSError) as exc:
            last_error = exc
            if call_number == maximum_calls:
                break
            time.sleep(min(30, 5 * call_number))
    raise ConnectionError(f"Earth Engine status unavailable after {maximum_calls} calls: {last_error}") from last_error


def refresh_submitted_only(registry: dict) -> None:
    """Refresh known submissions without probing every never-submitted asset."""
    for task in registry["tasks"]:
        if task["status"] in base.TERMINAL:
            continue
        if not task.get("task_id"):
            # Preflight proved that every pending asset/description was absent.
            # Each later submission also performs a direct duplicate-asset gate.
            continue
        status = task_status_with_retry(task["task_id"])
        state = status.get("state")
        task["remote_state"] = state
        task["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
        task["duration_ms"] = (
            status.get("update_timestamp_ms", 0) - status.get("creation_timestamp_ms", 0)
            if status.get("update_timestamp_ms") and status.get("creation_timestamp_ms") else None
        )
        if state in {"READY", "RUNNING"}:
            task["status"] = state
        elif state == "COMPLETED":
            task["status"] = "REMOTE_COMPLETED"
            task["completed_at_utc"] = task.get("completed_at_utc") or now()
        elif state in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
            task["error"] = status.get("error_message")
            retryable = any(value in str(task["error"]).lower() for value in ["internal", "timeout", "429", "quota", "unavailable"])
            task["status"] = "FAILED_RETRYABLE" if retryable and int(task["attempts"]) < MAX_ATTEMPTS else "FAILED_BLOCKED"
        history = task.get("revision_attempt_history", [])
        if history and history[-1].get("task_id") == task.get("task_id"):
            history[-1].update(
                remote_state=state,
                batch_eecu_usage_seconds=status.get("batch_eecu_usage_seconds"),
                duration_ms=task.get("duration_ms"), error=status.get("error_message"),
                last_reconciled_at_utc=now(),
            )


def reconcile(registry: dict) -> None:
    refresh_submitted_only(registry)
    base.download_completed(registry)


def usage_summary(registry: dict) -> dict:
    history = attempts(registry)
    terminal = [a for a in history if a.get("remote_state") in {"COMPLETED", "FAILED", "CANCELLED"}]
    reported = [float(a["batch_eecu_usage_seconds"]) for a in terminal if a.get("batch_eecu_usage_seconds") is not None]
    missing = [a for a in terminal if a.get("batch_eecu_usage_seconds") is None]
    stage = [a for a in terminal if a.get("stage") == "STAGE_1"]
    stage_reported = [float(a["batch_eecu_usage_seconds"]) for a in stage if a.get("batch_eecu_usage_seconds") is not None]
    active = [a for a in history if a.get("remote_state") in {"READY", "RUNNING"}]
    return {
        "generated_at_utc": now(),
        "revision_id": REVISION_ID,
        "attempts_submitted": len(history),
        "terminal_attempts": len(terminal),
        "active_attempts": len(active),
        "terminal_attempts_missing_eecu": len(missing),
        "reported_additional_eecu_s": sum(reported),
        "remaining_additional_budget_eecu_s": ADDITIONAL_BUDGET - sum(reported),
        "maximum_attempt_eecu_s": max(reported, default=0.0),
        "stage1_terminal_attempts": len(stage),
        "stage1_reported_eecu_s": sum(stage_reported),
        "stage1_budget_remaining_eecu_s": STAGE1_BUDGET - sum(stage_reported),
        "download_bytes": sum(int(t.get("download_bytes") or 0) for t in registry["tasks"] if t.get("revision_id") == REVISION_ID),
        "logical_statuses": dict(Counter(t["status"] for t in registry["tasks"])),
        "qc_completed_total": sum(t["status"] == "QC_COMPLETED" for t in registry["tasks"]),
        "qc_completed_post_revision": sum(t["status"] == "QC_COMPLETED" and t.get("revision_id") == REVISION_ID for t in registry["tasks"]),
        "pending_logical_tasks": sum(t["status"] == "PENDING" for t in registry["tasks"]),
    }


def gate(registry: dict, stage: str, prospective_submissions: int = 0) -> tuple[bool, str]:
    info = usage_summary(registry)
    history = attempts(registry)
    terminal = [a for a in history if a.get("remote_state") in {"COMPLETED", "FAILED", "CANCELLED"}]
    missing = [a for a in terminal if a.get("batch_eecu_usage_seconds") is None]
    if missing:
        return False, f"{len(missing)} terminal attempts lack provider EECU metadata"
    excessive = [a for a in terminal if float(a.get("batch_eecu_usage_seconds") or 0) > PER_TASK_EECU]
    if excessive:
        last = excessive[-1]
        return False, f"attempt {last['description']} reported {last['batch_eecu_usage_seconds']:.6f} EECU-s > {PER_TASK_EECU:.3f}"
    if stage == "STAGE_1" and info["stage1_reported_eecu_s"] > STAGE1_BUDGET:
        return False, f"stage-1 reported EECU {info['stage1_reported_eecu_s']:.6f} > {STAGE1_BUDGET:.3f}"
    reserved = (info["active_attempts"] + prospective_submissions) * PER_TASK_EECU
    if info["reported_additional_eecu_s"] + reserved > ADDITIONAL_BUDGET:
        return False, "reported usage plus worst-case in-flight exposure exceeds the approved additional budget"
    return True, "PASS"


def create_policy_artifacts(registry: dict, remote: list[dict], quota: dict, config: dict) -> dict:
    manifest = base.frozen_manifest()
    by_key = {t["task_key"]: t for t in registry["tasks"]}
    selected = [by_key[k] for k in STAGE1_KEYS]
    if any(t["status"] != "PENDING" or t.get("task_id") for t in selected):
        raise RuntimeError("Representative stage contains a previously submitted logical task")
    if Counter(int(t["month"]) for t in selected) != Counter({2: 5, 9: 5}):
        raise RuntimeError("Representative stage is not balanced 5/5 by month")
    policy = {
        "status": "APPROVED_AND_FROZEN", "revision_id": REVISION_ID,
        "approved_at_context_date": "2026-11-26", "created_at_utc": now(),
        "manifest_sha256": digest(base.MANIFEST_PATH),
        "master_sha256": digest(base.MASTER),
        "authorized_remaining_logical_tasks": 101,
        "authorized_months": [{"year": 2025, "month": 2}, {"year": 2025, "month": 9}],
        "qa_profile": "qa_5", "per_task_reported_eecu_stop_gate_s": PER_TASK_EECU,
        "initial_stage_task_count": 10, "initial_stage_budget_eecu_s": STAGE1_BUDGET,
        "total_additional_budget_eecu_s": ADDITIONAL_BUDGET,
        "maximum_attempts_per_logical_task": MAX_ATTEMPTS,
        "maximum_stage2_concurrency": MAX_CONCURRENCY, "stage1_sequential": True,
        "all_attempts_count_toward_budget": True,
        "threshold_semantics": "STOP_NEW_SUBMISSIONS_NOT_PROVIDER_HARD_KILL",
        "stage1_selection_method": "fixed geographic-order quantiles from frozen manifest; no target outcomes inspected",
        "stage1_task_keys": STAGE1_KEYS,
    }
    write_json(POLICY, policy)
    completed = [t for t in registry["tasks"] if t["status"] == "QC_COMPLETED"]
    active = [x for x in remote if x.get("state") in {"READY", "RUNNING"}]
    pending_descriptions = {t["description"] for t in registry["tasks"] if t["status"] == "PENDING"}
    remote_pending_duplicates = [x for x in remote if x.get("description") in pending_descriptions]
    pending_assets = [t["asset_id"] for t in registry["tasks"] if t["status"] == "PENDING" and base.asset_exists(t["asset_id"])]
    hashes_ok = all(t.get("download_path") and digest(ROOT / t["download_path"]) == t.get("sha256") for t in completed)
    disk = shutil.disk_usage(ROOT)
    checks = {
        "master_checksum": digest(base.MASTER) == base.EXPECTED_MASTER,
        "manifest_lock": len(manifest["tasks"]) == 104 and sum(t["cell_count_contract"] for t in manifest["tasks"]) == 51924,
        "registry_state": Counter(t["status"] for t in registry["tasks"]) == Counter({"PENDING": 101, "QC_COMPLETED": 3}),
        "completed_output_hashes": hashes_ok, "active_remote_zero": len(active) == 0,
        "pending_remote_duplicates_zero": len(remote_pending_duplicates) == 0,
        "pending_assets_zero": len(pending_assets) == 0,
        "project": base.PROJECT, "noncommercial_registration": config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
        "asset_count_capacity": int(quota["asset_count"]["limit"] - quota["asset_count"]["usage"]) >= 101,
        "asset_bytes_capacity": int(quota["asset_size"]["limit"] - quota["asset_size"]["usage"]) > 1_000_000_000,
        "local_free_bytes": int(disk.free), "stage1_balanced": True,
    }
    boolean_checks = [v for k, v in checks.items() if k not in {"project", "local_free_bytes"}]
    status = "PASS_READY_FOR_STAGE_1" if all(boolean_checks) and checks["project"] == base.PROJECT else "FAIL_STOP"
    audit = {
        "status": status, "generated_at_utc": now(), "revision_id": REVISION_ID,
        "original_gate_artifact": str(OLD_GATE.relative_to(ROOT)),
        "original_gate_sha256_preserved": digest(OLD_GATE),
        "original_gate_status": base.read_json(OLD_GATE)["status"],
        "revised_policy_artifact": str(POLICY.relative_to(ROOT)), "checks": checks,
        "remote_active": active, "remote_pending_duplicates": remote_pending_duplicates,
        "pending_assets": pending_assets, "project_config": config, "asset_quota": quota,
        "completed_logical_tasks": [t["task_key"] for t in completed],
        "pending_logical_task_count": 101,
    }
    write_json(AUDIT, audit)
    write_json(PREFLIGHT, audit)
    return audit


def preflight() -> dict:
    base.initialize()
    registry = base.load_registry()
    reconcile(registry)
    remote = ee.data.getTaskList()
    quota = ee.data.getAssetRootQuota(f"projects/{base.PROJECT}/assets")
    config = ee.data.getProjectConfig()
    result = create_policy_artifacts(registry, remote, quota, config)
    if result["status"].startswith("PASS"):
        registry["resource_policy_revision"] = REVISION_ID
        registry["revised_resource_policy_path"] = str(POLICY.relative_to(ROOT))
        registry["max_active"] = MAX_CONCURRENCY
        base.save_registry(registry, base.read_json(base.STATE))
        write_json(USAGE, usage_summary(registry))
    return result


def target_tasks(registry: dict, stage: str) -> list[dict]:
    if stage == "STAGE_1":
        lookup = {t["task_key"]: t for t in registry["tasks"]}
        return [lookup[k] for k in STAGE1_KEYS]
    return [t for t in registry["tasks"] if t["status"] != "QC_COMPLETED"]


def submit(registry: dict, task: dict, stage: str) -> None:
    if task["status"] not in {"PENDING", "FAILED_RETRYABLE"}:
        raise RuntimeError(f"Task is not submit-ready: {task['task_key']} {task['status']}")
    if int(task["attempts"]) >= MAX_ATTEMPTS:
        task["status"] = "FAILED_BLOCKED"
        task["error"] = "Maximum three attempts exhausted"
        return
    if base.asset_exists(task["asset_id"]):
        raise RuntimeError(f"Duplicate asset prevention gate: {task['asset_id']}")
    attempt_number = int(task["attempts"]) + 1
    description = task["description"] if attempt_number == 1 else f"{task['description']}_a{attempt_number}"
    export = ee.batch.Export.table.toAsset(
        collection=base.collection_for(task), description=description, assetId=task["asset_id"]
    )
    export.start()
    entry = {
        "revision_id": REVISION_ID, "stage": stage, "logical_task_key": task["task_key"],
        "attempt_number": attempt_number, "description": description, "task_id": export.id,
        "submitted_at_utc": now(), "remote_state": "READY", "batch_eecu_usage_seconds": None,
    }
    task.setdefault("revision_attempt_history", []).append(entry)
    task.update(status="SUBMITTED", remote_state="READY", task_id=export.id, attempts=attempt_number,
                active_description=description, submitted_at_utc=entry["submitted_at_utc"],
                error=None, revision_id=REVISION_ID, execution_stage=stage)


def stage1_complete(registry: dict) -> bool:
    lookup = {t["task_key"]: t for t in registry["tasks"]}
    return all(lookup[k]["status"] == "QC_COMPLETED" for k in STAGE1_KEYS)


def feasibility(registry: dict) -> dict:
    samples = [float(a["batch_eecu_usage_seconds"]) for a in attempts(registry)
               if a.get("remote_state") == "COMPLETED" and a.get("batch_eecu_usage_seconds") is not None]
    remaining = sum(t["status"] != "QC_COMPLETED" for t in registry["tasks"])
    mean = statistics.mean(samples) if samples else math.nan
    stdev = statistics.stdev(samples) if len(samples) > 1 else 0.0
    ordered = sorted(samples)
    q95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)] if ordered else math.nan
    conservative = min(PER_TASK_EECU, max(q95, mean + 2 * stdev)) if ordered else PER_TASK_EECU
    used = sum(samples)
    projected = remaining * conservative
    result = {
        "generated_at_utc": now(), "sample_attempt_count": len(samples), "mean_eecu_s": mean,
        "stdev_eecu_s": stdev, "minimum_eecu_s": min(samples, default=None),
        "maximum_eecu_s": max(samples, default=None), "empirical_q95_eecu_s": q95,
        "conservative_per_remaining_task_eecu_s": conservative,
        "remaining_logical_tasks": remaining, "reported_additional_eecu_s": used,
        "projected_remaining_eecu_s": projected,
        "approved_remaining_budget_eecu_s": ADDITIONAL_BUDGET - used,
        "feasible": bool(projected <= ADDITIONAL_BUDGET - used and max(samples, default=0) <= PER_TASK_EECU),
    }
    write_json(OUT / "stage1_resource_feasibility.json", result)
    return result


def execute(stage: str, runtime_minutes: int, poll_seconds: int) -> dict:
    base.initialize()
    if not POLICY.exists() or base.read_json(AUDIT).get("status") != "PASS_READY_FOR_STAGE_1":
        raise RuntimeError("Run and pass resume preflight before execution")
    registry = base.load_registry()
    targets = target_tasks(registry, stage)
    if stage == "STAGE_2" and not stage1_complete(registry):
        return {"status": "BLOCKED_STAGE1_INCOMPLETE", **usage_summary(registry)}
    if stage == "STAGE_2" and not feasibility(registry)["feasible"]:
        return {"status": "PAUSED_RESOURCE_FEASIBILITY", **usage_summary(registry)}
    deadline = time.monotonic() + runtime_minutes * 60 if runtime_minutes else None
    while True:
        reconcile(registry)
        allowed, reason = gate(registry, stage)
        if not allowed:
            state = {"phase": 18, "status": "PAUSED_REVISED_RESOURCE_GATE", "stage": stage,
                     "blocker": reason, "updated_at_utc": now()}
            base.save_registry(registry, state)
            payload = {"status": state["status"], "blocker": reason, **usage_summary(registry)}
            write_json(USAGE, payload)
            return payload
        blocked = [t for t in targets if t["status"] == "FAILED_BLOCKED"]
        if blocked:
            payload = {"status": "PAUSED_TASK_FAILURE", "blocked": [t["task_key"] for t in blocked], **usage_summary(registry)}
            base.save_registry(registry, payload)
            write_json(USAGE, payload)
            return payload
        if all(t["status"] == "QC_COMPLETED" for t in targets):
            payload = {"status": f"{stage}_COMPLETED", **usage_summary(registry)}
            if stage == "STAGE_1":
                payload["feasibility"] = feasibility(registry)
            base.save_registry(registry, payload)
            write_json(USAGE, payload)
            return payload
        active_tasks = [t for t in registry["tasks"] if t["status"] in ACTIVE]
        capacity = (1 if stage == "STAGE_1" else MAX_CONCURRENCY) - len(active_tasks)
        ready = [t for t in targets if t["status"] in {"PENDING", "FAILED_RETRYABLE"}]
        for task in ready[:max(0, capacity)]:
            allowed, reason = gate(registry, stage, prospective_submissions=1)
            if not allowed:
                break
            submit(registry, task, stage)
        state = {"phase": 18, "status": f"{stage}_RUNNING", "stage": stage,
                 "resource_gate": reason, "updated_at_utc": now()}
        base.save_registry(registry, state)
        write_json(USAGE, usage_summary(registry) | {"status": state["status"]})
        print(json.dumps(usage_summary(registry), ensure_ascii=False), flush=True)
        if deadline and time.monotonic() >= deadline:
            payload = {"status": "PAUSED_RUNTIME_LIMIT", **usage_summary(registry)}
            base.save_registry(registry, payload)
            write_json(USAGE, payload)
            return payload
        time.sleep(max(10, poll_seconds))


def status() -> dict:
    base.initialize()
    registry = base.load_registry()
    reconcile(registry)
    allowed, reason = gate(registry, "STAGE_2") if POLICY.exists() else (False, "policy not created")
    payload = {"status": "READY" if allowed else "PAUSED", "gate": reason, **usage_summary(registry)}
    base.save_registry(registry, base.read_json(base.STATE))
    write_json(USAGE, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preflight", "stage1", "stage2", "status"])
    parser.add_argument("--max-runtime-minutes", type=int, default=360)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    if args.action == "preflight":
        result = preflight()
    elif args.action == "stage1":
        result = execute("STAGE_1", args.max_runtime_minutes, args.poll_seconds)
    elif args.action == "stage2":
        result = execute("STAGE_2", args.max_runtime_minutes, args.poll_seconds)
    else:
        result = status()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if not str(result.get("status", "")).startswith(("FAIL", "PAUSED", "BLOCKED")) else 2


if __name__ == "__main__":
    raise SystemExit(main())
