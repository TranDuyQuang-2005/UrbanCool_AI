"""Create the one-time canonical Stage-3 tranche-3 authorization.

This command is deliberately submission-free.  It validates the completed
tranche-2 checkpoint, hashes every tranche-2 QC artifact, confirms the local
registry/accounting and refreshed remote-operation evidence, and then writes
an exact 500-task authorization in frozen-manifest order.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
PROJECT = "urbancool-ai-huit-2026"
MANIFEST = OUT / "historical_full_execution_manifest.json"
STATE = OUT / "historical_full_execution_state.json"
REGISTRY = OUT / "historical_full_task_registry.json"
USAGE = OUT / "historical_full_resource_usage.json"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
TRANCHE2_AUTH = OUT / "historical_stage3_tranche2_authorization.json"
TRANCHE2_RECOVERY = OUT / "historical_stage3_tranche2_resource_recovery_authorization.json"
TRANCHE2_CHECKPOINT = OUT / "historical_stage3_tranche2_checkpoint_300.json"
QUOTA_REFRESH = OUT / "historical_stage3_noncommercial_runtime_quota_refresh.json"
COMPLETION = OUT / "historical_stage3_tranche2_completion_validation.json"
AUTHORIZATION = OUT / "historical_stage3_tranche3_authorization.json"

EXPECTED_MANIFEST = "D86812D85F760F6803823B34D9B3AE4F2D0A6A8CA2E5707FC3760D83138D9381"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_TRANCHE2_AUTH = "72F6361BB4695D0FD7BBCD6EAF1F787CB2A9483560B5B1FA562E62598FFE4E87"
EXPECTED_TRANCHE2_RECOVERY = "044B7BAD6EFAEF4C305233AAE5D45BE28AE1FB0843B21ADFB547AA30CDC2E165"
TOTAL_BUDGET = 22000.0
TRANCHE3_BUDGET = 6000.0
PLANNING_RESERVE = 15.0
TRANCHE3_TASKS = 500
TRANCHE3_MILESTONES = [50, 100, 200, 300, 400, 500]
RUNTIME_MINUTES = 168 * 60


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def hash_values(values) -> str:
    return hashlib.sha256("\n".join(str(value) for value in values).encode("utf-8")).hexdigest().upper()


def write_once(path: Path, value: dict) -> None:
    if path.exists():
        raise RuntimeError(f"One-time evidence already exists and will not be overwritten: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    required = [MANIFEST, STATE, REGISTRY, USAGE, MASTER, TRANCHE2_AUTH, TRANCHE2_RECOVERY, TRANCHE2_CHECKPOINT, QUOTA_REFRESH]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Required completion evidence is missing: {missing}")

    manifest = read(MANIFEST)
    state = read(STATE)
    registry = read(REGISTRY)
    usage = read(USAGE)
    quota = read(QUOTA_REFRESH)
    stage3_manifest = [task for task in manifest["tasks"] if int(task["stage"]) == 3]
    prior_stage3_keys = [task["task_key"] for task in stage3_manifest[:400]]
    tranche2_keys = [task["task_key"] for task in stage3_manifest[100:400]]
    tranche3_keys = [task["task_key"] for task in stage3_manifest[400:900]]
    later_keys = {task["task_key"] for task in stage3_manifest[900:]}
    by_key = {task["task_key"]: task for task in state["tasks"]}
    registry_by_key = {task["task_key"]: task for task in registry["tasks"]}
    tranche2 = [by_key[key] for key in tranche2_keys]
    prior = [by_key[key] for key in prior_stage3_keys]
    next_scope = [by_key[key] for key in tranche3_keys]

    remote_ids = [
        attempt.get("task_id")
        for task in state["tasks"]
        for attempt in task.get("attempt_history", [])
        if attempt.get("task_id")
    ]
    checksum_failures = []
    for task in tranche2:
        path = (ROOT / str(task.get("download_path") or "")).resolve()
        recorded = str(task.get("download_sha256") or "").upper()
        if not path.is_file() or sha256(path) != recorded:
            checksum_failures.append(task["task_key"])

    terminal_values = [float(task["batch_eecu_usage_seconds"]) for task in state["tasks"] if task.get("remote_state") in {"COMPLETED", "FAILED", "CANCELLED"}]
    tranche2_values = [float(task["batch_eecu_usage_seconds"]) for task in tranche2]
    sample = [float(value) for value in terminal_values]
    remaining = 2004 - len(terminal_values)
    deviation = statistics.stdev(sample) if len(sample) > 1 else 0.0
    ordered = sorted(sample)
    high = ordered[round((len(ordered) - 1) * 0.90)]
    conservative = max(max(sample), high, statistics.mean(sample) + 2 * deviation)
    projected_historical = sum(sample) + remaining * conservative
    non_historical = 23.953146934509277
    refreshed_at = datetime.fromisoformat(str(quota.get("checked_at_utc", "")).replace("Z", "+00:00"))
    quota_age_s = (datetime.now(timezone.utc) - refreshed_at).total_seconds()

    checks = {
        "frozen_manifest_hash": sha256(MANIFEST) == EXPECTED_MANIFEST == state.get("manifest_sha256"),
        "master_hash": sha256(MASTER) == EXPECTED_MASTER == state.get("master_sha256"),
        "tranche2_authorization_hash": sha256(TRANCHE2_AUTH) == EXPECTED_TRANCHE2_AUTH,
        "tranche2_recovery_hash": sha256(TRANCHE2_RECOVERY) == EXPECTED_TRANCHE2_RECOVERY,
        "historical_508_qc": sum(task.get("status") == "QC_COMPLETED" for task in state["tasks"]) == 508,
        "tranche2_300_qc": len(tranche2) == 300 and all(task.get("status") == "QC_COMPLETED" for task in tranche2),
        "tranche2_one_attempt": all(int(task.get("attempts") or 0) == 1 and len(task.get("attempt_history", [])) == 1 for task in tranche2),
        "tranche2_remote_completed": all(task.get("remote_state") == "COMPLETED" for task in tranche2),
        "tranche2_eecu_complete": all(task.get("batch_eecu_usage_seconds") is not None for task in tranche2),
        "tranche2_artifact_hashes": not checksum_failures,
        "registry_exact": set(registry_by_key) == set(by_key) and all(registry_by_key[key] == by_key[key] for key in by_key),
        "attempt_ids_unique": len(remote_ids) == len(set(remote_ids)) == 508,
        "accounting_exact": (
            usage.get("attempts_submitted") == 508
            and usage.get("terminal_attempts") == 508
            and usage.get("active_attempts") == 0
            and usage.get("terminal_attempts_missing_eecu") == 0
            and math.isclose(float(usage.get("cumulative_terminal_eecu_s", -1)), sum(terminal_values), abs_tol=1e-9)
        ),
        "completion_checkpoint": (
            read(TRANCHE2_CHECKPOINT).get("milestone_qc_completed") == 300
            and read(TRANCHE2_CHECKPOINT).get("resource", {}).get("qc_completed_authorized_tasks") == 300
        ),
        "quota_refresh_pass": quota.get("status") == "PASS_STAGE3_NONCOMMERCIAL_RUNTIME_REFRESH" and 0 <= quota_age_s <= 86400,
        "no_hidden_remote_operation": quota.get("hidden_operation_count") == 0,
        "no_duplicate_remote_operation": quota.get("duplicate_operation_count") == 0,
        "no_ambiguous_operation": quota.get("ambiguous_operation_count") == 0,
        "no_active_remote_operation": quota.get("active_or_queued_operation_count") == 0 and quota.get("all_active_operations_known") is True,
        "exact_next_500_scope": len(tranche3_keys) == TRANCHE3_TASKS and [int(task["batch_index"]) for task in stage3_manifest[400:900:100]] == [7, 8, 9, 10, 11],
        "next_scope_pristine": all(task.get("status") == "PENDING" and int(task.get("attempts") or 0) == 0 and not task.get("attempt_history") for task in next_scope),
        "later_scope_locked": all(by_key[key].get("status") == "PENDING" and int(by_key[key].get("attempts") or 0) == 0 for key in later_keys),
        "conservative_projection_within_total_budget": projected_historical + non_historical <= TOTAL_BUDGET,
        "tranche3_projection_within_incremental_budget": TRANCHE3_TASKS * conservative <= TRANCHE3_BUDGET,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Tranche-2 completion / tranche-3 authorization gate failed: {checks}; checksum_failures={checksum_failures[:10]}")

    completion = {
        "status": "PASS_CANONICAL_STAGE3_TRANCHE2_COMPLETION_VALIDATION",
        "validated_at_utc": now(),
        "project": PROJECT,
        "checks": checks,
        "frozen_manifest_sha256": sha256(MANIFEST),
        "state_sha256": sha256(STATE),
        "registry_sha256": sha256(REGISTRY),
        "resource_usage_sha256": sha256(USAGE),
        "tranche2_checkpoint_300_sha256": sha256(TRANCHE2_CHECKPOINT),
        "quota_refresh_sha256": sha256(QUOTA_REFRESH),
        "quota_refresh_age_seconds": quota_age_s,
        "historical_qc_completed": 508,
        "historical_manifest_tasks": 2004,
        "canary_qc_completed": 12,
        "combined_qc_completed": 520,
        "combined_logical_tasks": 2016,
        "tranche2_qc_completed": 300,
        "tranche2_artifact_checksums_recomputed": 300,
        "tranche2_terminal_eecu_s": sum(tranche2_values),
        "historical_terminal_eecu_s": sum(terminal_values),
        "terminal_attempts_missing_eecu": 0,
        "active_or_queued_remote_operations": 0,
        "hidden_remote_operations": 0,
        "duplicate_remote_operations": 0,
        "ambiguous_remote_operations": 0,
        "automatic_export_retry_performed": False,
        "accounting_reset_performed": False,
    }
    write_once(COMPLETION, completion)

    checkpoint_historical = sum(terminal_values)
    authorization = {
        "status": "APPROVED_CANONICAL_STAGE3_TRANCHE3",
        "created_at_utc": now(),
        "project": PROJECT,
        "scope": "CURRENT_CANONICAL_STAGE3_TRANCHE3_ONLY",
        "execution_architecture": "CANONICAL_ONE_LOGICAL_TASK_PER_PHYSICAL_EXPORT",
        "grouped_export_production_forbidden": True,
        "manifest_sha256": EXPECTED_MANIFEST,
        "master_sha256": EXPECTED_MASTER,
        "tranche2_completion_validation_sha256": sha256(COMPLETION),
        "checkpoint_state_sha256": sha256(STATE),
        "checkpoint_registry_sha256": sha256(REGISTRY),
        "checkpoint_resource_usage_sha256": sha256(USAGE),
        "checkpoint_quota_refresh_sha256": sha256(QUOTA_REFRESH),
        "checkpoint_historical_qc_completed": 508,
        "checkpoint_stage3_qc_completed": 400,
        "checkpoint_completed_stage3_task_keys": prior_stage3_keys,
        "checkpoint_completed_stage3_task_keys_sha256": hash_values(prior_stage3_keys),
        "checkpoint_historical_terminal_eecu_s": checkpoint_historical,
        "checkpoint_all_prior_evidence_eecu_s": checkpoint_historical + non_historical,
        "authorized_stage": 3,
        "authorized_tranche": 3,
        "authorized_task_count": TRANCHE3_TASKS,
        "authorized_task_keys": tranche3_keys,
        "authorized_task_keys_sha256": hash_values(tranche3_keys),
        "authorized_batch_indices": [7, 8, 9, 10, 11],
        "remote_concurrency_ceiling": 2,
        "local_download_pyarrow_qc_mode": "SEQUENTIAL",
        "maximum_attempts_per_task": 1,
        "automatic_export_retry": False,
        "resubmission_forbidden": True,
        "per_attempt_planning_reserve_eecu_s": PLANNING_RESERVE,
        "planning_reserve_is_hard_attempt_limit": False,
        "incremental_stage3_tranche_budget_eecu_s": TRANCHE3_BUDGET,
        "stage3_tranche_historical_cumulative_ceiling_eecu_s": checkpoint_historical + TRANCHE3_BUDGET,
        "stage3_tranche_all_evidence_cumulative_ceiling_eecu_s": checkpoint_historical + non_historical + TRANCHE3_BUDGET,
        "effective_internal_total_budget_eecu_s": TOTAL_BUDGET,
        "conservative_projection_formula_unchanged": True,
        "conservative_unit_eecu_s_at_authorization": conservative,
        "projected_tranche_eecu_s_at_authorization": TRANCHE3_TASKS * conservative,
        "projected_full_historical_eecu_s_at_authorization": projected_historical,
        "projected_full_all_evidence_eecu_s_at_authorization": projected_historical + non_historical,
        "required_registration_state": "REGISTERED_NOT_COMMERCIALLY",
        "required_monthly_quota_eecu_s": 540000.0,
        "strict_current_month_usage_eecu_s": None,
        "strict_remaining_monthly_quota_eecu_s": None,
        "user_authorized_noncommercial_monitoring_unavailable": True,
        "billing_must_remain_disabled": True,
        "stop_on_quota_http_403_429_or_restricted_mode_evidence": True,
        "stop_at_tranche_qc_completed": 500,
        "stop_at_historical_qc_completed": 1008,
        "automatic_next_tranche_transition": False,
        "remaining_stage3_tasks_authorized": 0,
        "checkpoint_report_milestones": TRANCHE3_MILESTONES,
        "maximum_runtime_minutes": RUNTIME_MINUTES,
        "runtime_deadline_policy": "FIRST_TRANCHE3_LAUNCH_PLUS_168_HOURS_NO_RESET_ON_RESUME",
        "runtime_safety_gate_disabled": False,
        "storage_policy_unchanged": True,
        "retry_reconciliation_atomic_checkpoint_fixes_preserved": True,
        "frozen_manifest_mutation_forbidden": True,
        "scientific_graph_mutation_forbidden": True,
        "master_dataset_mutation_forbidden": True,
        "annual_2025_mutation_forbidden": True,
        "blind_2026_forbidden": True,
        "model_training_forbidden": True,
        "phase19_forbidden": True,
    }
    write_once(AUTHORIZATION, authorization)
    print(json.dumps({
        "completion_status": completion["status"],
        "authorization_status": authorization["status"],
        "authorization_sha256": sha256(AUTHORIZATION),
        "authorized_tasks": len(tranche3_keys),
        "first_task": tranche3_keys[0],
        "last_task": tranche3_keys[-1],
        "projected_tranche_eecu_s": authorization["projected_tranche_eecu_s_at_authorization"],
        "projected_full_all_evidence_eecu_s": authorization["projected_full_all_evidence_eecu_s_at_authorization"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
