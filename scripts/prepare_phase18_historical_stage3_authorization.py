"""Create the pinned authorization overlay for canonical Stage-3 tranche 2.

This helper is local-only.  It never initializes Earth Engine and cannot
submit, cancel, retry, or delete a remote operation.  The frozen 2,004-task
manifest remains unchanged; the overlay authorizes the next 300 pending
Stage-3 logical tasks in frozen-manifest order after the audited 100-task
tranche-1 checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
MANIFEST = OUT / "historical_full_execution_manifest.json"
STATE = OUT / "historical_full_execution_state.json"
REGISTRY = OUT / "historical_full_task_registry.json"
USAGE = OUT / "historical_full_resource_usage.json"
CANARY_STATE = OUT / "historical_canary_execution_state.json"
CANARY_USAGE = OUT / "historical_canary_resource_usage.json"
ANNUAL_STATE = OUT / "full_city_2025_execution_state.json"
ANNUAL_REGISTRY = OUT / "full_city_2025_task_registry.json"
ORIGINAL_PILOT_STATE = OUT / "historical_stage3_acceleration_pilot" / "execution_state.json"
ORIGINAL_PILOT_LEDGER = OUT / "historical_stage3_acceleration_pilot" / "resource_ledger.json"
LINEAGE_PILOT_STATE = OUT / "historical_stage3_lineage_pilot" / "execution_state.json"
LINEAGE_PILOT_LEDGER = OUT / "historical_stage3_lineage_pilot" / "resource_ledger.json"
TRANCHE1_AUDIT = OUT / "historical_stage3_post_tranche1_audit" / "post_tranche1_audit.json"
OUTPUT = OUT / "historical_stage3_tranche2_authorization.json"

EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_MANIFEST = "D86812D85F760F6803823B34D9B3AE4F2D0A6A8CA2E5707FC3760D83138D9381"
PROJECT = "urbancool-ai-huit-2026"
TRANCHE_TASKS = 300
TRANCHE_BUDGET = 2_100.0
TOTAL_BUDGET = 15_000.0
PER_ATTEMPT = 10.0


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def hash_values(values) -> str:
    return hashlib.sha256("\n".join(str(value) for value in values).encode("utf-8")).hexdigest().upper()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def terminal_eecu(tasks: list[dict]) -> float:
    terminal = [task for task in tasks if task.get("remote_state") in {"COMPLETED", "FAILED", "CANCELLED"}]
    if any(task.get("batch_eecu_usage_seconds") is None for task in terminal):
        raise RuntimeError("Terminal task EECU accounting is incomplete")
    return float(sum(float(task["batch_eecu_usage_seconds"]) for task in terminal))


def main() -> int:
    required = (
        MASTER, MANIFEST, STATE, REGISTRY, USAGE, CANARY_STATE, CANARY_USAGE,
        ANNUAL_STATE, ANNUAL_REGISTRY, ORIGINAL_PILOT_STATE,
        ORIGINAL_PILOT_LEDGER, LINEAGE_PILOT_STATE, LINEAGE_PILOT_LEDGER,
        TRANCHE1_AUDIT,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Required Stage-3 evidence is missing: {missing}")
    if sha256(MASTER) != EXPECTED_MASTER or sha256(MANIFEST) != EXPECTED_MANIFEST:
        raise RuntimeError("Master or frozen historical manifest checksum changed")

    manifest = read(MANIFEST)
    state = read(STATE)
    registry = read(REGISTRY)
    usage = read(USAGE)
    canary = read(CANARY_STATE)
    canary_usage = read(CANARY_USAGE)
    original_pilot = read(ORIGINAL_PILOT_STATE)
    original_ledger = read(ORIGINAL_PILOT_LEDGER)
    lineage_pilot = read(LINEAGE_PILOT_STATE)
    lineage_ledger = read(LINEAGE_PILOT_LEDGER)
    tranche1_audit = read(TRANCHE1_AUDIT)
    if tranche1_audit.get("status") != "PASS":
        raise RuntimeError("The independent tranche-1 audit is not PASS")

    if len(manifest.get("tasks", [])) != 2004 or len(state.get("tasks", [])) != 2004:
        raise RuntimeError("Frozen Historical Full scope is not exactly 2,004 logical tasks")
    state_by_key = {task["task_key"]: task for task in state["tasks"]}
    registry_by_key = {task["task_key"]: task for task in registry["tasks"]}
    if set(state_by_key) != set(registry_by_key):
        raise RuntimeError("Execution state and registry task scopes differ")
    for key in state_by_key:
        left, right = state_by_key[key], registry_by_key[key]
        if (left.get("status"), left.get("attempts"), left.get("task_id")) != (
            right.get("status"), right.get("attempts"), right.get("task_id")
        ):
            raise RuntimeError(f"Execution state and registry disagree for {key}")

    stage1 = [task for task in state["tasks"] if int(task["stage"]) == 1]
    stage2 = [task for task in state["tasks"] if int(task["stage"]) == 2]
    stage3 = [task for task in state["tasks"] if int(task["stage"]) == 3]
    if len(stage1) != 36 or len(stage2) != 72 or len(stage3) != 1896:
        raise RuntimeError("Historical stage task counts changed")
    if any(task["status"] != "QC_COMPLETED" for task in stage1 + stage2):
        raise RuntimeError("Stage 1/2 are not 108/108 QC_COMPLETED")
    completed_stage3 = stage3[:100]
    pending_stage3 = stage3[100:]
    if any(task["status"] != "QC_COMPLETED" or int(task.get("attempts") or 0) != 1 for task in completed_stage3):
        raise RuntimeError("Stage 3 tranche-1 is not exactly 100/100 QC_COMPLETED")
    if any(task["status"] != "PENDING" or int(task.get("attempts") or 0) != 0 for task in pending_stage3):
        raise RuntimeError("Stage 3 remainder is not pristine after tranche-1")
    if state.get("stage_gates", {}).get("1") != "PASS" or state.get("stage_gates", {}).get("2") != "PASS":
        raise RuntimeError("Stage 1/2 gates are not PASS")
    if len(canary.get("tasks", [])) != 12 or any(task["status"] != "QC_COMPLETED" for task in canary["tasks"]):
        raise RuntimeError("Historical canary is not 12/12 QC_COMPLETED")

    manifest_stage3_keys = [task["task_key"] for task in manifest["tasks"] if int(task["stage"]) == 3]
    if manifest_stage3_keys != [task["task_key"] for task in stage3]:
        raise RuntimeError("Stage-3 state order differs from frozen-manifest order")
    authorized_keys = manifest_stage3_keys[100:100 + TRANCHE_TASKS]
    authorized_batches = sorted({int(state_by_key[key]["batch_index"]) for key in authorized_keys})
    if len(authorized_keys) != TRANCHE_TASKS or authorized_batches != [4, 5, 6]:
        raise RuntimeError("Stage-3 tranche-2 is not the exact next 300 tasks from frozen batches 4-6")

    historical_terminal = terminal_eecu(state["tasks"])
    if abs(historical_terminal - float(usage["cumulative_terminal_eecu_s"])) > 1e-9:
        raise RuntimeError("Historical resource ledger disagrees with task accounting")
    canary_terminal = terminal_eecu(canary["tasks"])
    if abs(canary_terminal - float(canary_usage["cumulative_terminal_eecu_s"])) > 1e-9:
        raise RuntimeError("Canary resource ledger disagrees with task accounting")
    original_pilot_eecu = float(original_ledger["cumulative_terminal_eecu_s"])
    lineage_new_eecu = float(lineage_ledger["new_terminal_eecu_s"])
    if abs(float(lineage_ledger["failed_pilot_preserved_eecu_s"]) - original_pilot_eecu) > 1e-9:
        raise RuntimeError("Lineage ledger does not preserve the original pilot EECU")
    if original_pilot.get("status") not in {
        "PILOT_STOPPED_FAIL_CLOSED", "PILOT_STOPPED_SCIENTIFIC_EQUIVALENCE_FAIL"
    } or lineage_pilot.get("status") != "LINEAGE_PILOT_STOPPED_FAIL_CLOSED":
        raise RuntimeError("Optimization pilot evidence is not preserved fail-closed")

    prior_global = historical_terminal + canary_terminal + original_pilot_eecu + lineage_new_eecu
    authorization = {
        "status": "APPROVED_CANONICAL_STAGE3_TRANCHE2",
        "created_at_utc": now(),
        "project": PROJECT,
        "execution_architecture": "CANONICAL_ONE_LOGICAL_TASK_PER_PHYSICAL_EXPORT",
        "grouped_export_production_forbidden": True,
        "master_sha256": sha256(MASTER),
        "manifest_sha256": sha256(MANIFEST),
        "annual_2025_execution_state_sha256": sha256(ANNUAL_STATE),
        "annual_2025_task_registry_sha256": sha256(ANNUAL_REGISTRY),
        "historical_checkpoint_state_sha256": sha256(STATE),
        "historical_checkpoint_registry_sha256": sha256(REGISTRY),
        "historical_canary_state_sha256": sha256(CANARY_STATE),
        "original_optimization_pilot_state_sha256": sha256(ORIGINAL_PILOT_STATE),
        "lineage_pilot_state_sha256": sha256(LINEAGE_PILOT_STATE),
        "tranche1_audit_sha256": sha256(TRANCHE1_AUDIT),
        "checkpoint_stage1_qc_completed": 36,
        "checkpoint_stage2_qc_completed": 72,
        "checkpoint_historical_qc_completed": 208,
        "checkpoint_stage3_attempts": 100,
        "checkpoint_completed_stage3_task_keys": manifest_stage3_keys[:100],
        "checkpoint_completed_stage3_task_keys_sha256": hash_values(manifest_stage3_keys[:100]),
        "checkpoint_historical_terminal_eecu_s": historical_terminal,
        "checkpoint_canary_terminal_eecu_s": canary_terminal,
        "checkpoint_original_optimization_pilot_eecu_s": original_pilot_eecu,
        "checkpoint_corrected_lineage_pilot_new_eecu_s": lineage_new_eecu,
        "checkpoint_all_prior_evidence_eecu_s_no_double_count": prior_global,
        "authorized_stage": 3,
        "authorized_tranche": 2,
        "authorized_task_count": TRANCHE_TASKS,
        "authorized_task_keys": authorized_keys,
        "authorized_task_keys_sha256": hash_values(authorized_keys),
        "authorized_batch_indices": authorized_batches,
        "remote_concurrency_ceiling": 2,
        "local_download_pyarrow_qc_mode": "SEQUENTIAL",
        "maximum_attempts_per_task": 1,
        "automatic_export_retry": False,
        "per_attempt_planning_ceiling_eecu_s": PER_ATTEMPT,
        "incremental_stage3_tranche_budget_eecu_s": TRANCHE_BUDGET,
        "stage3_tranche_historical_cumulative_ceiling_eecu_s": historical_terminal + TRANCHE_BUDGET,
        "stage3_tranche_all_evidence_cumulative_ceiling_eecu_s": prior_global + TRANCHE_BUDGET,
        "effective_internal_total_budget_eecu_s": TOTAL_BUDGET,
        "preserve_conservative_projection_formula": True,
        "resource_headroom_required_before_each_submission": True,
        "required_registration_state": "REGISTERED_NOT_COMMERCIALLY",
        "required_monthly_quota_eecu_s": 540_000.0,
        "strict_current_month_usage_eecu_s": None,
        "strict_remaining_monthly_quota_eecu_s": None,
        "user_authorized_noncommercial_monitoring_unavailable": True,
        "billing_must_remain_disabled": True,
        "stop_on_quota_http_403_429_or_restricted_mode_evidence": True,
        "stop_at_tranche_qc_completed": TRANCHE_TASKS,
        "stop_at_historical_qc_completed": 208 + TRANCHE_TASKS,
        "automatic_next_tranche_transition": False,
        "remaining_stage3_tasks_authorized": 0,
        "checkpoint_report_milestones": [10, 50, 100, 200, 300],
        "maximum_runtime_minutes": 6480,
        "runtime_safety_gate_disabled": False,
        "c0_qa5_contract_preserved": True,
        "c1_c2_research_only": True,
        "frozen_scientific_graph_preserved": True,
        "frozen_manifest_mutation_forbidden": True,
        "scientific_graph_mutation_forbidden": True,
        "billing_enablement_forbidden": True,
        "blind_2026_forbidden": True,
        "model_training_forbidden": True,
        "phase19_forbidden": True,
    }
    write(OUTPUT, authorization)
    print(json.dumps({
        "status": authorization["status"],
        "output": str(OUTPUT),
        "authorization_sha256": sha256(OUTPUT),
        "authorized_task_count": len(authorized_keys),
        "checkpoint_historical_terminal_eecu_s": historical_terminal,
        "historical_cumulative_ceiling_eecu_s": historical_terminal + TRANCHE_BUDGET,
        "all_evidence_prior_eecu_s": prior_global,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
