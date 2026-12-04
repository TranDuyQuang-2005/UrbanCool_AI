"""Create the immutable conditional authorization overlay for Historical Stage 2.

The frozen 2,004-task manifest is deliberately not modified.  This overlay
captures the user's conditional Stage 2 authority and remains unusable until
the separate live quota verification artifact reports PASS.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MANIFEST = OUT / "historical_full_execution_manifest.json"
STATE = OUT / "historical_full_execution_state.json"
QUOTA = OUT / "historical_stage2_quota_verification_20261130.json"
AUTHORIZATION = OUT / "historical_full_stage2_authorization.json"
DECISION = OUT / "historical_full_stage2_authorization_decision.json"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_MANIFEST = "D86812D85F760F6803823B34D9B3AE4F2D0A6A8CA2E5707FC3760D83138D9381"
CHECKPOINT_EECU = 44.773121774196625
INCREMENTAL_BUDGET = 325.0
TOTAL_BUDGET = 10000.0
TARGET_QC = 108


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def hash_values(values) -> str:
    return hashlib.sha256("\n".join(str(value) for value in values).encode()).hexdigest().upper()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    manifest = read_json(MANIFEST)
    state = read_json(STATE)
    quota = read_json(QUOTA)
    manifest_hash = sha256(MANIFEST)
    stage1 = [task for task in state["tasks"] if int(task["stage"]) == 1]
    stage2 = [task for task in state["tasks"] if int(task["stage"]) == 2]
    terminal_eecu = sum(
        float(task.get("batch_eecu_usage_seconds") or 0.0)
        for task in state["tasks"]
        if task.get("remote_state") in {"COMPLETED", "FAILED", "CANCELLED"}
    )
    checks = {
        "manifest_hash": manifest_hash == EXPECTED_MANIFEST,
        "master_hash": manifest.get("master_sha256") == state.get("master_sha256") == EXPECTED_MASTER,
        "manifest_frozen": manifest.get("status") == "FROZEN_BEFORE_SUBMISSION",
        "manifest_budget_preserved": float(manifest.get("additional_budget_eecu_s")) == 4000.0,
        "state_scope": len(state.get("tasks", [])) == 2004,
        "stage1_complete": len(stage1) == 36 and all(task.get("status") == "QC_COMPLETED" for task in stage1),
        "stage2_unattempted": len(stage2) == 72 and all(int(task.get("attempts", 0)) == 0 for task in stage2),
        "stage2_locked": state.get("stage_gates", {}).get("2") == "LOCKED_AWAITING_APPROVAL",
        "terminal_eecu": math.isclose(terminal_eecu, CHECKPOINT_EECU, rel_tol=0.0, abs_tol=1e-9),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Stage 2 authorization checkpoint failed: {checks}")

    stage1_keys = [task["task_key"] for task in stage1]
    stage2_keys = [task["task_key"] for task in stage2]
    authorization = {
        "status": "APPROVED_CONDITIONAL_STAGE2",
        "created_at_utc": now(),
        "project": "urbancool-ai-huit-2026",
        "purpose": "Exactly 72 frozen-manifest Stage 2 tasks; execution remains locked until live quota verification passes.",
        "manifest_sha256": manifest_hash,
        "master_sha256": EXPECTED_MASTER,
        "frozen_manifest_original_budget_eecu_s": 4000.0,
        "authorized_internal_total_budget_eecu_s": TOTAL_BUDGET,
        "checkpoint_qc_completed": 36,
        "checkpoint_stage1_task_keys_sha256": hash_values(stage1_keys),
        "checkpoint_terminal_eecu_s": CHECKPOINT_EECU,
        "authorized_task_count": 72,
        "authorized_task_keys": stage2_keys,
        "authorized_task_keys_sha256": hash_values(stage2_keys),
        "incremental_stage2_budget_eecu_s": INCREMENTAL_BUDGET,
        "stage2_cumulative_ceiling_eecu_s": CHECKPOINT_EECU + INCREMENTAL_BUDGET,
        "per_attempt_planning_ceiling_eecu_s": 10.0,
        "maximum_attempts_per_task": 1,
        "automatic_export_retry": False,
        "remote_concurrency": 2,
        "local_download_pyarrow_qc_mode": "SEQUENTIAL",
        "preserve_conservative_projection_formula": True,
        "quota_verification_required_before_submission": True,
        "quota_verification_artifact": str(QUOTA.relative_to(ROOT)),
        "quota_status_at_preparation": quota.get("status"),
        "quota_gate_pass_at_preparation": quota.get("quota_gate_pass") is True,
        "quota_evidence_sha256_at_preparation": sha256(QUOTA),
        "stop_at_total_qc_completed": TARGET_QC,
        "automatic_stage3_transition": False,
        "stage3_submission_authorized": False,
        "no_manifest_registry_or_accounting_reset": True,
        "c0_qa5_contract_preserved": True,
        "blind_2026_forbidden": True,
    }
    write_json(AUTHORIZATION, authorization)
    authorization_hash = sha256(AUTHORIZATION)
    decision = {
        "status": "PREPARED_LOCKED_BY_QUOTA_GATE" if not quota.get("quota_gate_pass") else "PREPARED_QUOTA_PASS",
        "created_at_utc": now(),
        "authorization_path": str(AUTHORIZATION.relative_to(ROOT)),
        "authorization_sha256": authorization_hash,
        "checkpoint_checks": checks,
        "quota_report_path": str(QUOTA.relative_to(ROOT)),
        "quota_report_sha256": sha256(QUOTA),
        "quota_gate_pass": quota.get("quota_gate_pass") is True,
        "earth_engine_task_submitted": False,
    }
    write_json(DECISION, decision)
    print(json.dumps(decision, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
