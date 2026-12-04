"""Independent fail-closed validator for the lineage-preserving pilot."""
from __future__ import annotations

import json
from pathlib import Path

from scripts import run_phase18_stage3_lineage_pilot as pilot


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> None:
    auth = load(pilot.AUTHORIZATION)
    preflight = load(pilot.PREFLIGHT)
    graph = load(pilot.GRAPH_AUDIT)
    manifest = load(pilot.MANIFEST)
    state = load(pilot.STATE)
    failed_state = load(pilot.FAILED_DIR / "execution_state.json")
    historical_state = load(pilot.base.HISTORICAL_STATE)
    equivalence = load(pilot.EQUIVALENCE_JSON) if pilot.EQUIVALENCE_JSON.exists() else None
    ledger = load(pilot.LEDGER)
    remote = load(pilot.REMOTE_RECONCILIATION_JSON) if pilot.REMOTE_RECONCILIATION_JSON.exists() else None
    checks = {
        "authorization_hashes": pilot.authorization_contract()["checks"],
        "preflight_pass": preflight.get("status") == "PASS_BOUNDED_NONCOMMERCIAL_USAGE_UNKNOWN",
        "graph_structure_pass": graph.get("status") == "PASS",
        "manifest_exact_two": len(manifest.get("tasks", [])) == 2,
        "concurrency_one": manifest.get("concurrency") == 1,
        "one_attempt_no_retry": manifest.get("maximum_attempts_per_export") == 1 and manifest.get("automatic_retry") is False,
        "new_budget_20": float(manifest.get("new_incremental_budget_eecu_s", -1)) == 20.0,
        "combined_ceiling_exact": abs(float(manifest.get("combined_pilot_ceiling_eecu_s", -1)) - pilot.COMBINED_CEILING_EECU) < 1e-12,
        "stage3_locked": state.get("stage3_production_gate") == "LOCKED" and auth.get("stage3_production_authorized") is False,
        "old_failure_preserved": failed_state.get("status") == "PILOT_STOPPED_SCIENTIFIC_EQUIVALENCE_FAIL",
        "old_operation_not_reused": all(t.get("task_id") != auth.get("old_operation_id") for t in state.get("tasks", [])),
        "at_most_two_new_attempts": sum(int(t.get("attempts", 0)) for t in state.get("tasks", [])) <= 2,
        "export2_conditional": auth.get("export_2_requires_export_1_all_hard_gates_pass") is True,
        "historical_stage3_attempts_zero": sum(int(t.get("attempts", 0)) for t in historical_state["tasks"] if t.get("stage") == 3) == 0,
        "blind_2026_not_accessed": state.get("blind_2026_accessed") is False,
        "terminal_accounting_complete": ledger.get("terminal_attempts_missing_eecu") == 0,
        "combined_budget_preserved": float(ledger.get("combined_pilot_eecu_s", 1e9)) <= float(ledger.get("combined_pilot_ceiling_eecu_s", -1)),
        "remote_reconciliation_pass": remote is None or remote.get("status") == "PASS",
        "no_remote_active_after_final_reconcile": remote is None or remote.get("active_matching") == 0,
    }
    flat = [value for key, value in checks.items() if key != "authorization_hashes"] + list(checks["authorization_hashes"].values())
    submitted = sum(int(t.get("attempts", 0)) for t in state.get("tasks", []))
    scientific_status = None if equivalence is None else equivalence.get("status")
    if not all(flat):
        status = "FAIL_VALIDATION"
    elif submitted == 0:
        status = "PASS_PREEXECUTION_FAIL_CLOSED"
    elif submitted == 2 and scientific_status == "FAIL" and state.get("status") == "LINEAGE_PILOT_STOPPED_FAIL_CLOSED":
        status = "PASS_VALIDATED_SCIENTIFIC_FAIL_CLOSED"
    else:
        status = "PASS_EXECUTION_IN_PROGRESS_OR_COMPLETE"
    result = {
        "status": status,
        "checks": checks,
        "new_attempts": submitted,
        "new_terminal_eecu_s": sum(float(t.get("batch_eecu_usage_seconds") or 0) for t in state.get("tasks", [])),
        "stage3_production_gate": "LOCKED",
        "strict_monthly_usage": "UNKNOWN",
        "scientific_equivalence": scientific_status,
    }
    output = pilot.PILOT_DIR / "independent_validation.json"
    pilot.base.write_json(output, result)
    print(json.dumps(result, indent=2))
    if not all(flat):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
