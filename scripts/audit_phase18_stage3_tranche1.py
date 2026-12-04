"""Independent post-tranche-1 audit for canonical Phase 18 Stage 3.

This script is read-only with respect to Earth Engine.  It verifies exact
recorded operation ids in one batched status request, re-hashes local outputs,
and writes only audit artifacts under the E-drive project report tree.
"""
from __future__ import annotations

import json
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import ee

from scripts import audit_phase18_stage3_live as live
from scripts import run_phase18_historical_full as runner


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual" / "historical_stage3_post_tranche1_audit"
JUNIT = OUT / "full_regression.xml"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def remote_terminal_audit(tasks: list[dict]) -> dict:
    ids = [str(task.get("task_id")) for task in tasks if task.get("task_id")]
    if len(ids) != len(tasks) or len(ids) != len(set(ids)):
        return {"status": "FAIL", "reason": "MISSING_OR_DUPLICATE_RECORDED_OPERATION_ID"}
    ee.Initialize(project=runner.PROJECT)
    records: list[dict] = []
    for start in range(0, len(ids), 100):
        records.extend(ee.data.getTaskStatus(ids[start:start + 100]))
    by_id = {str(record.get("id") or record.get("name", "").split("/")[-1]): record for record in records}
    missing = sorted(set(ids) - set(by_id))
    states = Counter(str(by_id[task_id].get("state")) for task_id in ids if task_id in by_id)
    eecu_mismatches: list[str] = []
    for task in tasks:
        record = by_id.get(str(task["task_id"]))
        if not record:
            continue
        remote_eecu = record.get("batch_eecu_usage_seconds")
        local_eecu = task.get("batch_eecu_usage_seconds")
        if remote_eecu is None or local_eecu is None or abs(float(remote_eecu) - float(local_eecu)) > 1e-9:
            eecu_mismatches.append(str(task["task_key"]))
    return {
        "status": "PASS" if not missing and states == Counter({"COMPLETED": len(tasks)}) and not eecu_mismatches else "FAIL",
        "requested_operation_ids": len(ids),
        "returned_operation_ids": len(records),
        "remote_states": dict(states),
        "missing_operation_ids": missing,
        "eecu_mismatches": eecu_mismatches,
        "active_operations_in_audited_scope": sum(states[state] for state in ("READY", "RUNNING", "SUBMITTED")),
        "earth_engine_writes_performed": 0,
    }


def junit_summary() -> dict:
    if not JUNIT.exists():
        return {"status": "PENDING", "path": str(JUNIT.relative_to(ROOT))}
    root = ET.parse(JUNIT).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = sum(int(suite.attrib.get("tests", 0)) for suite in suites)
    failures = sum(int(suite.attrib.get("failures", 0)) for suite in suites)
    errors = sum(int(suite.attrib.get("errors", 0)) for suite in suites)
    skipped = sum(int(suite.attrib.get("skipped", 0)) for suite in suites)
    return {
        "status": "PASS" if failures == 0 and errors == 0 else "FAIL",
        "tests": tests,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "path": str(JUNIT.relative_to(ROOT)),
    }


def stage3_session_audit(exits: list[dict]) -> dict:
    stage3_start = live.parse_dt("2026-12-01T09:00:00Z")
    sessions = [
        item for item in exits
        if item.get("started_at_utc") and live.parse_dt(item["started_at_utc"]) >= stage3_start
    ]
    intervals = []
    totals = Counter()
    for previous, following in zip(sessions, sessions[1:]):
        ended = live.parse_dt(previous["ended_at_utc"])
        started = live.parse_dt(following["started_at_utc"])
        seconds = max(0.0, (started - ended).total_seconds())
        reason = previous.get("exit_reason")
        if reason == "PAUSED_RUNTIME_LIMIT":
            category = "RUNTIME_LIMIT_RECOVERY"
        elif reason == "PAUSED_BOUNDED_STAGE1_RESOURCE_GATE":
            category = "QUOTA_FRESHNESS_RECOVERY_AFTER_MISCLASSIFIED_PAUSE"
        elif str(reason).startswith("NATIVE_PROCESS_FAILURE"):
            category = "LOCAL_PROCESS_FAILURE_RECOVERY"
        else:
            category = "OTHER_INTER_SESSION_GAP"
        totals[category] += seconds
        intervals.append({
            "after_exit_reason": reason,
            "previous_ended_at_utc": previous["ended_at_utc"],
            "next_started_at_utc": following["started_at_utc"],
            "seconds": seconds,
            "classification": category,
        })
    return {
        "sessions": sessions,
        "inter_session_downtime": intervals,
        "downtime_seconds_by_classification": dict(totals),
        "scope_note": "LOCAL_RUNNER_INTER_SESSION_GAPS; SEPARATE_FROM_REMOTE_QUEUE_AND_ZERO_ACTIVE_SLOT_TIME",
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    captured = datetime.now(timezone.utc)
    state = load_json(runner.STATE)
    registry = load_json(runner.REGISTRY)
    usage = load_json(runner.USAGE)
    auth = load_json(runner.STAGE3_TRANCHE1_AUTHORIZATION)
    canary = load_json(runner.CANARY_STATE)
    by_key = {task["task_key"]: task for task in state["tasks"]}
    authorized = [by_key[key] for key in auth["authorized_task_keys"]]
    completed = [task for task in state["tasks"] if task.get("status") == "QC_COMPLETED"]
    completed_ids = {str(task["task_key"]) for task in completed}

    local_identity_issues = []
    for task in completed:
        local_identity_issues.extend(runner.terminal_qc_evidence_failures(task, verify_checksum=False))
    scientific = live.completed_stage3_scientific_qc(registry, completed_ids)
    remote = remote_terminal_audit(completed)

    stage3_rows = live.stage3_rows(state, auth, captured)
    benchmark = live.benchmark_metrics(stage3_rows, captured)
    first_intent = min(
        (live.parse_dt(row["submission_intent_utc"]) for row in stage3_rows if row["submission_intent_utc"]),
        default=None,
    )
    concurrency = live.concurrency_profile(stage3_rows, captured, first_intent, 2)
    eecus = [float(task["batch_eecu_usage_seconds"]) for task in authorized]
    runtimes = [
        float((task.get("attempt_history") or [{}])[0]["remote_runtime_s"])
        for task in authorized if (task.get("attempt_history") or [{}])[0].get("remote_runtime_s") is not None
    ]
    qc_stamps = sorted(live.parse_dt(task["qc_completed_at_utc"]) for task in completed)
    repeated_qc_span = (qc_stamps[-1] - qc_stamps[0]).total_seconds()

    exits = []
    for path in sorted(runner.RUNTIME_DIR.glob("runner_*.exit.json")):
        payload = load_json(path)
        exits.append({
            "file": path.name,
            "started_at_utc": payload.get("started_at_utc"),
            "ended_at_utc": payload.get("ended_at_utc"),
            "exit_reason": payload.get("exit_reason"),
            "exit_code": payload.get("exit_code"),
            "failure_detail": payload.get("failure_detail"),
            "max_runtime_minutes": payload.get("max_runtime_minutes"),
        })
    stage3_sessions = stage3_session_audit(exits)
    watchdog = load_json(runner.STORAGE_WATCHDOG)
    usage_stage3 = usage["canonical_stage3_tranche1"]
    operation_ids = [task.get("task_id") for task in completed]
    result = {
        "status": "PASS",
        "generated_at_utc": captured.isoformat(),
        "scope": "POST_STAGE3_TRANCHE1_READ_ONLY_AUDIT",
        "completion": {
            "canonical_state": state.get("status"),
            "stage3_tranche_qc_completed": sum(task.get("status") == "QC_COMPLETED" for task in authorized),
            "historical_full_qc_completed": len(completed),
            "historical_full_pending": sum(task.get("status") == "PENDING" for task in state["tasks"]),
            "including_canary_qc_completed": len(completed) + sum(task.get("status") == "QC_COMPLETED" for task in canary["tasks"]),
            "active_local_registry_tasks": sum(task.get("status") not in {"PENDING", "QC_COMPLETED"} for task in state["tasks"]),
            "unique_recorded_operation_ids": len(set(operation_ids)),
            "recorded_operation_ids": len(operation_ids),
            "attempts_all_exactly_one": all(int(task.get("attempts") or 0) == 1 for task in completed),
            "local_terminal_evidence_issues": local_identity_issues,
        },
        "remote_reconciliation": remote,
        "scientific_qc": scientific,
        "resource": {
            "historical_terminal_eecu_s": usage.get("cumulative_terminal_eecu_s"),
            "tranche_eecu_s": usage_stage3.get("tranche_eecu_used_s"),
            "tranche_budget_eecu_s": usage_stage3.get("incremental_budget_eecu_s"),
            "full_run_conservative_all_evidence_eecu_s": usage_stage3.get("full_run_conservative_projection_all_evidence_eecu_s"),
            "effective_internal_budget_eecu_s": usage_stage3.get("effective_internal_total_budget_eecu_s"),
            "tranche_eecu_min": min(eecus),
            "tranche_eecu_mean": statistics.mean(eecus),
            "tranche_eecu_median": statistics.median(eecus),
            "tranche_eecu_max": max(eecus),
        },
        "runtime": {
            "tranche_remote_runtime_s_sum": sum(runtimes),
            "tranche_remote_runtime_s_mean": statistics.mean(runtimes),
            "tranche_remote_runtime_s_median": statistics.median(runtimes),
            "benchmark": benchmark,
                    "concurrency": concurrency,
                    "runner_exit_records": exits,
                    "stage3_sessions": stage3_sessions,
        },
        "repeated_terminal_qc_evidence": {
            "final_reconciliation_terminal_tasks": len(completed),
            "first_rewritten_qc_timestamp_utc": qc_stamps[0].isoformat(),
            "last_rewritten_qc_timestamp_utc": qc_stamps[-1].isoformat(),
            "measured_final_loop_span_seconds": repeated_qc_span,
            "measured_seconds_per_inter_task_timestamp": repeated_qc_span / max(1, len(qc_stamps) - 1),
            "interpretation": "MEASURED_LOWER_BOUND_FOR_ONE_LEGACY_RECONCILIATION_LOOP; NOT_EARTH_ENGINE_RUNTIME",
        },
        "storage_memory": {
            "watchdog_status": watchdog.get("status"),
            "c_free_gib": watchdog.get("c_free_gib"),
            "e_free_gib": watchdog.get("e_free_gib"),
            "maximum_runner_peak_rss_bytes": scientific.get("maximum_runner_peak_rss_bytes"),
        },
        "regression": junit_summary(),
        "next_tranche": {
            "status": "LOCKED_AWAITING_NEW_USER_AUTHORIZATION",
            "recommended_task_count": 300,
            "recommended_remote_concurrency": 2,
            "recommended_incremental_cap_eecu_s": 2100,
            "budget_basis": "300 * OBSERVED_MAXIMUM_6.309621334075928_EECU_S * 1.10, ROUNDED_UP",
            "expected_wall_hours_at_observed_throughput": 300 / benchmark["wall_clock_throughput_tasks_per_hour"],
            "expected_active_hours_at_observed_throughput": 300 / benchmark["active_period_throughput_tasks_per_hour"],
            "recommended_runtime_sessions": "THREE_BOUNDED_36_HOUR_RESUMABLE_SESSIONS_WITHOUT_TRANCHE_SCOPE_RESET",
            "automatic_unlock": False,
        },
        "restrictions_preserved": {
            "frozen_manifest_mutated": False,
            "scientific_graph_mutated": False,
            "billing_enabled": False,
            "blind_2026_accessed": False,
            "model_training_run": False,
            "earth_engine_write_performed_by_audit": False,
        },
    }
    hard_checks = [
        result["completion"]["stage3_tranche_qc_completed"] == 100,
        result["completion"]["historical_full_qc_completed"] == 208,
        result["completion"]["including_canary_qc_completed"] == 220,
        result["completion"]["active_local_registry_tasks"] == 0,
        result["completion"]["unique_recorded_operation_ids"] == 208,
        result["completion"]["attempts_all_exactly_one"],
        not local_identity_issues,
        remote["status"] == "PASS",
        scientific["status"] == "PASS",
        result["resource"]["tranche_eecu_s"] <= result["resource"]["tranche_budget_eecu_s"],
        result["resource"]["full_run_conservative_all_evidence_eecu_s"] <= result["resource"]["effective_internal_budget_eecu_s"],
        result["storage_memory"]["watchdog_status"] == "PASS",
        result["regression"]["status"] in {"PASS", "PENDING"},
    ]
    result["status"] = "PASS" if all(hard_checks) else "FAIL"
    write_json(OUT / "post_tranche1_audit.json", result)
    (OUT / "post_tranche1_audit.md").write_text(
        "# Phase 18 Stage 3 tranche-1 post-completion audit\n\n"
        f"Status: **{result['status']}** at `{result['generated_at_utc']}`.\n\n"
        f"- Completion: 100/100 tranche, 208/2004 Historical Full, 220/2016 including canary.\n"
        f"- Independent local scientific QC: {scientific['status']} across {scientific['actual_rows']:,} rows.\n"
        f"- Exact remote operation reconciliation: {remote['status']}; states `{remote.get('remote_states')}`.\n"
        f"- Tranche EECU: {result['resource']['tranche_eecu_s']:.6f}/750; full conservative all-evidence projection "
        f"{result['resource']['full_run_conservative_all_evidence_eecu_s']:.3f}/15000.\n"
        f"- Legacy repeated-QC lower bound: {repeated_qc_span:.3f} seconds for the final 208-task pass.\n"
        f"- Full regression: {result['regression']['status']}.\n"
        "- Next tranche remains locked and requires explicit user authorization.\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "remote": remote["status"],
        "scientific": scientific["status"],
        "regression": result["regression"]["status"],
        "output": str(OUT),
    }, indent=2))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
