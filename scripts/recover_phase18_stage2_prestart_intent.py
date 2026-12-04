"""Recover one proven pre-export Stage 2 intent after a local validator crash.

This is deliberately narrower than general submission reconciliation.  It may
only clear the exact first Community validation task when the durable intent
has no task id, Earth Engine has no matching operation or asset, and the
preserved wrapper traceback proves the crash occurred in ``save(state)``
before ``export.start()``.  A submitted Earth Engine attempt is never reset.
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts import run_phase18_historical_full as runner


TASK_KEY = "P18HIST_OBS_202201_C002"
EXIT_RECORD = runner.RUNTIME_DIR / "runner_20261130T010927228Z.exit.json"
TRACE_LOG = runner.RUNTIME_DIR / "runner_20261130T010458Z.log"
EVIDENCE = runner.OUT / "historical_stage2_prestart_intent_recovery_20261130.json"


def main() -> int:
    if not EXIT_RECORD.exists() or not TRACE_LOG.exists():
        raise RuntimeError("Preserved runner exit/trace evidence is missing")
    exit_record = runner.read_json_local_retry(EXIT_RECORD)
    trace_bytes = TRACE_LOG.read_bytes()
    trace_encoding = "utf-16" if trace_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    traceback = trace_bytes.decode(trace_encoding, errors="replace")
    source = Path(runner.__file__).read_text(encoding="utf-8")
    intent_index = source.index('status="SUBMISSION_INTENT"')
    save_index = source.index("save(state)", intent_index)
    start_index = source.index("export.start()", intent_index)
    if not (intent_index < save_index < start_index):
        raise RuntimeError("Durable intent ordering no longer proves pre-start failure")
    if exit_record.get("exit_reason") != "NATIVE_PROCESS_FAILURE_run-stage2":
        raise RuntimeError("Unexpected exit record; refusing intent recovery")
    required_trace = (
        "submit_one(state, task, task_list)",
        "save(state)",
        "Bounded Stage 1 authorization contract failed",
        "'no_out_of_scope_attempts': False",
    )
    if not all(token in traceback for token in required_trace):
        raise RuntimeError("Traceback does not prove the approved pre-export failure mode")

    state = runner.prepare_state()
    task = next(task for task in state["tasks"] if task["task_key"] == TASK_KEY)
    history = list(task.get("attempt_history") or [])
    checks = {
        "exact_task": task.get("task_key") == TASK_KEY,
        "status": task.get("status") == "SUBMISSION_INTENT",
        "attempt_counter": int(task.get("attempts") or 0) == 1,
        "task_id_absent": task.get("task_id") is None,
        "single_intent": len(history) == 1,
        "intent_task_id_absent": len(history) == 1 and history[0].get("task_id") is None,
        "intent_not_started": len(history) == 1 and history[0].get("remote_state") == "INTENT_NOT_YET_STARTED",
    }
    if not all(checks.values()):
        raise RuntimeError(f"Local pre-start intent contract failed: {checks}")

    runner.initialize()
    matches = runner.matching_remote(task["description"])
    asset_exists = runner.asset_exists(task["asset_id"])
    if matches or asset_exists:
        raise RuntimeError(
            f"Remote identity/asset exists; refusing recovery: matches={len(matches)} asset={asset_exists}"
        )

    before = {
        key: task.get(key)
        for key in ("task_key", "description", "asset_id", "status", "attempts", "task_id", "remote_state", "error")
    }
    before["attempt_history"] = history
    evidence = {
        "status": "VERIFIED_PRESTART_INTENT_RECOVERY",
        "recovered_at_utc": runner.now(),
        "project": runner.PROJECT,
        "task_key": TASK_KEY,
        "reason": "Local save-time Stage 1 validator crash occurred before export.start; no remote operation or asset exists.",
        "exit_record": str(EXIT_RECORD.relative_to(runner.ROOT)),
        "exit_record_sha256": runner.sha256(EXIT_RECORD),
        "trace_log": str(TRACE_LOG.relative_to(runner.ROOT)),
        "trace_log_sha256": runner.sha256(TRACE_LOG),
        "trace_log_encoding": trace_encoding,
        "source_order": {"intent_index": intent_index, "save_index": save_index, "export_start_index": start_index},
        "local_checks": checks,
        "remote_matching_operations": [],
        "destination_asset_exists": False,
        "submitted_attempt_reset": False,
        "prestart_local_intent_cleared": True,
        "before": before,
    }
    runner.write_json(EVIDENCE, evidence)

    state.setdefault("prestart_intent_recovery_history", []).append({
        "task_key": TASK_KEY,
        "recovered_at_utc": evidence["recovered_at_utc"],
        "evidence_path": str(EVIDENCE.relative_to(runner.ROOT)),
        "evidence_sha256": runner.sha256(EVIDENCE),
    })
    task.update(
        status="PENDING", attempts=0, task_id=None, remote_state=None,
        batch_eecu_usage_seconds=None, attempt_history=[], error=None,
    )
    runner.stage2_initial_validation(state, update=True)
    state["status"] = "STAGE2_READY_AFTER_VERIFIED_PRESTART_RECOVERY"
    state["blocker"] = None
    runner.save(state)
    print(json.dumps({
        "status": state["status"], "task_key": TASK_KEY,
        "remote_matches": 0, "asset_exists": False,
        "evidence": str(EVIDENCE), "evidence_sha256": runner.sha256(EVIDENCE),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
