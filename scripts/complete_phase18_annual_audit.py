"""Watch the existing annual runner and complete the approved audit workflow.

This helper never starts or resumes Earth Engine work.  While the single GEE
runner is active it only reads its checkpoint.  Once that runner writes a
terminal state, this helper either performs the approved local post-processing
chain or creates an explicitly PARTIAL/BLOCKED audit package.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
EXPORTS = ROOT / "exports"
STATE = OUT / "full_city_2025_execution_state.json"
REGISTRY = OUT / "full_city_2025_task_registry.json"
STATUS = OUT / "phase18_annual_postprocess_status.json"
LOG = EXPORTS / "phase18_annual_audit_orchestrator.log"
LOCK = EXPORTS / ".phase18_annual_audit_orchestrator.lock"
LOCK_ARCHIVE = EXPORTS / "recovery_archive"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def log(message: str) -> None:
    EXPORTS.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()


def task_counts() -> dict:
    tasks = load(REGISTRY).get("tasks", []) if REGISTRY.exists() else []
    counts = {}
    for task in tasks:
        counts[task.get("status", "UNKNOWN")] = counts.get(task.get("status", "UNKNOWN"), 0) + 1
    return {"total": len(tasks), "statuses": counts, "qc_completed": counts.get("QC_COMPLETED", 0)}


def matching_processes(script_name: str) -> list[dict]:
    """Return live Python processes whose argv contains the exact script name."""
    matches = []
    for process in psutil.process_iter(["pid", "ppid", "create_time", "exe", "cmdline"]):
        try:
            command = process.info.get("cmdline") or []
            if any(Path(str(argument)).name.lower() == script_name.lower() for argument in command):
                matches.append(process.info)
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return matches


def runner_disposition(state: dict, counts: dict, runner_active: bool) -> str:
    """Classify runner state without treating process exit as annual completion."""
    status = str(state.get("status", ""))
    complete = counts.get("total") == 520 and counts.get("qc_completed") == 520
    blocked = state.get("blocked") or []
    if status == "PAUSED_ASSET_COLLISION" or any(
        "asset" in str(item.get("error", "")).lower()
        and ("overwrite" in str(item.get("error", "")).lower() or "reconciliation" in str(item.get("error", "")).lower())
        for item in blocked if isinstance(item, dict)
    ):
        return "ASSET_COLLISION_RECONCILIATION_REQUIRED"
    if status == "PAUSED_SUBMISSION_RECONCILIATION":
        return "AMBIGUOUS_SUBMISSION_RECONCILIATION_REQUIRED"
    if status == "ANNUAL_COMPLETED":
        return "ACTUAL_ANNUAL_COMPLETED" if complete else "INVALID_COMPLETION_STATE"
    if status == "PAUSED_RUNTIME_LIMIT":
        return "TEMPORARILY_PAUSED_RUNTIME_LIMIT"
    if status in {"PAUSED_ANNUAL_RESOURCE_GATE", "PAUSED_RESOURCE_FEASIBILITY"}:
        return "RESOURCE_GATE_TERMINATION"
    if status.startswith("BLOCKED_") or status.startswith("FAIL") or status == "PAUSED_TASK_FAILURE":
        return "BLOCKED_SCIENTIFIC_OR_TASK_EXECUTION"
    if status.endswith("_RUNNING"):
        return "ACTIVE_RUNNER" if runner_active else "ABNORMAL_RUNNER_TERMINATION"
    if status in {"READY", "CANARY_COMPLETED"}:
        return "TEMPORARILY_PAUSED_READY_FOR_RESUME"
    return "WAITING_OR_UNKNOWN"


def lock_owner_pid() -> int | None:
    if not LOCK.exists():
        return None
    match = re.search(r"\bpid=(\d+)\b", LOCK.read_text(encoding="utf-8", errors="replace"))
    return int(match.group(1)) if match else None


def archive_stale_lock() -> Path | None:
    """Archive only a lock whose original watcher process is provably absent."""
    if not LOCK.exists():
        return None
    owner_pid = lock_owner_pid()
    if owner_pid is not None:
        try:
            process = psutil.Process(owner_pid)
            command = process.cmdline()
            if any(Path(str(argument)).name.lower() == Path(__file__).name.lower() for argument in command):
                raise RuntimeError(f"Watcher lock is owned by live PID {owner_pid}")
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied as exc:
            raise RuntimeError(f"Cannot prove watcher PID {owner_pid} is stale: {exc}") from exc
    LOCK_ARCHIVE.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archived = LOCK_ARCHIVE / f"{LOCK.name}.stale.{stamp}"
    os.replace(LOCK, archived)
    return archived


def acquire_lock() -> int:
    archived = archive_stale_lock()
    if archived:
        log(f"STALE WATCHER LOCK ARCHIVED: {archived}")
    try:
        descriptor = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Watcher lock already exists: {LOCK}") from exc
    os.write(descriptor, f"pid={os.getpid()} started={now()}\n".encode("utf-8"))
    os.close(descriptor)
    return os.getpid()


def run_step(name: str, arguments: list[str], allow_failure: bool = False) -> subprocess.CompletedProcess:
    command = [sys.executable, *arguments]
    log(f"START {name}: {' '.join(command)}")
    started = time.monotonic()
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    elapsed = time.monotonic() - started
    if result.stdout:
        log(f"STDOUT {name}:\n{result.stdout.rstrip()}")
    if result.stderr:
        log(f"STDERR {name}:\n{result.stderr.rstrip()}")
    log(f"END {name}: returncode={result.returncode} elapsed_seconds={elapsed:.3f}")
    if result.returncode and not allow_failure:
        raise RuntimeError(f"{name} failed with return code {result.returncode}")
    return result


def write_status(status: str, runner_state: dict, **extra) -> None:
    dump(STATUS, {
        "status": status, "generated_at_utc": now(), "runner_state": runner_state,
        "task_counts": task_counts(), "earth_engine_runner_started_by_this_helper": False,
        "blind_2026_accessed": False, "phase19_started": False, **extra,
    })


def package_partial(runner_state: dict, blocker: str) -> int:
    write_status("PARTIAL_OR_BLOCKED_READY_FOR_AUDIT_PACKAGE", runner_state, blocker=blocker)
    result = run_step(
        "package_partial_audit",
        ["scripts/package_phase18_annual_audit.py", "--allow-partial"],
        allow_failure=True,
    )
    write_status(
        "PARTIAL_OR_BLOCKED_PACKAGE_CREATED" if result.returncode == 0 else "PARTIAL_PACKAGE_FAILED",
        runner_state, blocker=blocker, package_returncode=result.returncode,
    )
    return result.returncode


def complete_pipeline(runner_state: dict) -> int:
    steps = [
        ("annual_analysis", ["scripts/analyze_phase18_annual.py"]),
        ("freeze_model_a_contracts", ["scripts/prepare_phase18_annual_model_a.py"]),
        ("run_model_a_research", ["scripts/run_phase18_annual_model_a.py"]),
        ("prepare_historical_roadmap", ["scripts/prepare_phase18_historical_roadmap.py"]),
        ("finalize_before_validation", ["scripts/finalize_phase18_annual.py"]),
        ("independent_validation_first", ["scripts/validate_phase18_annual.py"]),
        ("finalize_with_validation", ["scripts/finalize_phase18_annual.py"]),
        ("independent_validation_final", ["scripts/validate_phase18_annual.py"]),
        ("regression_tests", ["-m", "pytest", "tests/test_phase18_annual_guards.py", "tests/test_phase18_annual_audit_package.py", "-q"]),
    ]
    completed = []
    try:
        for name, arguments in steps:
            run_step(name, arguments)
            completed.append(name)
        write_status("LOCAL_POSTPROCESS_COMPLETE_VALIDATED", runner_state, completed_steps=completed)
        run_step("build_complete_audit_package", ["scripts/package_phase18_annual_audit.py"])
        write_status("COMPLETE_VALIDATED_AUDIT_PACKAGE_CREATED", runner_state, completed_steps=completed)
        return 0
    except Exception as exc:
        log(f"POSTPROCESS BLOCKED: {type(exc).__name__}: {exc}")
        write_status(
            "LOCAL_POSTPROCESS_BLOCKED", runner_state, completed_steps=completed,
            blocker=f"{type(exc).__name__}: {exc}",
        )
        package_partial(runner_state, f"Local post-processing failed after {completed}: {exc}")
        return 2


def terminal(state: dict) -> bool:
    status = str(state.get("status", ""))
    return status == "ANNUAL_COMPLETED" or status.startswith(("PAUSED_", "BLOCKED_", "FAIL"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    EXPORTS.mkdir(parents=True, exist_ok=True)
    try:
        acquire_lock()
    except RuntimeError as exc:
        print(json.dumps({"status": "BLOCKED_DUPLICATE_WATCHER", "lock": str(LOCK), "error": str(exc)}, indent=2))
        return 2
    try:
        log(f"WATCHER START pid={os.getpid()}; does not start/resume Earth Engine")
        last_snapshot = None
        missing_runner_checks = 0
        while True:
            if not STATE.exists():
                log("Waiting for annual execution state file")
                time.sleep(max(10, args.poll_seconds))
                continue
            state = load(STATE)
            counts = task_counts()
            runner_processes = matching_processes("run_phase18_annual.py")
            disposition = runner_disposition(state, counts, bool(runner_processes))
            snapshot = (state.get("status"), counts["qc_completed"], counts["total"], disposition)
            if snapshot != last_snapshot:
                log(
                    f"RUNNER CHECKPOINT status={snapshot[0]} qc_completed={snapshot[1]}/{snapshot[2]} "
                    f"disposition={disposition} runner_pids={[item['pid'] for item in runner_processes]}"
                )
                last_snapshot = snapshot
            if disposition == "ACTUAL_ANNUAL_COMPLETED":
                time.sleep(10)  # allow the runner's final registry/resource writes to settle
                state = load(STATE)
                counts = task_counts()
                if state.get("status") == "ANNUAL_COMPLETED" and counts["total"] == 520 and counts["qc_completed"] == 520:
                    return complete_pipeline(state)
                return package_partial(state, "Annual completion state changed during settlement interval")
            if disposition == "TEMPORARILY_PAUSED_RUNTIME_LIMIT":
                write_status(disposition, state, resume_allowed=True, complete_package_allowed=False)
                log("RUNNER PAUSED AT RUNTIME LIMIT; checkpoint is resumable and no COMPLETE package was created")
                return 0
            if disposition in {
                "RESOURCE_GATE_TERMINATION", "BLOCKED_SCIENTIFIC_OR_TASK_EXECUTION",
                "INVALID_COMPLETION_STATE", "ASSET_COLLISION_RECONCILIATION_REQUIRED",
                "AMBIGUOUS_SUBMISSION_RECONCILIATION_REQUIRED",
            }:
                return package_partial(
                    state,
                    f"{disposition}: runner state {state.get('status')} with "
                    f"{counts['qc_completed']}/{counts['total']} QC-complete tasks",
                )
            if disposition == "ABNORMAL_RUNNER_TERMINATION":
                missing_runner_checks += 1
                if missing_runner_checks >= 2:
                    write_status(
                        disposition, state, resume_allowed_after_reconciliation=True,
                        complete_package_allowed=False,
                    )
                    log("ABNORMAL RUNNER TERMINATION detected; no COMPLETE package was created")
                    return 3
            else:
                missing_runner_checks = 0
            time.sleep(max(10, args.poll_seconds))
    finally:
        if LOCK.exists():
            LOCK.unlink()
        log("WATCHER END")


if __name__ == "__main__":
    raise SystemExit(main())
