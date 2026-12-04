from __future__ import annotations

import sys
import copy
import json
import shutil
import subprocess
import time
from pathlib import Path

import psutil
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import complete_phase18_annual_audit as watcher
import run_phase18_annual as runner
import validate_phase18_annual as annual_validator


@pytest.mark.parametrize(
    ("state", "qc", "runner_active", "expected"),
    [
        ("ANNUAL_RUNNING", 135, True, "ACTIVE_RUNNER"),
        ("ANNUAL_RUNNING", 135, False, "ABNORMAL_RUNNER_TERMINATION"),
        ("READY", 135, False, "TEMPORARILY_PAUSED_READY_FOR_RESUME"),
        ("PAUSED_RUNTIME_LIMIT", 200, False, "TEMPORARILY_PAUSED_RUNTIME_LIMIT"),
        ("PAUSED_ANNUAL_RESOURCE_GATE", 200, False, "RESOURCE_GATE_TERMINATION"),
        ("PAUSED_RESOURCE_FEASIBILITY", 200, False, "RESOURCE_GATE_TERMINATION"),
        ("PAUSED_TASK_FAILURE", 200, False, "BLOCKED_SCIENTIFIC_OR_TASK_EXECUTION"),
        ("PAUSED_ASSET_COLLISION", 162, False, "ASSET_COLLISION_RECONCILIATION_REQUIRED"),
        ("PAUSED_SUBMISSION_RECONCILIATION", 162, False, "AMBIGUOUS_SUBMISSION_RECONCILIATION_REQUIRED"),
        ("BLOCKED_CANARIES_INCOMPLETE", 0, False, "BLOCKED_SCIENTIFIC_OR_TASK_EXECUTION"),
        ("ANNUAL_COMPLETED", 519, False, "INVALID_COMPLETION_STATE"),
        ("ANNUAL_COMPLETED", 520, False, "ACTUAL_ANNUAL_COMPLETED"),
    ],
)
def test_watcher_distinguishes_recovery_dispositions(
    state: str, qc: int, runner_active: bool, expected: str
) -> None:
    counts = {"total": 520, "qc_completed": qc}
    assert watcher.runner_disposition({"status": state}, counts, runner_active) == expected


def test_stale_lock_is_archived_not_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / ".watcher.lock"
    archive = tmp_path / "archive"
    lock.write_text("pid=999999 started=2026-11-26T00:00:00+00:00\n", encoding="utf-8")

    def missing_process(pid: int):
        raise psutil.NoSuchProcess(pid)

    monkeypatch.setattr(watcher, "LOCK", lock)
    monkeypatch.setattr(watcher, "LOCK_ARCHIVE", archive)
    monkeypatch.setattr(watcher.psutil, "Process", missing_process)
    archived = watcher.archive_stale_lock()
    assert archived is not None and archived.is_file()
    assert archived.read_text(encoding="utf-8").startswith("pid=999999")
    assert not lock.exists()


def test_live_watcher_lock_is_never_archived(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / ".watcher.lock"
    lock.write_text("pid=42 started=2026-11-26T00:00:00+00:00\n", encoding="utf-8")

    class LiveWatcher:
        def cmdline(self):
            return ["python.exe", "complete_phase18_annual_audit.py"]

    monkeypatch.setattr(watcher, "LOCK", lock)
    monkeypatch.setattr(watcher, "LOCK_ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(watcher.psutil, "Process", lambda _pid: LiveWatcher())
    with pytest.raises(RuntimeError, match="live PID 42"):
        watcher.archive_stale_lock()
    assert lock.is_file()


def test_standalone_scripts_preserve_frozen_recovery_contract() -> None:
    runner = (SCRIPTS / "start_phase18_annual_runner.ps1").read_text(encoding="utf-8")
    watcher_script = (SCRIPTS / "start_phase18_annual_watcher.ps1").read_text(encoding="utf-8")
    monitor = (SCRIPTS / "monitor_phase18_annual.ps1").read_text(encoding="utf-8")
    for token in (
        "--max-runtime-minutes", "maximum_concurrency", "maximum_attempts_per_logical_task",
        "total_additional_budget_eecu_s", "FROZEN_BEFORE_SUBMISSION", "Get-FileHash",
        "Tee-Object", "WaitOne(0)",
    ):
        assert token in runner
    assert "complete_phase18_annual_audit.py" in watcher_script
    assert "Archived stale watcher lock" in watcher_script
    assert "WaitOne(0)" in watcher_script
    assert "QC:" in monitor and "EECU:" in monitor and "Get-Phase18Processes" in monitor
    assert "Register-ScheduledTask" not in runner + watcher_script
    assert "Start-Process" not in runner + watcher_script


def test_status_query_retries_transient_ee_error_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def transient_then_complete(_task_id: str):
        calls.append(1)
        if len(calls) == 1:
            raise runner.ee.EEException("Service unavailable: internal error")
        return [{"state": "COMPLETED"}]

    monkeypatch.setattr(runner.ee.data, "getTaskStatus", transient_then_complete)
    monkeypatch.setattr(runner.time, "sleep", lambda _seconds: None)
    assert runner.status_with_retry("TASK", maximum_calls=3)["state"] == "COMPLETED"
    assert len(calls) == 2


def test_status_query_does_not_retry_auth_or_contract_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def authentication_failure(_task_id: str):
        calls.append(1)
        raise runner.ee.EEException("Permission denied: authentication required")

    monkeypatch.setattr(runner.ee.data, "getTaskStatus", authentication_failure)
    monkeypatch.setattr(runner.time, "sleep", lambda _seconds: None)
    with pytest.raises(runner.ee.EEException, match="Permission denied"):
        runner.status_with_retry("TASK", maximum_calls=3)
    assert len(calls) == 1


def test_runner_wrapper_preserves_native_stderr_and_exit_code() -> None:
    script = (SCRIPTS / "start_phase18_annual_runner.ps1").read_text(encoding="utf-8")
    watcher_script = (SCRIPTS / "start_phase18_annual_watcher.ps1").read_text(encoding="utf-8")
    for wrapper in (script, watcher_script):
        assert "$ErrorActionPreference = 'Continue'" in wrapper
        assert "Tee-Object -FilePath $logPath" in wrapper
        assert "$exitCode = $LASTEXITCODE" in wrapper
        assert "native_stderr_is_fatal = $false" in wrapper
        assert "native_process_failed = ($exitCode -ne 0)" in wrapper
        assert "failure_detail = $failureDetail" in wrapper
        assert "Write-Error $_" not in wrapper


def test_mutex_contract_catches_abandonment_and_separates_watcher() -> None:
    runner_script = (SCRIPTS / "start_phase18_annual_runner.ps1").read_text(encoding="utf-8")
    watcher_script = (SCRIPTS / "start_phase18_annual_watcher.ps1").read_text(encoding="utf-8")
    assert "Local\\UrbanCool_Phase18_Annual_Runner" in runner_script
    assert "Local\\UrbanCool_Phase18_Annual_Watcher" in watcher_script
    assert "[System.Threading.AbandonedMutexException]" in runner_script
    assert "[System.Threading.AbandonedMutexException]" in watcher_script
    for script in (runner_script, watcher_script):
        assert ".ReleaseMutex()" in script
        assert ".Dispose()" in script
        assert "mutex_owner.json" in script
        assert "if ($owner.token -eq $mutexToken)" in script


def test_atomic_json_retries_transient_windows_replace_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "state.json"
    destination.write_text('{"old": true}', encoding="utf-8")
    real_replace = runner.os.replace
    calls: list[tuple[Path, Path]] = []

    def transient_replace(source, target):
        calls.append((Path(source), Path(target)))
        if len(calls) < 3:
            raise PermissionError(13, "transient Windows file lock", str(target))
        return real_replace(source, target)

    monkeypatch.setattr(runner.os, "replace", transient_replace)
    monkeypatch.setattr(runner.time, "sleep", lambda _seconds: None)
    runner.write_json(destination, {"new": 1})
    assert json.loads(destination.read_text(encoding="utf-8")) == {"new": 1}
    assert len(calls) == 3
    assert calls[0][0].name.startswith(".state.json.")
    assert calls[0][0].name.endswith(".tmp")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows named mutex regression")
def test_runner_mutex_blocks_duplicate_then_releases() -> None:
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    assert powershell
    script = SCRIPTS / "start_phase18_annual_runner.ps1"
    owner = ROOT / "reports" / "phase18_annual" / "runtime_logs" / "runner_mutex_owner.json"
    first = subprocess.Popen(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
         "-MutexProbeOnly", "-MutexProbeHoldSeconds", "3"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = time.time() + 5
        while time.time() < deadline and not owner.exists():
            time.sleep(0.05)
        assert owner.exists()
        owner_record = json.loads(owner.read_text(encoding="utf-8-sig"))
        assert int(owner_record["wrapper_pid"]) == first.pid
        duplicate = subprocess.run(
            [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
             "-MutexProbeOnly"], cwd=ROOT, capture_output=True, text=True, timeout=15,
        )
        assert duplicate.returncode == 1
        assert "owns the execution mutex" in duplicate.stderr
        assert first.wait(timeout=10) == 0
        assert not owner.exists()
        after = subprocess.run(
            [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
             "-MutexProbeOnly"], cwd=ROOT, capture_output=True, text=True, timeout=15,
        )
        assert after.returncode == 0
    finally:
        if first.poll() is None:
            first.terminate()
            first.wait(timeout=10)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows named mutex regression")
def test_runner_mutex_releases_after_wrapper_exception() -> None:
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    assert powershell
    script = SCRIPTS / "start_phase18_annual_runner.ps1"
    failed = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
         "-MutexProbeOnly", "-MutexProbeThrowAfterAcquire"],
        cwd=ROOT, capture_output=True, text=True, timeout=15,
    )
    assert failed.returncode == 1
    recovered = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
         "-MutexProbeOnly"], cwd=ROOT, capture_output=True, text=True, timeout=15,
    )
    assert recovered.returncode == 0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows named mutex regression")
def test_runner_and_watcher_mutexes_are_independent() -> None:
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    assert powershell
    commands = []
    for name in ("start_phase18_annual_runner.ps1", "start_phase18_annual_watcher.ps1"):
        commands.append(subprocess.Popen(
            [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPTS / name),
             "-MutexProbeOnly", "-MutexProbeHoldSeconds", "2"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        ))
    try:
        assert [process.wait(timeout=10) for process in commands] == [0, 0]
    finally:
        for process in commands:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def completed_registry_and_audit() -> tuple[list[dict], list[dict], dict]:
    registry = json.loads(
        (ROOT / "reports" / "phase18_annual" / "full_city_2025_task_registry.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (ROOT / "reports" / "phase18_annual" / "full_city_2025_execution_manifest.json").read_text(encoding="utf-8")
    )
    audit = json.loads(
        (ROOT / "reports" / "phase18_annual" / "full_city_2025_asset_collision_audit.json").read_text(encoding="utf-8")
    )
    return registry["tasks"], manifest["tasks"], audit


def test_validator_accepts_520_logical_tasks_and_521_audited_attempts() -> None:
    tasks, manifest, audit = completed_registry_and_audit()
    collision_passed, _ = annual_validator.audited_collision_recovery(tasks, audit)
    logical = annual_validator.logical_task_integrity(tasks, manifest, collision_passed)
    attempts = annual_validator.attempt_integrity(tasks, collision_passed)
    assert collision_passed
    assert all(logical[key] for key in ("exact_count", "unique_keys", "ordered_keys_exact", "key_set_exact", "qc_valid"))
    assert logical["unresolved"] == []
    assert attempts["attempt_count"] == 521
    assert attempts["operation_ids_unique"]
    assert attempts["unexplained_duplicate_descriptions"] == {}
    assert set(attempts["explained_duplicate_descriptions"]) == {annual_validator.COLLISION_TASK_KEY}
    assert attempts["exactly_one_successful_output_per_logical_task"]


def test_validator_rejects_duplicate_operation_and_missing_eecu() -> None:
    tasks, _, audit = completed_registry_and_audit()
    collision_passed, _ = annual_validator.audited_collision_recovery(tasks, audit)
    mutated = copy.deepcopy(tasks[:2])
    mutated[1]["attempt_history"][0]["task_id"] = mutated[0]["attempt_history"][0]["task_id"]
    mutated[1]["attempt_history"][0]["batch_eecu_usage_seconds"] = None
    result = annual_validator.attempt_integrity(mutated, collision_passed)
    assert not result["operation_ids_unique"]
    assert not result["all_attempts_well_formed"]


def test_validator_rejects_unresolved_collision_and_duplicate_description() -> None:
    tasks, _, audit = completed_registry_and_audit()
    broken_audit = copy.deepcopy(audit)
    broken_audit["collision_forensics"]["content_validation"]["pass"] = False
    collision_passed, _ = annual_validator.audited_collision_recovery(tasks, broken_audit)
    result = annual_validator.attempt_integrity(tasks, collision_passed)
    assert not collision_passed
    assert annual_validator.COLLISION_TASK_KEY in result["unexplained_duplicate_descriptions"]


def test_validator_rejects_missing_and_duplicated_logical_keys() -> None:
    manifest = [
        {"task_key": f"K{index:03d}"} for index in range(520)
    ]
    valid = [
        {"task_key": item["task_key"], "status": "QC_COMPLETED", "qc_status": "PASS"}
        for item in manifest
    ]
    missing = annual_validator.logical_task_integrity(valid[:-1], manifest, False)
    assert not missing["exact_count"] and missing["missing_keys"] == ["K519"]
    duplicated = copy.deepcopy(valid)
    duplicated[-1]["task_key"] = duplicated[0]["task_key"]
    duplicate_result = annual_validator.logical_task_integrity(duplicated, manifest, False)
    assert not duplicate_result["unique_keys"]
    assert not duplicate_result["key_set_exact"]


def minimal_task(status: str = "PENDING") -> dict:
    return {
        "task_key": "P18AN_OBS_202504_C043", "description": "P18AN_OBS_202504_C043",
        "asset_id": "projects/example/assets/P18AN_OBS_202504_C043",
        "status": status, "attempts": 0, "attempt_history": [], "year": 2025,
        "month": 4, "cell_ids": ["1_1"], "cell_count_contract": 1,
        "cell_ids_sha256": runner.hash_values(["1_1"]), "download_bytes": 0,
    }


def test_existing_asset_blocks_before_export_start(monkeypatch: pytest.MonkeyPatch) -> None:
    task = minimal_task()
    registry = {"tasks": [task]}
    saved = []
    monkeypatch.setattr(runner, "asset_exists", lambda _asset: True)
    monkeypatch.setattr(runner, "save_registry", lambda _registry, state=None: saved.append(copy.deepcopy(state)))
    assert runner.submit(registry, task, "ANNUAL") is False
    assert task["status"] == "ASSET_RECONCILIATION_REQUIRED"
    assert saved[-1]["status"] == "PAUSED_ASSET_COLLISION"
    assert task["attempt_history"] == []


def test_remote_attempt_is_attached_instead_of_resubmitted(monkeypatch: pytest.MonkeyPatch) -> None:
    task = minimal_task()
    registry = {"tasks": [task]}
    monkeypatch.setattr(runner, "asset_exists", lambda _asset: False)
    monkeypatch.setattr(runner, "save_registry", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner.ee.data, "getTaskList", lambda: [{
        "id": "REMOTE", "description": task["description"], "state": "RUNNING",
        "creation_timestamp_ms": 1000, "update_timestamp_ms": 2000,
    }])
    assert runner.submit(registry, task, "ANNUAL") is False
    assert task["task_id"] == "REMOTE" and task["status"] == "RUNNING"
    assert task["attempts"] == 1
    assert task["attempt_history"][0]["recovered_from_remote_after_ambiguous_submission"]


def test_submission_intent_is_saved_before_remote_start(monkeypatch: pytest.MonkeyPatch) -> None:
    task = minimal_task()
    registry = {"tasks": [task]}
    events = []

    class Export:
        id = "NEW_TASK"
        def start(self):
            events.append("start")

    monkeypatch.setattr(runner, "asset_exists", lambda _asset: False)
    monkeypatch.setattr(runner.ee.data, "getTaskList", lambda: [])
    monkeypatch.setattr(runner, "collection_for", lambda _task: object())
    monkeypatch.setattr(runner.ee.batch.Export.table, "toAsset", lambda **_kwargs: Export())
    monkeypatch.setattr(
        runner, "save_registry",
        lambda _registry, state=None: events.append(("save", state["status"], task["status"])),
    )
    assert runner.submit(registry, task, "ANNUAL") is True
    assert events[0] == ("save", "SUBMISSION_INTENT_DURABLY_RECORDED", "SUBMISSION_INTENT")
    assert events[1] == "start"
    assert events[2][1] == "SUBMISSION_RECORDED"
    assert task["task_id"] == "NEW_TASK" and "submission_intent" not in task


def test_ambiguous_start_is_never_blindly_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    task = minimal_task()
    registry = {"tasks": [task]}
    starts = []

    class Export:
        id = None
        def start(self):
            starts.append(1)
            raise ConnectionError("response lost")

    monkeypatch.setattr(runner, "asset_exists", lambda _asset: False)
    monkeypatch.setattr(runner.ee.data, "getTaskList", lambda: [])
    monkeypatch.setattr(runner, "collection_for", lambda _task: object())
    monkeypatch.setattr(runner.ee.batch.Export.table, "toAsset", lambda **_kwargs: Export())
    monkeypatch.setattr(runner, "save_registry", lambda *_args, **_kwargs: None)
    assert runner.submit(registry, task, "ANNUAL") is False
    assert len(starts) == 1
    assert task["status"] == "SUBMISSION_AMBIGUOUS"
    assert "automatic retry is prohibited" in task["error"]


def test_usage_summary_cannot_overwrite_terminal_status() -> None:
    summary = runner.usage_summary({"tasks": []})
    assert "status" not in summary
    payload = summary | {"status": "PAUSED_TASK_FAILURE"}
    assert payload["status"] == "PAUSED_TASK_FAILURE"


def test_collision_audit_has_unique_valid_c043_and_no_orphan_assets() -> None:
    audit_path = ROOT / "reports" / "phase18_annual" / "full_city_2025_asset_collision_audit.json"
    if not audit_path.exists():
        pytest.skip("Read-only remote audit has not been run")
    audit = __import__("json").loads(audit_path.read_text(encoding="utf-8"))
    forensic = audit["collision_forensics"]
    assert forensic["reuse_decision"] == "VALID_REUSABLE_ASSET"
    assert forensic["completed_records"] == 1
    assert forensic["failed_collision_records"] == 1
    assert forensic["content_validation"]["pass"] is True
    assert audit["inventory"]["orphan_assets_outside_frozen_manifest"] == []
