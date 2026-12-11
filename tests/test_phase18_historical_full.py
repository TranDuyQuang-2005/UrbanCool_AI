import hashlib
import json
import copy
import io
import subprocess
from collections import Counter
from datetime import datetime, timedelta, timezone
from http.client import IncompleteRead
from pathlib import Path

import pandas as pd
import pytest

from scripts import run_phase18_historical_full as runner


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"


def manifest():
    return json.loads((OUT / "historical_full_execution_manifest.json").read_text(encoding="utf-8"))


def test_full_manifest_is_pinned_and_exactly_authorized():
    value, digest = runner.frozen_manifest()
    assert digest == runner.EXPECTED_MANIFEST
    assert len(value["tasks"]) == 2004
    assert sum(int(task["cell_count_contract"]) for task in value["tasks"]) == 1_000_632
    assert value["additional_budget_eecu_s"] == 4000


def test_canary_is_exactly_reused_and_excluded():
    value = manifest()
    canary = json.loads((OUT / "historical_canary_manifest.json").read_text(encoding="utf-8"))
    full_keys = {task["task_key"] for task in value["tasks"]}
    canary_keys = {task["task_key"] for task in canary["tasks"]}
    assert len(canary_keys) == 12
    assert not full_keys & canary_keys
    assert set(value["completed_canary_task_keys"]) == canary_keys


def test_full_manifest_is_exact_roadmap_difference():
    value = manifest()
    roadmap = json.loads((OUT / "historical_36_month_manifest.json").read_text(encoding="utf-8"))
    assert {task["task_key"] for task in value["tasks"]} | set(value["completed_canary_task_keys"]) == {task["task_key"] for task in roadmap["tasks"]}


def test_stage_cardinality_and_one_per_month_stage1():
    tasks = manifest()["tasks"]
    assert Counter(int(task["stage"]) for task in tasks) == Counter({1: 36, 2: 72, 3: 1896})
    stage1 = [task for task in tasks if int(task["stage"]) == 1]
    assert Counter((int(task["year"]), int(task["month"])) for task in stage1) == Counter({(year, month): 1 for year in (2022, 2023, 2024) for month in range(1, 13)})


def test_stage2_has_two_tasks_per_month():
    stage2 = [task for task in manifest()["tasks"] if int(task["stage"]) == 2]
    assert Counter((int(task["year"]), int(task["month"])) for task in stage2) == Counter({(year, month): 2 for year in (2022, 2023, 2024) for month in range(1, 13)})


def test_batches_never_exceed_one_hundred_tasks():
    counts = Counter(int(task["batch_index"]) for task in manifest()["tasks"])
    assert counts[1] == 36 and counts[2] == 72
    assert max(counts.values()) <= 100
    assert sorted(counts) == list(range(1, 22))


def test_task_cell_and_geometry_hashes_are_frozen():
    for task in manifest()["tasks"]:
        assert hashlib.sha256("\n".join(task["cell_ids"]).encode()).hexdigest().upper() == task["cell_ids_sha256"]
        assert len(task["analysis_geometry_hashes_sha256"]) == 64
        assert len(task["analysis_geometry_areas_sha256"]) == 64


def test_one_attempt_and_concurrency_are_frozen():
    value = manifest()
    assert value["maximum_attempts_per_logical_task"] == runner.MAX_ATTEMPTS == 1
    assert value["maximum_concurrency_by_stage"] == {"1": 1, "2": 2, "3": 3}
    assert runner.stage_concurrency(1) == 1
    assert runner.stage_concurrency(2) == 2
    # Frozen manifest metadata remains unchanged; the user-approved Stage-3
    # tranche overlay narrows the effective scheduler ceiling to two.
    assert runner.stage_concurrency(3) == 2


def test_initial_conservative_projection_fits_authorized_budget():
    state = {"tasks": [runner.task_template(task) for task in manifest()["tasks"]]}
    estimate = runner.projection(state)
    assert estimate["sample_tasks"] == 12
    assert estimate["remaining_tasks"] == 2004
    assert estimate["projected_conservative_total_eecu_s"] <= 4000


def test_active_attempt_headroom_is_reserved_at_ceiling():
    source = (ROOT / "scripts/run_phase18_historical_full.py").read_text(encoding="utf-8")
    assert "effective_planning_reserve" in source
    assert "STAGE3_TRANCHE2_PER_ATTEMPT_RESERVE_EECU" in source


def test_durable_intent_precedes_export_start():
    source = (ROOT / "scripts/run_phase18_historical_full.py").read_text(encoding="utf-8")
    intent = source.index('status="SUBMISSION_INTENT"')
    persisted = source.index("save(state)", intent)
    started = source.index("export.start()", intent)
    assert intent < persisted < started


def test_ambiguous_submission_never_blindly_retries():
    source = (ROOT / "scripts/run_phase18_historical_full.py").read_text(encoding="utf-8")
    assert "SUBMISSION_AMBIGUOUS" in source
    assert "MAX_ATTEMPTS = 1" in source
    assert "FAILED_RETRYABLE" not in source


def test_read_only_transport_retry_is_separate_from_submission():
    source = (ROOT / "scripts/run_phase18_historical_full.py").read_text(encoding="utf-8")
    retry_body = source[source.index("def read_only_retry"):source.index("def matching_remote")]
    assert "export.start" not in retry_body
    assert "TRANSIENT_TOKENS" in source


def test_dns_exhaustion_is_classified_and_checkpointed_without_export_retry(monkeypatch):
    writes = []
    state = {"status": "RECONCILED", "tasks": []}
    error = ConnectionError(
        "HTTPSConnectionPool: NameResolutionError failed to resolve; getaddrinfo failed"
    )
    monkeypatch.setattr(runner, "save", lambda value: writes.append(copy.deepcopy(value)))

    assert runner.retryable(error)
    assert runner.READ_ONLY_MAXIMUM_CALLS == 12
    assert runner.pause_for_exhausted_transient_read(
        state, error, "POLL_RECONCILIATION"
    )
    assert state["status"] == "PAUSED_TRANSIENT_API_UNAVAILABLE"
    assert state["blocker"]["read_only_calls_attempted"] == 12
    assert state["blocker"]["export_retry_performed"] is False
    assert state["blocker"]["safe_resume_requires_remote_reconciliation"] is True
    assert len(writes) == 1


def test_asset_collision_read_uses_bounded_read_only_retry(monkeypatch):
    calls = []

    def bounded(function, *args, **kwargs):
        calls.append((function, args, kwargs))
        raise ConnectionError("NameResolutionError: getaddrinfo failed")

    monkeypatch.setattr(runner, "read_only_retry", bounded)
    with pytest.raises(ConnectionError, match="getaddrinfo"):
        runner.asset_exists("projects/example/assets/item")
    assert calls == [(runner.ee.data.getAsset, ("projects/example/assets/item",), {})]


def test_pre_submission_dns_exhaustion_pauses_without_export_retry(monkeypatch):
    writes = []
    state = {"status": "CANONICAL_STAGE3_TRANCHE3_RUNNING", "tasks": []}
    task = {"task_key": "FIXTURE", "attempts": 0, "status": "PENDING"}

    def fail_before_intent(*args, **kwargs):
        raise ConnectionError("failed to resolve earthengine.googleapis.com")

    monkeypatch.setattr(runner, "submit_one", fail_before_intent)
    monkeypatch.setattr(runner, "save", lambda value: writes.append(copy.deepcopy(value)))

    assert not runner.submit_one_or_pause_on_transient(state, task, [])
    assert task["attempts"] == 0
    assert task["status"] == "PENDING"
    assert state["status"] == "PAUSED_TRANSIENT_API_UNAVAILABLE"
    assert state["blocker"]["phase"] == "PRE_SUBMISSION_READ_ONLY_VALIDATION"
    assert state["blocker"]["export_retry_performed"] is False
    assert len(writes) == 1


def test_stage3_checkpoint_50_is_written_only_after_fifty_qc(monkeypatch, tmp_path):
    keys = [f"TASK_{index:03d}" for index in range(50)]
    tasks = []
    for index, key in enumerate(keys):
        tasks.append(
            {
                "task_key": key,
                "status": "QC_COMPLETED" if index < 49 else "PENDING",
                "attempt_history": [
                    {
                        "remote_queue_s": 1.0,
                        "remote_runtime_s": 2.0,
                        "remote_start_timestamp_ms": 1000 + index * 1000,
                        "remote_update_timestamp_ms": 2000 + index * 1000,
                    }
                ],
                "download_path": "fixture.csv",
                "local_download_seconds": 0.1,
                "local_qc_seconds": 0.2,
                "runner_peak_rss_bytes": 1024,
            }
        )
    authorization_file = tmp_path / "authorization.json"
    authorization_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(runner, "OUT", tmp_path)
    monkeypatch.setattr(runner, "STAGE3_TRANCHE1_AUTHORIZATION", authorization_file)
    monkeypatch.setattr(
        runner,
        "stage3_tranche1_authorization",
        lambda state: {"authorization_sha256": "FIXTURE_HASH", "authorized_task_keys": keys},
    )
    monkeypatch.setattr(runner, "stage3_tranche1_snapshot", lambda state: {"status": "FIXTURE_PASS"})
    monkeypatch.setattr(runner, "controlled_storage_snapshot", lambda: {"stop_reasons": []})
    monkeypatch.setattr(runner.pd, "read_csv", lambda *args, **kwargs: pd.DataFrame())

    state = {"tasks": tasks}
    checkpoint = tmp_path / "historical_stage3_tranche3_checkpoint_050.json"
    runner.write_stage3_checkpoint_reports(state)
    assert not checkpoint.exists()

    tasks[-1]["status"] = "QC_COMPLETED"
    runner.write_stage3_checkpoint_reports(state)
    report = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert report["milestone_qc_completed"] == 50
    assert report["observed_tranche_qc_completed_when_written"] == 50
    assert report["authorization_sha256"] == "FIXTURE_HASH"


def test_auto_recovery_supervisor_fixture_is_bounded_and_never_launches(tmp_path):
    transient = {
        "status": "PAUSED_TRANSIENT_API_UNAVAILABLE",
        "stage_gates": {"3": "AUTHORIZED_TRANCHE3_RUNNING"},
        "blocker": {
            "reason": "READ_ONLY_EARTH_ENGINE_API_TRANSIENT_RETRIES_EXHAUSTED",
            "phase": "PRE_SUBMISSION_READ_ONLY_VALIDATION",
            "export_retry_performed": False,
            "safe_resume_requires_remote_reconciliation": True,
        },
    }
    fixture = tmp_path / "supervisor_fixture.json"
    output = tmp_path / "supervisor_result.json"
    fixture.write_text(json.dumps({"events": [transient] * 4}), encoding="utf-8")
    completed = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ROOT / "scripts" / "supervise_phase18_historical_full.ps1"),
            "-FixturePath",
            str(fixture),
            "-FixtureOutputPath",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    assert [item["backoff_seconds"] for item in result["decisions"][:3]] == [60, 120, 300]
    assert result["decisions"][3]["action"] == "STOP_MAX_RECOVERIES"
    assert result["check_interval_seconds"] == 60
    assert result["external_process_started"] is False
    assert result["production_state_modified"] is False


def test_auto_recovery_supervisor_fixture_refuses_unknown_failure(tmp_path):
    fixture = tmp_path / "supervisor_unknown.json"
    output = tmp_path / "supervisor_unknown_result.json"
    fixture.write_text(
        json.dumps({"events": [{"status": "CANONICAL_STAGE3_TRANCHE3_RUNNING", "stage_gates": {"3": "AUTHORIZED_TRANCHE3_RUNNING"}, "blocker": None}]}),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(ROOT / "scripts" / "supervise_phase18_historical_full.ps1"),
            "-FixturePath", str(fixture), "-FixtureOutputPath", str(output),
        ],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["decisions"] == [
        {
            "classification": "NON_RECOVERABLE_OR_UNKNOWN",
            "action": "STOP_NON_RECOVERABLE_OR_UNKNOWN",
            "backoff_seconds": None,
        }
    ]


def test_auto_recovery_supervisor_uses_only_canonical_resume_path():
    source = (ROOT / "scripts" / "supervise_phase18_historical_full.ps1").read_text(encoding="utf-8")
    assert "[ValidateSet(60)] [int]$CheckIntervalSeconds = 60" in source
    assert "[ValidateSet(3)] [int]$MaxConsecutiveRecoveries = 3" in source
    assert "$backoffSeconds = @(60,120,300)" in source
    assert "READ_ONLY_EARTH_ENGINE_API_TRANSIENT_RETRIES_EXHAUSTED" in source
    assert "Invoke-ReconcileAndPreflight" in source
    assert "'reconcile'" in source
    assert "'preflight','--allow-existing-active'" in source
    assert "start_phase18_historical_full_runner.ps1" in source
    assert "run-stage3" not in source
    assert "automatic_next_tranche_transition" in source
    assert "SUPERVISOR_STOPPED_NON_RECOVERABLE_OR_UNKNOWN" in source
    assert "SUPERVISOR_STOPPED_TRANCHE_COMPLETE" in source
    assert "SUPERVISOR_STOPPED_DEADLINE" in source


def test_auto_recovery_supervisor_allows_only_stale_quota_fixture(tmp_path):
    events = [
        {
            "status": "PAUSED_STAGE3_QUOTA_GATE",
            "stage_gates": {"3": "AUTHORIZED_TRANCHE3_RUNNING"},
            "blocker": {"code": "QUOTA_EVIDENCE_STALE"},
        }
    ]
    fixture = tmp_path / "quota_stale.json"
    output = tmp_path / "quota_stale_result.json"
    fixture.write_text(json.dumps({"events": events}), encoding="utf-8")
    completed = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(ROOT / "scripts" / "supervise_phase18_historical_full.ps1"),
            "-FixturePath", str(fixture), "-FixtureOutputPath", str(output),
        ],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    decision = json.loads(output.read_text(encoding="utf-8"))["decisions"][0]
    assert decision == {
        "classification": "QUOTA_EVIDENCE_STALE",
        "action": "RECONCILE_REFRESH_PREFLIGHT_THEN_RESUME",
        "backoff_seconds": 60,
    }


@pytest.mark.parametrize(
    "code",
    ["QUOTA_EXHAUSTION_OR_RESTRICTED", "QUOTA_AUTHORIZATION_FAILURE", "QUOTA_GATE_UNKNOWN"],
)
def test_auto_recovery_supervisor_refuses_nonstale_quota_fixtures(tmp_path, code):
    fixture = tmp_path / f"{code}.json"
    output = tmp_path / f"{code}.result.json"
    fixture.write_text(
        json.dumps({"events": [{
            "status": "PAUSED_STAGE3_QUOTA_GATE",
            "stage_gates": {"3": "AUTHORIZED_TRANCHE3_RUNNING"},
            "blocker": {"code": code},
        }]}),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(ROOT / "scripts" / "supervise_phase18_historical_full.ps1"),
            "-FixturePath", str(fixture), "-FixtureOutputPath", str(output),
        ],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    decision = json.loads(output.read_text(encoding="utf-8"))["decisions"][0]
    assert decision["classification"] == code
    assert decision["action"] == "STOP_NON_RECOVERABLE_OR_UNKNOWN"


def test_stage3_quota_failure_codes_are_fail_closed():
    base = {
        "fresh": True, "no_exhaustion_signal": True, "scope": True,
        "required_budget": True, "project": True, "registration": True,
        "quota_api": True, "read_only": True, "authorization": True,
        "community_quota": True, "tier": True, "monitoring_unknown": True,
        "monitoring_billing_limitation": True, "daily_cap": True,
        "bounded_gate": True, "concurrency_contract": True,
    }
    refresh = {
        "available": True, "status": True, "project": True, "scope": True,
        "authorization": True, "base_evidence": True, "registration": True,
        "monthly_quota": True, "daily_cap_present": True,
        "monitoring_not_requeried": True, "strict_usage_unknown": True,
        "no_quota_signal": True, "remote_identity": True,
        "active_within_concurrency": True, "active_all_known": True,
        "read_only": True, "fresh": True,
    }
    stale_base, stale_refresh = dict(base, fresh=False), dict(refresh, fresh=False)
    assert runner._stage3_quota_failure_code(stale_base, stale_refresh) == "QUOTA_EVIDENCE_STALE"
    assert runner._stage3_quota_failure_code(dict(base, no_exhaustion_signal=False), refresh) == "QUOTA_EXHAUSTION_OR_RESTRICTED"
    assert runner._stage3_quota_failure_code(dict(base, authorization=False), refresh) == "QUOTA_AUTHORIZATION_FAILURE"
    assert runner._stage3_quota_failure_code(base, dict(refresh, remote_identity=False)) == "QUOTA_GATE_UNKNOWN"


def test_proactive_quota_refresh_runs_at_twenty_hours_without_restart(monkeypatch, tmp_path):
    refresh_path = tmp_path / "quota.json"
    calls = []
    writes = []
    monkeypatch.setattr(runner, "STAGE3_QUOTA_RUNTIME_REFRESH", refresh_path)
    monkeypatch.setattr(
        runner, "stage3_quota_verification",
        lambda require_fresh=True: calls.append(("verify", require_fresh)) or {"status": "PASS"},
    )
    monkeypatch.setattr(
        runner.stage3_quota_refresh, "refresh_runtime_quota",
        lambda: calls.append(("refresh", True)) or {
            "status": "PASS_STAGE3_NONCOMMERCIAL_RUNTIME_REFRESH",
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    monkeypatch.setattr(runner, "save", lambda state: writes.append(copy.deepcopy(state)))

    refresh_path.write_text(json.dumps({
        "checked_at_utc": (datetime.now(timezone.utc) - timedelta(hours=19)).isoformat()
    }), encoding="utf-8")
    not_due_state = {}
    not_due = runner.maybe_refresh_stage3_quota_evidence(not_due_state)
    assert not_due["status"] == "ACTIVE_NOT_DUE"
    assert not_due_state["stage3_proactive_quota_refresh"]["canonical_live_refresh_performed"] is False
    assert calls == []

    refresh_path.write_text(json.dumps({
        "checked_at_utc": (datetime.now(timezone.utc) - timedelta(hours=20, seconds=1)).isoformat()
    }), encoding="utf-8")
    state = {}
    result = runner.maybe_refresh_stage3_quota_evidence(state)
    assert result["status"] == "REFRESHED"
    assert calls == [("verify", False), ("refresh", True), ("verify", True)]
    assert writes and state["last_proactive_quota_refresh"]["threshold_seconds"] == 20 * 60 * 60
    assert state["stage3_proactive_quota_refresh"]["status"] == "REFRESHED_PASS"


def test_quota_refresh_never_queries_cloud_monitoring_or_submits_exports():
    source = (ROOT / "scripts" / "refresh_phase18_stage3_noncommercial_quota.py").read_text(encoding="utf-8")
    assert "getProjectConfig" in source and "getTaskList" in source
    assert "cloud_monitoring_query_performed\": False" in source
    assert "google.cloud.monitoring" not in source
    assert "Export." not in source and ".start()" not in source


def test_runner_clamps_to_the_immutable_tranche3_deadline():
    source = (ROOT / "scripts" / "run_phase18_historical_full.py").read_text(encoding="utf-8")
    assert 'STAGE3_RUNTIME_SESSION = OUT / "historical_stage3_tranche3_runtime_session.json"' in source
    assert "deadline = min(deadline, fixed_deadline)" in source
    assert 'runtime_session.get("authorization_sha256")' in source


def test_runner_reads_powershell_utf8_bom_session_artifacts(tmp_path):
    artifact = tmp_path / "session.json"
    artifact.write_bytes(b"\xef\xbb\xbf" + json.dumps({"status": "STARTED"}).encode("utf-8"))
    assert runner.read_json(artifact) == {"status": "STARTED"}


def test_supervisor_classifies_process_exit_and_refuses_memory_recovery(tmp_path):
    events = [
        {
            "status": "CANONICAL_STAGE3_TRANCHE3_RUNNING",
            "stage_gates": {"3": "AUTHORIZED_TRANCHE3_RUNNING"},
            "blocker": None,
            "launcher_exit_evidence": {"failure_class": "RESOURCE_MEMORY_FAILURE"},
        }
    ]
    fixture = tmp_path / "memory_exit.json"
    output = tmp_path / "memory_exit_result.json"
    fixture.write_text(json.dumps({"events": events}), encoding="utf-8")
    completed = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(ROOT / "scripts" / "supervise_phase18_historical_full.ps1"),
            "-FixturePath", str(fixture), "-FixtureOutputPath", str(output),
        ], cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    decision = json.loads(output.read_text(encoding="utf-8"))["decisions"][0]
    assert decision["classification"] == "RESOURCE_MEMORY_FAILURE"
    assert decision["action"] == "STOP_NON_RECOVERABLE_OR_UNKNOWN"


def test_supervisor_recovers_classified_transport_process_exit_fixture(tmp_path):
    event = {
        "status": "CANONICAL_STAGE3_TRANCHE3_RUNNING",
        "stage_gates": {"3": "AUTHORIZED_TRANCHE3_RUNNING"},
        "blocker": None,
        "launcher_exit_evidence": {"failure_class": "TRANSIENT_TRANSPORT_PROCESS_EXIT"},
    }
    fixture = tmp_path / "transport_exit.json"
    output = tmp_path / "transport_exit_result.json"
    fixture.write_text(json.dumps({"events": [event] * 4}), encoding="utf-8")
    completed = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(ROOT / "scripts" / "supervise_phase18_historical_full.ps1"),
            "-FixturePath", str(fixture), "-FixtureOutputPath", str(output),
        ], cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    decisions = json.loads(output.read_text(encoding="utf-8"))["decisions"]
    assert [item["backoff_seconds"] for item in decisions[:3]] == [60, 120, 300]
    assert decisions[0]["classification"] == "CLASSIFIED_TRANSIENT_PROCESS_EXIT"
    assert decisions[0]["action"] == "RECONCILE_PREFLIGHT_THEN_RESUME"
    assert decisions[3]["action"] == "STOP_MAX_RECOVERIES"


def test_monitor_exposes_supervisor_and_proactive_refresh_lifecycle():
    source = (ROOT / "scripts" / "monitor_phase18_historical_full.ps1").read_text(encoding="utf-8")
    assert "auto_recovery_supervisor_owner.json" in source
    assert "auto_recovery_supervisor_state.json" in source
    assert "Supervisor PID(s)" in source
    assert "recovery count" in source and "last reason" in source
    assert "Proactive refresh loop" in source


def test_incomplete_chunked_download_retries_read_only_without_duplicate_eecu(monkeypatch, tmp_path):
    payload = b"cell_id\nCELL_1\n"
    downloads = []
    saves = []

    class Collection:
        def getDownloadURL(self, *, filetype):
            assert filetype == "CSV"
            return "https://example.invalid/result.csv"

    class InterruptedResponse(io.BytesIO):
        def read(self, size=-1):
            raise IncompleteRead(b"partial", 8)

    def open_download(url, timeout):
        assert url == "https://example.invalid/result.csv"
        assert timeout == 900
        downloads.append(url)
        return InterruptedResponse() if len(downloads) == 1 else io.BytesIO(payload)

    task = {
        "task_key": "TEST_INCOMPLETE_READ",
        "asset_id": "projects/test/assets/result",
        "remote_state": "COMPLETED",
        "batch_eecu_usage_seconds": 1.25,
        "attempts": 1,
    }
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "RAW_DIR", tmp_path)
    monkeypatch.setattr(runner.ee, "FeatureCollection", lambda _asset_id: Collection())
    monkeypatch.setattr(runner, "urlopen", open_download)
    monkeypatch.setattr(runner.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        runner,
        "normalize_earth_engine_all_null_columns",
        lambda _path: ({"applied": False}, []),
    )
    monkeypatch.setattr(runner, "validate_download", lambda _task, _path: [])
    monkeypatch.setattr(runner, "save", lambda state: saves.append(copy.deepcopy(state)))

    assert runner.retryable(IncompleteRead(b"partial", 8))
    runner.download_and_qc({"tasks": [task]}, task)

    assert len(downloads) == 2
    assert task["status"] == "QC_COMPLETED"
    assert task["attempts"] == 1
    assert task["batch_eecu_usage_seconds"] == 1.25
    assert task["row_count"] == 1
    assert len(saves) == 1


@pytest.mark.parametrize("message", [
    "HTTP 429 Too Many Requests", "quota exceeded", "project entered restricted mode",
    "RESOURCE_EXHAUSTED", "HTTP 403 quota policy",
])
def test_quota_or_restricted_mode_signals_are_fail_stop(message):
    assert runner.quota_stop_signal(message)


def test_non_quota_transport_failure_is_not_mislabeled_as_quota():
    assert not runner.quota_stop_signal("temporary socket timeout")


def test_c0_c1_c2_science_reuses_canary_graph():
    source = (ROOT / "scripts/run_phase18_historical_full.py").read_text(encoding="utf-8")
    assert "scientific.collection_for_task" in source
    assert "scientific.validate_download" in source
    assert "C0_LITERAL_PRODUCTION_QA5" in json.dumps(manifest())


def test_no_completed_task_resubmission_path():
    source = (ROOT / "scripts/run_phase18_historical_full.py").read_text(encoding="utf-8")
    assert 'task["status"] != "PENDING"' in source
    assert "Canary task resubmission is forbidden" in source
    assert "Destination asset exists without validated recorded attempt" in source


def test_partial_months_are_not_checked_as_full_months_during_task_qc():
    source = (ROOT / "scripts/run_phase18_historical_full.py").read_text(encoding="utf-8")
    assert "cell identity/count mismatch" in (ROOT / "scripts/run_phase18_historical_canary.py").read_text(encoding="utf-8")
    assert "completed_batch_gate" in source
    assert "27962" not in source[source.index("def validate_download"):source.index("def status_with_retry")]


def test_windows_mutex_and_owner_record_are_enabled():
    python_source = (ROOT / "scripts/run_phase18_historical_full.py").read_text(encoding="utf-8")
    ps_source = (ROOT / "scripts/start_phase18_historical_full_runner.ps1").read_text(encoding="utf-8")
    assert "msvcrt.LK_NBLCK" in python_source
    assert "UrbanCool_Phase18_Historical_Full_Runner" in ps_source
    assert "AbandonedMutexException" in ps_source
    assert "ReleaseMutex" in ps_source and "Dispose" in ps_source


def test_no_blind_2026_or_out_of_scope_side_effects():
    tasks = manifest()["tasks"]
    assert all(int(task["year"]) < 2026 for task in tasks)
    source = (ROOT / "scripts/run_phase18_historical_full.py").read_text(encoding="utf-8").lower()
    assert "postgres" not in source
    assert "vercel" not in source
    assert "deleteasset" not in source
    assert "model a" not in source and "model b" not in source


def test_expected_historical_universe_is_exact_after_canary_reuse():
    value = manifest()
    assert value["authorized_new_rows"] + value["completed_canary_rows"] == 1_006_632
    assert value["authorized_remaining_tasks"] + len(value["completed_canary_task_keys"]) == 2016


def test_monitor_and_reconcile_are_submission_free():
    monitor = (ROOT / "scripts/monitor_phase18_historical_full.ps1").read_text(encoding="utf-8")
    reconcile = (ROOT / "scripts/reconcile_phase18_historical_full.ps1").read_text(encoding="utf-8")
    assert "run-stage" not in monitor
    assert "historical_stage2_resource_recovery_authorization.json" in monitor
    assert "effective_internal_total_budget_eecu_s" in monitor
    assert "effective_incremental_stage2_budget_eecu_s" in monitor
    assert "Strict quota verification" in monitor
    assert " reconcile" in reconcile
    assert "run-stage" not in reconcile


def test_stage3_monitor_resolves_active_tranche_without_hardcoded_scope():
    monitor = (ROOT / "scripts/monitor_phase18_historical_full.ps1").read_text(encoding="utf-8")
    assert "Resolve-ActiveStage3Authorization" in monitor
    assert "active_stage3_authorization_sha256" in monitor
    assert "^historical_stage3_tranche([0-9]+)_authorization\\.json$" in monitor
    assert "Get-ActiveTrancheSnapshot" in monitor
    assert "checkpoint_stage3_qc_completed" in monitor
    assert "checkpoint_report_milestones" in monitor
    assert "frozen order={2}" in monitor
    assert "STAGE_3_CANONICAL_TRANCHE_{0}" in monitor
    assert "historical_stage3_tranche2_authorization.json" not in monitor
    assert "STAGE_3_CANONICAL_TRANCHE_2" not in monitor
    assert "Stage 3 tranche-2 progress" not in monitor
    assert "local checkpoint reports: 10/50/100/200/300" not in monitor


def test_monitor_reports_execution_health_and_complete_stage2_accounting():
    source = (ROOT / "scripts/monitor_phase18_historical_full.ps1").read_text(encoding="utf-8")
    assert "EXECUTION_RUNNING" in source
    assert "EXECUTION_INTERRUPTED" in source
    assert "EXECUTION_STALE" in source
    assert "FAILED_BLOCKED" in source
    assert "Accounted Stage 2 statuses" in source
    assert "ETA suppressed" in source
    assert "Raw checkpoint state (not liveness)" in source
    assert "Effective execution state" in source
    assert "MUTEX_OWNER_PID_VERIFIED" in source
    assert "WATCHDOG_HEARTBEAT_PID_VERIFIED" in source
    assert "Get-Process -Id" in source
    assert "watchdogLiveAndFresh" in source


def test_all_null_earth_engine_columns_are_materialized_only_with_zero_support(tmp_path):
    path = tmp_path / "download.csv"
    original = pd.DataFrame({
        "cell_id": ["a", "b"],
        "valid_pixel_area_m2": [0, 0],
        "research_c0_valid_area_m2": [0, 0],
        "research_c1_valid_area_m2": [0, 0],
        "research_c2_valid_area_m2": [0, 0],
    })
    original.to_csv(path, index=False)
    original_hash = runner.sha256(path)

    evidence, failures = runner.normalize_earth_engine_all_null_columns(path)

    assert failures == []
    assert evidence["applied"] is True
    assert set(evidence["added_columns"]) == set(runner.ALL_NULL_VALUE_SUPPORT_COLUMNS)
    normalized = pd.read_csv(path)
    assert set(runner.ALL_NULL_VALUE_SUPPORT_COLUMNS).issubset(normalized.columns)
    assert normalized[list(runner.ALL_NULL_VALUE_SUPPORT_COLUMNS)].isna().all().all()
    backup = tmp_path / "download.earthengine-original.csv"
    assert backup.exists()
    assert runner.sha256(backup) == original_hash
    repeated_evidence, repeated_failures = runner.normalize_earth_engine_all_null_columns(path)
    assert repeated_failures == []
    assert repeated_evidence["applied"] is True
    assert set(repeated_evidence["added_columns"]) == set(runner.ALL_NULL_VALUE_SUPPORT_COLUMNS)


def test_missing_value_column_with_nonzero_support_remains_blocked(tmp_path):
    path = tmp_path / "download.csv"
    pd.DataFrame({
        "valid_pixel_area_m2": [0, 1],
        "research_c0_valid_area_m2": [0, 0],
        "research_c1_valid_area_m2": [0, 0],
        "research_c2_valid_area_m2": [0, 0],
    }).to_csv(path, index=False)
    original_hash = runner.sha256(path)

    evidence, failures = runner.normalize_earth_engine_all_null_columns(path)

    assert evidence["applied"] is False
    assert any("valid_pixel_area_m2 is not uniformly zero" in failure for failure in failures)
    assert runner.sha256(path) == original_hash
    assert not (tmp_path / "download.earthengine-original.csv").exists()


def test_save_validates_usage_before_replacing_any_checkpoint(monkeypatch):
    writes = []

    def fail_usage(_state):
        raise RuntimeError("contract failure")

    monkeypatch.setattr(runner, "usage_summary", fail_usage)
    monkeypatch.setattr(runner, "write_json", lambda path, value: writes.append(path))

    with pytest.raises(RuntimeError, match="contract failure"):
        runner.save({"status": "TEST"})
    assert writes == []


def test_measured_storage_override_is_documented_and_conservative():
    decision = json.loads((OUT / "historical_full_storage_gate_decision.json").read_text(encoding="utf-8"))
    assert decision["status"] == "MEASURED_OVERRIDE_OF_DEFAULT_20_GIB_GATE"
    assert decision["safety_factor"] >= 2
    assert decision["minimum_free_bytes"] >= 2 * decision["linear_projection"]["combined_bytes"]
    assert decision["preflight_free_bytes_observed"] > decision["minimum_free_bytes"]


def test_full_remote_task_list_is_reused_within_each_loop():
    source = (ROOT / "scripts/run_phase18_historical_full.py").read_text(encoding="utf-8")
    assert "submit_one(state, task, task_list)" in source
    assert 'matching_remote(task["description"], task_list)' in source


def current_state():
    return json.loads((OUT / "historical_full_execution_state.json").read_text(encoding="utf-8"))


def stage3_state_with_one_pending_authorized_task():
    """Return a deterministic pre-submission snapshot after tranche completion.

    Live-state tests must remain valid after the authorized tranche reaches its
    terminal checkpoint.  Rewind exactly one in-scope task in a deep copy; no
    production checkpoint or accounting artifact is changed.
    """
    state = copy.deepcopy(current_state())
    authorization = runner.stage3_tranche1_authorization(state)
    by_key = {task["task_key"]: task for task in state["tasks"]}
    for key in authorization["authorized_task_keys"]:
        task = by_key[key]
        if task.get("remote_state") in runner.ACTIVE:
            task.update({
                "status": "PENDING", "remote_state": None, "attempts": 0,
                "attempt_history": [], "task_id": None,
                "batch_eecu_usage_seconds": None,
            })
    candidate = by_key[authorization["authorized_task_keys"][-1]]
    candidate.update({
        "status": "PENDING",
        "remote_state": None,
        "attempts": 0,
        "attempt_history": [],
        "task_id": None,
        "batch_eecu_usage_seconds": None,
        "qc_completed_at_utc": None,
        "download_path": None,
        "download_bytes": None,
        "download_sha256": None,
    })
    return state, authorization, candidate


def test_bounded_stage1_authorization_is_pinned_and_exact():
    state = current_state()
    authorization = runner.bounded_stage1_authorization(state)
    assert authorization is not None
    assert authorization["authorization_sha256"] == runner.EXPECTED_BOUNDED_STAGE1_AUTHORIZATION
    assert len(authorization["authorized_task_keys"]) == 33
    stage1 = [task["task_key"] for task in manifest()["tasks"] if int(task["stage"]) == 1]
    assert authorization["authorized_task_keys"] == [
        key for key in stage1 if key not in set(authorization["checkpoint_completed_task_keys"])
    ]


def test_bounded_stage1_snapshot_preserves_full_projection_formula():
    state = current_state()
    snapshot = runner.bounded_stage1_snapshot(state)
    full = runner.projection(state)
    assert snapshot["authorized_tasks"] == 33
    assert snapshot["qc_completed_authorized_tasks"] == 33
    assert snapshot["remaining_authorized_tasks"] == 0
    assert snapshot["additional_eecu_used_s"] == pytest.approx(40.314740002155304)
    assert snapshot["projected_additional_eecu_s"] == pytest.approx(
        snapshot["additional_eecu_used_s"]
    )
    assert snapshot["incremental_budget_eecu_s"] == 150
    assert snapshot["unit_conservative_eecu_s"] == full["unit_conservative_eecu_s"]
    assert snapshot["full_run_conservative_projection_eecu_s"] == full["projected_conservative_total_eecu_s"]
    assert snapshot["full_run_projection_exception_active"] is False
    assert snapshot["status"] == "COMPLETE_AWAITING_APPROVAL"


def test_completed_stage1_closes_narrow_projection_exception():
    state = current_state()
    authorization = runner.bounded_stage1_authorization(state)
    task = next(task for task in state["tasks"] if task["task_key"] == authorization["authorized_task_keys"][0])
    ok, reasons, details = runner.resource_gate(state, prospective=1, submission_task=task)
    assert not ok
    assert "bounded Stage 1 has no authorized task remaining" in reasons
    assert details["projected_conservative_total_eecu_s"] > runner.FROZEN_MANIFEST_EECU
    assert details["projected_conservative_total_eecu_s"] < runner.TOTAL_EECU
    assert details["full_run_projection_exception_applied"] is False


def test_stage2_two_task_barrier_blocks_third_until_initial_qc(monkeypatch):
    state = copy.deepcopy(current_state())
    stage2 = [task for task in state["tasks"] if int(task["stage"]) == 2]
    for task in stage2:
        task.update(status="PENDING", attempts=0, task_id=None, remote_state=None, attempt_history=[], error=None)
    state.pop("stage2_noncommercial_initial_validation", None)
    validation = runner.stage2_initial_validation(state)
    assert validation["status"] == "NOT_STARTED"
    assert validation["task_keys"] == [stage2[0]["task_key"], stage2[1]["task_key"]]
    assert validation["project_specific_concurrency_status"] == "PROJECT_SPECIFIC_CONCURRENCY_UNKNOWN"
    monkeypatch.setattr(runner, "controlled_storage_snapshot", lambda: {
        "stop_reasons": [], "status": "PASS", "invalid_paths": {},
    })
    # This synthetic state deliberately rewinds Stage 2 before the real
    # 46-task recovery checkpoint; isolate the barrier behavior from the
    # immutable recovery-checkpoint validator.
    monkeypatch.setattr(runner, "stage2_resource_recovery_authorization", lambda state=None: {
        "authorization_sha256": runner.EXPECTED_STAGE2_RESOURCE_RECOVERY_AUTHORIZATION,
    })
    monkeypatch.setattr(runner, "stage3_attempt_scope_respected", lambda state=None: True)
    ok, reasons, details = runner.resource_gate(state, prospective=1, submission_task=stage2[2])
    assert not ok
    assert "Stage 2 two-task validation barrier blocks additional submissions" in reasons
    assert details["conditional_stage2"]["authorized_tasks"] == 72
    assert details["full_run_projection_exception_applied"] is False


def test_stage2_initial_validation_pass_unlocks_remaining_scope():
    state = copy.deepcopy(current_state())
    initial = runner.stage2_noncommercial_authorization()["initial_validation_task_keys"]
    by_key = {task["task_key"]: task for task in state["tasks"]}
    for index, key in enumerate(initial):
        by_key[key].update(
            status="QC_COMPLETED", attempts=1, remote_state="COMPLETED",
            task_id=f"TEST-{index}", batch_eecu_usage_seconds=1.0,
            attempt_history=[{"task_id": f"TEST-{index}"}],
        )
    state["stage2_noncommercial_initial_validation"] = {
        "observed_max_running": 2, "saw_running_with_ready": True,
        "observation_history": [],
    }
    validation = runner.stage2_initial_validation(state)
    assert validation["status"] == "PASS"
    assert validation["additional_stage2_submission_unlocked"] is True
    assert validation["effective_scheduler_concurrency"] == 2


def test_completed_stage1_validator_allows_separately_authorized_stage2_intent():
    state = copy.deepcopy(current_state())
    for task in state["tasks"]:
        if int(task["stage"]) == 3:
            task.update(status="PENDING", attempts=0, task_id=None, remote_state=None,
                        attempt_history=[], error=None)
    stage2 = next(task for task in state["tasks"] if int(task["stage"]) == 2)
    stage2.update(
        status="SUBMISSION_INTENT", attempts=1, task_id=None, remote_state=None,
        attempt_history=[{"remote_state": "INTENT_NOT_YET_STARTED", "task_id": None}],
    )
    authorization = runner.bounded_stage1_authorization(state)
    assert authorization["authorization_sha256"] == runner.EXPECTED_BOUNDED_STAGE1_AUTHORIZATION
    assert all(int(task.get("attempts") or 0) == 0 for task in state["tasks"] if int(task["stage"]) == 3)


def test_completed_stage_validators_allow_pinned_stage3_intent_only_in_scope():
    state = copy.deepcopy(current_state())
    authorization = runner.stage3_tranche1_authorization(state)
    by_key = {task["task_key"]: task for task in state["tasks"]}
    task = by_key[authorization["authorized_task_keys"][0]]
    task.update(
        status="SUBMISSION_INTENT", attempts=1, task_id="TEST-STAGE3-INTENT",
        remote_state="INTENT_NOT_YET_STARTED",
        attempt_history=[{"remote_state": "INTENT_NOT_YET_STARTED", "task_id": "TEST-STAGE3-INTENT"}],
    )
    assert runner.stage3_attempt_scope_respected(state)
    assert runner.bounded_stage1_authorization(state)["authorization_sha256"] == runner.EXPECTED_BOUNDED_STAGE1_AUTHORIZATION
    assert runner.stage2_authorization(state)["authorization_sha256"] == runner.EXPECTED_STAGE2_AUTHORIZATION
    assert runner.stage2_resource_recovery_authorization(state)["authorization_sha256"] == runner.EXPECTED_STAGE2_RESOURCE_RECOVERY_AUTHORIZATION

    outside = next(
        candidate for candidate in state["tasks"]
        if int(candidate["stage"]) == 3 and candidate["task_key"] not in set(authorization["authorized_task_keys"])
    )
    outside.update(status="SUBMISSION_INTENT", attempts=1, task_id="TEST-OUTSIDE-SCOPE")
    assert not runner.stage3_attempt_scope_respected(state)


def test_bounded_stage1_headroom_and_forecast_stop_submission(tmp_path, monkeypatch):
    # This synthetic test rewrites completed Stage 1 evidence; isolate it from
    # the real Stage 2 checkpoint contract, which correctly rejects that edit.
    state = copy.deepcopy(current_state())
    authorization = runner.bounded_stage1_authorization(state)
    monkeypatch.setattr(runner, "STAGE2_AUTHORIZATION", tmp_path / "missing-stage2-authorization.json")
    by_key = {task["task_key"]: task for task in state["tasks"]}
    for task in state["tasks"]:
        if int(task["stage"]) >= 2:
            task.update(status="PENDING", attempts=0, task_id=None, remote_state=None, attempt_history=[], error=None)
    for key in authorization["authorized_task_keys"]:
        by_key[key].update(
            status="PENDING", attempts=0, remote_state=None,
            batch_eecu_usage_seconds=None, attempt_history=[],
        )
    for key in authorization["authorized_task_keys"][:15]:
        by_key[key].update(
            status="QC_COMPLETED", attempts=1, remote_state="COMPLETED",
            batch_eecu_usage_seconds=10.0, attempt_history=[{"task_id": f"TEST-{key}"}],
        )
    candidate = by_key[authorization["authorized_task_keys"][15]]
    ok, reasons, _ = runner.resource_gate(state, prospective=1, submission_task=candidate)
    assert not ok
    assert "bounded Stage 1 lacks 10 EECU-s prospective headroom" in reasons
    assert "bounded Stage 1 projection exceeds the 150 EECU-s incremental budget" in reasons


def test_wrapper_targets_only_authorized_canonical_stage3_tranche():
    source = (ROOT / "scripts/start_phase18_historical_full_runner.ps1").read_text(encoding="utf-8")
    assert "$action = 'run-stage3'" in source
    assert "PASS_QUOTA_VERIFIED" in source
    assert "ELIGIBLE_NONCOMMERCIAL_MONITORING_UNAVAILABLE" in source
    assert "70BCDBAC9D258B9B98613F6A326A676C8AAA598EDF9BA5B6C598362BF081CC45" in source
    assert "78F048F83C675F598D8BD2F1405045CDA790D0D8AD743A1639A39CF2AEDE6D6C" in source
    assert "effective_internal_total_budget_eecu_s -ne 15000.0" in source
    assert "effective_incremental_stage2_budget_eecu_s -ne 500.0" in source
    assert "APPROVED_CANONICAL_STAGE3_TRANCHE3" in source
    assert "CANONICAL_ONE_LOGICAL_TASK_PER_PHYSICAL_EXPORT" in source
    assert "grouped_export_production_forbidden" in source
    assert "incremental_stage3_tranche_budget_eecu_s -ne 6000.0" in source
    assert "CANONICAL_STAGE3_TRANCHE3_COMPLETE_AWAITING_APPROVAL" in source
    assert "$action = 'run-stage1'" not in source
    assert "$action = 'run-stage2'" not in source


def test_canonical_stage3_tranche_authorization_is_exact_and_fail_closed():
    state = current_state()
    base = runner.stage3_tranche1_authorization(state)
    authorization = runner.stage3_tranche2_resource_recovery_authorization(state)
    snapshot = runner.stage3_tranche1_snapshot(state)
    stage3_keys = [task["task_key"] for task in manifest()["tasks"] if int(task["stage"]) == 3]
    assert base["authorization_sha256"] == runner.EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION
    assert authorization["resource_recovery_authorization_sha256"] == runner.EXPECTED_STAGE3_TRANCHE2_RESOURCE_RECOVERY_AUTHORIZATION
    assert authorization["authorized_task_keys"] == stage3_keys[400:900]
    assert authorization["grouped_export_production_forbidden"] is True
    assert authorization["automatic_next_tranche_transition"] is False
    assert authorization["remaining_stage3_tasks_authorized"] == 0
    assert snapshot["authorized_tasks"] == 500
    assert snapshot["incremental_budget_eecu_s"] == 6000
    assert snapshot["historical_cumulative_ceiling_eecu_s"] == pytest.approx(6719.534594461322)
    assert snapshot["projected_tranche_eecu_s"] <= 6000
    assert snapshot["full_run_conservative_projection_all_evidence_eecu_s"] <= 22000


def test_stage3_quota_keeps_strict_usage_unknown_and_uses_bounded_community_authorization():
    evidence = runner.stage3_quota_verification(require_fresh=True)
    assert evidence["status"] == "LOCKED_QUOTA_NOT_FULLY_VERIFIED"
    assert evidence["quota_gate_pass"] is False
    assert evidence["runner_authorization_mode"] == "AUTHORIZED_NONCOMMERCIAL_MONITORING_UNAVAILABLE"
    assert evidence["authorization_scope"] == "STAGE3_TRANCHE1"
    assert evidence["required_incremental_budget_eecu_s"] == 750
    assert evidence["noncommercial_bounded_authorization_evidence"]["current_month_usage_eecu_s"] is None
    assert evidence["noncommercial_bounded_authorization_evidence"]["remaining_monthly_quota_eecu_s"] is None
    assert all(evidence["runner_checks"].values())


def test_stage3_resource_gate_allows_only_the_first_100_frozen_tasks(monkeypatch):
    state, authorization, inside = stage3_state_with_one_pending_authorized_task()
    outside = next(
        task for task in state["tasks"]
        if int(task["stage"]) == 3 and task["task_key"] not in set(authorization["authorized_task_keys"])
    )
    monkeypatch.setattr(runner, "controlled_storage_snapshot", lambda: {"stop_reasons": []})
    ok, reasons, _ = runner.resource_gate(state, prospective=1, submission_task=inside)
    assert ok, reasons
    ok, reasons, _ = runner.resource_gate(state, prospective=1, submission_task=outside)
    assert not ok
    assert "task is outside the approved canonical Stage 3 tranche-1 scope" in reasons


def test_conditional_stage2_authorization_is_exact_and_budgeted():
    state = current_state()
    authorization = runner.stage2_authorization(state)
    snapshot = runner.stage2_snapshot(state)
    assert authorization["authorization_sha256"] == runner.EXPECTED_STAGE2_AUTHORIZATION
    assert len(authorization["authorized_task_keys"]) == 72
    assert authorization["authorized_internal_total_budget_eecu_s"] == 10000
    assert snapshot["authorized_tasks"] == 72
    expected_qc = sum(
        task["status"] == "QC_COMPLETED"
        for task in state["tasks"]
        if int(task["stage"]) == 2
    )
    assert snapshot["qc_completed_authorized_tasks"] == expected_qc
    assert snapshot["incremental_budget_eecu_s"] == 500
    assert snapshot["internal_total_budget_eecu_s"] == 15000
    assert snapshot["projected_stage2_eecu_s"] <= 500
    assert snapshot["projected_cumulative_eecu_s"] <= runner.STAGE2_CUMULATIVE_CEILING


def test_stage2_resource_recovery_overlay_is_pinned_and_preserves_scope():
    state = current_state()
    recovery = runner.stage2_resource_recovery_authorization(state)
    assert recovery["authorization_sha256"] == runner.EXPECTED_STAGE2_RESOURCE_RECOVERY_AUTHORIZATION
    assert recovery["previous_internal_total_budget_eecu_s"] == 10000
    assert recovery["effective_internal_total_budget_eecu_s"] == 15000
    assert recovery["previous_incremental_stage2_budget_eecu_s"] == 325
    assert recovery["effective_incremental_stage2_budget_eecu_s"] == 500
    assert recovery["effective_stage2_cumulative_ceiling_eecu_s"] == pytest.approx(544.7731217741966)
    assert recovery["preserve_conservative_projection_formula"] is True
    assert recovery["stage3_submission_authorized"] is False
    # Stage 2 did not authorize Stage 3; the current Stage 3 attempts are
    # governed by their later, separately pinned tranche authorization.
    assert runner.stage3_attempt_scope_respected(state)


def test_stage2_recovery_checkpoint_does_not_revalidate_later_stage3_eecu():
    state = copy.deepcopy(current_state())
    authorization = runner.stage3_tranche1_authorization(state)
    by_key = {task["task_key"]: task for task in state["tasks"]}
    later_stage3 = by_key[authorization["authorized_task_keys"][0]]
    later_stage3.update(
        status="QC_COMPLETED",
        attempts=1,
        task_id="TEST-STAGE3-OVER-STAGE2-PLANNING-CEILING",
        remote_state="COMPLETED",
        batch_eecu_usage_seconds=12.5,
        attempt_history=[{
            "task_id": "TEST-STAGE3-OVER-STAGE2-PLANNING-CEILING",
            "remote_state": "COMPLETED",
            "batch_eecu_usage_seconds": 12.5,
        }],
    )

    recovery = runner.stage2_resource_recovery_authorization(state)
    assert recovery["authorization_sha256"] == runner.EXPECTED_STAGE2_RESOURCE_RECOVERY_AUTHORIZATION


def test_tranche2_accounting_uses_authorized_terminal_eecu_and_active_reserve():
    state = copy.deepcopy(current_state())
    authorization = runner.stage3_tranche1_authorization(state)
    authorized = set(authorization["authorized_task_keys"])
    expected_used = sum(
        float(task["batch_eecu_usage_seconds"])
        for task in state["tasks"]
        if task["task_key"] in authorized
        and task.get("remote_state") in runner.TERMINAL
        and task.get("batch_eecu_usage_seconds") is not None
    )
    snapshot = runner.stage3_tranche1_snapshot(state)
    assert snapshot["tranche_eecu_used_s"] == pytest.approx(expected_used)
    assert snapshot["prospective_active_reserve_eecu_s"] == 0.0

    pending = next(
        task for task in state["tasks"]
        if task["task_key"] in authorized and task["status"] == "PENDING"
    )
    pending.update(
        status="RUNNING",
        attempts=1,
        task_id="TEST-TRANCHE2-ACTIVE",
        remote_state="RUNNING",
        batch_eecu_usage_seconds=None,
        attempt_history=[{
            "task_id": "TEST-TRANCHE2-ACTIVE",
            "remote_state": "RUNNING",
            "batch_eecu_usage_seconds": None,
        }],
    )
    active_snapshot = runner.stage3_tranche1_snapshot(state)
    assert active_snapshot["tranche_eecu_used_s"] == pytest.approx(expected_used)
    assert active_snapshot["active_authorized_tasks"] == 1
    assert active_snapshot["prospective_active_reserve_eecu_s"] == runner.STAGE3_TRANCHE2_PER_ATTEMPT_RESERVE_EECU


def test_tranche2_resource_recovery_overlay_is_pinned_and_preserves_safety():
    state = current_state()
    effective = runner.stage3_tranche2_resource_recovery_authorization(state)
    assert effective["base_authorization_sha256"] == runner.EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION
    assert effective["resource_recovery_authorization_sha256"] == runner.EXPECTED_STAGE3_TRANCHE2_RESOURCE_RECOVERY_AUTHORIZATION
    assert effective["incremental_stage3_tranche_budget_eecu_s"] == 6000
    assert effective["effective_internal_total_budget_eecu_s"] == 22000
    assert effective["per_attempt_planning_ceiling_eecu_s"] == 15
    assert effective["automatic_export_retry"] is False
    assert effective["maximum_attempts_per_task"] == 1


def test_tranche2_planning_reserve_is_not_accounting_reset_and_still_fails_closed(monkeypatch):
    state, authorization, candidate = stage3_state_with_one_pending_authorized_task()
    extra = next(
        task for task in state["tasks"]
        if task["task_key"] in set(authorization["authorized_task_keys"])
        and task["task_key"] != candidate["task_key"] and task["status"] == "PENDING"
    )
    extra.update(
        status="QC_COMPLETED", attempts=1, task_id="TEST-OBSERVED-OVER-PLANNING-RESERVE",
        remote_state="COMPLETED", batch_eecu_usage_seconds=15.5,
        attempt_history=[{
            "task_id": "TEST-OBSERVED-OVER-PLANNING-RESERVE",
            "remote_state": "COMPLETED", "batch_eecu_usage_seconds": 15.5,
        }],
    )
    monkeypatch.setattr(runner, "stage3_quota_verification", lambda require_fresh=True: {"status": "TEST_PASS"})
    monkeypatch.setattr(runner, "controlled_storage_snapshot", lambda: {"stop_reasons": []})
    ok, reasons, details = runner.resource_gate(state, prospective=1, submission_task=candidate)
    assert not ok
    assert any("exceeds the active planning reserve" in reason for reason in reasons)
    assert details["planning_reserve_is_hard_attempt_limit"] is False


def test_noncommercial_stage2_authorization_is_pinned_and_exact():
    authorization = runner.stage2_noncommercial_authorization()
    stage2_keys = [task["task_key"] for task in manifest()["tasks"] if int(task["stage"]) == 2]
    assert authorization["authorization_sha256"] == runner.EXPECTED_STAGE2_NONCOMMERCIAL_AUTHORIZATION
    assert authorization["initial_validation_task_keys"] == stage2_keys[:2]
    assert authorization["current_month_usage_eecu_s"] is None
    assert authorization["remaining_monthly_quota_eecu_s"] is None
    assert authorization["visible_batch_eecu_is_total_usage"] is False


def test_stage2_quota_contract_keeps_strict_unknown_but_allows_bounded_community_path():
    # Stage 2 is complete; this regression validates the immutable historical
    # contract without requiring its operational evidence to remain fresh.
    evidence = runner.stage2_quota_verification(require_fresh=False)
    assert evidence["status"] == "LOCKED_QUOTA_NOT_FULLY_VERIFIED"
    assert evidence["quota_gate_pass"] is False
    assert evidence["runner_authorization_mode"] == "AUTHORIZED_NONCOMMERCIAL_MONITORING_UNAVAILABLE"
    assert evidence["noncommercial_bounded_authorization_evidence"]["current_month_usage_eecu_s"] is None
    assert evidence["noncommercial_bounded_authorization_evidence"]["remaining_monthly_quota_eecu_s"] is None
    assert all(evidence["runner_checks"].values())


def test_post_stage1_audit_is_submission_free_and_requires_36_qc():
    source = (ROOT / "scripts/audit_phase18_historical_stage1.py").read_text(encoding="utf-8")
    assert 'task["status"] != "QC_COMPLETED"' in source
    assert "Stage 1 is not 36/36 QC_COMPLETED" in source
    assert "stage2_stage3_attempts" in source
    assert "Export." not in source
    assert "submit_one" not in source


def test_stage3_runtime_recovery_overlay_is_pinned_and_fail_closed(monkeypatch):
    state = current_state()
    monkeypatch.delenv("URBANCOOL_RUNTIME_RECOVERY_AUTHORIZATION_SHA256", raising=False)
    with pytest.raises(RuntimeError, match="authorization contract failed"):
        runner.stage3_runtime_recovery_authorization(2160, state)

    monkeypatch.setenv(
        "URBANCOOL_RUNTIME_RECOVERY_AUTHORIZATION_SHA256",
        runner.EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION,
    )
    authorization = runner.stage3_runtime_recovery_authorization(10080, state)
    assert authorization["authorization_sha256"] == runner.EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION
    assert authorization["authorized_tranche"] == 3
    assert authorization["maximum_runtime_minutes"] == 10080
    assert authorization["runtime_safety_gate_disabled"] is False
    assert authorization["automatic_next_tranche_transition"] is False
    assert authorization["remaining_stage3_tasks_authorized"] == 0


def test_stage3_runtime_recovery_rejects_out_of_contract_envelope(monkeypatch):
    monkeypatch.setenv(
        "URBANCOOL_RUNTIME_RECOVERY_AUTHORIZATION_SHA256",
        runner.EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION,
    )
    with pytest.raises(RuntimeError, match="between 1 and 10080"):
        runner.stage3_runtime_recovery_authorization(10081, current_state())
    assert runner.stage3_runtime_recovery_authorization(720, current_state()) is None


def test_stage3_runtime_launcher_and_monitor_share_recovery_contract():
    launcher = (ROOT / "scripts/start_phase18_historical_full_runner.ps1").read_text(encoding="utf-8")
    monitor = (ROOT / "scripts/monitor_phase18_historical_full.ps1").read_text(encoding="utf-8")
    assert "[ValidateRange(1, 10080)]" in launcher
    assert "$MaxRuntimeMinutes = 10080" in launcher
    assert "historical_stage3_tranche3_runtime_session.json" in launcher
    assert runner.EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION in launcher
    assert "runtime_started_at_utc" in launcher
    assert "runtime_deadline_utc" in launcher
    assert "Runtime envelope: limit=" in monitor
    assert "elapsed=" in monitor and "remaining=" in monitor
    assert "ETA suppressed" in monitor
    assert runner.EXPECTED_STAGE3_TRANCHE2_RESOURCE_RECOVERY_AUTHORIZATION in launcher
    assert "FIRST_TRANCHE3_LAUNCH_PLUS_168_HOURS_NO_RESET_ON_RESUME" in launcher
    assert "effective_internal_total_budget_eecu_s -ne 22000.0" in launcher
    assert "incremental_stage3_tranche_budget_eecu_s -ne 6000.0" in launcher
    assert "per_attempt_planning_reserve_eecu_s -ne 15.0" in launcher
    assert "[Math]::Abs([double]$stage3Authorization.stage3_tranche_historical_cumulative_ceiling_eecu_s" in launcher
    assert "function Get-UrbanCoolFileSha256" in launcher
    assert "Get-FileHash" not in launcher
    assert "function ConvertTo-UrbanCoolUtc" in launcher
    assert "ConvertTo-UrbanCoolUtc $priorTranche3Session.deadline_utc" in launcher
    assert "first_started_at_utc" in launcher


def test_runtime_reconciliation_reserve_and_duplicate_attempts_are_consistent():
    state = current_state()
    tranche = set(runner.stage3_tranche1_authorization(state)["authorized_task_keys"])
    scoped = [task for task in state["tasks"] if task["task_key"] in tranche]
    remote_ids = [
        attempt.get("task_id")
        for task in scoped
        for attempt in task.get("attempt_history", [])
        if attempt.get("task_id")
    ]
    assert len(remote_ids) == len(set(remote_ids))
    active = sum(task.get("remote_state") in {"READY", "RUNNING"} for task in scoped)
    assert active <= 2
    snapshot = runner.stage3_tranche1_snapshot(state)
    assert snapshot["prospective_active_reserve_eecu_s"] == pytest.approx(active * 15.0)
    expected_qc = sum(task["status"] == "QC_COMPLETED" for task in scoped)
    expected_pending = sum(task["status"] == "PENDING" and task["attempts"] == 0 for task in scoped)
    assert snapshot["qc_completed_authorized_tasks"] == expected_qc
    assert snapshot["remaining_authorized_tasks"] == len(scoped) - expected_qc
    assert expected_pending <= len(scoped) - expected_qc


def test_resource_pause_state_is_stage_specific():
    assert runner.resource_pause_state(1, ["x"]) == "PAUSED_BOUNDED_STAGE1_RESOURCE_GATE"
    assert runner.resource_pause_state(2, ["x"]) == "PAUSED_STAGE2_RESOURCE_OR_QUOTA_GATE"
    assert runner.resource_pause_state(3, ["x"]) == "PAUSED_STAGE3_RESOURCE_GATE"
    assert runner.resource_pause_state(3, ["Stage 3 quota gate: stale"]) == "PAUSED_STAGE3_QUOTA_GATE"
    with pytest.raises(ValueError, match="Unsupported execution stage"):
        runner.resource_pause_state(4, ["x"])


def test_stage3_resource_gate_does_not_construct_stage1_or_stage2_gate(monkeypatch):
    state, _, candidate = stage3_state_with_one_pending_authorized_task()
    monkeypatch.setattr(runner, "stage3_quota_verification", lambda require_fresh=True: {"status": "TEST_PASS"})
    monkeypatch.setattr(runner, "controlled_storage_snapshot", lambda: {"stop_reasons": []})
    ok, reasons, details = runner.resource_gate(state, prospective=1, submission_task=candidate)
    assert ok, reasons
    assert details["bounded_stage1"] is None
    assert details["conditional_stage2"] is None
    assert details["canonical_stage3_tranche1"] is not None


def test_stage3_resource_gate_uses_exact_tranche_budget_and_reservation(monkeypatch):
    state, _, candidate = stage3_state_with_one_pending_authorized_task()
    monkeypatch.setattr(runner, "stage3_quota_verification", lambda require_fresh=True: {"status": "TEST_PASS"})
    monkeypatch.setattr(runner, "controlled_storage_snapshot", lambda: {"stop_reasons": []})
    ok, reasons, details = runner.resource_gate(state, prospective=1, submission_task=candidate)
    assert ok, reasons
    stage3 = details["canonical_stage3_tranche1"]
    assert stage3["incremental_budget_eecu_s"] == 6000
    assert stage3["historical_cumulative_ceiling_eecu_s"] == pytest.approx(6719.534594461322)
    assert stage3["effective_internal_total_budget_eecu_s"] == 22000
    expected_reserve = (stage3["active_authorized_tasks"] + 1) * 15
    assert stage3["prospective_active_reserve_eecu_s"] == pytest.approx(expected_reserve)
    assert stage3["headroom_after_reserve_eecu_s"] >= 0
    assert details["non_historical_evidence_eecu_s"] == pytest.approx(
        11.483930826187134 + 3.204472541809082 + 9.264743566513062
    )


def _completed_task_for_scheduler_test():
    state = current_state()
    return copy.deepcopy(next(task for task in state["tasks"] if task["status"] == "QC_COMPLETED"))


def _isolate_reconcile_all(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "initialize", lambda: None)
    monkeypatch.setattr(runner, "STAGE2_NONCOMMERCIAL_AUTHORIZATION", tmp_path / "missing-stage2-auth.json")
    monkeypatch.setattr(runner, "write_batch_validation", lambda state: None)
    monkeypatch.setattr(runner, "save", lambda state: None)


def test_reconcile_all_never_redownloads_or_revalidates_qc_completed_task(monkeypatch, tmp_path):
    task = _completed_task_for_scheduler_test()
    state = {"status": "TEST", "tasks": [task]}
    calls = Counter()
    original_eecu = task["batch_eecu_usage_seconds"]
    original_qc_time = task["qc_completed_at_utc"]
    _isolate_reconcile_all(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "reconcile_task", lambda *args, **kwargs: calls.update(["reconcile"]))
    monkeypatch.setattr(runner, "download_and_qc", lambda *args, **kwargs: calls.update(["download_qc"]))

    runner.reconcile_all(state, task_list=[])
    runner.reconcile_all(state, task_list=[])

    assert calls == Counter()
    assert task["status"] == "QC_COMPLETED"
    assert task["batch_eecu_usage_seconds"] == original_eecu
    assert task["qc_completed_at_utc"] == original_qc_time


def test_reconcile_all_processes_new_remote_completion_exactly_once(monkeypatch, tmp_path):
    task = _completed_task_for_scheduler_test()
    task.update(status="RUNNING", remote_state="RUNNING")
    state = {"status": "TEST", "tasks": [task]}
    calls = Counter()
    _isolate_reconcile_all(monkeypatch, tmp_path)

    def complete(_state, candidate, _task_list):
        calls.update(["reconcile"])
        candidate.update(status="REMOTE_COMPLETED", remote_state="COMPLETED")

    def qc(_state, candidate):
        calls.update(["download_qc"])
        candidate["status"] = "QC_COMPLETED"

    monkeypatch.setattr(runner, "reconcile_task", complete)
    monkeypatch.setattr(runner, "download_and_qc", qc)
    runner.reconcile_all(state, task_list=[])
    runner.reconcile_all(state, task_list=[])

    assert calls == Counter({"reconcile": 1, "download_qc": 1})
    assert task["status"] == "QC_COMPLETED"


def test_reconcile_all_fails_closed_on_incomplete_terminal_evidence(monkeypatch, tmp_path):
    task = _completed_task_for_scheduler_test()
    task["download_sha256"] = None
    state = {"status": "TEST", "tasks": [task]}
    calls = Counter()
    _isolate_reconcile_all(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "reconcile_task", lambda *args, **kwargs: calls.update(["reconcile"]))
    monkeypatch.setattr(runner, "download_and_qc", lambda *args, **kwargs: calls.update(["download_qc"]))

    runner.reconcile_all(state, task_list=[])

    assert task["status"] == "FAILED_BLOCKED"
    assert "terminal checksum evidence is invalid" in task["error"]
    assert calls == Counter()


def test_explicit_terminal_revalidation_detects_checksum_mismatch(monkeypatch, tmp_path):
    artifact = tmp_path / "artifact.csv"
    artifact.write_text("cell_id\nA\n", encoding="utf-8")
    task = {
        "task_key": "TEST_TERMINAL",
        "status": "QC_COMPLETED",
        "remote_state": "COMPLETED",
        "attempts": 1,
        "task_id": "REMOTE-1",
        "attempt_history": [{"task_id": "REMOTE-1"}],
        "batch_eecu_usage_seconds": 1.0,
        "qc_completed_at_utc": "2026-12-03T00:00:00+00:00",
        "row_count": 1,
        "cell_count_contract": 1,
        "download_path": "artifact.csv",
        "download_bytes": artifact.stat().st_size,
        "download_sha256": "0" * 64,
    }
    monkeypatch.setattr(runner, "ROOT", tmp_path)

    failures = runner.terminal_qc_evidence_failures(task, verify_checksum=True)

    assert failures == ["TEST_TERMINAL: terminal artifact checksum mismatch"]


def test_stage3_runtime_quota_refresh_preserves_unknown_monitoring():
    refresh_path = OUT / "historical_stage3_noncommercial_runtime_quota_refresh.json"
    if not refresh_path.exists():
        pytest.skip("runtime quota refresh is generated during recovery preflight")
    refresh = json.loads(refresh_path.read_text(encoding="utf-8"))
    assert refresh["status"] == "PASS_STAGE3_NONCOMMERCIAL_RUNTIME_REFRESH"
    assert refresh["cloud_monitoring_query_performed"] is False
    assert refresh["strict_current_month_usage_eecu_s"] is None
    assert refresh["strict_remaining_monthly_quota_eecu_s"] is None
    assert refresh["stage3_authorization_sha256"] == runner.EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION
    assert refresh["base_quota_evidence_sha256"] == runner.EXPECTED_STAGE3_QUOTA_BASE_EVIDENCE
    assert refresh["quota_or_restricted_mode_failure_count"] == 0
    evidence = runner.stage3_quota_verification(require_fresh=True)
    assert evidence["runner_authorization_mode"] == "AUTHORIZED_NONCOMMERCIAL_MONITORING_UNAVAILABLE"
    assert evidence["runtime_refresh_checks"]["fresh"] is True
    assert all(evidence["runtime_refresh_checks"].values())


def test_stage3_resource_gate_recovery_overlay_is_exact(monkeypatch):
    state = current_state()
    # The consumed tranche-1 recovery overlay cannot authorize tranche 2.
    with pytest.raises(RuntimeError, match="authorization contract failed"):
        runner.stage3_resource_gate_recovery_authorization(state)
