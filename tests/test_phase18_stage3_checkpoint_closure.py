from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "reports" / "phase18_annual" / "historical_stage3_live_audit"
PARALLEL = ROOT / "reports" / "phase18_parallel_development"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def test_exact_checkpoint10_is_frozen_and_separate_from_live_snapshot() -> None:
    payload = load_json(LIVE / "stage3_checkpoint10_runtime_metrics.json")
    checkpoint = payload["checkpoint10"]
    assert checkpoint["qc_completed"] == 10
    assert len(checkpoint["logical_task_ids"]) == 10
    assert checkpoint["year_month_counts"] == {"2022-01": 10}
    assert payload["interpretation"]["stage3_faster_claim_supported"] is False
    assert payload["current_snapshot"]["qc_completed"] >= 10


def test_checkpoint_productive_time_excludes_ready_and_submitted() -> None:
    checkpoint = load_json(LIVE / "stage3_checkpoint10_runtime_metrics.json")["checkpoint10"]
    profile = checkpoint["concurrency_profile"]
    assert checkpoint["actual_running_concurrency_max"] <= 2
    assert 0 <= checkpoint["productive_concurrency_utilization"] <= 1
    assert abs(
        profile["active_execution_union_s"] + profile["wall_downtime_s"]
        - profile["wall_window_seconds"]
    ) < 1e-5
    assert profile["summed_running_slot_seconds"] <= profile["authorized_slot_seconds"] + 1e-5


def test_checkpoint_has_required_measured_distributions() -> None:
    checkpoint = load_json(LIVE / "stage3_checkpoint10_runtime_metrics.json")["checkpoint10"]
    for field in ("eecu_s", "remote_runtime_s", "ready_queue_s", "scheduler_refill_latency_s"):
        assert checkpoint[field]["n"] > 0
        for statistic in ("mean", "median", "p90", "maximum"):
            assert checkpoint[field][statistic] is not None
    assert checkpoint["download_s"]["n"] == 10
    assert checkpoint["local_qc_s"]["n"] == 10


def test_checkpoint24_is_durable_and_windows_balance() -> None:
    payload = load_json(LIVE / "stage3_checkpoint24_runtime_metrics.json")
    checkpoint10 = payload["checkpoint10"]
    checkpoint24 = payload["checkpoint24"]
    current = payload["current_snapshot"]
    assert checkpoint10["qc_completed"] == 10
    assert checkpoint24["qc_completed"] == 24
    assert len(checkpoint24["logical_task_ids"]) == 24
    assert checkpoint24["year_month_counts"] == {"2022-01": 24}
    assert current["qc_completed"] >= 24
    for window in payload["windows"].values():
        assert abs(
            window["active_execution_time_s"] + window["downtime_s"]
            - window["wall_clock_elapsed_s"]
        ) < 1e-5
        assert window["actual_running_concurrency_max"] <= 2
        assert 0 <= window["productive_concurrency_utilization"] <= 1


def test_live_scientific_qc_covers_every_completed_product() -> None:
    qc = load_json(LIVE / "stage3_scientific_qc_summary.json")
    throughput = load_json(LIVE / "stage3_throughput_summary.json")
    assert qc["status"] == "PASS"
    assert qc["completed_tasks_checked"] == throughput["qc_completed"]
    assert qc["expected_completed_tasks"] == throughput["qc_completed"]
    assert qc["actual_rows"] == qc["expected_rows"]
    assert qc["unique_cell_month_keys"] == qc["actual_rows"]
    assert not any(qc["issues"].values())


def test_forecast_is_conditional_and_current_tranche_only() -> None:
    with (LIVE / "stage3_updated_completion_forecast.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["scenario"] for row in rows if row["row_type"] == "SCENARIO"} == {
        "OPTIMISTIC", "EXPECTED", "CONSERVATIVE"
    }
    assert all(row["authorization_scope"] == "ONLY_CURRENT_100_TASK_TRANCHE_AUTHORIZED" for row in rows)
    assert all(row["conditional_forecast_not_authorization"] == "True" for row in rows)


def test_hotspot_transition_summary_is_cell_level_complete() -> None:
    with (PARALLEL / "annual_hotspot_transition_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    s1_fixed = next(row for row in rows if row["scenario"] == "S1" and row["threshold_branch"] == "A_FIXED_CANONICAL_THRESHOLDS")
    assert int(s1_fixed["canonical_hotspot_retained"]) == 814
    assert int(s1_fixed["canonical_hotspot_becomes_not_estimable"]) == 312
    assert int(s1_fixed["canonical_hotspot_remains_estimable_but_no_longer_hotspot"]) == 12
    assert int(s1_fixed["newly_classified_hotspot"]) == 55
    assert int(s1_fixed["common_estimable_population"]) == 12_937


def test_parallel_closure_does_not_open_execution_gates() -> None:
    status = load_json(PARALLEL / "parallel_workstream_status.json")
    assert status["closure_status"] == "PARALLEL_DEVELOPMENT_LOCAL_ONLY_CLOSED"
    assert status["further_workstreams_opened"] is False
    assert status["gates_g1_g10_opened"] is False
    assert status["earth_engine_submissions_by_workstream"] == 0


def test_decision_package_is_preparation_only() -> None:
    package = load_json(PARALLEL / "post_tranche_decision_package.json")
    assert package["status"] == "PREPARED_NOT_EXECUTED"
    assert package["current_authorization"]["later_tranches_unlocked"] is False
    canary = package["decisions"]["B_DEM_SLOPE_SINGLE_CANARY"]
    assert canary["status"] == "REQUIRES_SEPARATE_AUTHORIZATION"
    assert canary["proposed_resource_reservation_eecu_s"] == 10.0
    assert canary["reservation_semantics"] == "PLANNING_CAP_NOT_A_MEASURED_COST_OR_ESTIMATE"
    assert canary["maximum_attempts"] == 1
    assert canary["retry"] is False
