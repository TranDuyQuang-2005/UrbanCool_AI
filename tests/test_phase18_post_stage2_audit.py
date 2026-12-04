import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_phase18_post_stage2.py"
REPORTS = ROOT / "reports" / "phase18_annual"


def test_post_stage2_audit_has_no_earth_engine_mutation_path():
    source = SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("Export.table", ".start()", "deleteAsset", "run-stage3", "submit_one("):
        assert forbidden not in source
    assert "getTaskStatus" in source
    assert "getTaskList" in source


def test_post_stage2_audit_does_not_write_execution_state_registry_or_budget():
    source = SCRIPT.read_text(encoding="utf-8")
    assert "atomic_text(STATE" not in source
    assert "atomic_text(REGISTRY" not in source
    assert "atomic_text(USAGE" not in source
    assert '"stage3_submission_authorized": False' in source
    assert '"optimization_pilot_authorized": False' in source


def test_acceleration_pilot_is_plan_only_and_reversible():
    pilot = json.loads((REPORTS / "historical_stage3_acceleration_pilot_plan_20261201.json").read_text(encoding="utf-8"))
    assert pilot["status"] == "PROPOSED_NOT_AUTHORIZED_NOT_SUBMITTED"
    assert pilot["physical_exports"] == 3
    assert pilot["reference_logical_tasks"] == 9
    assert pilot["attempts_per_export"] == 1
    assert pilot["automatic_retry"] is False
    assert pilot["speedup_claim"].startswith("NOT_YET_MEASURED")


def test_post_stage2_report_accounts_for_all_evidence_and_keeps_canary_separate():
    report = json.loads((REPORTS / "historical_post_stage2_audit_20261201.json").read_text(encoding="utf-8"))
    assert report["completion"]["stage1_qc"] == 36
    assert report["completion"]["stage2_qc"] == 72
    assert report["completion"]["canary_qc"] == 12
    assert report["scientific_qc"]["rows"] == 60000
    assert report["scientific_qc"]["duplicate_cell_month_keys"] == 0
    assert report["resource_accounting"]["canary_accounted_separately"] is True
    assert report["restrictions_observed"]["earth_engine_mutation"] is False
