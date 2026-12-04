import ast
import json
from pathlib import Path

import pandas as pd

from scripts import run_phase18_stage3_acceleration_pilot as pilot


ROOT = Path(__file__).resolve().parents[1]


def test_authorization_is_exactly_three_exports_and_keeps_stage3_locked():
    authorization = json.loads(pilot.AUTHORIZATION.read_text(encoding="utf-8"))
    assert authorization["authorized_physical_export_count"] == 3
    assert authorization["authorized_logical_task_count"] == 9
    assert authorization["pilot_budget_eecu_s"] == 30
    assert authorization["maximum_attempts_per_physical_export"] == 1
    assert authorization["automatic_export_retry"] is False
    assert authorization["stage3_production_authorized"] is False
    assert authorization["stage3_production_gate"] == "LOCKED"


def test_mapping_is_three_compatible_same_month_groups():
    references = pilot.reference_tasks()
    assert len(pilot.EXACT_MAPPING) == 3
    assert len({key for _, keys in pilot.EXACT_MAPPING for key in keys}) == 9
    for _, keys in pilot.EXACT_MAPPING:
        assert len(keys) == 3
        assert len({(references[key]["year"], references[key]["month"]) for key in keys}) == 1
        cells = [str(cell) for key in keys for cell in references[key]["cell_ids"]]
        assert len(cells) == len(set(cells)) == 1500


def test_runner_has_no_export_retry_and_maximum_three_submission_loop():
    source = pilot.Path(pilot.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    starts = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "start"]
    assert len(starts) == 1
    assert "for task in state[\"tasks\"]" in source
    assert "maximum_attempts_per_export" in source
    assert "stage3_production_gate" in source
    assert "LOCKED" in source


def test_resource_gate_reserves_ten_eecu_per_active_or_prospective_export():
    state = {"tasks": [
        {"remote_state": "COMPLETED", "batch_eecu_usage_seconds": 9.0, "attempts": 1, "status": "QC_COMPLETED"},
        {"remote_state": "RUNNING", "batch_eecu_usage_seconds": None, "attempts": 1, "status": "RUNNING"},
        {"remote_state": None, "batch_eecu_usage_seconds": None, "attempts": 0, "status": "PENDING"},
    ]}
    ok, reasons = pilot.resource_gate(state, prospective=1)
    assert ok
    state["tasks"][0]["batch_eecu_usage_seconds"] = 10.01
    ok, reasons = pilot.resource_gate(state)
    assert not ok
    assert any("exceeds 10" in reason for reason in reasons)


def test_frame_comparison_checks_keys_nulls_exact_values_and_numeric_tolerance():
    base = pd.DataFrame({
        "system:index": ["a", "b"], "cell_id": ["x", "y"], "year": [2022, 2022], "month": [1, 1],
        "task_key": ["T", "T"], "value": [1.0, None], "label": ["same", "same"], ".geo": ["g1", "g2"],
    })
    candidate = base.copy()
    candidate["system:index"] = ["new-a", "new-b"]
    candidate.loc[0, "value"] += 5e-7
    result, rows = pilot.compare_frames(base, candidate, "T")
    assert result["status"] == "PASS"
    candidate.loc[0, "value"] += 2e-6
    result, rows = pilot.compare_frames(base, candidate, "T")
    assert result["status"] == "FAIL"
    assert any("numeric tolerance exceeded" in failure for failure in result["failures"])
    candidate = base.copy()
    candidate.loc[1, "value"] = 0.0
    result, rows = pilot.compare_frames(base, candidate, "T")
    assert result["status"] == "FAIL"
    assert any("null-mask mismatch" in failure for failure in result["failures"])


def test_frame_comparison_treats_boolean_columns_as_exact_not_numeric():
    base = pd.DataFrame({
        "system:index": ["a", "b"], "cell_id": ["x", "y"], "year": [2022, 2022], "month": [1, 1],
        "task_key": ["T", "T"], "is_boundary_cell": [True, False],
    })
    candidate = base.copy()
    candidate["system:index"] = ["new-a", "new-b"]
    result, rows = pilot.compare_frames(base, candidate, "T")
    assert result["status"] == "PASS"
    candidate.loc[1, "is_boundary_cell"] = True
    result, rows = pilot.compare_frames(base, candidate, "T")
    assert result["status"] == "FAIL"
    assert any("exact value mismatch: is_boundary_cell" in failure for failure in result["failures"])


def test_pilot_namespace_does_not_modify_historical_execution_paths():
    assert pilot.PILOT_DIR != pilot.OUT
    assert "historical_stage3_acceleration_pilot" in str(pilot.PILOT_DIR)
    assert pilot.STATE != pilot.HISTORICAL_STATE
    assert pilot.ASSET_FOLDER.endswith("phase18_stage3_acceleration_pilot_20261201")


def test_reconcile_fail_closed_status_is_explicit_in_source():
    source = pilot.Path(pilot.__file__).read_text(encoding="utf-8")
    assert "PILOT_STOPPED_SCIENTIFIC_EQUIVALENCE_FAIL" in source
    assert "no further export is authorized" in source
