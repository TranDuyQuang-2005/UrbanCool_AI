import ast
import json

import pandas as pd

from scripts import run_phase18_stage3_lineage_pilot as pilot


def test_authorization_is_two_conditional_exports_and_stage3_stays_locked():
    contract = pilot.authorization_contract()
    assert all(contract["checks"].values())
    auth = contract["authorization"]
    assert auth["new_incremental_budget_eecu_s"] == 20
    assert auth["maximum_attempts_per_physical_export"] == 1
    assert auth["automatic_export_retry"] is False
    assert auth["export_2_requires_export_1_all_hard_gates_pass"] is True
    assert auth["stage3_production_authorized"] is False


def test_graph_builds_each_logical_collection_separately_and_preserves_identity():
    refs = {
        key: {"task_key": key, "cell_ids": [f"{key}-{i}" for i in range(500)], "year": 2022, "month": 1}
        for key in pilot.MAPPING[0][1]
    }
    calls = []
    def builder(task):
        calls.append(task["task_key"])
        return {"task_key": task["task_key"]}
    task = {"logical_task_ids": pilot.MAPPING[0][1]}
    pieces = pilot.logical_collections(task, refs, builder=builder)
    assert calls == pilot.MAPPING[0][1]
    assert [x["task_key"] for x in pieces] == pilot.MAPPING[0][1]


def test_corrected_graph_has_no_union_grid_or_source_filter_and_flattens_last():
    source = pilot.inspect.getsource(pilot.group_collection)
    assert "ee_grids" not in source
    assert "filterBounds" not in source
    assert "logical_collections" in source
    assert ".flatten()" in source
    assert "for item in logical for cell" in pilot.FAILED_GROUP_SOURCE
    assert "landsat_collection(polygons" in pilot.FAILED_GROUP_SOURCE


def test_distinct_and_overlapping_lineage_is_compared_exactly():
    base = pd.DataFrame({
        "system:index": ["a"], "cell_id": ["x"], "year": [2022], "month": [1], "task_key": ["T"],
        "scene_ids": ["S1|S2"], "product_ids": ["P1|P2"], "scene_count_l2sp": [2],
        "diagnostic_scene_ids": ["S1|S2"], "diagnostic_product_ids": ["P1|P2"], "diagnostic_scene_count": [2],
    })
    same = base.copy(); same["system:index"] = ["new"]
    result, _ = pilot.base.compare_frames(base, same, "T")
    assert result["status"] == "PASS"
    changed = same.copy(); changed["scene_ids"] = ["S1|S2|S3"]
    result, _ = pilot.base.compare_frames(base, changed, "T")
    assert result["status"] == "FAIL"
    assert any("scene_ids" in failure for failure in result["failures"])


def test_empty_all_null_and_zero_support_semantics_are_hard_gates():
    columns = ["system:index", "cell_id", "year", "month", "task_key", "research_c0_lst_c", "research_c0_valid_area_m2"]
    empty = pd.DataFrame(columns=columns)
    result, _ = pilot.base.compare_frames(empty, empty.copy(), "T")
    assert result["status"] == "PASS"
    base = pd.DataFrame({
        "system:index": ["a"], "cell_id": ["x"], "year": [2022], "month": [1], "task_key": ["T"],
        "research_c0_lst_c": [None], "research_c0_valid_area_m2": [0.0],
    })
    candidate = base.copy(); candidate["system:index"] = ["b"]
    result, _ = pilot.base.compare_frames(base, candidate, "T")
    assert result["status"] == "PASS"
    candidate.loc[0, "research_c0_lst_c"] = 30.0
    result, _ = pilot.base.compare_frames(base, candidate, "T")
    assert result["status"] == "FAIL"


def test_resource_accounting_preserves_failed_pilot_and_reserves_headroom():
    state = {"tasks": [
        {"status": "QC_COMPLETED", "attempts": 1, "remote_state": "COMPLETED", "batch_eecu_usage_seconds": 9.0, "equivalence_status": "PASS"},
        {"status": "PENDING", "attempts": 0, "remote_state": None, "batch_eecu_usage_seconds": None},
    ]}
    usage = pilot.usage_summary(state)
    assert usage["failed_pilot_preserved_eecu_s"] == pilot.FAILED_PILOT_EECU
    assert usage["combined_pilot_eecu_s"] == pilot.FAILED_PILOT_EECU + 9
    ok, reasons = pilot.resource_gate(state, prospective=1)
    assert ok, reasons
    state["tasks"][0]["batch_eecu_usage_seconds"] = 10.01
    ok, reasons = pilot.resource_gate(state)
    assert not ok


def test_output_namespace_is_isolated_and_old_operation_is_not_retried():
    assert pilot.PILOT_DIR != pilot.FAILED_DIR
    assert "lineage" in pilot.ASSET_FOLDER
    auth = json.loads(pilot.AUTHORIZATION.read_text(encoding="utf-8"))
    assert auth["old_operation_id"] == "OF2G7WVAG4GEAYQ2PWEHHELV"
    assert auth["old_operation_retry_authorized"] is False
    source = pilot.Path(pilot.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    starts = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "start"]
    # start() remains only in the imported canonical submit primitive.
    assert starts == []


def test_second_export_is_fail_closed_in_source():
    source = pilot.Path(pilot.__file__).read_text(encoding="utf-8")
    assert "Export 2 is unauthorized because Export 1 did not pass every hard gate" in source
    assert "stage3_production_gate\": \"LOCKED" in source
