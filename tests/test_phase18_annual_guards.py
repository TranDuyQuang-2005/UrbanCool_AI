from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import analyze_phase18_annual as analysis
import prepare_phase18_annual_model_a as model_prep
import run_phase18_annual as runner
import run_phase18_annual_model_a as model


def test_frozen_annual_manifest_exact_scope():
    manifest = runner.frozen_manifest()
    assert len(manifest["tasks"]) == 520
    assert {task["month"] for task in manifest["tasks"]} == {1, 3, 4, 5, 6, 7, 8, 10, 11, 12}
    assert sum(task["cell_count_contract"] for task in manifest["tasks"]) == 259620


def test_annual_qc_accepts_raster_boundary_semantics():
    task = {"cell_count_contract": 1, "cell_ids": ["1_2"], "month": 3}
    frame = pd.DataFrame({
        "cell_id": ["1_2"], "year": [2025], "month": [3], "qa_profile": ["qa_5"],
        "aggregation": [runner.EXPECTED_AGGREGATION], "analysis_geometry_area_m2": [100.0],
        "analysis_geometry_hash": ["ABC"], "rasterized_support_area_m2": [180.0],
        "valid_pixel_area_m2": [150.0],
    })
    assert runner.qc_frame(task, frame) == (True, "PASS")


def test_annual_qc_rejects_invalid_qa_and_raster_area():
    task = {"cell_count_contract": 1, "cell_ids": ["1_2"], "month": 3}
    frame = pd.DataFrame({
        "cell_id": ["1_2"], "year": [2025], "month": [3], "qa_profile": ["qa_3"],
        "aggregation": [runner.EXPECTED_AGGREGATION], "analysis_geometry_area_m2": [100.0],
        "analysis_geometry_hash": ["ABC"], "rasterized_support_area_m2": [100.0],
        "valid_pixel_area_m2": [150.0],
    })
    passed, reason = runner.qc_frame(task, frame)
    assert not passed and "qa_5" in reason
    frame["qa_profile"] = "qa_5"
    passed, reason = runner.qc_frame(task, frame)
    assert not passed and "raster" in reason


def test_resource_gate_stops_attempt_over_ten_eecu():
    registry = {"tasks": [{
        "status": "QC_COMPLETED", "download_bytes": 1,
        "attempt_history": [{
            "stage": "CANARY", "remote_state": "COMPLETED", "description": "x",
            "batch_eecu_usage_seconds": 10.01,
        }],
    }]}
    allowed, reason = runner.gate(registry, "CANARY")
    assert not allowed and "> 10.000" in reason


def test_missing_components_four_neighbour():
    frame = pd.DataFrame({
        "cell_id": ["0_0", "1_0", "5_5", "9_9"],
        "month": [1, 1, 1, 2],
        "accepted_qa5": [False, False, False, True],
    })
    components = analysis.component_rows(frame)
    january = components[components.month == 1]
    assert sorted(january.missing_cell_count.tolist(), reverse=True) == [2, 1]


def test_cutoff_temporal_prediction_ignores_future_observation():
    mask = pd.DataFrame({
        "scenario": ["S"], "cell_id": ["1_1"], "month": [3], "actual_c": [30.0],
    })
    annual = pd.DataFrame({
        "cell_id": ["1_1", "1_1", "1_1"], "month": [1, 3, 5],
        "accepted_qa5": [True, True, True], "accepted_observed_lst_c": [10.0, 30.0, 50.0],
    })
    first = model.add_temporal_predictions(mask, annual)
    annual.loc[annual.month == 5, "accepted_observed_lst_c"] = 5000.0
    second = model.add_temporal_predictions(mask, annual)
    assert first.a3_cutoff_last_c.iloc[0] == second.a3_cutoff_last_c.iloc[0] == 10.0
    assert first.a3_retrospective_c.iloc[0] != second.a3_retrospective_c.iloc[0]


def test_metrics_preserve_bias_direction():
    result = model.metrics(np.array([1.0, 2.0]), np.array([2.0, 3.0]))
    assert result["mae"] == 1.0
    assert result["bias"] == 1.0


def test_february_stress_target_can_be_forced_to_evaluation():
    frame = pd.DataFrame({
        "cell_id": ["1_1"], "year": [2025], "month": [2],
        "spatial_block_id": ["B1"],
    })
    row = model_prep.records(frame, "FEBRUARY_HIGH_COVERAGE", "test", "EVALUATION")[0]
    assert row["temporal_role"] == "EVALUATION"


def test_a2_metrics_include_identical_common_support():
    rows = []
    for method, values in (("IDW", [10.0, 20.0]), ("OTHER", [11.0, np.nan])):
        for index, value in enumerate(values):
            rows.append({
                "branch": "A2", "method": method, "temporal_role": "EVALUATION",
                "scenario": "S", "cell_id": f"{index}_0", "year": 2025,
                "month": 10, "spatial_block_id": "B", "actual_c": 10.0 + index * 10,
                "prediction_c": value,
            })
    metrics = model.aggregate_metrics(pd.DataFrame(rows))
    common = metrics[
        metrics.support_basis.eq("COMMON_WITHIN_A2_SCENARIO_ROLE")
        & metrics.scenario.eq("S")
    ]
    assert set(common.method) == {"IDW", "OTHER"}
    assert common.n.eq(1).all()


def test_local_support_std_propagates_nan_only_for_zero_support():
    distances = np.array([[500.0, 1000.0], [4000.0, 5000.0], [2000.0, 4000.0]])
    values = np.array([[10.0, 14.0], [20.0, 22.0], [30.0, 100.0]])
    result = model.local_support_std(distances, values)
    assert result[0] == 2.0
    assert np.isnan(result[1])
    assert result[2] == 0.0


def test_adaptive_predictions_and_intervals_preserve_abstention_contract():
    path = SCRIPTS.parent / "reports" / "phase18_annual" / "model_a_research_predictions.parquet"
    if not path.exists():
        return
    frame = pd.read_parquet(
        path,
        columns=["branch", "method", "prediction_c", "uncertainty_q90_c", "adaptive_status"],
    )
    adaptive = frame[frame.branch.eq("A4_ADAPTIVE")]
    predicted = adaptive[adaptive.adaptive_status.eq("PREDICTED")]
    abstained = adaptive[adaptive.adaptive_status.eq("ABSTAIN")]
    summary_path = SCRIPTS.parent / "reports" / "phase18_annual" / "model_a_research_summary.json"
    if summary_path.exists():
        import json
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if "adaptive_eligible_masked_rows" in summary:
            assert len(adaptive) == summary["adaptive_eligible_masked_rows"]
            assert len(predicted) == summary["adaptive_predicted_rows"]
    assert np.isfinite(predicted.prediction_c).all()
    assert np.isfinite(predicted.uncertainty_q90_c).all()
    assert predicted.uncertainty_q90_c.le(5.0).all()
    assert abstained.prediction_c.isna().all()
    assert abstained.uncertainty_q90_c.isna().all()
