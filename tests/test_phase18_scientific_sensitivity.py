from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.analyze_phase18_terrain_sensitivity import (
    OUT,
    annual_persistence_vectorized,
    classify_monthly,
)


ROOT = Path(__file__).resolve().parents[1]


def test_missing_month_is_not_non_hotspot_denominator() -> None:
    monthly = pd.DataFrame({
        "cell_id": ["a"] * 12,
        "year": [2025] * 12,
        "month": list(range(1, 13)),
        "relative_hotspot": pd.Series([True] * 4 + [False] * 4 + [pd.NA] * 4, dtype="boolean"),
    })
    result = annual_persistence_vectorized(monthly).iloc[0]
    assert result.eligible_months == 8
    assert result.hotspot_months == 4
    assert result.hotspot_frequency == 0.5
    assert result.annual_status == "PERSISTENT_HOTSPOT"


def test_insufficient_season_support_remains_not_estimable() -> None:
    monthly = pd.DataFrame({
        "cell_id": ["a"] * 12,
        "year": [2025] * 12,
        "month": list(range(1, 13)),
        "relative_hotspot": pd.Series([True] * 5 + [pd.NA] * 7, dtype="boolean"),
    })
    assert annual_persistence_vectorized(monthly).iloc[0].annual_status == "NOT_ESTIMABLE"


def test_fixed_and_recomputed_threshold_branches_are_distinct() -> None:
    frame = pd.DataFrame({
        "cell_id": ["a", "b", "c", "d"], "year": [2025] * 4, "month": [1] * 4,
        "accepted_observed_lst_c": [10.0, 20.0, 30.0, 40.0],
    })
    eligible = pd.Series([True, True, True, False])
    fixed, fixed_threshold = classify_monthly(frame, eligible, {1: 37.0})
    recomputed, recomputed_threshold = classify_monthly(frame, eligible, None)
    assert fixed_threshold[1] == 37.0
    assert recomputed_threshold[1] != 37.0
    assert int(fixed.relative_hotspot.fillna(False).sum()) == 0
    assert int(recomputed.relative_hotspot.fillna(False).sum()) == 1


def test_support_protocol_uses_valid_fraction_not_raster_ratio() -> None:
    protocol = json.loads((OUT / "annual_support_sensitivity_protocol.json").read_text(encoding="utf-8"))
    assert protocol["support_field"] == "valid_fraction_analysis_geometry"
    assert protocol["prohibited_support_field"] == "raster_support_fraction_analysis_geometry"
    assert protocol["no_clipping_to_unit_interval"] is True


def test_s0_reproduces_canonical_hotspots() -> None:
    frame = pd.read_csv(OUT / "annual_support_sensitivity_results.csv")
    s0 = frame[(frame.record_type == "OVERALL") & (frame.scenario == "S0")]
    assert len(s0) == 2
    assert set(s0.persistent_hotspot_cells.astype(int)) == {1138}
    assert set(s0.hotspots_lost.astype(int)) == {0}
    assert set(s0.newly_classified_hotspots.astype(int)) == {0}
    assert set(s0.jaccard_vs_canonical) == {1.0}


def test_hotspot_stability_has_complete_cell_scenario_branch_grain() -> None:
    frame = pd.read_csv(OUT / "annual_hotspot_stability.csv")
    assert len(frame) == 27_962 * 4 * 2
    assert not frame[["cell_id", "scenario", "threshold_branch"]].duplicated().any()


def test_terrain_manifest_and_decision_are_locked() -> None:
    decision = json.loads((OUT / "terrain_acquisition_decision.json").read_text(encoding="utf-8"))
    audit = decision["manifest_validation"]
    assert audit["manifest_rows"] == 54
    assert audit["missing_cells"] == 26_585
    assert audit["existing_reusable_cells"] == 1_377
    assert audit["duplicate_cells"] == 0
    assert audit["expected_final_static_coverage"] == 27_962
    assert decision["acquisition_opened"] is False
    assert decision["canary_submitted"] is False


def test_model_b0_is_not_executed_or_strict_asof() -> None:
    protocol = json.loads((OUT / "model_b0_execution_protocol.json").read_text(encoding="utf-8"))
    authorization = json.loads((OUT / "model_b0_authorization_proposal.json").read_text(encoding="utf-8"))
    assert protocol["training_or_evaluation_executed"] is False
    assert protocol["verified_B1_pairs"] == 0
    assert protocol["verified_B2_pairs"] == 0
    assert authorization["status"] == "PROPOSED_NOT_AUTHORIZED"

