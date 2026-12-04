import json
from pathlib import Path

import pandas as pd

from scripts import package_phase18_representative_qa_pilot as packager


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
POLICIES = {
    "C0_QA5_BASELINE",
    "C1_OFFICIAL_VALIDITY",
    "C2_QA_POSITIVE_SENSITIVITY",
    "C3_EMISSIVITY_QUALITY_SENSITIVITY",
    "C4_COMBINED_RETRIEVAL_QUALITY",
}


def test_single_attempt_completed_inside_authorized_resource():
    state = json.loads((OUT / "representative_qa_pilot_execution_state.json").read_text(encoding="utf-8"))
    usage = json.loads((OUT / "representative_qa_pilot_resource_usage.json").read_text(encoding="utf-8"))
    assert state["status"] == "QC_COMPLETED"
    assert state["attempts"] == 1
    assert usage["attempts_submitted"] == usage["terminal_attempts"] == 1
    assert 0 < usage["accounted_eecu_s"] <= 25


def test_policy_aggregate_identity_is_complete_and_unique():
    frame = pd.read_csv(OUT / "representative_qa_pilot_policy_aggregates.csv")
    assert len(frame) == 30 * 5
    assert set(frame.policy_id) == POLICIES
    assert not frame.duplicated(["cell_id", "year", "month", "policy_id"]).any()


def test_c0_remote_aggregate_exactly_reproduces_matching_production():
    frame = pd.read_csv(OUT / "representative_qa_pilot_policy_aggregates.csv")
    c0 = frame[(frame.policy_id == "C0_QA5_BASELINE") & frame.accepted_qa5]
    assert ((c0.remote_weighted_lst_c - c0.accepted_observed_lst_c).abs() < 1e-9).all()


def test_candidate_support_never_exceeds_c0():
    frame = pd.read_csv(OUT / "representative_qa_pilot_policy_aggregates.csv")
    candidates = frame[frame.policy_id != "C0_QA5_BASELINE"]
    assert (candidates.native_area_retention_vs_c0.dropna() <= 1 + 1e-9).all()


def test_validator_passes_but_preserves_external_source_blocker():
    validation = json.loads((OUT / "independent_representative_qa_pilot_validation.json").read_text(encoding="utf-8"))
    assert validation["status"] == "PASS"
    assert all(validation["checks"].values())
    assert validation["production_qa_approval_blocked"] is True
    assert validation["direct_usgs_crosscheck_status"] == "DEFERRED_PUBLIC_COG_AUTHENTICATION_REQUIRED"


def test_scene_subset_diagnostic_is_not_claimed_as_full_month():
    frame = pd.read_csv(OUT / "representative_qa_pilot_anomaly_decisions.csv")
    subset = frame[(frame.cell_id.astype(str) == "1305_2534") & (frame.year == 2022) & (frame.month == 10)]
    assert len(subset) == 5
    assert set(subset.scene_comparability) == {"SCENE_SUBSET_DIAGNOSTIC_ONLY"}


def test_package_allowlist_excludes_master_uncompressed_raw_and_blind_2026():
    names = {str(path.relative_to(ROOT)).replace("\\", "/") for path in packager.MEMBERS}
    assert "data/full_city/master/grid_month_features.parquet" not in names
    assert "reports/phase18_annual/representative_qa_pilot_raw/P18_FINAL_QA_REPRESENTATIVE_SINGLE_EXPORT.csv" not in names
    assert not any("blind" in name.lower() or "2026" in name for name in names)


def test_package_gate_inputs_exist_and_are_unique():
    assert len(packager.MEMBERS) == len(set(packager.MEMBERS))
    assert all(path.is_file() for path in packager.MEMBERS)
