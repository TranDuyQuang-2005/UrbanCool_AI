from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_parallel_development"


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def test_frozen_manifest_accounting_is_explicit() -> None:
    plan = pd.read_csv(OUT / "feature_recovery_manifest_plan.csv")
    assert len(plan) == 5488
    assert plan.groupby("source").size().to_dict() == {
        "COPERNICUS_DEM_GLO30_2024_1": 56,
        "COPERNICUS_S1_GRD": 2688,
        "COPERNICUS_S2_SR_HARMONIZED": 2688,
        "LCZ_PINNED_VERSION_REQUIRED": 56,
    }
    assert int(plan["cell_count"].sum()) == 2_740_276


def test_minimal_manifest_is_exactly_missing_dem_cells() -> None:
    minimal = pd.read_csv(OUT / "feature_recovery_manifest_minimal.csv")
    assert len(minimal) == 54
    assert set(minimal["source"]) == {"COPERNICUS_DEM_GLO30_2024_1"}
    cells: list[str] = []
    for row in minimal.itertuples(index=False):
        current = str(row.cell_ids).split("|")
        assert len(current) == int(row.cell_count)
        assert hashlib.sha256(str(row.cell_ids).encode()).hexdigest().upper() == row.cell_ids_sha256
        cells.extend(current)
    static = pd.read_parquet(
        ROOT / "data/full_city/master/grid_static_features.parquet",
        columns=["cell_id", "elevation_m_mean", "slope_deg_mean", "dem_verified"],
    )
    valid = static["elevation_m_mean"].notna() & static["slope_deg_mean"].notna() & static["dem_verified"].fillna(False)
    expected = set(static.loc[~valid, "cell_id"].astype(str))
    assert len(cells) == len(set(cells)) == 26585
    assert set(cells) == expected


def test_local_static_reuse_is_identity_safe_and_not_a_fake_repair() -> None:
    audit = load("local_feature_reuse_audit.json")
    assert audit["official_cells"] == 27962
    assert audit["dem_slope_valid_cells"] == 1377
    assert audit["lcz_valid_cells"] == 1211
    assert sum(audit["static_broadcast_mismatches"].values()) == 0
    assert audit["local_repair_candidate"]["duplicate_keys"] == 0
    assert audit["local_repair_candidate"]["official_cell_ids_only"] is True
    assert "does not increase coverage" in audit["local_repair_candidate"]["scope"]


def test_feature_necessity_does_not_equate_missing_with_required() -> None:
    audit = pd.read_csv(OUT / "feature_necessity_audit.csv").set_index("feature_group")
    assert audit.loc["DEM_SLOPE", "classification"] == "HIGH_VALUE_OPTIONAL"
    assert audit.loc["LCZ", "classification"] == "BLOCKED_BY_PROVENANCE"
    assert audit.loc["SENTINEL_1", "classification"] == "HIGH_VALUE_OPTIONAL"
    assert audit.loc["SENTINEL_2", "classification"] == "REDUNDANT_CANDIDATE"
    assert "not justified" in audit.loc["SENTINEL_2", "acquisition_cost"]


def test_model_b_baseline_ready_does_not_promote_strict_models() -> None:
    protocol = load("model_b_baseline_execution_protocol.json")
    eligibility = load("model_b_forecast_pair_eligibility.json")
    assert protocol["status"] == "READY_FOR_SEPARATE_EXECUTION_AUTHORIZATION_NOT_RUN"
    assert protocol["training_executed"] is False
    assert protocol["candidate_pairs_are_not_test_samples"] is True
    assert eligibility["retrospective_observed_lag_pairs"] == 146820
    assert eligibility["strict_verified_pairs"]["B1_VERIFIED_LAGS"] == 0
    assert eligibility["strict_verified_pairs"]["B2_VERIFIED_DYNAMIC"] == 0


def test_annual_scientific_review_preserves_qa_and_missingness() -> None:
    review = load("annual_scientific_quality_summary.json")
    assert review["logical_slots"] == 335544
    assert review["valid_observations"] == 221829
    assert review["missing"] == 113715
    assert review["qa5_changed"] is False
    assert review["c1_c2_promoted"] is False
    assert review["official_invalid_full_population"] == "NOT_MEASURED_IN_ANNUAL_AGGREGATE"
    assert review["known_source_anomaly_targets"] == 5


def test_hotspot_proposal_preserves_support_semantics() -> None:
    readiness = load("multiyear_hotspot_readiness.json")
    assert readiness["status"] == "PROPOSAL_FROZEN_NOT_EXECUTED"
    assert readiness["missing_excluded_from_denominator"] is True
    assert readiness["not_estimable_semantics"] is True
    assert readiness["observed_only_separation"] is True
    assert readiness["multiyear_results_published"] is False


def test_scalability_report_does_not_overclaim_full_integration() -> None:
    audit = load("integration_scalability_scope_audit.json")
    assert audit["full_column_master_scan"]["rows"] == 1342176
    assert audit["full_column_master_scan"]["columns"] == 109
    assert audit["full_historical_join"]["executed"] is False
    assert audit["actual_integrated_output_size"]["available"] is False
    assert audit["final_integration_pass"] is False


def test_workstream_did_not_submit_or_train() -> None:
    status = load("feature_recovery_workstream_status.json")
    assert status["earth_engine_tasks_submitted"] == 0
    assert status["blind_2026_accessed"] is False
    assert status["models_trained"] is False
    assert status["canonical_master_modified"] is False
    assert status["pre_runner_snapshot"]["runner_present"] is True
    assert status["post_runner_snapshot"]["watchdog_present"] is True

