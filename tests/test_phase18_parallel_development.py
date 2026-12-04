from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.parallel_development.asof import AvailabilityClass, build_forecast_pairs, classify_availability
from src.parallel_development.hotspots import annual_persistence, monthly_relative_hotspot, multiyear_classification
from src.parallel_development.integration import ObservationStatus, classify_observation_status, validate_key_domain
from src.parallel_development.model_a import assert_disjoint_keys, support_aware_mask


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/phase18_parallel_development"


def test_not_collected_is_not_collected_null() -> None:
    assert classify_observation_status(
        collected=False,
        source_scene_count=None,
        accepted_by_qa=None,
        observed_lst_c=None,
        sufficient_valid_support=None,
    ) == ObservationStatus.NOT_COLLECTED_YET
    assert classify_observation_status(
        collected=True,
        source_scene_count=2,
        accepted_by_qa=True,
        observed_lst_c=None,
        sufficient_valid_support=False,
    ) == ObservationStatus.COLLECTED_INSUFFICIENT_VALID_SUPPORT


def test_key_validation_detects_duplicate_and_bad_month() -> None:
    frame = pd.DataFrame({"cell_id": ["a", "a"], "year": [2022, 2022], "month": [13, 13]})
    result = validate_key_domain(frame, known_cell_ids={"a"})
    assert not result["pass"]
    assert result["duplicate_rows"] == 2
    assert result["unexpected_month_rows"] == 2


def test_unknown_publication_evidence_abstains() -> None:
    result = classify_availability(
        role="CANDIDATE_FEATURE",
        static=False,
        provenance_verified=True,
        publication_evidence=False,
        available_at_issue=None,
    )
    assert result == AvailabilityClass.AVAILABILITY_UNKNOWN


def test_forecast_pair_builder_excludes_late_or_unknown_features() -> None:
    features = pd.DataFrame(
        {
            "cell_id": ["a", "b", "c"],
            "feature_month": ["2024-01", "2024-01", "2024-01"],
            "forecast_issue_time": ["2024-01-31T23:59:59Z"] * 3,
            "feature_available_time": ["2024-01-20T00:00:00Z", "2024-02-02T00:00:00Z", None],
            "x": [1.0, 2.0, 3.0],
        }
    )
    targets = pd.DataFrame(
        {"cell_id": ["a", "b", "c"], "target_month": ["2024-02"] * 3, "target_lst_c": [31.0, 32.0, 33.0]}
    )
    pairs = build_forecast_pairs(features, targets, feature_columns=["x"])
    assert pairs["cell_id"].tolist() == ["a"]


def test_hotspot_missing_is_not_non_hotspot() -> None:
    frame = pd.DataFrame(
        {
            "cell_id": ["a", "b", "c"],
            "year": [2025] * 3,
            "month": [1] * 3,
            "observed_lst_c": [30.0, 40.0, None],
            "eligible_observed_support": [True, True, False],
        }
    )
    ranked = monthly_relative_hotspot(frame, quantile=0.5)
    assert pd.isna(ranked.loc[2, "relative_hotspot"])
    assert bool(ranked.loc[1, "relative_hotspot"])


def test_frozen_annual_protocol_and_multiyear_candidate() -> None:
    rows = []
    for year in [2022, 2023, 2024, 2025]:
        for month in range(1, 13):
            rows.append({"cell_id": "a", "year": year, "month": month, "relative_hotspot": month <= 7})
    annual = annual_persistence(pd.DataFrame(rows))
    assert set(annual["annual_status"]) == {"PERSISTENT_HOTSPOT"}
    multi = multiyear_classification(annual)
    assert multi.loc[0, "multiyear_status"] == "MULTIYEAR_PERSISTENT"


def test_model_a_key_leakage_and_target_independent_masks() -> None:
    train = pd.DataFrame({"cell_id": ["a"], "year": [2022], "month": [1], "spatial_block_id": ["x"]})
    evaluation = pd.DataFrame({"cell_id": ["a"], "year": [2022], "month": [1], "spatial_block_id": ["x"]})
    with pytest.raises(ValueError, match="leakage"):
        assert_disjoint_keys(train, evaluation)
    frame = pd.concat([train.assign(cell_id="a"), train.assign(cell_id="b", spatial_block_id="y")], ignore_index=True)
    mask = support_aware_mask(frame, scenario="LARGE_MISSING_REGION", fraction=0.5)
    assert mask.sum() == 1


def test_development_snapshot_uses_real_verified_roles_and_unique_keys() -> None:
    table = pq.read_table(OUTPUT / "development_integration_snapshot.parquet")
    frame = table.to_pandas()
    assert table.num_rows == 1000
    assert not frame.duplicated(["cell_id", "year", "month"]).any()
    assert set(frame["source_dataset"]) == {"HISTORICAL_FULL_QC_COMPLETED", "ANNUAL_2025_QA5_VERIFIED"}
    assert not (frame["observed_lst_c"].isna() & frame["observed_lst_c"].eq(0)).any()


def test_integration_gate_stays_closed_while_historical_is_partial() -> None:
    readiness = json.loads((OUTPUT / "historical_integration_readiness.json").read_text(encoding="utf-8"))
    assert readiness["status"] == "PARTIAL_WAITING_FOR_HISTORICAL_FULL"
    assert readiness["ready_for_finalization"] is False
    assert readiness["production_output_written"] is False


def test_model_b_and_phase19_are_not_promoted() -> None:
    model_b = json.loads((OUTPUT / "model_b_readiness.json").read_text(encoding="utf-8"))
    assert model_b["status"] == "BLOCKED"
    assert model_b["verified_eligible_pairs"] == 0
    matrix = pd.read_csv(OUTPUT / "integration_readiness_matrix.csv")
    assert matrix.set_index("gate").loc["G10", "status"] == "BLOCKED"


def test_local_prototype_has_explicit_unavailable_states() -> None:
    html = (OUTPUT / "webgis_prototype/index.html").read_text(encoding="utf-8")
    readiness = json.loads((OUTPUT / "webgis_readiness.json").read_text(encoding="utf-8"))
    assert "NOT YET VALIDATED" in html
    assert "RESEARCH ONLY" in html
    assert "BLOCKED STRICT-AS-OF" in html
    assert readiness["deployed"] is False
    assert readiness["earth_engine_api_called"] is False
