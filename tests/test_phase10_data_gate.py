import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_missing_policy_forbids_zero_and_future_fill():
    policy = json.loads((ROOT / "configs/missing_data_policy.json").read_text(encoding="utf-8"))
    assert policy["zero_is_never_a_missing_value"] is True
    assert policy["future_data_forbidden"] is True
    assert policy["rules"]["dynamic_world"]["maximum_lag_days"] == 90
    assert policy["rules"]["dynamic_world"]["future_observations_allowed"] is False


def test_landsat_sr_branch_is_independent_of_lst():
    source = (ROOT / "src/data/phase10_components.py").read_text(encoding="utf-8")
    assert "def prepare_landsat_lst" in source
    assert "def prepare_landsat_sr" in source
    assert 'inList("PROCESSING_LEVEL", ["L2SP", "L2SR"])' in source


def test_bounded_observation_artifact_gate():
    frame = pd.read_parquet(ROOT / "data/processed/grid_month_observations.parquet")
    assert len(frame) == 6396
    assert frame.cell_id.astype(str).nunique() == 1066
    assert set(zip(frame.year, frame.month)) == {(2024, month) for month in range(1, 7)}
    assert not frame.duplicated(["cell_id", "year", "month"]).any()
    assert frame.representative_region.notna().all()
    assert frame.loc[frame.lst_missing.astype(bool), "lst_median_c"].isna().all()
    assert frame.loc[frame.sr_missing.astype(bool), "ndvi"].isna().all()
    for column in ["ndvi", "ndbi", "mndwi"]:
        assert frame[column].dropna().between(-1, 1).all()
    dw = [name for name in frame if name.startswith("dw_") and name.endswith("_prob")]
    assert (frame[dw].sum(axis=1, min_count=len(dw)).dropna() - 1).abs().max() <= 0.02


def test_static_artifact_discloses_partial_export():
    frame = pd.read_parquet(ROOT / "data/processed/grid_static_features.parquet")
    summary = json.loads((ROOT / "reports/phase11_static_summary.json").read_text(encoding="utf-8"))
    assert len(frame) == 27962 and frame.cell_id.is_unique
    assert frame.dem_verified.sum() >= summary["dem_valid"]
    assert frame.lcz_verified.sum() >= summary["lcz_valid"]
    roads_report = ROOT / "reports/phase13_roads_validation.json"
    if roads_report.exists():
        assert frame.roads_status.eq("VERIFIED_SNAPSHOT_2024-01-01").all()
    else:
        assert frame.roads_status.eq("INPUT_SNAPSHOT_NOT_PROVIDED").all()
    assert frame.static_export_status.eq("FULL_CITY_EXPORT_PENDING").sum() <= summary["full_grid_pending"]
    assert summary["status"] == "STATIC_EXPORT_PARTIAL"


def test_validation_labels_are_not_claimed_as_ground_truth():
    frame = pd.read_parquet(ROOT / "data/validation/landcover_validation.parquet")
    assert 300 <= len(frame) <= 500
    assert frame.cell_id.is_unique
    assert (~frame.is_independent_ground_truth).all()
    assert frame.validation_status.eq("VALIDATION_DATA_PENDING").all()


def test_model_b_has_no_nonadjacent_pairs():
    frame = pd.read_parquet(ROOT / "data/processed/model_b_ready.parquet")
    assert len(frame) == 5198
    assert (frame.target_date == frame.forecast_issue_date + pd.offsets.MonthBegin(1)).all()
    assert frame.retrospective_eligible.all()
    assert not frame.strict_asof_eligible.any()
    assert frame.dataset_role.eq("MODEL_B_RETROSPECTIVE_PAIRS_NOT_STRICT_ASOF").all()
    summary = json.loads((ROOT / "reports/phase10_dataset_summary.json").read_text(encoding="utf-8"))
    assert summary["model_b_status"] == "INSUFFICIENT_CONTIGUOUS_SAMPLE"  # historical Phase 10 result
    assert summary["models_retrained"] is False
