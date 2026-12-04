import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_phase11_queue_scope_and_temporal_cells():
    queue = json.loads((ROOT / "data/outputs/phase11_tranche_tasks.json").read_text(encoding="utf-8"))
    assert len(queue["tasks"]) == 12
    assert queue["max_active_tasks"] == 2
    assert queue["periods"] == ["2024-01", "2024-02", "2024-03"]
    assert all(166 <= spec["cell_count"] <= 300 for spec in queue["slices"].values())
    for region, spec in queue["slices"].items():
        tasks = [item for item in queue["tasks"] if item["representative_region"] == region]
        assert len(tasks) == 3
        assert {item["expected_rows"] for item in tasks} == {spec["cell_count"]}


def test_remote_lifecycle_completed_and_downloaded():
    queue = json.loads((ROOT / "data/outputs/phase11_tranche_tasks.json").read_text(encoding="utf-8"))
    assert all(item["local_status"] == "COMPLETED" for item in queue["tasks"])
    assert all(item["task_id"] and item["output_csv"] and item["sha256"] for item in queue["tasks"])
    assert all(item["attempts"] <= item["max_attempts"] for item in queue["tasks"])


def test_remote_tranche_is_complete_and_unique():
    frame = pd.read_parquet(ROOT / "data/processed/phase11_tranche_observations.parquet")
    assert len(frame) == 3198
    assert frame.cell_id.nunique() == 1066
    assert not frame.duplicated(["cell_id", "year", "month"]).any()
    assert set(zip(frame.year, frame.month)) == {(2024, 1), (2024, 2), (2024, 3)}
    for _, region in frame.groupby("representative_region"):
        sets = [set(month.cell_id) for _, month in region.groupby("month")]
        assert len(sets) == 3 and sets[0] == sets[1] == sets[2]


def test_forecast_pairs_are_adjacent_and_leakage_marked():
    pairs = pd.read_parquet(ROOT / "data/modeling/forecasting/forecast_pairs_sample.parquet")
    assert len(pairs) > 0
    assert ((pairs.forecast_issue_date + pd.offsets.MonthBegin(1)) == pairs.target_date).all()
    assert pairs.horizon_months.eq(1).all()
    assert pairs.temporally_valid.all() and pairs.target_lst_c.notna().all()
    assert not pairs.duplicated(["cell_id", "forecast_issue_date", "target_date"]).any()
    assert pairs.retrospective_eligible.all() and not pairs.strict_asof_eligible.any()
    assert pairs.worldpop_vintage.eq("R2025A_V1_RELEASED_2025-09").all()
    assert not any(name.startswith("x_target") for name in pairs.columns)


def test_static_tranche_categorical_and_nodata_flags():
    frame = pd.read_parquet(ROOT / "data/processed/phase11_static_tranche.parquet")
    assert len(frame) == 1066 and frame.cell_id.is_unique
    assert frame.dem_missing.eq(frame.elevation_m_count.fillna(0).eq(0)).all()
    classes = frame.LCZ_Filter_mode.dropna()
    assert classes.between(1, 17).all()
    assert (classes % 1 == 0).all()
    assert frame.lcz_missing.eq(frame.LCZ_Filter_mode.isna()).all()
    assert frame.lcz_source_year.eq(2018).all()


def test_roads_and_independent_validation_provenance():
    roads = json.loads((ROOT / "reports/phase11_roads_source_audit.json").read_text(encoding="utf-8"))
    assert roads["status"] == "ROAD_SOURCE_PENDING"
    assert roads["historical_candidate"]["snapshot_date"] == "2024-01-01"
    validation = pd.read_parquet(ROOT / "data/validation/landcover_validation.parquet")
    assert validation.validation_status.eq("VALIDATION_DATA_PENDING").all()
    assert validation.verification_label.isna().all()
    assert (~validation.is_independent_ground_truth).all()
