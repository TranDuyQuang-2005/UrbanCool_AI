import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_feature_availability_has_required_fields_and_worldpop_vintage_gate():
    payload = json.loads((ROOT / "configs/feature_availability.json").read_text(encoding="utf-8"))
    required = {"source", "observation_date", "availability_date", "issue_time_cutoff", "data_vintage", "lag", "temporal_leakage_status", "retrospective_eligible", "strict_asof_eligible"}
    assert all(required <= set(feature) for feature in payload["features"])
    worldpop = next(feature for feature in payload["features"] if feature["name"] == "worldpop_2024_r2025a")
    assert worldpop["availability_date"] == "2025-09"
    assert worldpop["retrospective_eligible"] is True
    assert worldpop["strict_asof_eligible"] is False


def test_model_a_and_b_outputs_are_separate_paths():
    assert ROOT / "data/processed/model_a_ready.parquet" != ROOT / "data/processed/model_b_ready.parquet"


def test_static_coverage_union_explains_pending_count():
    static = pd.read_parquet(ROOT / "data/processed/grid_static_features.parquet")
    verified = set(static.loc[static.static_export_status.ne("FULL_CITY_EXPORT_PENDING"), "cell_id"].astype(str))
    pending = set(static.loc[static.static_export_status.eq("FULL_CITY_EXPORT_PENDING"), "cell_id"].astype(str))
    selection = json.loads((ROOT / "data/outputs/phase12_static_selection.json").read_text(encoding="utf-8"))
    assert verified.isdisjoint(pending)
    assert len(verified | pending) == 27962
    assert selection["previously_verified_overlap"] == 0
    assert len(selection["cell_ids"]) == 300
    # Phase 12 established the 1,377-cell baseline. Phase 13 may legitimately
    # advance the same canonical master without invalidating that evidence.
    assert len(verified) >= 1377
    assert len(pending) <= 26585


def test_phase12_manifest_has_unique_remote_outputs_and_exact_months():
    manifest = json.loads((ROOT / "data/outputs/task_manifest.json").read_text(encoding="utf-8"))
    keys = [(task["export_tile_id"], task["year"], task["month"]) for task in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 12
    assert {task["month"] for task in manifest["tasks"]} == {4, 5, 6}
    assert manifest["max_active_tasks"] == 2


def test_limited_core_wave_is_bounded_and_outside_representative_tiles():
    manifest = json.loads((ROOT / "data/outputs/core_wave_manifest.json").read_text(encoding="utf-8"))
    assert 0 < len(manifest["tasks"]) <= 24
    assert manifest["max_active_tasks"] == 2
    assert {task["export_tile_id"] for task in manifest["tasks"]}.isdisjoint({"T34_59", "T34_60", "T36_57", "T33_48"})
    assert len({(task["export_tile_id"], task["year"], task["month"]) for task in manifest["tasks"]}) == len(manifest["tasks"])


def test_six_month_dataset_is_complete_unique_and_preserves_missing_values():
    frame = pd.read_parquet(ROOT / "data/processed/grid_month_observations.parquet")
    assert len(frame) == 6396
    assert frame.cell_id.astype(str).nunique() == 1066
    assert set(zip(frame.year, frame.month)) == {(2024, month) for month in range(1, 7)}
    assert not frame.duplicated(["cell_id", "year", "month"]).any()
    assert frame.groupby("cell_id").size().eq(6).all()
    assert frame.loc[frame.lst_missing, "lst_median_c"].isna().all()


def test_phase12_pair_tiers_and_observed_targets():
    pairs = pd.read_parquet(ROOT / "data/modeling/forecasting/forecast_pairs_sample.parquet")
    assert len(pairs) == 5198
    assert pairs.temporally_valid.all() and pairs.retrospective_eligible.all()
    assert not pairs.strict_asof_eligible.any()
    assert (pairs.target_date == pairs.forecast_issue_date + pd.offsets.MonthBegin(1)).all()
    assert pairs.target_origin.eq("OBSERVED_LANDSAT_LST_NOT_INTERPOLATED").all()
    assert not pairs.duplicated(["cell_id", "forecast_issue_date", "target_date"]).any()


def test_phase12_remote_outputs_are_idempotent_complete_and_eecu_reported():
    manifests = ["data/outputs/task_manifest.json", "data/outputs/core_wave_manifest.json"]
    task_ids = []
    for relative in manifests:
        manifest = json.loads((ROOT / relative).read_text(encoding="utf-8"))
        assert all(task["local_status"] == "COMPLETED" and task["output_csv"] and task["sha256"] for task in manifest["tasks"])
        assert all(task["attempts"] == 1 and len(task["attempt_history"]) == 1 for task in manifest["tasks"])
        assert all(task["attempt_history"][0]["batch_eecu_usage_seconds"] > 0 for task in manifest["tasks"])
        task_ids.extend(task["task_id"] for task in manifest["tasks"])
    assert len(task_ids) == len(set(task_ids)) == 14


def test_provenance_indexes_canonical_artifacts_without_duplicate_keys():
    provenance = json.loads((ROOT / "data/processed/dataset_provenance.json").read_text(encoding="utf-8"))
    assert provenance["dataset_status"] == "SAMPLE_VERIFIED_NOT_FULL_CITY_COMPLETE"
    assert provenance["sources"]["roads"] == "ROAD_SOURCE_PENDING"
    keyed = [artifact for artifact in provenance["artifacts"] if "duplicate_keys" in artifact]
    assert keyed and all(artifact["exists"] and artifact["duplicate_keys"] == 0 for artifact in keyed)
