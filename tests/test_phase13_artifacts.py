import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_phase13_coverage_matrix_is_unique_and_only_qc_states_are_covered():
    coverage = pd.read_parquet(ROOT / "data/outputs/full_city_coverage_matrix.parquet")
    assert len(coverage) == 1872
    assert not coverage.duplicated(["export_tile_id", "year", "month"]).any()
    assert coverage.loc[coverage.covered, "status"].isin(["QC_PASSED", "MERGED"]).all()


def test_phase13_static_manifest_exactly_partitions_pending_cells():
    payload = json.loads((ROOT / "data/outputs/phase13_static_manifest.json").read_text(encoding="utf-8"))
    ids = [cell_id for task in payload["tasks"] for cell_id in task["cell_ids"]]
    assert len(ids) == len(set(ids)) == payload["initial_pending_cells"] == 26585
    assert all(0 < task["expected_rows"] <= 300 for task in payload["tasks"])


def test_landcover_review_queue_has_no_manufactured_labels():
    review = pd.read_parquet(ROOT / "data/validation/landcover_validation.parquet")
    assert 300 <= len(review) <= 500
    assert review.cell_id.nunique() == len(review)
    assert review.verification_label.isna().all()
    assert not review.is_independent_ground_truth.any()


def test_phase13_configs_forbid_training_and_future_features():
    whitelist = json.loads((ROOT / "configs/phase13_model_feature_whitelists.json").read_text(encoding="utf-8"))
    ablation = json.loads((ROOT / "configs/phase13_ablation_config.json").read_text(encoding="utf-8"))
    assert whitelist["training_authorized"] is False
    assert "target_lst_c" in whitelist["model_b_retrospective"]["forbidden"]
    assert ablation["execute_training"] is False
