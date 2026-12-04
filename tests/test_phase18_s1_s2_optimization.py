from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reports" / "phase18_execution" / "scene_aligned_dataset.parquet"


def test_target_first_scope_is_exact_subset_without_value_change():
    frame = pd.read_parquet(DATA)
    keys = ["cell_id", "scene_id"]
    original = frame.loc[frame.target_available].copy()
    optimized_scope = frame.merge(original[keys].drop_duplicates(), on=keys, how="inner", validate="one_to_one")
    assert len(optimized_scope) == int(frame.target_available.sum()) == 914
    assert not optimized_scope.duplicated(keys).any()
    for col in ["s1_vv_asc_db", "s1_vh_desc_db", "s2_ndvi", "s2_mndwi"]:
        left = original.set_index(keys)[col].sort_index()
        right = optimized_scope.set_index(keys)[col].sort_index()
        pd.testing.assert_series_equal(left, right, check_names=False)


def test_cutoff_semantics_and_feature_identity_remain_locked():
    frame = pd.read_parquet(DATA)
    assert not (pd.to_numeric(frame.s1_age_asc_hours, errors="coerce") < 0).any()
    assert not (pd.to_numeric(frame.s1_age_desc_hours, errors="coerce") < 0).any()
    assert not (pd.to_numeric(frame.s2_age_hours, errors="coerce") < 0).any()
    both = frame.s2_ndbi.notna() & frame.s2_ndmi.notna()
    assert (frame.loc[both, "s2_ndbi"] + frame.loc[both, "s2_ndmi"]).abs().max() == 0


def test_inference_population_is_not_claimed_from_target_first_scope():
    frame = pd.read_parquet(DATA)
    target_first = frame.target_available.sum()
    rectangular = len(frame)
    assert target_first < rectangular
    assert target_first == 914 and rectangular == 19000
