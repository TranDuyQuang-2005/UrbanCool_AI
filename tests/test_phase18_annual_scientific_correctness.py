from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_phase18_annual_model_a as model


class ConstantPredictor:
    def __init__(self, value: float):
        self.value = value

    def predict(self, frame):
        return np.repeat(self.value, len(frame))


def test_a1_dispatch_is_explicit_and_unknown_method_fails_closed():
    data = pd.DataFrame({
        "month": [1, 6], "feature": [1.0, 2.0],
        "climate": [3.0, 4.0], "cat_feature": [5.0, 6.0],
    })
    common = dict(
        data=data, feature_columns=["feature"], ridge=ConstantPredictor(11.0),
        climate_ridge=ConstantPredictor(12.0), climate_features=["climate"],
        cat=ConstantPredictor(13.0), medians=pd.Series({"cat_feature": 0.0}),
        cat_features=["cat_feature"], seasonal={"DRY": 21.0, "WET": 22.0},
        train_mean=31.0,
    )
    assert np.array_equal(model.a1_predict("TRAIN_MEAN", **common), [31.0, 31.0])
    assert np.array_equal(model.a1_predict("SEASONAL_CLIMATOLOGY", **common), [21.0, 22.0])
    assert np.array_equal(model.a1_predict("A1_RIDGE", **common), [11.0, 11.0])
    assert np.array_equal(model.a1_predict("CLIMATE_RIDGE_BASELINE", **common), [12.0, 12.0])
    assert np.array_equal(model.a1_predict("A1_CATBOOST", **common), [13.0, 13.0])
    with pytest.raises(ValueError, match="Unknown A1 method"):
        model.a1_predict("TYPO_OR_NEW_METHOD", **common)


def test_global_supervised_keys_are_pairwise_disjoint_with_eval_priority():
    masks = pd.DataFrame({
        "cell_id": ["1_1", "1_1", "2_2", "2_2", "3_3"],
        "month": [2, 2, 3, 3, 4],
        "temporal_role": ["TRAIN", "EVALUATION", "TRAIN", "VALIDATION", "TRAIN"],
    })
    split = model.disjoint_mask_key_sets(masks)
    assert split["EVALUATION"] == {("1_1", 2)}
    assert split["VALIDATION"] == {("2_2", 3)}
    assert split["TRAIN"] == {("3_3", 4)}
    assert not split["TRAIN"] & split["VALIDATION"]
    assert not split["TRAIN"] & split["EVALUATION"]
    assert not split["VALIDATION"] & split["EVALUATION"]


def test_support_exclusions_hide_parent_and_full_central_geometry():
    annual = pd.DataFrame({
        "cell_id": [f"{col}_{row}" for col in range(10) for row in range(10)],
        "month": 2,
    })
    parent = [f"{col}_{row}" for col in range(2, 8) for row in range(2, 8)]
    masks = pd.DataFrame([
        *({"scenario": "SEPTEMBER_PATTERN_ON_FEBRUARY", "cell_id": cell, "month": 2} for cell in parent),
        {"scenario": "SPARSE_NEIGHBOR_SUPPORT", "cell_id": parent[0], "month": 2},
        {"scenario": "NEAR_ZERO_NEIGHBOR_SUPPORT", "cell_id": parent[-1], "month": 2},
        {"scenario": "LARGE_MISSING_REGION", "cell_id": "4_4", "month": 2},
    ])
    exclusions = model.corrected_support_exclusions(annual, masks)
    assert exclusions[("SPARSE_NEIGHBOR_SUPPORT", 2)] == set(parent)
    assert exclusions[("NEAR_ZERO_NEIGHBOR_SUPPORT", 2)] == set(parent)
    assert {"4_4", "5_5"}.issubset(exclusions[("LARGE_MISSING_REGION", 2)])
    assert len(exclusions[("LARGE_MISSING_REGION", 2)]) > 1


def test_spatial_metrics_preserve_scenario_identity_and_reject_true_duplicates():
    distinct = pd.DataFrame({
        "scenario": ["A", "A", "A", "B", "B", "B"],
        "month": [2] * 6,
        "cell_id": ["0_0", "1_0", "2_0"] * 2,
        "actual_c": [1.0, 2.0, 3.0, 2.0, 3.0, 4.0],
        "prediction_c": [1.1, 1.9, 3.2, 2.1, 2.8, 4.2],
    })
    assert model.residual_moran(distinct) is not None
    duplicated = pd.concat([distinct, distinct.iloc[[0]]], ignore_index=True)
    with pytest.raises(RuntimeError, match="duplicate cell IDs"):
        model.residual_moran(duplicated)


def test_support_contract_and_local_forensic_outputs_exist():
    root = SCRIPTS.parent
    required = [
        "scientific_correctness_audit.md", "lst_physical_plausibility_audit.csv",
        "spatial_support_sensitivity.csv", "feature_quality_audit.csv",
        "cross_scenario_leakage_audit.json", "masking_support_contract.json",
        "masking_support_validation.csv", "lst_remote_forensic_proposal.json",
    ]
    for name in required:
        assert (root / "reports" / "phase18_annual" / name).exists(), name
