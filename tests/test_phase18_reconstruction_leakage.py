import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.run_phase18_model_a_research import neighbor_features


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_scaleup"


def _frame(index, values):
    return pd.DataFrame(
        {
            "cell_id": [f"C{x}" for x in index],
            "month": [1] * len(index),
            "centroid_x_m": [float(x * 500) for x in index],
            "centroid_y_m": [0.0] * len(index),
            "target_lst_c": values,
        },
        index=index,
    )


def test_hidden_target_is_not_neighbor_support():
    query = _frame([10, 11], [999.0, -999.0])
    support = _frame([1, 2, 3], [30.0, 31.0, 32.0])
    first = neighbor_features(query, support)
    changed = query.copy()
    changed["target_lst_c"] = [1e9, -1e9]
    second = neighbor_features(changed, support)
    pd.testing.assert_frame_equal(first, second)


def test_overlap_negative_gate_rejects_self_target():
    query = _frame([1], [40.0])
    support = _frame([1, 2], [40.0, 30.0])
    with pytest.raises(RuntimeError, match="Hidden target leakage"):
        neighbor_features(query, support)


def test_assumed_availability_cannot_be_promoted_to_verified():
    scenarios = json.loads((OUT / "model_b_assumed_availability_scenarios.json").read_text(encoding="utf-8"))
    assert scenarios["strict_asof_pairs_promoted"] == 0
    assert all(item["verified"] is False for item in scenarios["scenarios"])


def test_research_checkpoints_are_non_operational():
    a = json.loads((OUT / "model_a_research" / "research_checkpoint_status.json").read_text(encoding="utf-8"))
    b = json.loads((OUT / "model_b_retrospective_summary.json").read_text(encoding="utf-8"))
    assert a["operational"] is False
    assert b["operational_checkpoint_replaced"] is False
    assert b["verified_strict_asof_pairs"] == 0
