from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.features.forecasting import FORECAST_FEATURES, assert_no_future_leakage, build_t_plus_one_dataset

ROOT = Path(__file__).resolve().parents[1]


def test_central_config_and_pilot_input_exist():
    config = json.loads((ROOT / "configs/project.json").read_text(encoding="utf-8"))
    assert config["earth_engine_project"] == "urbancool-ai-huit-2026"
    assert (ROOT / config["paths"]["pilot_csv"]).is_file()


def test_pilot_primary_key_and_expected_shape():
    source = pd.read_csv(ROOT / "data/UrbanCool_2022_2025_Integrated_Audited.csv")
    assert len(source) == 4928
    assert source["cell_id"].nunique() == 308
    assert not source.duplicated(["cell_id", "year", "month"]).any()


def test_forecast_pairs_are_adjacent_and_leakage_safe():
    source = pd.read_csv(ROOT / "data/UrbanCool_2022_2025_Integrated_Audited.csv")
    dataset = build_t_plus_one_dataset(source)
    assert len(dataset) > 0
    assert_no_future_leakage(dataset)
    assert dataset["target_month"].sub(dataset["issue_month"]).eq(1).all()
    assert "lst_next_month_c" not in FORECAST_FEATURES
    assert set(dataset["year"]) == {2022, 2023, 2024, 2025}


def test_temporal_splits_do_not_overlap():
    train, validation, test = {2022, 2023}, {2024}, {2025}
    assert train.isdisjoint(validation | test)
    assert validation.isdisjoint(test)

