import json
from pathlib import Path

from src.data.ee_batch_features import OUTPUT_COLUMNS


def test_full_city_schema_covers_export_columns():
    schema = json.loads(Path("configs/full_city_dataset_schema.json").read_text(encoding="utf-8"))
    declared = {name for group in schema["columns"].values() for name in group}
    assert declared == set(OUTPUT_COLUMNS)
    assert schema["primary_key"] == ["cell_id", "year", "month"]
    assert schema["full_city_status"] == "NOT_EXPORTED"


def test_feature_registry_forbids_future_information():
    registry = json.loads(Path("configs/full_city_feature_registry.json").read_text(encoding="utf-8"))
    indexed = {item["name"]: item for item in registry["features"]}
    assert indexed["target_month_era5_land"]["available_at_issue"] is False
    assert indexed["target_month_dynamic_world"]["available_at_issue"] is False
    assert indexed["lst_next_month_c"]["available_at_issue"] is False
    assert registry["models_retrained"] is False
