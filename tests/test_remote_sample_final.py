import json
from pathlib import Path

import pandas as pd


def test_remote_sample_final_gate():
    manifest_path = Path("data/outputs/remote_sample_final_manifest.json")
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "SAMPLE_GATE_PASSED_WITH_DOCUMENTED_SOURCE_MASK_GAPS"
    assert manifest["batches"] == 12
    assert manifest["rows"] == manifest["unique_primary_keys"] == 10866
    assert manifest["duplicate_primary_keys"] == 0
    assert manifest["full_city_exports_submitted"] == 0

    frame = pd.read_parquet(manifest["merged_parquet"])
    assert len(frame) == 10866
    assert not frame.duplicated(["cell_id", "year", "month"]).any()
    assert frame["population"].notna().all()
    assert frame.loc[frame["era5_air_temp_c"].isna(), "climate_missing"].astype(bool).all()
