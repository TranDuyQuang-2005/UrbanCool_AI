from pathlib import Path

import pandas as pd


def test_sample_batch_when_present():
    path = Path("data/outputs/sample_batch/ee_sample_2024_01.csv")
    if not path.exists():
        return
    frame = pd.read_csv(path)
    required = {
        "cell_id", "year", "month", "lst_c", "lst_obs", "ndvi", "ndbi", "mndwi",
        "tree_prob", "built_prob", "dw_water_prob", "population",
        "era5_air_temp_c", "era5_precip_mm",
    }
    assert required.issubset(frame.columns)
    assert not frame.duplicated(["cell_id", "year", "month"]).any()
    assert frame["year"].eq(2024).all() and frame["month"].eq(1).all()
