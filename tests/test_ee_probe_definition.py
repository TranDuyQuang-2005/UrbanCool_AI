from pathlib import Path


def test_probe_script_defines_required_public_assets():
    text = Path("scripts/probe_earth_engine_sources.py").read_text(encoding="utf-8")
    for asset in (
        "LANDSAT/LC08/C02/T1_L2",
        "LANDSAT/LC09/C02/T1_L2",
        "GOOGLE/DYNAMICWORLD/V1",
        "WorldPop/GP/100m/R2025A/v1/pop",
        "ECMWF/ERA5_LAND/MONTHLY_AGGR",
    ):
        assert asset in text
    assert "Export." not in text
