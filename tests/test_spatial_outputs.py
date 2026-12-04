from pathlib import Path

import geopandas as gpd


def test_boundary_outputs_when_present():
    path = Path("data/spatial/hcm_2025_boundary.geojson")
    if not path.exists():
        return
    boundary = gpd.read_file(path)
    assert len(boundary) == 1
    assert boundary.crs.to_epsg() == 4326
    assert boundary.geometry.is_valid.all()
    assert boundary.adm1_pcode.iloc[0] == "VN79"


def test_grid_outputs_when_present():
    path = Path("data/spatial/hcm_2025_grid_500m.parquet")
    if not path.exists():
        return
    grid = gpd.read_parquet(path)
    assert grid.crs.to_epsg() == 32648
    assert not grid.cell_id.duplicated().any()
    assert grid.boundary_intersection_ratio.between(0, 1.000001).all()
    assert set(grid.pilot_cell.unique()).issubset({True, False})
