import json
from pathlib import Path

import geopandas as gpd


def test_boundary_grid_gate1_when_present():
    path = Path("data/spatial/boundary_grid_audit.json")
    if not path.exists():
        return
    audit = json.loads(path.read_text(encoding="utf-8"))
    assert audit["status"] == "PASSED"
    assert audit["geometry"]["component_count"] == 40
    assert audit["geometry"]["con_dao_component_count"] >= 1
    assert audit["grid_integrity"]["unique_cell_ids"] == audit["grid_integrity"]["cell_count"]
    assert audit["grid_integrity"]["clipped_overlap_area_m2"] < 1
    assert audit["grid_integrity"]["uncovered_boundary_area_m2"] < 1


def test_unverified_region_labels_are_guarded_when_present():
    path = Path("data/spatial/hcm_2025_grid_500m.parquet")
    if not path.exists():
        return
    grid = gpd.read_parquet(path)
    if "region_assignment_confidence" not in grid:
        return
    uncertain = grid.region_assignment_confidence.eq("UNVERIFIED")
    assert grid.loc[uncertain, "former_region"].eq("UNVERIFIED").all()
    assert grid.loc[uncertain, "region_assignment_distance_m"].gt(0).all()
