"""Exact projected-grid adapter for Earth Engine table reductions."""
from __future__ import annotations

from pathlib import Path

import ee
import geopandas as gpd
from shapely.geometry import mapping


ROOT = Path(__file__).resolve().parents[1]


def projected_ee_grid(tile_id: str | None = None, cell_ids: set[str] | None = None) -> ee.FeatureCollection:
    """Build EE features without a WGS84 round-trip, preserving fixed UTM cell edges."""
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    grid["export_tile_id"] = "T" + (grid.grid_col // 40).astype(str) + "_" + (grid.grid_row // 40).astype(str)
    if tile_id is not None:
        grid = grid[grid.export_tile_id.eq(tile_id)]
    if cell_ids is not None:
        grid = grid[grid.cell_id.isin(cell_ids)]
    boundary = gpd.read_file(ROOT / "data/spatial/hcm_2025_boundary.geojson").to_crs(grid.crs).geometry.iloc[0]
    features = []
    for row in grid.itertuples():
        geometry = row.geometry.intersection(boundary)
        properties = {
            "cell_id": row.cell_id,
            "area_m2": float(row.boundary_intersection_m2),
            "boundary_intersection_ratio": float(row.boundary_intersection_ratio),
            "spatial_block_id": row.spatial_block_id,
            "former_region": row.former_region,
            "region_assignment_method": getattr(row, "region_assignment_method", "unknown"),
            "region_assignment_distance_m": float(getattr(row, "region_assignment_distance_m", 0.0)),
            "region_assignment_confidence": getattr(row, "region_assignment_confidence", "unknown"),
        }
        ee_geometry = ee.Geometry(mapping(geometry), proj="EPSG:32648", geodesic=False)
        features.append(ee.Feature(ee_geometry, properties))
    return ee.FeatureCollection(features)
