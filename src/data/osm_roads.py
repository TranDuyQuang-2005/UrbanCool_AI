"""Versioned OSM-road feature preparation.

No network download is performed here.  Callers must supply a dated OSM
snapshot and retain its checksum/license metadata before invoking this module.
"""
from __future__ import annotations

import geopandas as gpd
import pandas as pd


ROAD_CLASSES = {
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
    "residential", "unclassified", "living_street", "service",
}
MAJOR_CLASSES = {"motorway", "trunk", "primary", "motorway_link", "trunk_link", "primary_link"}


def road_features(
    grid: gpd.GeoDataFrame,
    roads: gpd.GeoDataFrame,
    *,
    class_column: str = "highway",
) -> pd.DataFrame:
    """Calculate road density and centroid distance to a major road.

    Both inputs must have a CRS.  Results preserve every grid cell; cells with
    no road have density 0 (a measured absence), while distance remains null
    if the supplied snapshot contains no major roads at all.
    """
    if grid.crs is None or roads.crs is None:
        raise ValueError("grid and roads must both declare CRS")
    if class_column not in roads:
        raise ValueError(f"missing OSM class column: {class_column}")
    work_grid = grid[["cell_id", "boundary_intersection_m2", "geometry"]].copy()
    work_roads = roads[roads[class_column].isin(ROAD_CLASSES)].to_crs(work_grid.crs).copy()
    result = pd.DataFrame({"cell_id": work_grid.cell_id.astype(str)})
    if work_roads.empty:
        result["road_length_km"] = 0.0
        result["road_density_km_per_km2"] = 0.0
        result["distance_to_major_road_m"] = pd.NA
        return result
    pieces = gpd.overlay(work_roads[[class_column, "geometry"]], work_grid[["cell_id", "geometry"]], how="intersection")
    lengths = pieces.assign(road_length_km=pieces.length / 1000).groupby("cell_id").road_length_km.sum()
    result["road_length_km"] = result.cell_id.map(lengths).fillna(0.0)
    area = work_grid.set_index("cell_id").boundary_intersection_m2 / 1_000_000
    result["road_density_km_per_km2"] = result.road_length_km / result.cell_id.map(area)
    major = work_roads[work_roads[class_column].isin(MAJOR_CLASSES)]
    if major.empty:
        result["distance_to_major_road_m"] = pd.NA
    else:
        major_union = major.geometry.union_all()
        distances = work_grid.geometry.centroid.distance(major_union)
        result["distance_to_major_road_m"] = distances.to_numpy()
    return result
