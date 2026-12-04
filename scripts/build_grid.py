"""Build the fixed-origin 500 m full-city research grid."""
from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
GRID_SIZE = 500
CRS = "EPSG:32648"


def _candidate_cells(geometry) -> list[tuple[int, int]]:
    components = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
    candidates: set[tuple[int, int]] = set()
    for part in components:
        minx, miny, maxx, maxy = part.bounds
        for col in range(math.floor(minx / GRID_SIZE), math.floor(maxx / GRID_SIZE) + 1):
            for row in range(math.floor(miny / GRID_SIZE), math.floor(maxy / GRID_SIZE) + 1):
                candidates.add((col, row))
    return sorted(candidates)


def main() -> int:
    boundary = gpd.read_file(ROOT / "data/spatial/hcm_2025_boundary.geojson").to_crs(CRS)
    city = boundary.geometry.iloc[0]
    candidates = _candidate_cells(city)
    grid = gpd.GeoDataFrame(
        {"grid_col": [x for x, _ in candidates], "grid_row": [y for _, y in candidates]},
        geometry=[box(x * GRID_SIZE, y * GRID_SIZE, (x + 1) * GRID_SIZE, (y + 1) * GRID_SIZE) for x, y in candidates],
        crs=CRS,
    )
    grid = grid[grid.intersects(city)].copy()
    grid["cell_id"] = grid["grid_col"].astype(str) + "_" + grid["grid_row"].astype(str)
    intersections = grid.geometry.intersection(city)
    grid["cell_area_m2"] = float(GRID_SIZE * GRID_SIZE)
    grid["boundary_intersection_m2"] = intersections.area
    grid["boundary_intersection_ratio"] = grid["boundary_intersection_m2"] / grid["cell_area_m2"]
    grid["is_boundary_cell"] = grid["boundary_intersection_ratio"] < 0.999999
    grid["spatial_block_id"] = (
        "B" + (grid["grid_col"] // 8).astype(str) + "_" + (grid["grid_row"] // 8).astype(str)
    )

    lineage = gpd.read_file(ROOT / "data/raw/boundary/geoBoundaries-VNM-ADM1-2008.geojson").to_crs(CRS)
    mapping = {"VN-SG": "HCM_old", "VN-57": "Binh_Duong_old", "VN-43": "Ba_Ria_Vung_Tau_old"}
    lineage = lineage[lineage["shapeISO"].isin(mapping)].copy()
    lineage["former_region"] = lineage["shapeISO"].map(mapping)
    lineage = lineage.dissolve(by="former_region", as_index=False)[["former_region", "geometry"]]
    centroids = grid[["cell_id", "geometry"]].copy()
    centroids.geometry = centroids.geometry.centroid
    joined = gpd.sjoin(centroids, lineage, how="left", predicate="within")
    old_region = joined.drop_duplicates("cell_id").set_index("cell_id")["former_region"]
    grid["former_region"] = grid["cell_id"].map(old_region).fillna("UNMATCHED_OLD_BOUNDARY")

    pilot = pd.read_csv(ROOT / "data/UrbanCool_2022_2025_Integrated_Audited.csv", usecols=["cell_id"])
    pilot_ids = set(pilot["cell_id"].unique())
    grid["pilot_cell"] = grid["cell_id"].isin(pilot_ids)
    matched_pilot = int(grid["pilot_cell"].sum())
    if grid["cell_id"].duplicated().any():
        raise RuntimeError("Grid cell_id is not unique")

    columns = [
        "cell_id", "grid_col", "grid_row", "cell_area_m2", "boundary_intersection_m2",
        "boundary_intersection_ratio", "is_boundary_cell", "former_region",
        "spatial_block_id", "pilot_cell", "geometry",
    ]
    grid = grid[columns].sort_values(["grid_col", "grid_row"]).reset_index(drop=True)
    out = ROOT / "data/spatial"
    grid.to_file(out / "hcm_2025_grid_500m.gpkg", layer="grid_500m", driver="GPKG")
    grid.to_file(out / "hcm_2025_grid_500m.geojson", driver="GeoJSON")
    grid.to_parquet(out / "hcm_2025_grid_500m.parquet", index=False)

    summary = {
        "status": "COMPLETED",
        "crs": CRS,
        "grid_size_m": GRID_SIZE,
        "origin_m": [0, 0],
        "cell_count": len(grid),
        "boundary_cell_count": int(grid["is_boundary_cell"].sum()),
        "intersection_area_sqkm": float(grid["boundary_intersection_m2"].sum() / 1_000_000),
        "former_region_counts": grid["former_region"].value_counts().to_dict(),
        "spatial_block_count": int(grid["spatial_block_id"].nunique()),
        "pilot_expected_cells": len(pilot_ids),
        "pilot_matched_cells": matched_pilot,
        "pilot_missing_ids": sorted(pilot_ids - set(grid["cell_id"])),
        "id_rule": "floor(EPSG:32648 x / 500)_floor(EPSG:32648 y / 500); origin (0,0)",
        "lineage_warning": "former_region uses Public Domain geoBoundaries 2008 only as a historical overlay; VN79 COD-AB 2025 remains the master boundary",
    }
    (out / "grid_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

