"""Complete former-region labels while retaining historical-boundary uncertainty."""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
SPATIAL = ROOT / "data/spatial"


def main() -> int:
    grid = gpd.read_parquet(SPATIAL / "hcm_2025_grid_500m.parquet")
    lineage = gpd.read_file(ROOT / "data/raw/boundary/geoBoundaries-VNM-ADM1-2008.geojson").to_crs(grid.crs)
    mapping = {"VN-SG": "HCM_old", "VN-57": "Binh_Duong_old", "VN-43": "Ba_Ria_Vung_Tau_old"}
    lineage = lineage[lineage["shapeISO"].isin(mapping)].copy()
    lineage["former_region"] = lineage["shapeISO"].map(mapping)
    lineage = lineage.dissolve(by="former_region", as_index=False)[["former_region", "geometry"]]
    centroids = grid[["cell_id", "geometry"]].copy()
    centroids.geometry = centroids.geometry.centroid
    grid["former_region_assignment"] = "within_2008_boundary"
    grid["former_region_distance_m"] = 0.0
    missing = grid["former_region"].eq("UNMATCHED_OLD_BOUNDARY")
    nearest = gpd.sjoin_nearest(
        centroids[centroids["cell_id"].isin(grid.loc[missing, "cell_id"])],
        lineage,
        how="left",
        distance_col="former_region_distance_m",
    ).drop_duplicates("cell_id").set_index("cell_id")
    grid.loc[missing, "former_region"] = grid.loc[missing, "cell_id"].map(nearest["former_region"])
    grid.loc[missing, "former_region_distance_m"] = grid.loc[missing, "cell_id"].map(nearest["former_region_distance_m"])
    grid.loc[missing, "former_region_assignment"] = "nearest_2008_boundary"
    if grid["former_region"].isna().any():
        raise RuntimeError("Former-region assignment remains incomplete")
    grid.to_file(SPATIAL / "hcm_2025_grid_500m.gpkg", layer="grid_500m", driver="GPKG")
    grid.to_file(SPATIAL / "hcm_2025_grid_500m.geojson", driver="GeoJSON")
    grid.to_parquet(SPATIAL / "hcm_2025_grid_500m.parquet", index=False)
    manifest_path = SPATIAL / "grid_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        former_region_counts=grid["former_region"].value_counts().to_dict(),
        former_region_assignment_counts=grid["former_region_assignment"].value_counts().to_dict(),
        nearest_assignment_max_distance_m=float(grid["former_region_distance_m"].max()),
        lineage_warning=(
            "former_region uses Public Domain geoBoundaries 2008 only as a historical overlay; "
            "cells outside that geometry use nearest-region assignment with distance retained; "
            "VN79 COD-AB 2025 remains the master boundary"
        ),
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
