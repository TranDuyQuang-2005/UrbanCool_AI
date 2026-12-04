"""Parse, clip and feature-engineer the dated Geofabrik Vietnam snapshot."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio

from src.data.osm_roads import ROAD_CLASSES, road_features
from src.data.phase13_scheduler import sha256_file


ROOT = Path(__file__).resolve().parents[1]
PBF = ROOT / "data/raw/osm/vietnam-240101.osm.pbf"
ROADS = ROOT / "data/processed/osm_roads_hcm_2024-01-01.parquet"
FEATURES = ROOT / "data/processed/road_features.parquet"
MASTER = ROOT / "data/processed/grid_static_features.parquet"
MANIFEST = ROOT / "data/raw/osm/vietnam-240101.manifest.json"
REPORT = ROOT / "reports/phase13_roads_validation.json"
EXPECTED_SIZE = 289_424_308
SOURCE_URL = "https://download.geofabrik.de/asia/vietnam/vietnam-240101.osm.pbf"


def main() -> int:
    if not PBF.is_file() or PBF.stat().st_size != EXPECTED_SIZE:
        raise FileNotFoundError(f"Snapshot missing/incomplete: expected {EXPECTED_SIZE} bytes at {PBF}")
    checksum = sha256_file(PBF)
    boundary = gpd.read_file(ROOT / "data/spatial/hcm_2025_boundary.geojson").to_crs(4326)
    layers = {name for name, _ in pyogrio.list_layers(PBF)}
    parts = []
    for layer in ["lines", "multilinestrings"]:
        if layer not in layers:
            continue
        frame = pyogrio.read_dataframe(PBF, layer=layer, bbox=tuple(boundary.total_bounds), columns=["highway"])
        if "highway" not in frame:
            continue
        frame = frame[frame.highway.isin(ROAD_CLASSES) & frame.geometry.notna()].copy()
        if not frame.empty:
            parts.append(frame[["highway", "geometry"]])
    if not parts:
        raise ValueError("No eligible highway geometries parsed from the snapshot")
    roads = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs).to_crs(boundary.crs)
    invalid_before = int((~roads.geometry.is_valid).sum())
    if invalid_before:
        roads.geometry = roads.geometry.make_valid()
    roads = gpd.clip(roads, boundary).explode(index_parts=False, ignore_index=True)
    roads = roads[roads.geometry.notna() & ~roads.geometry.is_empty].copy()
    roads.to_crs(32648).to_parquet(ROADS, index=False)
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    derived = road_features(grid, roads.to_crs(grid.crs))
    if len(derived) != len(grid) or derived.cell_id.nunique() != len(grid):
        raise ValueError("Road feature output does not preserve the full grid")
    derived["roads_source"] = "Geofabrik Vietnam OSM snapshot 2024-01-01"
    derived["roads_status"] = "VERIFIED_SNAPSHOT_2024-01-01"
    derived.to_parquet(FEATURES, index=False)
    master = pd.read_parquet(MASTER).set_index("cell_id")
    update = derived.set_index("cell_id")
    for column in ["road_density_km_per_km2", "distance_to_major_road_m", "roads_source", "roads_status"]:
        master.loc[update.index, column] = update[column]
    master.reset_index().to_parquet(MASTER, index=False)
    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(), "snapshot_date": "2024-01-01",
        "source_url": SOURCE_URL, "bytes": PBF.stat().st_size, "sha256": checksum,
        "provider": "Geofabrik GmbH", "data_license": "Open Database License (ODbL) 1.0",
        "license_url": "https://www.openstreetmap.org/copyright",
        "attribution": "© OpenStreetMap contributors; download prepared by Geofabrik GmbH",
        "scope": "Vietnam extract clipped to hcm_2025_boundary.geojson",
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": "ROADS_FULL_CITY_ELIGIBLE",
        "source_sha256": checksum, "eligible_geometries": len(roads),
        "invalid_geometries_before_repair": invalid_before,
        "invalid_geometries_after_clip": int((~roads.geometry.is_valid).sum()),
        "feature_rows": len(derived), "zero_road_length_cells": int(derived.road_length_km.eq(0).sum()),
        "major_road_distance_missing": int(derived.distance_to_major_road_m.isna().sum()),
        "road_length_km": float(derived.road_length_km.sum()),
        "density_min": float(derived.road_density_km_per_km2.min()),
        "density_max": float(derived.road_density_km_per_km2.max()),
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
