"""Build a transparent static-feature table with a bounded EE-verified sample."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd

from scripts.ee_fixed_grid import projected_ee_grid
from scripts.run_phase10_sample import representative_ids


ROOT = Path(__file__).resolve().parents[1]
PROJECT = "urbancool-ai-huit-2026"


def to_frame(collection: ee.FeatureCollection) -> pd.DataFrame:
    return pd.DataFrame([item["properties"] for item in collection.getInfo()["features"]])


def main() -> int:
    ee.Initialize(project=PROJECT)
    ids = representative_ids()
    sample_grid = projected_ee_grid(cell_ids=set(ids))

    dem_collection = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").filterBounds(sample_grid.geometry())
    dem = dem_collection.select("DEM").mosaic().reproject(crs="EPSG:32648", scale=30).rename("elevation_m")
    slope = ee.Terrain.slope(dem).rename("slope_deg")
    dem_stats = dem.addBands(slope).reduceRegions(
        sample_grid,
        ee.Reducer.mean().combine(ee.Reducer.median(), sharedInputs=True).combine(
            ee.Reducer.stdDev(), sharedInputs=True
        ),
        30, "EPSG:32648", tileScale=4,
    )

    lcz_collection = ee.ImageCollection("RUB/RUBCLIM/LCZ/global_lcz_map/latest").filterBounds(sample_grid.geometry())
    lcz = lcz_collection.mosaic().select(["LCZ_Filter", "LCZ_Probability"])
    lcz_stats = lcz.reduceRegions(
        sample_grid,
        ee.Reducer.mode().combine(ee.Reducer.mean(), sharedInputs=True),
        100, tileScale=4,
    )
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    cover_stats = worldcover.reduceRegions(sample_grid, ee.Reducer.mode(), 10, tileScale=4)

    sample = to_frame(dem_stats)[["cell_id", "elevation_m_mean", "elevation_m_median", "elevation_m_stdDev", "slope_deg_mean"]]
    lcz_frame = to_frame(lcz_stats)[["cell_id", "LCZ_Filter_mode", "LCZ_Probability_mean"]]
    cover_frame = to_frame(cover_stats)[["cell_id", "mode"]].rename(columns={"mode": "worldcover_2021_mode"})
    sample = sample.merge(lcz_frame, on="cell_id", how="left").merge(cover_frame, on="cell_id", how="left")

    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet").drop(columns="geometry")
    static = grid.merge(sample, on="cell_id", how="left")
    static["dem_source"] = "COPERNICUS/DEM/GLO30_2024_1"
    static["dem_verified"] = static.cell_id.isin(ids) & static.elevation_m_mean.notna()
    static["lcz_source"] = "RUB/RUBCLIM/LCZ/global_lcz_map/latest"
    static["lcz_nominal_year"] = 2018
    static["lcz_verified"] = static.cell_id.isin(ids) & static.LCZ_Filter_mode.notna()
    static["roads_source"] = pd.NA
    static["road_density_km_per_km2"] = pd.NA
    static["distance_to_major_road_m"] = pd.NA
    static["roads_status"] = "INPUT_SNAPSHOT_NOT_PROVIDED"
    static["static_export_status"] = static.cell_id.map(
        lambda value: "BOUNDED_SAMPLE_VERIFIED" if value in ids else "FULL_CITY_EXPORT_PENDING"
    )
    out_dir = ROOT / "data/processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    static.to_parquet(out_dir / "grid_static_features.parquet", index=False)

    validation_dir = ROOT / "data/validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    validation = sample[["cell_id", "worldcover_2021_mode"]].copy()
    validation["reference_source"] = "ESA WorldCover 2021 v200 (stratification candidate only)"
    validation["is_independent_ground_truth"] = False
    validation["review_status"] = "PENDING_INDEPENDENT_REVIEW"
    validation["validation_status"] = "VALIDATION_DATA_PENDING"
    validation.to_parquet(validation_dir / "landcover_validation.parquet", index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "FULL_GRID_SCHEMA_WITH_12_CELL_EE_SAMPLE",
        "rows": int(len(static)), "sample_cells": len(ids),
        "dem_sample_valid": int(sample.elevation_m_mean.notna().sum()),
        "lcz_sample_valid": int(sample.LCZ_Filter_mode.notna().sum()),
        "roads_status": "INPUT_SNAPSHOT_NOT_PROVIDED",
        "landcover_validation_status": "VALIDATION_DATA_PENDING",
    }
    (ROOT / "reports/static_sample_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
