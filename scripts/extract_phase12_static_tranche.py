"""Extract one audited static tranche outside all previously verified cells."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd

from scripts.ee_fixed_grid import projected_ee_grid


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data/processed/grid_static_features.parquet"
OUT = ROOT / "data/processed/phase12_static_tranche.parquet"
SELECTION = ROOT / "data/outputs/phase12_static_selection.json"
SUMMARY = ROOT / "reports/phase12_static_summary.json"


def remote_frame(collection: ee.FeatureCollection) -> pd.DataFrame:
    return pd.DataFrame([feature["properties"] for feature in collection.getInfo()["features"]])


def select_tranche(limit: int = 300) -> dict:
    master = pd.read_parquet(MASTER)
    pending_ids = set(master.loc[master.static_export_status.eq("FULL_CITY_EXPORT_PENDING"), "cell_id"].astype(str))
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    grid["cell_id"] = grid.cell_id.astype(str)
    grid["export_tile_id"] = "T" + (grid.grid_col // 40).astype(str) + "_" + (grid.grid_row // 40).astype(str)
    candidates = grid[grid.cell_id.isin(pending_ids)].copy()
    counts = candidates.groupby("export_tile_id").size().sort_values(ascending=False)
    if counts.empty:
        raise RuntimeError("No pending static cells remain")
    tile_id = str(counts.index[0])
    selected = candidates[candidates.export_tile_id.eq(tile_id)].sort_values(["grid_row", "grid_col", "cell_id"]).head(limit)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rule": "first cell_id order in largest existing spatial tile among FULL_CITY_EXPORT_PENDING cells",
        "export_tile_id": tile_id,
        "cell_count": len(selected),
        "cell_ids": selected.cell_id.tolist(),
        "previously_verified_overlap": 0,
    }
    SELECTION.parent.mkdir(parents=True, exist_ok=True)
    SELECTION.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    selection = json.loads(SELECTION.read_text(encoding="utf-8")) if SELECTION.exists() else select_tranche()
    ee.Initialize(project="urbancool-ai-huit-2026")
    grid = projected_ee_grid(cell_ids=set(selection["cell_ids"]))
    dem_collection = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1")
    dem = dem_collection.select("DEM").mosaic().reproject(crs="EPSG:32648", scale=30).rename("elevation_m")
    hem = dem_collection.select("HEM").mosaic().reproject(crs="EPSG:32648", scale=30).rename("dem_height_error_m")
    slope = ee.Terrain.slope(dem).rename("slope_deg")
    dem_image = dem.addBands(hem).addBands(slope)
    lcz = ee.ImageCollection("RUB/RUBCLIM/LCZ/global_lcz_map/latest").mosaic().select("LCZ_Filter")

    dem_stats = remote_frame(dem_image.reduceRegions(
        grid, ee.Reducer.mean().combine(ee.Reducer.median(), sharedInputs=True)
        .combine(ee.Reducer.stdDev(), sharedInputs=True).combine(ee.Reducer.count(), sharedInputs=True),
        30, "EPSG:32648", tileScale=4,
    ))
    dem_coverage = remote_frame(dem.mask().unmask(0).rename("dem_coverage").reduceRegions(
        grid, ee.Reducer.mean(), 30, "EPSG:32648", tileScale=4,
    ))
    if "mean" in dem_coverage and "dem_coverage" not in dem_coverage:
        dem_coverage.rename(columns={"mean": "dem_coverage"}, inplace=True)
    lcz_stats = remote_frame(lcz.reduceRegions(
        grid, ee.Reducer.mode().combine(ee.Reducer.frequencyHistogram(), sharedInputs=True), 100, tileScale=4,
    ))
    if "mode" in lcz_stats and "LCZ_Filter_mode" not in lcz_stats:
        lcz_stats.rename(columns={"mode": "LCZ_Filter_mode"}, inplace=True)
    if "histogram" in lcz_stats and "LCZ_Filter_histogram" not in lcz_stats:
        lcz_stats.rename(columns={"histogram": "LCZ_Filter_histogram"}, inplace=True)
    lcz_coverage = remote_frame(lcz.mask().unmask(0).rename("lcz_coverage").reduceRegions(
        grid, ee.Reducer.mean(), 100, tileScale=4,
    ))
    if "mean" in lcz_coverage and "lcz_coverage" not in lcz_coverage:
        lcz_coverage.rename(columns={"mean": "lcz_coverage"}, inplace=True)

    keep_dem = [c for c in dem_stats if c == "cell_id" or c.startswith(("elevation_m_", "dem_height_error_m_", "slope_deg_"))]
    keep_lcz = [c for c in lcz_stats if c == "cell_id" or c.startswith("LCZ_Filter_")]
    result = dem_stats[keep_dem].merge(dem_coverage[["cell_id", "dem_coverage"]], on="cell_id", how="left")
    result = result.merge(lcz_stats[keep_lcz], on="cell_id", how="left").merge(lcz_coverage[["cell_id", "lcz_coverage"]], on="cell_id", how="left")
    if len(result) != selection["cell_count"] or result.cell_id.astype(str).nunique() != selection["cell_count"]:
        raise ValueError("Static tranche row/cell count mismatch")
    result["cell_id"] = result.cell_id.astype(str)
    result["export_tile_id"] = selection["export_tile_id"]
    result["dem_source"] = "COPERNICUS/DEM/GLO30_2024_1"
    result["dem_native_resolution_m"] = 30
    result["dem_missing"] = result.elevation_m_count.fillna(0).eq(0)
    result["lcz_source"] = "RUB/RUBCLIM/LCZ/global_lcz_map/latest"
    result["lcz_source_year"] = 2018
    result["lcz_missing"] = result.LCZ_Filter_mode.isna()
    result["static_export_status"] = "PHASE12_TRANCHE_VERIFIED"
    result.to_parquet(OUT, index=False)

    master = pd.read_parquet(MASTER).set_index("cell_id")
    update = result.set_index("cell_id")
    if not set(update.index).issubset(master.index):
        raise ValueError("Static tranche contains cells outside master grid")
    for column in result.columns:
        if column in {"cell_id", "export_tile_id"}:
            continue
        master.loc[update.index, column] = update[column]
    master.loc[update.index, "dem_verified"] = ~update.dem_missing
    master.loc[update.index, "lcz_verified"] = ~update.lcz_missing
    master.loc[update.index, "static_export_status"] = "PHASE12_TRANCHE_VERIFIED"
    master.reset_index().to_parquet(MASTER, index=False)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "STATIC_EXPORT_PARTIAL",
        "tile": selection["export_tile_id"],
        "rows": len(result),
        "unique_cells": result.cell_id.nunique(),
        "prior_verified_overlap": selection["previously_verified_overlap"],
        "dem_valid": int((~result.dem_missing).sum()),
        "dem_missing": int(result.dem_missing.sum()),
        "lcz_valid": int((~result.lcz_missing).sum()),
        "lcz_missing": int(result.lcz_missing.sum()),
        "full_grid_pending": int(master.static_export_status.eq("FULL_CITY_EXPORT_PENDING").sum()),
    }
    SUMMARY.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
