"""Extract DEM and categorical LCZ once for the Phase-11 spatial tranche."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import ee
import pandas as pd

from scripts.ee_fixed_grid import projected_ee_grid


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/phase11_tranche_tasks.json"
OUT = ROOT / "data/processed/phase11_static_tranche.parquet"


def frame(collection: ee.FeatureCollection) -> pd.DataFrame:
    return pd.DataFrame([feature["properties"] for feature in collection.getInfo()["features"]])


def main() -> int:
    ee.Initialize(project="urbancool-ai-huit-2026")
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    dem_collection = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1")
    dem = dem_collection.select("DEM").mosaic().reproject(crs="EPSG:32648", scale=30).rename("elevation_m")
    hem = dem_collection.select("HEM").mosaic().reproject(crs="EPSG:32648", scale=30).rename("dem_height_error_m")
    slope = ee.Terrain.slope(dem).rename("slope_deg")
    dem_image = dem.addBands(hem).addBands(slope)
    lcz = ee.ImageCollection("RUB/RUBCLIM/LCZ/global_lcz_map/latest").mosaic().select("LCZ_Filter")
    rows = []
    for region, spec in queue["slices"].items():
        print(f"static {region}: {spec['cell_count']} cells", flush=True)
        grid = projected_ee_grid(cell_ids=set(spec["cell_ids"]))
        dem_stats = frame(dem_image.reduceRegions(
            grid, ee.Reducer.mean().combine(ee.Reducer.median(), sharedInputs=True)
            .combine(ee.Reducer.stdDev(), sharedInputs=True).combine(ee.Reducer.count(), sharedInputs=True),
            30, "EPSG:32648", tileScale=4,
        ))
        dem_coverage = frame(dem.mask().unmask(0).rename("dem_coverage").reduceRegions(
            grid, ee.Reducer.mean(), 30, "EPSG:32648", tileScale=4,
        ))[["cell_id", "dem_coverage"]]
        lcz_stats = frame(lcz.reduceRegions(
            grid, ee.Reducer.mode().combine(ee.Reducer.frequencyHistogram(), sharedInputs=True),
            100, tileScale=4,
        ))
        lcz_coverage = frame(lcz.mask().unmask(0).rename("lcz_coverage").reduceRegions(
            grid, ee.Reducer.mean(), 100, tileScale=4,
        ))[["cell_id", "lcz_coverage"]]
        keep_dem = [name for name in dem_stats if name == "cell_id" or name.startswith(("elevation_m_", "dem_height_error_m_", "slope_deg_"))]
        keep_lcz = [name for name in lcz_stats if name == "cell_id" or name.startswith("LCZ_Filter_")]
        part = dem_stats[keep_dem].merge(dem_coverage, on="cell_id", how="left")
        part = part.merge(lcz_stats[keep_lcz], on="cell_id", how="left").merge(lcz_coverage, on="cell_id", how="left")
        part["representative_region"] = region
        rows.append(part)
    result = pd.concat(rows, ignore_index=True)
    result["dem_source"] = "COPERNICUS/DEM/GLO30_2024_1"
    result["dem_native_resolution_m"] = 30
    result["dem_missing"] = result.elevation_m_count.fillna(0).eq(0)
    result["lcz_source"] = "RUB/RUBCLIM/LCZ/global_lcz_map/latest"
    result["lcz_source_year"] = 2018
    result["lcz_missing"] = result.LCZ_Filter_mode.isna()
    result["static_export_status"] = "SAMPLE_VERIFIED"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUT, index=False)

    master_path = ROOT / "data/processed/grid_static_features.parquet"
    master = pd.read_parquet(master_path)
    update = result.set_index("cell_id")
    master = master.set_index("cell_id")
    for column in result.columns:
        if column in {"cell_id", "representative_region"}:
            continue
        master.loc[update.index, column] = update[column]
    master.loc[update.index, "dem_verified"] = ~update.dem_missing
    master.loc[update.index, "lcz_verified"] = ~update.lcz_missing
    master.loc[update.index, "static_export_status"] = "SAMPLE_VERIFIED"
    master.reset_index().to_parquet(master_path, index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": "STATIC_EXPORT_PARTIAL",
        "rows": int(len(result)), "unique_cells": int(result.cell_id.nunique()),
        "dem_valid": int((~result.dem_missing).sum()), "dem_missing": int(result.dem_missing.sum()),
        "lcz_valid": int((~result.lcz_missing).sum()), "lcz_missing": int(result.lcz_missing.sum()),
        "lcz_classes": sorted(int(value) for value in result.LCZ_Filter_mode.dropna().unique()),
        "full_grid_pending": int(master.static_export_status.eq("FULL_CITY_EXPORT_PENDING").sum()),
    }
    (ROOT / "reports/phase11_static_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
