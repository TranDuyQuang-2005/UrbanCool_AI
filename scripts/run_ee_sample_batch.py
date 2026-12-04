"""Run a synchronous, small Earth Engine pilot batch and compare Stage 05 data."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import ee
import numpy as np
import pandas as pd


def _features_to_frame(collection: ee.FeatureCollection) -> pd.DataFrame:
    info = collection.getInfo()
    return pd.DataFrame([feature["properties"] for feature in info["features"]])


def _prepare_landsat(image: ee.Image) -> ee.Image:
    clear = image.select("QA_PIXEL").bitwiseAnd(63).eq(0)
    unsaturated = image.select("QA_RADSAT").eq(0)
    mask = clear.And(unsaturated)
    lst = image.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("lst_c")
    sr = image.select(["SR_B3", "SR_B4", "SR_B5", "SR_B6"]).multiply(0.0000275).add(-0.2)
    green, red, nir, swir1 = [sr.select(name) for name in ["SR_B3", "SR_B4", "SR_B5", "SR_B6"]]
    ndvi = nir.subtract(red).divide(nir.add(red)).rename("ndvi")
    ndbi = swir1.subtract(nir).divide(swir1.add(nir)).rename("ndbi")
    mndwi = green.subtract(swir1).divide(green.add(swir1)).rename("mndwi")
    return lst.addBands([ndvi, ndbi, mndwi]).updateMask(mask).copyProperties(image, ["system:time_start"])


def _grid(aoi: ee.Geometry, cells: int) -> ee.FeatureCollection:
    projection = ee.Projection("EPSG:32648")

    def identify(feature):
        xy = feature.geometry().centroid(1).transform(projection, 1).coordinates()
        col = ee.Number(xy.get(0)).divide(500).floor()
        row = ee.Number(xy.get(1)).divide(500).floor()
        geometry = feature.geometry().intersection(aoi, ee.ErrorMargin(1))
        return ee.Feature(geometry, {
            "cell_id": col.format("%d").cat("_").cat(row.format("%d")),
            "area_m2": geometry.area(1),
        })

    return aoi.coveringGrid(projection, 500).map(identify).filter(ee.Filter.gte("area_m2", 125000)).sort("cell_id").limit(cells)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="urbancool-ai-huit-2026")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--month", type=int, default=1)
    parser.add_argument("--cells", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=Path("data/outputs/sample_batch"))
    args = parser.parse_args()
    ee.Initialize(project=args.project)

    aoi = ee.Geometry.Point([106.70, 10.78]).buffer(5000)
    grid = _grid(aoi, args.cells)
    start = ee.Date.fromYMD(args.year, args.month, 1)
    end = start.advance(1, "month")
    landsat_raw = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
        .filterBounds(aoi).filterDate(start, end)
        .filter(ee.Filter.eq("PROCESSING_LEVEL", "L2SP"))
    )
    landsat = landsat_raw.map(_prepare_landsat)
    dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(aoi).filterDate(start, end)
    era = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterBounds(aoi).filterDate(start, end)
    worldpop = (
        ee.ImageCollection("WorldPop/GP/100m/R2025A/v1/pop")
        .filter(ee.Filter.eq("country", "VNM"))
        .filter(ee.Filter.eq("year", args.year)).filterBounds(aoi)
    )
    source_counts = {
        "landsat": int(landsat_raw.size().getInfo()),
        "dynamic_world": int(dw.size().getInfo()),
        "worldpop": int(worldpop.size().getInfo()),
        "era5_land_monthly": int(era.size().getInfo()),
    }
    if min(source_counts.values()) < 1:
        raise RuntimeError(f"A required source is empty: {source_counts}")

    lst_obs = landsat.select("lst_c").count().unmask(0).rename("lst_obs")
    satellite = landsat.median().addBands(lst_obs)
    satellite = satellite.addBands(lst_obs.gte(1).toFloat().rename("frac_lst_valid"))
    satellite = satellite.addBands(lst_obs.gte(3).toFloat().rename("frac_obs_ge3"))
    dw_bands = ["water", "trees", "grass", "flooded_vegetation", "crops", "shrub_and_scrub", "built", "bare", "snow_and_ice"]
    dw_mean = dw.select(dw_bands).mean().rename([f"dw_{name}_prob" for name in dw_bands])
    dw_obs = dw.select("trees").count().unmask(0).rename("dw_obs")
    stack = satellite.addBands(dw_mean).addBands(dw_obs).addBands(dw_obs.gte(1).toFloat().rename("frac_dw_valid"))
    era_image = ee.Image(era.first())
    climate = era_image.select("temperature_2m").subtract(273.15).rename("era5_air_temp_c")
    climate = climate.addBands(era_image.select("total_precipitation_sum").multiply(1000).rename("era5_precip_mm"))
    stack = stack.addBands(climate)

    reduced = stack.reduceRegions(
        collection=grid, reducer=ee.Reducer.mean(), crs="EPSG:32648", scale=30, tileScale=4
    )
    frame = _features_to_frame(reduced)
    population_image = ee.Image(worldpop.first()).select("population")
    pop_projection = population_image.projection()
    population = population_image.reduceRegions(
        collection=grid,
        reducer=ee.Reducer.sum().combine(reducer2=ee.Reducer.count(), sharedInputs=True),
        crs=pop_projection,
        scale=pop_projection.nominalScale(),
        tileScale=4,
    )
    pop_frame = _features_to_frame(population)[["cell_id", "sum", "count"]].rename(
        columns={"sum": "population", "count": "population_valid_pixels"}
    )
    frame = frame.merge(pop_frame, on="cell_id", how="left", validate="one_to_one")
    frame["year"] = args.year
    frame["month"] = args.month
    frame["landsat_scenes"] = source_counts["landsat"]
    frame["dw_scenes"] = source_counts["dynamic_world"]
    frame = frame.rename(columns={"dw_trees_prob": "tree_prob", "dw_built_prob": "built_prob"})
    frame = frame.sort_values("cell_id").reset_index(drop=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"ee_sample_{args.year}_{args.month:02d}.csv"
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
    bundled = pd.read_csv("data/UrbanCool_2022_2025_Integrated_Audited.csv")
    reference = bundled[(bundled.year == args.year) & (bundled.month == args.month)]
    comparison = frame.merge(reference, on=["cell_id", "year", "month"], suffixes=("_new", "_stage05"))
    compare_columns = ["lst_c", "tree_prob", "built_prob", "population"]
    differences = {}
    for column in compare_columns:
        new = pd.to_numeric(comparison[f"{column}_new"], errors="coerce")
        old = pd.to_numeric(comparison[f"{column}_stage05"], errors="coerce")
        delta = (new - old).abs()
        differences[column] = {
            "paired_non_null": int((new.notna() & old.notna()).sum()),
            "mean_absolute_difference": None if delta.dropna().empty else float(delta.mean()),
            "max_absolute_difference": None if delta.dropna().empty else float(delta.max()),
        }
    comparison.to_csv(args.output_dir / f"pilot_comparison_{args.year}_{args.month:02d}.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "status": "COMPLETED_SYNC_LOCAL_EXPORT",
        "distinction": "Server-side reductions were retrieved and written locally; no Drive/Cloud batch Export task was submitted.",
        "project": args.project,
        "year": args.year,
        "month": args.month,
        "requested_cells": args.cells,
        "output_rows": len(frame),
        "unique_cell_ids": int(frame.cell_id.nunique()),
        "source_counts": source_counts,
        "output_csv": str(csv_path),
        "stage05_reference_rows_matched": len(comparison),
        "absolute_differences": differences,
        "missing_values": {key: int(value) for key, value in frame.isna().sum().items() if value},
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.output_dir / "sample_batch_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

