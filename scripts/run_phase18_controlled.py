"""Controlled Phase 18 Earth Engine execution (maximum 20 logical tasks).

Authorized scope:
* four observed qa_5 monthly tasks for the frozen 500 cells in 2025-01/04/07/10;
* sixteen scene-aligned tasks (target, ERA5, S1 and S2 for the same periods/cells).

The runner is resumable and refuses any task outside the linked Phase 18
preparation manifests.  It never opens 2026, expands to the 2,000-cell tranche,
exports rasters, changes the master, or trains a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import ee
import geopandas as gpd
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROJECT = "urbancool-ai-huit-2026"
PREP = ROOT / "reports" / "phase18_preparation"
OUT = ROOT / "reports" / "phase18_execution"
RAW = OUT / "raw_tasks"
GRID_PATH = ROOT / "data" / "spatial" / "hcm_2025_grid_500m.parquet"
BOUNDARY_PATH = ROOT / "data" / "spatial" / "hcm_2025_boundary.parquet"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
P17_REGISTRY = ROOT / "data" / "pilot" / "phase17_data_recovery" / "gee_task_registry.json"
ASSET_FOLDER = f"projects/{PROJECT}/assets/phase18_controlled"
REGISTRY = OUT / "phase18_task_registry.json"
STATE = OUT / "phase18_execution_state.json"
PERIODS = [(2025, 1), (2025, 4), (2025, 7), (2025, 10)]
MAX_TASKS = 20
MAX_ACTIVE = 2
MAX_ATTEMPTS = 3
QA5_K = 5.0
TERMINAL = {"QC_COMPLETED", "FAILED_BLOCKED"}
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    def clean(item):
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, np.integer):
            return int(item)
        if isinstance(item, np.floating):
            item = float(item)
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, np.bool_):
            return bool(item)
        return item

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    temp.replace(path)


def initialize() -> None:
    ee.Initialize(project=PROJECT)


def month_bounds(year: int, month: int):
    start = ee.Date.fromYMD(year, month, 1)
    return start, start.advance(1, "month")


def asset_exists(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except Exception:
        return False


def ensure_asset_folder() -> None:
    if not asset_exists(ASSET_FOLDER):
        ee.data.createAsset({"type": "FOLDER"}, ASSET_FOLDER)


def verify_preparation_locks() -> dict:
    observed = read_json(PREP / "observed_lst_tranche_manifest.json")
    aligned = read_json(PREP / "scene_aligned_gee_manifest.json")
    observed_ids = [str(x["cell_id"]) for x in observed["canary"]["records"]]
    aligned_sampling = read_json(PREP / "scene_aligned_sampling_manifest.json")
    aligned_ids = [str(x["cell_id"]) for x in aligned_sampling["existing_cells"]]
    checks = {
        "master_sha256": sha256(MASTER) == EXPECTED_MASTER,
        "observed_500_unique": len(observed_ids) == len(set(observed_ids)) == 500,
        "aligned_500_unique": len(aligned_ids) == len(set(aligned_ids)) == 500,
        "shared_scope": set(observed_ids) == set(aligned_ids),
        "observed_not_previously_submitted": observed["submitted"] is False,
        "aligned_not_previously_submitted": aligned["submitted"] is False,
        "authorized_periods": aligned["scope"]["period_windows"] == ["2025-01", "2025-04", "2025-07", "2025-10"],
        "authorized_max_tasks": observed["canary"]["logical_tasks"] + aligned["logical_tasks"] == MAX_TASKS,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Phase 18 preparation lock failure: {checks}")
    return {"checks": checks, "cell_ids": observed_ids}


def load_local_clipped_grid() -> gpd.GeoDataFrame:
    locks = verify_preparation_locks()
    ids = locks["cell_ids"]
    grid = gpd.read_parquet(GRID_PATH)
    grid["cell_id"] = grid.cell_id.astype(str)
    grid = grid[grid.cell_id.isin(ids)].copy().to_crs(32648)
    boundary = gpd.read_parquet(BOUNDARY_PATH).to_crs(32648).geometry.union_all()
    grid["full_geometry"] = grid.geometry
    grid["geometry"] = grid.geometry.intersection(boundary)
    grid["analysis_geometry_area_m2"] = grid.geometry.area
    grid["actual_boundary_ratio"] = grid.analysis_geometry_area_m2 / grid.cell_area_m2
    grid["full_geometry_hash"] = grid.full_geometry.apply(lambda g: hashlib.sha256(g.wkb).hexdigest().upper())
    grid["analysis_geometry_hash"] = grid.geometry.apply(lambda g: hashlib.sha256(g.wkb).hexdigest().upper())
    grid["geometry_valid"] = grid.geometry.is_valid
    grid["geometry_empty"] = grid.geometry.is_empty
    order = {cell_id: i for i, cell_id in enumerate(ids)}
    grid["_order"] = grid.cell_id.map(order)
    grid = grid.sort_values("_order")
    if len(grid) != 500 or grid.cell_id.nunique() != 500:
        raise RuntimeError(f"Clipped grid join failure: rows={len(grid)} unique={grid.cell_id.nunique()}")
    if not grid.geometry_valid.all() or grid.geometry_empty.any():
        raise RuntimeError("Invalid or empty clipped analysis geometry")
    delta = (grid.analysis_geometry_area_m2 - grid.boundary_intersection_m2).abs()
    if float(delta.max()) > 0.05:
        raise RuntimeError(f"Clipped geometry area mismatch, max delta={delta.max()}")
    return grid


def load_ee_grids():
    grid = load_local_clipped_grid().to_crs(4326)
    features = []
    centroids = []
    for row in grid.itertuples(index=False):
        props = {
            "cell_id": row.cell_id,
            "former_region": str(row.former_region),
            "spatial_block_id": str(row.spatial_block_id),
            "is_boundary_cell": bool(row.is_boundary_cell),
            "full_cell_area_m2": float(row.cell_area_m2),
            "analysis_geometry_area_m2": float(row.analysis_geometry_area_m2),
            "boundary_intersection_ratio": float(row.actual_boundary_ratio),
            "full_geometry_hash": row.full_geometry_hash,
            "analysis_geometry_hash": row.analysis_geometry_hash,
        }
        geom = ee.Geometry(row.geometry.__geo_interface__, proj="EPSG:4326", geodesic=False)
        features.append(ee.Feature(geom, props))
        centroids.append(ee.Feature(geom.centroid(1), props))
    return ee.FeatureCollection(features), ee.FeatureCollection(centroids)


def landsat_collection(grid: ee.FeatureCollection, year: int, month: int, processing_level: str | None = "L2SP"):
    start, end = month_bounds(year, month)
    coll = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
        .filterBounds(grid.geometry())
        .filterDate(start, end)
    )
    return coll.filter(ee.Filter.eq("PROCESSING_LEVEL", processing_level)) if processing_level else coll


def qa5_image(image: ee.Image) -> ee.Image:
    qa = image.select("QA_PIXEL")
    base = qa.bitwiseAnd(63).eq(0).And(image.select("QA_RADSAT").eq(0)).And(image.select("ST_B10").gt(0))
    qa5 = base.And(image.select("ST_QA").multiply(0.01).lte(QA5_K))
    lst = image.select("ST_B10").multiply(0.00341802).add(149).subtract(273.15)
    return ee.Image(
        lst.updateMask(qa5).rename("qa5_lst_c")
        .addBands(qa5.unmask(0).rename("qa5_valid"))
        .addBands(image.select("ST_B10").mask().unmask(0).rename("source_coverage"))
        .copyProperties(
            image,
            [
                "system:id", "system:time_start", "SPACECRAFT_ID", "PROCESSING_LEVEL",
                "LANDSAT_PRODUCT_ID", "WRS_PATH", "WRS_ROW", "COLLECTION_CATEGORY",
                "COLLECTION_NUMBER", "PROCESSING_SOFTWARE_VERSION",
            ],
        )
    )


def safe_property(image: ee.Image, name: str, fallback="UNKNOWN"):
    return ee.Algorithms.If(image.propertyNames().contains(name), image.get(name), fallback)


def clean_export_geometry(feature: ee.Feature, **props):
    feature = ee.Feature(feature)
    return ee.Feature(feature.geometry().centroid(1), feature.toDictionary()).set(props)


def monthly_feature(feature: ee.Feature, prepared: ee.ImageCollection, raw: ee.ImageCollection, year: int, month: int):
    feature = ee.Feature(feature)
    median = prepared.select("qa5_lst_c").median()
    obs = prepared.select("qa5_lst_c").count().rename("valid_observation_count")
    valid = median.mask().rename("valid_mask")
    source = prepared.select("source_coverage").max().gt(0).rename("source_mask")
    area = ee.Image.pixelArea()
    sums = ee.Image.cat([
        median.multiply(area).rename("weighted_lst_area_c_m2"),
        area.updateMask(valid).rename("valid_pixel_area_m2"),
        area.updateMask(source).rename("scene_covered_area_m2"),
        area.rename("rasterized_support_area_m2"),
        obs.multiply(area).rename("obs_area_count_m2"),
    ]).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=feature.geometry(), crs="EPSG:32648", scale=30,
        maxPixels=1_000_000, bestEffort=False, tileScale=4,
    )
    prior_mean = median.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=feature.geometry(), crs="EPSG:32648", scale=30,
        maxPixels=1_000_000, bestEffort=False, tileScale=4,
    ).get("qa5_lst_c")
    valid_area = ee.Number(ee.Algorithms.If(sums.get("valid_pixel_area_m2"), sums.get("valid_pixel_area_m2"), 0))
    weighted_sum = ee.Number(ee.Algorithms.If(sums.get("weighted_lst_area_c_m2"), sums.get("weighted_lst_area_c_m2"), 0))
    weighted_lst = ee.Algorithms.If(valid_area.gt(0), weighted_sum.divide(valid_area), None)
    analysis_area = ee.Number(feature.get("analysis_geometry_area_m2"))
    raster_area = ee.Number(ee.Algorithms.If(sums.get("rasterized_support_area_m2"), sums.get("rasterized_support_area_m2"), 0))
    covered_area = ee.Number(ee.Algorithms.If(sums.get("scene_covered_area_m2"), sums.get("scene_covered_area_m2"), 0))
    obs_area = ee.Number(ee.Algorithms.If(sums.get("obs_area_count_m2"), sums.get("obs_area_count_m2"), 0))
    props = {
        "row_kind": "OBSERVED_MONTHLY_QA5",
        "year": year,
        "month": month,
        "qa_profile": "qa_5",
        "aggregation": "PIXEL_TEMPORAL_MEDIAN_THEN_EXPLICIT_PIXEL_AREA_WEIGHTED_SPATIAL_MEAN",
        "observed_lst_qa5_c": weighted_lst,
        "previous_reducer_mean_c": prior_mean,
        "valid_pixel_area_m2": valid_area,
        "scene_covered_area_m2": covered_area,
        "rasterized_support_area_m2": raster_area,
        "valid_fraction_analysis_geometry": ee.Algorithms.If(analysis_area.gt(0), valid_area.divide(analysis_area), None),
        "scene_coverage_fraction_analysis_geometry": ee.Algorithms.If(analysis_area.gt(0), covered_area.divide(analysis_area), None),
        "raster_support_fraction_analysis_geometry": ee.Algorithms.If(analysis_area.gt(0), raster_area.divide(analysis_area), None),
        "valid_observation_count_area_mean": ee.Algorithms.If(valid_area.gt(0), obs_area.divide(valid_area), None),
        "scene_count_l2sp": raw.size(),
        "scene_ids": raw.aggregate_array("system:id").join("|"),
        "product_ids": raw.aggregate_array("LANDSAT_PRODUCT_ID").join("|"),
        "processing_versions": raw.aggregate_array("PROCESSING_SOFTWARE_VERSION").distinct().join("|"),
    }
    return clean_export_geometry(feature, **props)


def observed_monthly_task(grid: ee.FeatureCollection, year: int, month: int):
    raw = landsat_collection(grid, year, month, "L2SP")
    prepared = raw.map(qa5_image)
    return grid.map(lambda feature: monthly_feature(feature, prepared, raw, year, month))


def scene_target_rows(grid: ee.FeatureCollection, scene_ids: list[str], year: int, month: int):
    outputs = []
    for scene_id in scene_ids:
        image = ee.Image(scene_id)
        prepared = qa5_image(image)
        lst = prepared.select("qa5_lst_c")
        valid = lst.mask()
        source = prepared.select("source_coverage").gt(0)
        area = ee.Image.pixelArea()
        image_time = ee.Date(image.get("system:time_start"))

        def one(feature):
            feature = ee.Feature(feature)
            sums = ee.Image.cat([
                lst.multiply(area).rename("weighted_lst_area_c_m2"),
                area.updateMask(valid).rename("valid_pixel_area_m2"),
                area.updateMask(source).rename("source_covered_area_m2"),
                valid.unmask(0).rename("valid_pixel_count"),
                source.unmask(0).rename("source_pixel_count"),
            ]).reduceRegion(
                reducer=ee.Reducer.sum(), geometry=feature.geometry(), crs="EPSG:32648", scale=30,
                maxPixels=1_000_000, bestEffort=False, tileScale=4,
            )
            valid_area = ee.Number(ee.Algorithms.If(sums.get("valid_pixel_area_m2"), sums.get("valid_pixel_area_m2"), 0))
            covered_area = ee.Number(ee.Algorithms.If(sums.get("source_covered_area_m2"), sums.get("source_covered_area_m2"), 0))
            weighted_sum = ee.Number(ee.Algorithms.If(sums.get("weighted_lst_area_c_m2"), sums.get("weighted_lst_area_c_m2"), 0))
            target = ee.Algorithms.If(valid_area.gt(0), weighted_sum.divide(valid_area), None)
            props = {
                "row_kind": "SCENE_TARGET_QA5",
                "year": year,
                "month": month,
                "scene_id": scene_id,
                "acquisition_time_ms": image.get("system:time_start"),
                "acquisition_datetime_utc": image_time.format("YYYY-MM-dd'T'HH:mm:ss.SSS'Z'"),
                "scene_aligned_lst_spatial_mean_c": target,
                "valid_area_m2": valid_area,
                "source_covered_area_m2": covered_area,
                "valid_pixel_count": sums.get("valid_pixel_count"),
                "source_pixel_count": sums.get("source_pixel_count"),
                "source_intersects_cell": covered_area.gt(0),
                "qa_profile": "qa_5",
                "estimand": "SCENE_QA5_PIXEL_AREA_WEIGHTED_SPATIAL_MEAN_BOUNDARY_CLIPPED",
                "sensor": safe_property(image, "SPACECRAFT_ID"),
                "processing_level": safe_property(image, "PROCESSING_LEVEL"),
                "product_id": safe_property(image, "LANDSAT_PRODUCT_ID"),
                "processing_version": safe_property(image, "PROCESSING_SOFTWARE_VERSION"),
                "wrs_path": safe_property(image, "WRS_PATH"),
                "wrs_row": safe_property(image, "WRS_ROW"),
            }
            return clean_export_geometry(feature, **props)

        outputs.append(grid.map(one))
    return ee.FeatureCollection(outputs).flatten()


def era5_scene_rows(centroids: ee.FeatureCollection, scene_ids: list[str], year: int, month: int):
    outputs = []
    collection = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
    state_names = [
        "skin_temperature", "temperature_2m", "dewpoint_temperature_2m",
        "volumetric_soil_water_layer_1", "u_component_of_wind_10m", "v_component_of_wind_10m",
    ]
    for scene_id in scene_ids:
        landsat = ee.Image(scene_id)
        timestamp = ee.Date(landsat.get("system:time_start"))
        before = ee.Image(collection.filterDate(timestamp.advance(-3, "hour"), timestamp).sort("system:time_start", False).first())
        after = ee.Image(collection.filterDate(timestamp, timestamp.advance(3, "hour")).sort("system:time_start").first())
        before_t = ee.Date(before.get("system:time_start"))
        after_t = ee.Date(after.get("system:time_start"))
        total_ms = after_t.millis().subtract(before_t.millis())
        after_weight = ee.Number(timestamp.millis().subtract(before_t.millis())).divide(total_ms)
        before_weight = ee.Number(1).subtract(after_weight)
        before_states = before.select(state_names)
        after_states = after.select(state_names)
        interpolated = before_states.multiply(before_weight).add(after_states.multiply(after_weight))
        cutoff_states = before_states
        # Hourly accumulations are interval values.  Use only completed intervals
        # whose image valid time is not after the Landsat cutoff.
        precip_1h = before.select("total_precipitation_hourly").rename("era5_precip_prior_1h_m")
        solar_1h = before.select("surface_solar_radiation_downwards_hourly").rename("era5_solar_prior_1h_j_m2")
        hist6 = collection.filterDate(timestamp.advance(-6, "hour"), timestamp)
        hist24 = collection.filterDate(timestamp.advance(-24, "hour"), timestamp)
        precip_6h = hist6.select("total_precipitation_hourly").sum().rename("era5_precip_prior_6h_m")
        precip_24h = hist24.select("total_precipitation_hourly").sum().rename("era5_precip_prior_24h_m")

        def named_states(image, suffix):
            image = ee.Image(image)
            u = image.select("u_component_of_wind_10m")
            v = image.select("v_component_of_wind_10m")
            return ee.Image.cat([
                image.select("skin_temperature").subtract(273.15).rename(f"era5_skin_{suffix}_c"),
                image.select("temperature_2m").subtract(273.15).rename(f"era5_air2m_{suffix}_c"),
                image.select("dewpoint_temperature_2m").subtract(273.15).rename(f"era5_dewpoint2m_{suffix}_c"),
                image.select("volumetric_soil_water_layer_1").rename(f"era5_soil_water_l1_{suffix}"),
                u.pow(2).add(v.pow(2)).sqrt().rename(f"era5_wind10m_{suffix}_ms"),
            ])

        values = named_states(interpolated, "retrospective_interp").addBands(named_states(cutoff_states, "cutoff"))
        values = values.addBands([precip_1h, precip_6h, precip_24h, solar_1h])
        native = before.select("skin_temperature").projection()
        pixels = ee.Image.pixelCoordinates(native).rename(["era5_native_pixel_x", "era5_native_pixel_y"])
        values = values.addBands(pixels)
        reduced = values.reduceRegions(
            collection=centroids, reducer=ee.Reducer.first(), crs=native, scale=11132, tileScale=4,
        )
        before_offset = ee.Number(timestamp.difference(before_t, "minute"))
        after_offset = ee.Number(after_t.difference(timestamp, "minute"))
        outputs.append(reduced.map(lambda feature: clean_export_geometry(
            feature,
            row_kind="SCENE_ERA5_ALIGNED", year=year, month=month, scene_id=scene_id,
            acquisition_time_ms=landsat.get("system:time_start"),
            acquisition_datetime_utc=timestamp.format("YYYY-MM-dd'T'HH:mm:ss.SSS'Z'"),
            era5_cutoff_time_ms=before.get("system:time_start"),
            era5_after_time_ms=after.get("system:time_start"),
            era5_cutoff_offset_minutes=before_offset,
            era5_after_offset_minutes=after_offset,
            era5_interpolation_after_weight=after_weight,
            era5_cutoff_compliant=True,
            era5_reanalysis_availability_at_historical_issue_time="UNVERIFIED",
            accumulation_semantics="CATALOG_HOURLY_INTERVALS_ENDING_NO_LATER_THAN_CUTOFF",
            precip_6h_image_count=hist6.size(), precip_24h_image_count=hist24.size(),
        )))
    return ee.FeatureCollection(outputs).flatten()


def s1_scene_rows(grid: ee.FeatureCollection, scene_ids: list[str], year: int, month: int):
    outputs = []
    base = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(grid.geometry())
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    for scene_id in scene_ids:
        landsat = ee.Image(scene_id)
        timestamp = ee.Date(landsat.get("system:time_start"))
        window = base.filterDate(timestamp.advance(-30, "day"), timestamp)
        bands = []
        counts = {}
        latest_times = {}
        for orbit, label in [("ASCENDING", "asc"), ("DESCENDING", "desc")]:
            coll = window.filter(ee.Filter.eq("orbitProperties_pass", orbit))

            def prep(image):
                image = ee.Image(image)
                vv = image.select("VV")
                vh = image.select("VH")
                time_band = ee.Image.constant(image.get("system:time_start")).toDouble().updateMask(vv.mask()).rename(f"s1_latest_time_{label}_ms")
                return ee.Image.cat([
                    vv.rename(f"s1_vv_{label}_db"), vh.rename(f"s1_vh_{label}_db"),
                    vv.subtract(vh).rename(f"s1_vv_minus_vh_{label}_db"),
                    image.select("angle").rename(f"s1_angle_{label}_deg"), time_band,
                ])

            prepared = coll.map(prep)
            latest = prepared.select(f"s1_latest_time_{label}_ms").max()
            age = ee.Image.constant(landsat.get("system:time_start")).subtract(latest).divide(3_600_000).rename(f"s1_age_{label}_hours")
            bands.extend([
                prepared.select(f"s1_vv_{label}_db").median(), prepared.select(f"s1_vh_{label}_db").median(),
                prepared.select(f"s1_vv_minus_vh_{label}_db").median(), prepared.select(f"s1_angle_{label}_deg").mean(),
                prepared.select(f"s1_vv_{label}_db").count().toFloat().rename(f"s1_obs_{label}"), age,
            ])
            counts[label] = coll.size()
            latest_times[label] = ee.Algorithms.If(coll.size().gt(0), coll.aggregate_max("system:time_start"), None)
        image = ee.Image.cat(bands)
        reduced = image.reduceRegions(collection=grid, reducer=ee.Reducer.mean(), crs="EPSG:32648", scale=20, tileScale=4)
        outputs.append(reduced.map(lambda feature: clean_export_geometry(
            feature, row_kind="SCENE_S1_PRE_SCENE", year=year, month=month, scene_id=scene_id,
            acquisition_time_ms=landsat.get("system:time_start"),
            acquisition_datetime_utc=timestamp.format("YYYY-MM-dd'T'HH:mm:ss.SSS'Z'"),
            s1_window_start_utc=timestamp.advance(-30, "day").format("YYYY-MM-dd'T'HH:mm:ss.SSS'Z'"),
            s1_window_end_exclusive_utc=timestamp.format("YYYY-MM-dd'T'HH:mm:ss.SSS'Z'"),
            s1_asc_collection_count=counts["asc"], s1_desc_collection_count=counts["desc"],
            s1_latest_asc_time_ms=latest_times["asc"], s1_latest_desc_time_ms=latest_times["desc"],
            post_scene_observations_allowed=False,
        )))
    return ee.FeatureCollection(outputs).flatten()


def s2_scene_rows(grid: ee.FeatureCollection, scene_ids: list[str], year: int, month: int):
    outputs = []
    base = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(grid.geometry())
    for scene_id in scene_ids:
        landsat = ee.Image(scene_id)
        timestamp = ee.Date(landsat.get("system:time_start"))
        raw = base.filterDate(timestamp.advance(-30, "day"), timestamp)

        def prep(image):
            image = ee.Image(image)
            scl = image.select("SCL")
            clear = scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
            green = image.select("B3").multiply(0.0001)
            red = image.select("B4").multiply(0.0001)
            nir = image.select("B8").multiply(0.0001)
            swir = image.select("B11").multiply(0.0001)
            t = ee.Image.constant(image.get("system:time_start")).toDouble().updateMask(clear).rename("s2_latest_time_ms")
            return ee.Image.cat([
                nir.subtract(red).divide(nir.add(red)).rename("s2_ndvi"),
                swir.subtract(nir).divide(swir.add(nir)).rename("s2_ndbi"),
                nir.subtract(swir).divide(nir.add(swir)).rename("s2_ndmi"),
                green.subtract(swir).divide(green.add(swir)).rename("s2_mndwi"), t,
            ]).updateMask(clear)

        prepared = raw.map(prep)
        latest = prepared.select("s2_latest_time_ms").max()
        age = ee.Image.constant(landsat.get("system:time_start")).subtract(latest).divide(3_600_000).rename("s2_age_hours")
        image = prepared.select(["s2_ndvi", "s2_ndbi", "s2_ndmi", "s2_mndwi"]).median()
        image = image.addBands(prepared.select("s2_ndvi").count().rename("s2_clear_obs")).addBands(age)
        reduced = image.reduceRegions(collection=grid, reducer=ee.Reducer.mean(), crs="EPSG:32648", scale=20, tileScale=4)
        latest_collection = ee.Algorithms.If(raw.size().gt(0), raw.aggregate_max("system:time_start"), None)
        outputs.append(reduced.map(lambda feature: clean_export_geometry(
            feature, row_kind="SCENE_S2_PRE_SCENE", year=year, month=month, scene_id=scene_id,
            acquisition_time_ms=landsat.get("system:time_start"),
            acquisition_datetime_utc=timestamp.format("YYYY-MM-dd'T'HH:mm:ss.SSS'Z'"),
            s2_window_start_utc=timestamp.advance(-30, "day").format("YYYY-MM-dd'T'HH:mm:ss.SSS'Z'"),
            s2_window_end_exclusive_utc=timestamp.format("YYYY-MM-dd'T'HH:mm:ss.SSS'Z'"),
            s2_collection_count=raw.size(), s2_latest_collection_time_ms=latest_collection,
            cloud_shadow_mask="SCL_EXCLUDE_0_1_3_8_9_10_11", post_scene_observations_allowed=False,
        )))
    return ee.FeatureCollection(outputs).flatten()


def prefixed(image: ee.Image, prefix: str) -> ee.Image:
    image = ee.Image(image)
    return image.rename(image.bandNames().map(lambda name: ee.String(prefix).cat("_").cat(ee.String(name))))


def empty_band(name: str) -> ee.Image:
    return ee.Image.constant(-9999).updateMask(ee.Image.constant(0)).rename(name)


def scene_target_wide_rows(grid: ee.FeatureCollection, scene_ids: list[str], year: int, month: int):
    """One multi-band reduction avoids concurrent per-scene aggregations."""
    stacks = []
    area = ee.Image.pixelArea()
    for index, scene_id in enumerate(scene_ids):
        image = ee.Image(scene_id)
        prepared = qa5_image(image)
        lst = prepared.select("qa5_lst_c")
        valid = lst.mask()
        source = prepared.select("source_coverage").gt(0)
        stack = ee.Image.cat([
            lst.multiply(area).rename("weighted_lst_area_c_m2"),
            area.updateMask(valid).rename("valid_pixel_area_m2"),
            area.updateMask(source).rename("source_covered_area_m2"),
            valid.unmask(0).rename("valid_pixel_count"),
            source.unmask(0).rename("source_pixel_count"),
        ])
        stacks.append(prefixed(stack, f"s{index:03d}"))
    reduced = ee.Image.cat(stacks).reduceRegions(
        collection=grid, reducer=ee.Reducer.sum(), crs="EPSG:32648", scale=30, tileScale=4,
    )
    return reduced.map(lambda feature: clean_export_geometry(
        feature, row_kind="SCENE_TARGET_QA5_WIDE", year=year, month=month,
        scene_count=len(scene_ids), scene_index_contract="scene_enumeration.json period usable_l2sp_scenes order",
        qa_profile="qa_5", estimand="SCENE_QA5_PIXEL_AREA_WEIGHTED_SPATIAL_MEAN_BOUNDARY_CLIPPED",
    ))


def era5_scene_wide_rows(centroids: ee.FeatureCollection, scene_ids: list[str], year: int, month: int):
    collection = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
    state_names = [
        "skin_temperature", "temperature_2m", "dewpoint_temperature_2m",
        "volumetric_soil_water_layer_1", "u_component_of_wind_10m", "v_component_of_wind_10m",
    ]
    stacks = []
    for index, scene_id in enumerate(scene_ids):
        landsat = ee.Image(scene_id)
        timestamp = ee.Date(landsat.get("system:time_start"))
        before = ee.Image(collection.filterDate(timestamp.advance(-3, "hour"), timestamp).sort("system:time_start", False).first())
        after = ee.Image(collection.filterDate(timestamp, timestamp.advance(3, "hour")).sort("system:time_start").first())
        before_t = ee.Date(before.get("system:time_start"))
        after_t = ee.Date(after.get("system:time_start"))
        after_weight = ee.Number(timestamp.millis().subtract(before_t.millis())).divide(after_t.millis().subtract(before_t.millis()))
        interpolated = before.select(state_names).multiply(ee.Number(1).subtract(after_weight)).add(after.select(state_names).multiply(after_weight))

        def states(image, suffix):
            image = ee.Image(image)
            u = image.select("u_component_of_wind_10m")
            v = image.select("v_component_of_wind_10m")
            return ee.Image.cat([
                image.select("skin_temperature").subtract(273.15).rename(f"skin_{suffix}_c"),
                image.select("temperature_2m").subtract(273.15).rename(f"air2m_{suffix}_c"),
                image.select("dewpoint_temperature_2m").subtract(273.15).rename(f"dewpoint2m_{suffix}_c"),
                image.select("volumetric_soil_water_layer_1").rename(f"soil_water_l1_{suffix}"),
                u.pow(2).add(v.pow(2)).sqrt().rename(f"wind10m_{suffix}_ms"),
            ])

        hist6 = collection.filterDate(timestamp.advance(-6, "hour"), timestamp)
        hist24 = collection.filterDate(timestamp.advance(-24, "hour"), timestamp)
        native = before.select("skin_temperature").projection()
        stack = states(interpolated, "retrospective_interp").addBands(states(before.select(state_names), "cutoff"))
        stack = stack.addBands([
            before.select("total_precipitation_hourly").rename("precip_prior_1h_m"),
            hist6.select("total_precipitation_hourly").sum().rename("precip_prior_6h_m"),
            hist24.select("total_precipitation_hourly").sum().rename("precip_prior_24h_m"),
            before.select("surface_solar_radiation_downwards_hourly").rename("solar_prior_1h_j_m2"),
            ee.Image.pixelCoordinates(native).rename(["native_pixel_x", "native_pixel_y"]),
            ee.Image.constant(before.get("system:time_start")).toDouble().rename("cutoff_time_ms"),
            ee.Image.constant(after.get("system:time_start")).toDouble().rename("after_time_ms"),
            ee.Image.constant(timestamp.difference(before_t, "minute")).rename("cutoff_offset_minutes"),
            ee.Image.constant(after_t.difference(timestamp, "minute")).rename("after_offset_minutes"),
            ee.Image.constant(after_weight).rename("interpolation_after_weight"),
            ee.Image.constant(hist6.size()).rename("precip_6h_image_count"),
            ee.Image.constant(hist24.size()).rename("precip_24h_image_count"),
        ])
        stacks.append(prefixed(stack, f"s{index:03d}"))
    first_scene = ee.Image(scene_ids[0])
    native = ee.Image(collection.filterDate(ee.Date(first_scene.get("system:time_start")).advance(-3, "hour"), ee.Date(first_scene.get("system:time_start"))).first()).select("skin_temperature").projection()
    reduced = ee.Image.cat(stacks).reduceRegions(
        collection=centroids, reducer=ee.Reducer.first(), crs=native, scale=11132, tileScale=4,
    )
    return reduced.map(lambda feature: clean_export_geometry(
        feature, row_kind="SCENE_ERA5_ALIGNED_WIDE", year=year, month=month,
        scene_count=len(scene_ids), scene_index_contract="scene_enumeration.json period usable_l2sp_scenes order",
        era5_cutoff_compliant=True,
        accumulation_semantics="CATALOG_HOURLY_INTERVALS_ENDING_NO_LATER_THAN_CUTOFF",
        retrospective_reanalysis_availability_at_historical_issue_time="UNVERIFIED",
    ))


def s1_scene_wide_rows(grid: ee.FeatureCollection, scene_ids: list[str], year: int, month: int):
    base = (
        ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(grid.geometry())
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    stacks = []
    for index, scene_id in enumerate(scene_ids):
        landsat = ee.Image(scene_id)
        timestamp = ee.Date(landsat.get("system:time_start"))
        window = base.filterDate(timestamp.advance(-30, "day"), timestamp)
        bands = []
        for orbit, label in [("ASCENDING", "asc"), ("DESCENDING", "desc")]:
            coll = window.filter(ee.Filter.eq("orbitProperties_pass", orbit))
            count = coll.size()

            def prep(image):
                image = ee.Image(image)
                vv = image.select("VV")
                vh = image.select("VH")
                t = ee.Image.constant(image.get("system:time_start")).toDouble().updateMask(vv.mask()).rename("latest_time_ms")
                return ee.Image.cat([vv.rename("vv_db"), vh.rename("vh_db"), vv.subtract(vh).rename("vv_minus_vh_db"), image.select("angle").rename("angle_deg"), t])

            prepared = coll.map(prep)
            vv = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("vv_db").median(), empty_band("vv_db")))
            vh = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("vh_db").median(), empty_band("vh_db")))
            diff = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("vv_minus_vh_db").median(), empty_band("vv_minus_vh_db")))
            angle = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("angle_deg").mean(), empty_band("angle_deg")))
            obs = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("vv_db").count(), empty_band("obs"))).rename("obs")
            latest = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("latest_time_ms").max(), empty_band("latest_time_ms")))
            age = ee.Image.constant(landsat.get("system:time_start")).subtract(latest).divide(3_600_000).rename("age_hours")
            orbit_stack = ee.Image.cat([vv, vh, diff, angle, obs, age]).rename([
                f"vv_{label}_db", f"vh_{label}_db", f"vv_minus_vh_{label}_db", f"angle_{label}_deg", f"obs_{label}", f"age_{label}_hours",
            ])
            bands.append(orbit_stack)
        stacks.append(prefixed(ee.Image.cat(bands), f"s{index:03d}"))
    reduced = ee.Image.cat(stacks).reduceRegions(
        collection=grid, reducer=ee.Reducer.mean(), crs="EPSG:32648", scale=20, tileScale=4,
    )
    return reduced.map(lambda feature: clean_export_geometry(
        feature, row_kind="SCENE_S1_PRE_SCENE_WIDE", year=year, month=month,
        scene_count=len(scene_ids), scene_index_contract="scene_enumeration.json period usable_l2sp_scenes order",
        acquisition_window_days=30, post_scene_observations_allowed=False,
    ))


def s2_scene_wide_rows(grid: ee.FeatureCollection, scene_ids: list[str], year: int, month: int):
    base = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(grid.geometry())
    stacks = []
    for index, scene_id in enumerate(scene_ids):
        landsat = ee.Image(scene_id)
        timestamp = ee.Date(landsat.get("system:time_start"))
        raw = base.filterDate(timestamp.advance(-30, "day"), timestamp)
        count = raw.size()

        def prep(image):
            image = ee.Image(image)
            scl = image.select("SCL")
            clear = scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
            green = image.select("B3").multiply(0.0001)
            red = image.select("B4").multiply(0.0001)
            nir = image.select("B8").multiply(0.0001)
            swir = image.select("B11").multiply(0.0001)
            t = ee.Image.constant(image.get("system:time_start")).toDouble().updateMask(clear).rename("latest_time_ms")
            return ee.Image.cat([
                nir.subtract(red).divide(nir.add(red)).rename("ndvi"),
                swir.subtract(nir).divide(swir.add(nir)).rename("ndbi"),
                nir.subtract(swir).divide(nir.add(swir)).rename("ndmi"),
                green.subtract(swir).divide(green.add(swir)).rename("mndwi"), t,
            ]).updateMask(clear)

        prepared = raw.map(prep)
        pieces = []
        for name in ["ndvi", "ndbi", "ndmi", "mndwi"]:
            pieces.append(ee.Image(ee.Algorithms.If(count.gt(0), prepared.select(name).median(), empty_band(name))))
        obs = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("ndvi").count(), empty_band("clear_obs"))).rename("clear_obs")
        latest = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("latest_time_ms").max(), empty_band("latest_time_ms")))
        age = ee.Image.constant(landsat.get("system:time_start")).subtract(latest).divide(3_600_000).rename("age_hours")
        stacks.append(prefixed(ee.Image.cat(pieces + [obs, age]), f"s{index:03d}"))
    reduced = ee.Image.cat(stacks).reduceRegions(
        collection=grid, reducer=ee.Reducer.mean(), crs="EPSG:32648", scale=20, tileScale=4,
    )
    return reduced.map(lambda feature: clean_export_geometry(
        feature, row_kind="SCENE_S2_PRE_SCENE_WIDE", year=year, month=month,
        scene_count=len(scene_ids), scene_index_contract="scene_enumeration.json period usable_l2sp_scenes order",
        acquisition_window_days=30, cloud_shadow_mask="SCL_EXCLUDE_0_1_3_8_9_10_11",
        post_scene_observations_allowed=False,
    ))


def period_scene_ids(year: int, month: int) -> list[str]:
    enumeration = read_json(OUT / "scene_enumeration.json")
    key = f"{year:04d}-{month:02d}"
    return [x["scene_id"] for x in enumeration["periods"][key]["usable_l2sp_scenes"]]


def task_collection(source: str, grid: ee.FeatureCollection, centroids: ee.FeatureCollection, year: int, month: int):
    scene_ids = period_scene_ids(year, month)
    if source == "OBSERVED_MONTHLY":
        return observed_monthly_task(grid, year, month)
    if source == "SCENE_TARGET":
        return scene_target_wide_rows(grid, scene_ids, year, month)
    if source == "SCENE_ERA5":
        return era5_scene_wide_rows(centroids, scene_ids, year, month)
    if source == "SCENE_S1":
        return s1_scene_wide_rows(grid, scene_ids, year, month)
    if source == "SCENE_S2":
        return s2_scene_wide_rows(grid, scene_ids, year, month)
    raise ValueError(source)


def existing_phase17_scene_ids() -> set[str]:
    pattern = re.compile(r"LANDSAT/LC0[89]/C02/T1_L2/LC0[89]_[0-9]{6}_[0-9]{8}")
    found: set[str] = set()
    roots = [ROOT / "reports" / "phase17_data_recovery", ROOT / "data" / "pilot" / "phase17_data_recovery"]
    for base in roots:
        for path in base.rglob("*"):
            if path.suffix.lower() not in {".json", ".csv", ".md", ".txt"} or path.stat().st_size > 25_000_000:
                continue
            try:
                found.update(pattern.findall(path.read_text(encoding="utf-8", errors="ignore")))
            except OSError:
                pass
    return found


def enumerate_scenes(grid: ee.FeatureCollection) -> dict:
    prior = existing_phase17_scene_ids()
    periods = {}
    for year, month in PERIODS:
        all_scenes = landsat_collection(grid, year, month, None)
        size = int(all_scenes.size().getInfo())
        images = all_scenes.toList(size)
        indexes = ee.List.sequence(0, size - 1)

        def one_scene(i):
            image = ee.Image(images.get(i))
            props = ee.Dictionary({
                "scene_id": image.get("system:id"),
                "acquisition_time_ms": image.get("system:time_start"),
                "processing_level": image.get("PROCESSING_LEVEL"),
                "sensor": image.get("SPACECRAFT_ID"),
                "product_id": image.get("LANDSAT_PRODUCT_ID"),
                "processing_version": image.get("PROCESSING_SOFTWARE_VERSION"),
                "collection_category": image.get("COLLECTION_CATEGORY"),
                "collection_number": image.get("COLLECTION_NUMBER"),
                "wrs_path": image.get("WRS_PATH"),
                "wrs_row": image.get("WRS_ROW"),
                "footprint_area_m2": image.geometry().area(1),
                "scope_intersection_area_m2": image.geometry().intersection(grid.geometry(), 1).area(1),
                "footprint_bounds": image.geometry().bounds(1).coordinates(),
                "band_names": image.bandNames(),
            })
            return ee.Feature(image.geometry().centroid(1), props)

        # One server request per period, rather than one request per scene.
        info = ee.FeatureCollection(indexes.map(one_scene)).getInfo()
        records = []
        for feature in info.get("features", []):
            metadata = feature.get("properties", {})
            metadata["acquisition_datetime_utc"] = datetime.fromtimestamp(metadata["acquisition_time_ms"] / 1000, tz=timezone.utc).isoformat()
            metadata["previously_inspected_exact_scene"] = metadata["scene_id"] in prior
            metadata["evaluation_novelty"] = (
                "PREVIOUSLY_INSPECTED_EXACT_SCENE"
                if metadata["previously_inspected_exact_scene"]
                else "UNSEEN_EXACT_SCENE_OUTCOME_PROJECT_MONTHLY_CONTEXT_INSPECTED"
            )
            metadata["thermal_usable"] = metadata["processing_level"] == "L2SP" and "ST_B10" in metadata["band_names"]
            records.append(metadata)
        usable = [x for x in records if x["thermal_usable"]]
        l2sr = [x for x in records if x["processing_level"] == "L2SR"]
        periods[f"{year:04d}-{month:02d}"] = {
            "all_scenes": records,
            "usable_l2sp_scenes": usable,
            "l2sr_nonthermal_scenes": l2sr,
            "all_count": len(records),
            "usable_l2sp_count": len(usable),
            "l2sr_count": len(l2sr),
        }
    exact_ids = [x["scene_id"] for p in periods.values() for x in p["usable_l2sp_scenes"]]
    if not exact_ids or len(exact_ids) != len(set(exact_ids)):
        raise RuntimeError("Scene enumeration is empty or contains duplicate exact scene IDs")
    return {
        "status": "FROZEN_BEFORE_TARGET_RETRIEVAL",
        "generated_at_utc": now(),
        "project": PROJECT,
        "scope_cells": 500,
        "periods": periods,
        "usable_l2sp_scene_count": len(exact_ids),
        "usable_scene_ids_sha256": hash_text("\n".join(sorted(exact_ids))),
        "blind_2026": "UNTOUCHED",
        "novelty_caveat": "Exact unseen scene outcomes are not project-blind because monthly master/QA context has been inspected.",
    }


def landcover_proxy_audit() -> None:
    manifest = read_json(PREP / "observed_lst_tranche_manifest.json")
    canary_ids = [str(x["cell_id"]) for x in manifest["canary"]["records"]]
    tranche_ids = [str(x["cell_id"]) for x in manifest["representative_tranche"]["records"]]
    cols = [
        "cell_id", "worldcover_2021_mode", "dw_valid_pixel", "dw_missing",
        "dw_same_obs_count", "dw_historical_obs_count",
        "dw_water_prob", "dw_trees_prob", "dw_grass_prob", "dw_flooded_vegetation_prob",
        "dw_crops_prob", "dw_shrub_and_scrub_prob", "dw_built_prob", "dw_bare_prob", "dw_snow_and_ice_prob",
    ]
    master = pd.read_parquet(MASTER, columns=cols)
    master["cell_id"] = master.cell_id.astype(str)
    subset = master[master.cell_id.isin(tranche_ids)].copy()
    probability_cols = [x for x in cols if x.startswith("dw_") and x.endswith("_prob")]
    labels = {x: x.removeprefix("dw_").removesuffix("_prob").upper() for x in probability_cols}

    def summarize_cell(frame):
        means = frame[probability_cols].mean(skipna=True)
        available = means.notna().any()
        best = means.idxmax() if available else None
        return pd.Series({
            "existing_dw_surface_proxy": labels.get(best, "DW_UNAVAILABLE"),
            "dw_probability_months": int(frame[probability_cols].notna().any(axis=1).sum()),
            "dw_mean_probability_max": float(means.max()) if available else np.nan,
            "worldcover_values": "|".join(map(str, sorted(frame.worldcover_2021_mode.dropna().unique()))),
        })

    summary = subset.groupby("cell_id", sort=False).apply(summarize_cell, include_groups=False).reset_index()
    # Preserve the already frozen Phase 17 proxy for the approved 500 cells.
    # It is derived from existing Dynamic World metadata and was the actual
    # stratification field used to select the pilot.
    pilot_proxy = pd.read_csv(
        ROOT / "data" / "pilot" / "phase17_data_recovery" / "pilot_cells_500.csv",
        dtype={"cell_id": str},
        usecols=["cell_id", "surface_proxy"],
    ).set_index("cell_id")["surface_proxy"]
    in_canary = summary.cell_id.isin(canary_ids)
    summary.loc[in_canary, "existing_dw_surface_proxy"] = summary.loc[in_canary, "cell_id"].map(pilot_proxy)
    summary_map = summary.set_index("cell_id").to_dict("index")
    original_records = manifest["representative_tranche"]["records"]
    updated_records = []
    for record in original_records:
        item = dict(record)
        evidence = summary_map[str(record["cell_id"])]
        item.update(evidence)
        item["landcover_proxy_evidence"] = (
            "FROZEN_PHASE17_DYNAMIC_WORLD_SURFACE_PROXY_NOT_GROUND_TRUTH"
            if str(record["cell_id"]) in set(canary_ids)
            else "EXISTING_MASTER_DYNAMIC_WORLD_MONTHLY_PROBABILITY_MEAN_NOT_GROUND_TRUTH"
        )
        updated_records.append(item)
    updated = dict(manifest)
    updated["status"] = "CORRECTED_METADATA_PROPOSAL_IDS_AND_GEOMETRY_UNCHANGED_NOT_SUBMITTED"
    updated["source_manifest_sha256"] = sha256(PREP / "observed_lst_tranche_manifest.json")
    updated["representative_tranche"] = dict(manifest["representative_tranche"])
    updated["representative_tranche"]["records"] = updated_records
    updated["landcover_correction"] = {
        "worldcover_field": "worldcover_2021_mode",
        "finding": "499/500 canary and 1999/2000 tranche values missing; arithmetic/non-categorical use prohibited",
        "replacement_proxy": "preserve frozen Phase17 proxy for the 500 canary cells; use argmax of existing monthly Dynamic World mean probabilities only for the remaining tranche cells",
        "interpretation": "sampling surface proxy only, not independent label or ground truth",
        "scope_changed": False,
    }
    write_json(OUT / "updated_observed_lst_tranche_manifest.json", updated)
    audit = {
        "status": "CORRECTED_WITH_EXISTING_PROXY_LIMITATION",
        "worldcover_provenance": "scripts/build_phase10_static_sample.py uses ESA/WorldCover/v200 Map with ee.Reducer.mode at 10 m on a bounded 12-cell verification sample",
        "worldcover_semantics": "Categorical mode is valid, not arithmetic mean; it is missing for 499/500 and 1999/2000 because the Phase10 export was intentionally bounded. The sole floating 10.000000000000014 is numeric serialization of class 10, not representative evidence.",
        "categorical_arithmetic_mean_valid": False,
        "canary_worldcover_non_null": int(subset[subset.cell_id.isin(canary_ids)].groupby("cell_id").worldcover_2021_mode.first().notna().sum()),
        "tranche_worldcover_non_null": int(subset.groupby("cell_id").worldcover_2021_mode.first().notna().sum()),
        "corrected_proxy_distribution_canary": summary[summary.cell_id.isin(canary_ids)].existing_dw_surface_proxy.value_counts().to_dict(),
        "corrected_proxy_distribution_tranche": summary.existing_dw_surface_proxy.value_counts().to_dict(),
        "approved_cell_ids_changed": False,
        "new_landcover_tasks_submitted": 0,
    }
    write_json(OUT / "landcover_proxy_audit.json", audit)


def preflight() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    initialize()
    locks = verify_preparation_locks()
    local_grid = load_local_clipped_grid()
    grid, _ = load_ee_grids()
    config = ee.data.getProjectConfig()
    quota = ee.data.getAssetRootQuota(f"projects/{PROJECT}/assets")
    remote = ee.data.getTaskList()
    roots = ee.data.getAssetRoots()
    disk = shutil.disk_usage(ROOT)
    source_bands = {
        "landsat_l2sp": landsat_collection(grid, 2025, 1, "L2SP").first().bandNames().getInfo(),
        "era5": ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY").filterDate("2025-01-01", "2025-01-02").first().bandNames().getInfo(),
        "sentinel1": ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(grid.geometry()).filterDate("2024-12-01", "2025-02-01").first().bandNames().getInfo(),
        "sentinel2": ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(grid.geometry()).filterDate("2024-12-01", "2025-02-01").first().bandNames().getInfo(),
    }
    required = {
        "landsat_l2sp": {"ST_B10", "QA_PIXEL", "QA_RADSAT", "ST_QA", "ST_CDIST", "ST_EMIS", "ST_EMSD"},
        "era5": {"skin_temperature", "temperature_2m", "dewpoint_temperature_2m", "u_component_of_wind_10m", "v_component_of_wind_10m", "volumetric_soil_water_layer_1", "surface_solar_radiation_downwards_hourly", "total_precipitation_hourly"},
        "sentinel1": {"VV", "VH", "angle"},
        "sentinel2": {"B3", "B4", "B8", "B11", "SCL"},
    }
    band_checks = {key: values.issubset(set(source_bands[key])) for key, values in required.items()}
    geometry = {
        "cells": len(local_grid),
        "valid": bool(local_grid.geometry_valid.all()),
        "empty": int(local_grid.geometry_empty.sum()),
        "boundary_cells": int(local_grid.is_boundary_cell.sum()),
        "max_area_attribute_delta_m2": float((local_grid.analysis_geometry_area_m2 - local_grid.boundary_intersection_m2).abs().max()),
        "full_area_sum_m2": float(local_grid.cell_area_m2.sum()),
        "clipped_area_sum_m2": float(local_grid.analysis_geometry_area_m2.sum()),
        "full_equals_clipped_cells": int(np.isclose(local_grid.cell_area_m2, local_grid.analysis_geometry_area_m2, atol=0.05).sum()),
    }
    quota_available = (
        quota.get("asset_count", {}).get("usage", 0) + 20 < quota.get("asset_count", {}).get("limit", 0)
        and quota.get("asset_size", {}).get("usage", 0) < quota.get("asset_size", {}).get("limit", 0)
    )
    active = [x for x in remote if x.get("state") in {"READY", "RUNNING"}]
    p17 = read_json(P17_REGISTRY)["tasks"]
    payload = {
        "status": "PASS" if all(band_checks.values()) and quota_available and geometry["valid"] and not geometry["empty"] else "FAIL",
        "checked_at_utc": now(),
        "project": PROJECT,
        "authentication": "PASS",
        "registration_state": config.get("registrationState"),
        "noncommercial_registration_verified": config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
        "quota": quota,
        "quota_available_for_max_20_table_assets": quota_available,
        "asset_roots_visible": len(roots),
        "export_permission_evidence": "Existing project asset root visible; folder creation deferred until execution.",
        "remote_task_count": len(remote),
        "active_task_count": len(active),
        "active_tasks": [{k: x.get(k) for k in ["id", "description", "state"]} for x in active],
        "phase17_completed_logical_tasks": sum(x.get("status") == "QC_COMPLETED" for x in p17),
        "local_storage": {"total": disk.total, "used": disk.used, "free": disk.free},
        "source_bands": source_bands,
        "required_band_checks": band_checks,
        "geometry": geometry,
        "preparation_locks": locks["checks"],
        "blind_2026": "UNTOUCHED",
    }
    write_json(OUT / "earth_engine_preflight.json", payload)
    if payload["status"] != "PASS":
        raise RuntimeError(f"Preflight failed: {payload}")
    landcover_proxy_audit()
    enumeration = enumerate_scenes(grid)
    write_json(OUT / "scene_enumeration.json", enumeration)
    freeze_execution_manifests(enumeration, local_grid)
    return payload


def freeze_execution_manifests(enumeration: dict, local_grid: gpd.GeoDataFrame) -> None:
    exact_scenes = {
        period: [x["scene_id"] for x in record["usable_l2sp_scenes"]]
        for period, record in enumeration["periods"].items()
    }
    common = {
        "status": "FROZEN_BEFORE_RETRIEVAL",
        "generated_at_utc": now(),
        "project": PROJECT,
        "cells": 500,
        "cell_ids_sha256": hash_text("\n".join(sorted(local_grid.cell_id.astype(str)))),
        "analysis_geometry_hashes_sha256": hash_text("\n".join(sorted(local_grid.analysis_geometry_hash))),
        "periods": [f"{y:04d}-{m:02d}" for y, m in PERIODS],
        "exact_l2sp_scene_ids": exact_scenes,
        "qa_profile": "qa_5",
        "blind_2026": "UNTOUCHED",
        "master_modified": False,
    }
    observed = common | {
        "workstream": "OBSERVED_LST_CANARY",
        "logical_tasks": 4,
        "task_keys": [f"P18_OBS_QA5_{y:04d}{m:02d}" for y, m in PERIODS],
        "expected_rows": 2000,
        "aggregation": "per-pixel monthly temporal median then explicit pixel-area-weighted boundary-clipped spatial mean",
        "linked_proposal": "reports/phase18_preparation/observed_lst_tranche_manifest.json",
        "submitted_at_freeze": False,
    }
    write_json(OUT / "observed_canary_execution_manifest.json", observed)
    aligned = common | {
        "workstream": "SCENE_ALIGNED_METHOD_PILOT",
        "logical_tasks": 16,
        "sources": ["SCENE_TARGET", "SCENE_ERA5", "SCENE_S1", "SCENE_S2"],
        "task_keys": [f"P18_{source}_{y:04d}{m:02d}" for source in ["SCENE_TARGET", "SCENE_ERA5", "SCENE_S1", "SCENE_S2"] for y, m in PERIODS],
        "expected_rectangular_rows": {period: len(ids) * 500 for period, ids in exact_scenes.items()},
        "linked_proposal": "reports/phase18_preparation/scene_aligned_gee_manifest.json",
        "submitted_at_freeze": False,
    }
    write_json(OUT / "scene_aligned_execution_manifest.json", aligned)
    roles = []
    for period, record in enumeration["periods"].items():
        role = "DEVELOPMENT" if period in {"2025-01", "2025-04"} else "CHRONOLOGICAL_EVALUATION_SEALED"
        for scene in record["usable_l2sp_scenes"]:
            roles.append({
                "scene_id": scene["scene_id"],
                "acquisition_datetime_utc": scene["acquisition_datetime_utc"],
                "period": period,
                "role": role,
                "previously_inspected_exact_scene": scene["previously_inspected_exact_scene"],
                "project_blind": False,
                "reason": "Role frozen from calendar period and source metadata before target retrieval; never selected from target outcomes.",
            })
    write_json(OUT / "frozen_scene_roles.json", {
        "status": "FROZEN_BEFORE_TARGET_RETRIEVAL",
        "development_periods": ["2025-01", "2025-04"],
        "evaluation_periods": ["2025-07", "2025-10"],
        "no_shared_acquisition_date_required": True,
        "interannual_transfer_claim_allowed": False,
        "project_blind_claim_allowed": False,
        "evaluation_use": "engineering/schema checks until models, preprocessing and gates are frozen",
        "records": roles,
    })


def task_plan() -> list[dict]:
    tasks = []
    for source in ["OBSERVED_MONTHLY", "SCENE_TARGET", "SCENE_ERA5", "SCENE_S1", "SCENE_S2"]:
        for year, month in PERIODS:
            prefix = "OBS_QA5" if source == "OBSERVED_MONTHLY" else source
            key = f"P18_{prefix}_{year:04d}{month:02d}"
            tasks.append({
                "task_key": key,
                "source": source,
                "year": year,
                "month": month,
                "asset_id": f"{ASSET_FOLDER}/{key}",
                "description": key,
                "status": "PENDING",
                "attempts": 0,
                "max_attempts": MAX_ATTEMPTS,
                "task_id": None,
                "remote_state": None,
                "error": None,
                "submitted_at_utc": None,
                "completed_at_utc": None,
                "download_path": None,
                "sha256": None,
                "row_count": None,
                "batch_eecu_usage_seconds": None,
                "authorized": True,
                "scene_canary": source != "OBSERVED_MONTHLY" and month in {1, 7},
            })
    if len(tasks) != MAX_TASKS or len({x["task_key"] for x in tasks}) != MAX_TASKS:
        raise RuntimeError("Task plan must be exactly 20 unique logical keys")
    return tasks


def load_registry() -> dict:
    planned = task_plan()
    keys = {x["task_key"] for x in planned}
    if not REGISTRY.exists():
        registry = {
            "phase": 18,
            "project": PROJECT,
            "asset_folder": ASSET_FOLDER,
            "created_at_utc": now(),
            "authorized_task_count": MAX_TASKS,
            "max_active": MAX_ACTIVE,
            "tasks": planned,
        }
        write_json(REGISTRY, registry)
    registry = read_json(REGISTRY)
    if len(registry["tasks"]) != MAX_TASKS or {x["task_key"] for x in registry["tasks"]} != keys:
        raise RuntimeError("Registry diverged from frozen 20-task plan")
    for task in registry["tasks"]:
        task.setdefault("active_description", task["description"])
    return registry


def save_registry(registry: dict, state: dict | None = None) -> None:
    registry["updated_at_utc"] = now()
    write_json(REGISTRY, registry)
    if state is not None:
        state["updated_at_utc"] = now()
        write_json(STATE, state)


def active_count(registry: dict) -> int:
    return sum(x["status"] in {"SUBMITTED", "READY", "RUNNING"} for x in registry["tasks"])


def refresh(registry: dict) -> None:
    remote = {x.get("id"): x for x in ee.data.getTaskList()}
    for task in registry["tasks"]:
        if task["status"] in TERMINAL:
            continue
        if not task.get("task_id"):
            matches = [x for x in remote.values() if x.get("description") == task.get("active_description")]
            if matches:
                task["task_id"] = matches[0].get("id")
        if not task.get("task_id"):
            if asset_exists(task["asset_id"]):
                task["status"] = "REMOTE_COMPLETED"
            continue
        status = ee.data.getTaskStatus(task["task_id"])[0]
        state = status.get("state")
        task["remote_state"] = state
        task["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
        task["duration_ms"] = status.get("update_timestamp_ms", 0) - status.get("creation_timestamp_ms", 0) if status.get("update_timestamp_ms") and status.get("creation_timestamp_ms") else None
        if state in {"READY", "RUNNING"}:
            task["status"] = state
        elif state == "COMPLETED" or asset_exists(task["asset_id"]):
            task["status"] = "REMOTE_COMPLETED"
            task["completed_at_utc"] = task.get("completed_at_utc") or now()
        elif state in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
            task["error"] = status.get("error_message")
            retryable = any(x in str(task["error"]).lower() for x in ["internal", "timeout", "429", "quota", "unavailable"])
            task["status"] = "FAILED_RETRYABLE" if retryable and task["attempts"] < MAX_ATTEMPTS else "FAILED_BLOCKED"


def expected_rows(task: dict) -> int:
    # Scene-aligned remote exports are wide (one row per cell) to avoid the
    # Earth Engine concurrent-aggregation limit. They are deterministically
    # reshaped to cell_id+scene_id long form after download.
    return 500


def qc_frame(task: dict, frame: pd.DataFrame) -> tuple[bool, str]:
    expected = expected_rows(task)
    if len(frame) != expected:
        return False, f"row count {len(frame)} != {expected}"
    if frame.cell_id.astype(str).nunique() != 500:
        return False, f"unique cells {frame.cell_id.astype(str).nunique()} != 500"
    if task["source"] != "OBSERVED_MONTHLY":
        scene_count = len(period_scene_ids(task["year"], task["month"]))
        prefixes = {f"s{i:03d}" for i in range(scene_count)}
        found = {str(col).split("_")[0] for col in frame.columns if re.match(r"^s\d{3}_", str(col))}
        if found != prefixes:
            return False, f"wide scene index set differs: {len(found)} != {len(prefixes)}"
    if task["source"] == "SCENE_ERA5":
        if not frame.accumulation_semantics.eq("CATALOG_HOURLY_INTERVALS_ENDING_NO_LATER_THAN_CUTOFF").all():
            return False, "ERA5 accumulation semantics mismatch"
    analysis_area = pd.to_numeric(frame.analysis_geometry_area_m2, errors="coerce")
    if analysis_area.isna().any() or (analysis_area <= 0).any():
        return False, "invalid analysis geometry area"
    return True, "PASS"


def download_completed(registry: dict) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for task in registry["tasks"]:
        if task["status"] != "REMOTE_COMPLETED":
            continue
        csv_path = RAW / f"{task['task_key']}.csv"
        if not csv_path.exists():
            part = csv_path.with_suffix(".csv.part")
            try:
                url = ee.FeatureCollection(task["asset_id"]).getDownloadURL(filetype="CSV")
                with urlopen(url, timeout=900) as response, part.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                part.replace(csv_path)
                task["download_error"] = None
            except (HTTPError, URLError, TimeoutError, ConnectionError, OSError) as exc:
                part.unlink(missing_ok=True)
                attempts = int(task.get("download_attempts") or 0) + 1
                task.update(download_attempts=attempts, download_error=f"{type(exc).__name__}: {exc}")
                task["status"] = "FAILED_BLOCKED" if attempts >= 6 else "DOWNLOAD_RETRY_PENDING"
                continue
        frame = pd.read_csv(csv_path)
        passed, reason = qc_frame(task, frame)
        if not passed:
            task["status"] = "FAILED_BLOCKED"
            task["error"] = f"QC failed: {reason}"
            continue
        parquet = RAW / f"{task['task_key']}.parquet"
        frame.to_parquet(parquet, index=False)
        task.update(
            status="QC_COMPLETED", download_path=str(parquet.relative_to(ROOT)),
            download_bytes=csv_path.stat().st_size, parquet_bytes=parquet.stat().st_size,
            sha256=sha256(parquet), row_count=len(frame), qc_status=reason, qc_completed_at_utc=now(),
        )


def select_scope(registry: dict, scope: str) -> list[dict]:
    if scope == "observed":
        return [x for x in registry["tasks"] if x["source"] == "OBSERVED_MONTHLY"]
    if scope == "scene-canary":
        return [x for x in registry["tasks"] if x["scene_canary"]]
    if scope == "scene-rest":
        return [x for x in registry["tasks"] if x["source"] != "OBSERVED_MONTHLY" and not x["scene_canary"]]
    if scope == "all-scene":
        return [x for x in registry["tasks"] if x["source"] != "OBSERVED_MONTHLY"]
    raise ValueError(scope)


def submit_available(registry: dict, targets: list[dict]) -> int:
    ensure_asset_folder()
    capacity = max(0, MAX_ACTIVE - active_count(registry))
    if capacity == 0:
        return 0
    submitted = 0
    grid = centroids = None
    target_keys = {x["task_key"] for x in targets}
    for task in registry["tasks"]:
        if submitted >= capacity:
            break
        if task["task_key"] not in target_keys or task["status"] not in {"PENDING", "FAILED_RETRYABLE"}:
            continue
        if asset_exists(task["asset_id"]):
            task["status"] = "REMOTE_COMPLETED"
            continue
        if grid is None:
            grid, centroids = load_ee_grids()
        collection = task_collection(task["source"], grid, centroids, task["year"], task["month"])
        attempt = int(task["attempts"]) + 1
        description = task["description"] if attempt == 1 else f"{task['description']}_a{attempt}"
        export = ee.batch.Export.table.toAsset(collection=collection, description=description, assetId=task["asset_id"])
        export.start()
        task.update(
            status="SUBMITTED", remote_state="READY", task_id=export.id, attempts=attempt,
            active_description=description, submitted_at_utc=now(), error=None,
        )
        submitted += 1
    return submitted


def summary(registry: dict) -> dict:
    statuses = pd.Series([x["status"] for x in registry["tasks"]]).value_counts().to_dict()
    return {
        "planned": MAX_TASKS,
        "statuses": statuses,
        "submitted_unique": sum(bool(x.get("task_id")) for x in registry["tasks"]),
        "qc_completed": sum(x["status"] == "QC_COMPLETED" for x in registry["tasks"]),
        "failed_blocked": sum(x["status"] == "FAILED_BLOCKED" for x in registry["tasks"]),
        "eecu_seconds": sum(float(x.get("batch_eecu_usage_seconds") or 0) for x in registry["tasks"]),
        "download_bytes": sum(int(x.get("download_bytes") or 0) for x in registry["tasks"]),
    }


def run_scope(scope: str, max_runtime_minutes: int, poll_seconds: int) -> dict:
    initialize()
    verify_preparation_locks()
    if not (OUT / "scene_enumeration.json").exists():
        raise RuntimeError("Run preflight first; scene enumeration/manifests must be frozen before submission")
    registry = load_registry()
    targets = select_scope(registry, scope)
    state = read_json(STATE) if STATE.exists() else {"phase": 18, "created_at_utc": now()}
    deadline = time.monotonic() + max_runtime_minutes * 60 if max_runtime_minutes else None
    while True:
        refresh(registry)
        download_completed(registry)
        blocked = [x for x in targets if x["status"] == "FAILED_BLOCKED"]
        if blocked:
            state.update(status="PAUSED_BLOCKED", scope=scope, blocker=[{"task_key": x["task_key"], "error": x.get("error")} for x in blocked])
            save_registry(registry, state)
            return summary(registry) | {"scheduler_status": state["status"], "blocker": state["blocker"]}
        if all(x["status"] == "QC_COMPLETED" for x in targets):
            state.update(status=f"{scope.upper()}_COMPLETED", scope=scope, completed_at_utc=now())
            save_registry(registry, state)
            return summary(registry) | {"scheduler_status": state["status"]}
        submit_available(registry, targets)
        state.update(status="RUNNING", scope=scope)
        save_registry(registry, state)
        print(json.dumps(summary(registry)), flush=True)
        if deadline and time.monotonic() >= deadline:
            state["status"] = "PAUSED_RUNTIME_LIMIT"
            save_registry(registry, state)
            return summary(registry) | {"scheduler_status": state["status"]}
        time.sleep(max(10, poll_seconds))


def status() -> dict:
    initialize()
    registry = load_registry()
    refresh(registry)
    download_completed(registry)
    save_registry(registry, read_json(STATE) if STATE.exists() else {"phase": 18, "status": "STATUS"})
    return summary(registry)


def smoke() -> dict:
    """Synchronous two-row schema smoke test; creates no export task."""
    initialize()
    grid, centroids = load_ee_grids()
    results = {}
    for source in ["OBSERVED_MONTHLY", "SCENE_TARGET", "SCENE_ERA5", "SCENE_S1", "SCENE_S2"]:
        try:
            info = task_collection(source, grid, centroids, 2025, 1).limit(2).getInfo()
            rows = [x.get("properties", {}) for x in info.get("features", [])]
            results[source] = {
                "status": "PASS",
                "rows": len(rows),
                "properties": sorted({k for row in rows for k in row}),
            }
        except Exception as exc:
            results[source] = {
                "status": "FAIL",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
    payload = {
        "status": "PASS" if all(x["status"] == "PASS" for x in results.values()) else "FAIL",
        "generated_at_utc": now(),
        "scope": "two rows per source, 2025-01, read-only synchronous reduction, no export",
        "results": results,
    }
    write_json(OUT / "execution_schema_smoke.json", payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preflight", "smoke", "observed", "scene-canary", "scene-rest", "status"])
    parser.add_argument("--max-runtime-minutes", type=int, default=45)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    if args.action == "preflight":
        result = preflight()
    elif args.action == "smoke":
        result = smoke()
    elif args.action == "status":
        result = status()
    else:
        result = run_scope(args.action, args.max_runtime_minutes, args.poll_seconds)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("status", "PASS") != "FAIL" and not result.get("failed_blocked") else 2


if __name__ == "__main__":
    raise SystemExit(main())
