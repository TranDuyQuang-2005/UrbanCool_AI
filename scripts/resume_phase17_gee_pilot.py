"""Execute the locked Phase-17 Earth Engine pilot safely and resumably.

This runner never changes the Phase-14 master, never opens 2026 data, never
trains a model, and never creates work outside the 72 logical task keys frozen
in ``gee_task_manifest.csv``.  Earth Engine tables are exported to a dedicated
asset folder, downloaded locally, and checked before a task is marked complete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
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
PILOT = ROOT / "data/pilot/phase17_data_recovery"
REPORT = ROOT / "reports/phase17_data_recovery"
GRID_PATH = ROOT / "data/full_city/master/grid_catalog.parquet"
LOCKED_MANIFEST = PILOT / "pilot_manifest.json"
TASK_PLAN = PILOT / "gee_task_manifest.csv"
REGISTRY = PILOT / "gee_task_registry.json"
STATE = PILOT / "gee_execution_state.json"
RAW = PILOT / "raw_tasks"
ASSET_FOLDER = f"projects/{PROJECT}/assets/phase17_data_recovery"
MAX_ACTIVE = 2
MAX_ATTEMPTS = 3
CANARY_MONTH = (2022, 1)
TERMINAL = {"QC_COMPLETED", "FAILED_BLOCKED"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    tmp.replace(path)


def initialize() -> None:
    ee.Initialize(project=PROJECT)


def asset_exists(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except Exception:
        return False


def ensure_asset_folder() -> None:
    if not asset_exists(ASSET_FOLDER):
        ee.data.createAsset({"type": "FOLDER"}, ASSET_FOLDER)


def verify_locks() -> dict:
    locked = read_json(LOCKED_MANIFEST)
    checks = {
        "cell_manifest": sha(PILOT / "pilot_cells_500.csv") == locked["cell_manifest_sha256"],
        "cell_month_manifest": sha(PILOT / "pilot_cell_month_manifest.csv") == locked["cell_month_manifest_sha256"],
        "forensic_manifest": sha(PILOT / "forensic_cell_month_manifest.csv") == locked["forensic_manifest_sha256"],
    }
    plan = pd.read_csv(TASK_PLAN)
    checks["task_plan_72_unique"] = len(plan) == 72 and not plan.task_key.duplicated().any()
    checks["task_dates_locked"] = set(zip(plan.year.astype(int), plan.month.astype(int))) == {
        tuple(map(int, item.split("-"))) for item in locked["months"]
    }
    if not all(checks.values()):
        raise RuntimeError(f"Locked manifest verification failed: {checks}")
    return checks


def load_grid(limit: int | None = None) -> ee.FeatureCollection:
    selected = pd.read_csv(PILOT / "pilot_cells_500.csv", dtype={"cell_id": str})
    if limit:
        selected = selected.head(limit)
    grid = gpd.read_parquet(GRID_PATH)
    grid["cell_id"] = grid.cell_id.astype(str)
    grid = grid[grid.cell_id.isin(set(selected.cell_id))][["cell_id", "geometry"]].to_crs(4326)
    order = {cell: i for i, cell in enumerate(selected.cell_id)}
    grid["_order"] = grid.cell_id.map(order)
    grid = grid.sort_values("_order")
    if len(grid) != len(selected):
        raise RuntimeError(f"Grid join failed: {len(grid)} != {len(selected)}")
    features = []
    for row in grid.itertuples(index=False):
        features.append(ee.Feature(ee.Geometry(row.geometry.__geo_interface__), {"cell_id": row.cell_id}))
    return ee.FeatureCollection(features)


def month_bounds(year: int, month: int) -> tuple[ee.Date, ee.Date]:
    start = ee.Date.fromYMD(year, month, 1)
    return start, start.advance(1, "month")


def null_geometry(fc: ee.FeatureCollection, **properties) -> ee.FeatureCollection:
    def clean(feature):
        feature = ee.Feature(feature)
        # Table-to-Asset rejects null geometry.  A centroid retains cell
        # identity/mapping without duplicating full polygons for every scene.
        out = ee.Feature(feature.geometry().centroid(1), feature.toDictionary())
        return out.set(properties)
    return fc.map(clean)


def centroid_grid(grid: ee.FeatureCollection) -> ee.FeatureCollection:
    """Map a coarse source to the native pixel containing each cell centroid."""
    def one(feature):
        feature = ee.Feature(feature)
        return ee.Feature(feature.geometry().centroid(1), {"cell_id": feature.get("cell_id")})
    return grid.map(one)


def landsat_collection(grid: ee.FeatureCollection, year: int, month: int) -> ee.ImageCollection:
    start, end = month_bounds(year, month)
    return (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
            .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
            .filterBounds(grid.geometry()).filterDate(start, end)
            .filter(ee.Filter.eq("PROCESSING_LEVEL", "L2SP")))


def landsat_bands(image: ee.Image) -> ee.Image:
    qa = image.select("QA_PIXEL")
    base = qa.bitwiseAnd(63).eq(0).And(image.select("QA_RADSAT").eq(0)).And(image.select("ST_B10").gt(0))
    lst = image.select("ST_B10").multiply(0.00341802).add(149).subtract(273.15)
    stqa = image.select("ST_QA").multiply(0.01)
    cdist = image.select("ST_CDIST").multiply(0.01)
    emis = image.select("ST_EMIS").multiply(0.0001)
    emsd = image.select("ST_EMSD").multiply(0.0001)
    masks = {
        "q0": base,
        "q1": base.And(stqa.lte(3)).And(cdist.gte(0.5)).And(emsd.lte(0.03)),
        "q2": base.And(stqa.lte(2)).And(cdist.gte(1.0)).And(emsd.lte(0.02)),
        "q3": base.And(stqa.lte(1)).And(cdist.gte(2.0)).And(emsd.lte(0.01)),
    }
    bands = [
        image.select("ST_B10").rename("raw_st_b10_dn"), lst.rename("lst_unmasked_c"),
        stqa.rename("st_qa_k"), cdist.rename("st_cdist_km"), emis.rename("st_emis"), emsd.rename("st_emsd"),
        image.select("QA_PIXEL").rename("qa_pixel_raw"), image.select("QA_RADSAT").rename("qa_radsat_raw"),
    ]
    for name, mask in masks.items():
        bands.append(lst.updateMask(mask).rename(f"lst_{name}_c"))
        bands.append(mask.unmask(0).toFloat().rename(f"valid_{name}"))
    return ee.Image.cat(bands).copyProperties(image, ["system:id", "system:time_start", "SPACECRAFT_ID", "PROCESSING_LEVEL"])


def landsat_task(grid: ee.FeatureCollection, year: int, month: int) -> ee.FeatureCollection:
    raw = landsat_collection(grid, year, month)
    prepared = raw.map(landsat_bands)
    min_obs = {"q0": 1, "q1": 1, "q2": 2, "q3": 3}
    monthly_bands = []
    for name, minimum in min_obs.items():
        values = prepared.select(f"lst_{name}_c")
        obs = values.count()
        monthly_bands.extend([
            values.median().updateMask(obs.gte(minimum)).rename(f"lst_{name}_c"),
            obs.toFloat().rename(f"obs_{name}"),
            obs.gte(minimum).unmask(0).toFloat().rename(f"valid_fraction_{name}"),
        ])
    monthly_img = ee.Image.cat(monthly_bands)
    monthly = monthly_img.reduceRegions(grid, ee.Reducer.mean(), 30, "EPSG:32648", tileScale=4)
    monthly = null_geometry(monthly, source="LANDSAT", row_kind="MONTHLY", year=year, month=month,
                            scene_count=raw.size(), aggregation="PIXEL_TEMPORAL_MEDIAN_THEN_SPATIAL_MEAN")

    images = prepared.toList(prepared.size())
    indexes = ee.List.sequence(0, prepared.size().subtract(1))
    reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)
    def one_scene(index):
        image = ee.Image(images.get(index))
        reduced = image.reduceRegions(grid, reducer, 30, "EPSG:32648", tileScale=4)
        return null_geometry(
            reduced, source="LANDSAT", row_kind="SCENE", year=year, month=month,
            scene_id=image.get("system:id"), acquisition_time_ms=image.get("system:time_start"),
            spacecraft=image.get("SPACECRAFT_ID"), processing_level=image.get("PROCESSING_LEVEL"))
    scenes = ee.FeatureCollection(indexes.map(one_scene)).flatten()
    return monthly.merge(scenes)


def s1_task(grid: ee.FeatureCollection, year: int, month: int) -> ee.FeatureCollection:
    start, end = month_bounds(year, month)
    base = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(grid.geometry()).filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    bands = []
    counts = {}
    for orbit, label in [("ASCENDING", "asc"), ("DESCENDING", "desc")]:
        coll = base.filter(ee.Filter.eq("orbitProperties_pass", orbit))
        def prep(image):
            vv = image.select("VV")
            vh = image.select("VH")
            return ee.Image.cat([vv.rename(f"s1_vv_{label}_db"), vh.rename(f"s1_vh_{label}_db"),
                                 vv.subtract(vh).rename(f"s1_vv_minus_vh_{label}_db"),
                                 image.select("angle").rename(f"s1_angle_{label}_deg")])
        p = coll.map(prep)
        bands.extend([p.select(f"s1_vv_{label}_db").median(), p.select(f"s1_vh_{label}_db").median(),
                      p.select(f"s1_vv_minus_vh_{label}_db").median(), p.select(f"s1_angle_{label}_deg").mean(),
                      p.select(f"s1_vv_{label}_db").count().toFloat().rename(f"s1_obs_{label}")])
        counts[label] = coll.size()
    image = ee.Image.cat(bands)
    reduced = image.reduceRegions(grid, ee.Reducer.mean(), 20, "EPSG:32648", tileScale=4)
    return null_geometry(reduced, source="SENTINEL1", row_kind="MONTHLY", year=year, month=month,
                         asc_scene_count=counts["asc"], desc_scene_count=counts["desc"])


def modis_task(grid: ee.FeatureCollection, year: int, month: int, aqua: bool) -> ee.FeatureCollection:
    start, end = month_bounds(year, month)
    asset = "MODIS/061/MYD11A1" if aqua else "MODIS/061/MOD11A1"
    prefix = "aqua" if aqua else "terra"
    raw = ee.ImageCollection(asset).filterBounds(grid.geometry()).filterDate(start, end)
    def prep(image):
        day_ok = image.select("QC_Day").bitwiseAnd(3).lte(1)
        night_ok = image.select("QC_Night").bitwiseAnd(3).lte(1)
        return ee.Image.cat([
            image.select("LST_Day_1km").multiply(0.02).subtract(273.15).updateMask(day_ok).rename(f"modis_{prefix}_day_c"),
            image.select("LST_Night_1km").multiply(0.02).subtract(273.15).updateMask(night_ok).rename(f"modis_{prefix}_night_c"),
            image.select("Day_view_time").multiply(0.1).updateMask(day_ok).rename(f"modis_{prefix}_day_local_hour"),
            image.select("Night_view_time").multiply(0.1).updateMask(night_ok).rename(f"modis_{prefix}_night_local_hour"),
            image.select("Day_view_angle").subtract(65).updateMask(day_ok).rename(f"modis_{prefix}_day_view_angle"),
            image.select("Night_view_angle").subtract(65).updateMask(night_ok).rename(f"modis_{prefix}_night_view_angle"),
        ])
    p = raw.map(prep)
    names = [f"modis_{prefix}_{suffix}" for suffix in ["day_c", "night_c", "day_local_hour", "night_local_hour", "day_view_angle", "night_view_angle"]]
    image = p.select(names).median().addBands(p.select(names[0]).count().rename(f"modis_{prefix}_day_obs")).addBands(
        p.select(names[1]).count().rename(f"modis_{prefix}_night_obs"))
    native = ee.Image(raw.first()).select("LST_Day_1km").projection()
    pixels = ee.Image.pixelCoordinates(native).rename([f"modis_{prefix}_pixel_x", f"modis_{prefix}_pixel_y"])
    reduced = image.addBands(pixels).reduceRegions(centroid_grid(grid), ee.Reducer.first(), 1000, native, tileScale=4)
    return null_geometry(reduced, source="MODIS_AQUA" if aqua else "MODIS_TERRA", row_kind="MONTHLY",
                         year=year, month=month, scene_count=raw.size(),
                         coarse_mapping="NATIVE_PIXEL_CONTAINING_500M_CELL_CENTROID_NOT_500M_TRUTH")


def era5_task(grid: ee.FeatureCollection, year: int, month: int) -> ee.FeatureCollection:
    start, end = month_bounds(year, month)
    raw = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY").filterDate(start, end)
    def states(image):
        u = image.select("u_component_of_wind_10m")
        v = image.select("v_component_of_wind_10m")
        return ee.Image.cat([
            image.select("skin_temperature").subtract(273.15).rename("era5_skin_c"),
            image.select("temperature_2m").subtract(273.15).rename("era5_air2m_c"),
            image.select("dewpoint_temperature_2m").subtract(273.15).rename("era5_dewpoint2m_c"),
            image.select("volumetric_soil_water_layer_1").rename("era5_soil_water_l1"),
            u.pow(2).add(v.pow(2)).sqrt().rename("era5_wind10m_ms"),
        ])
    mean = raw.map(states).mean()
    sums = raw.select(["total_precipitation_hourly", "surface_solar_radiation_downwards_hourly"]).sum().rename(
        ["era5_precip_month_m", "era5_solar_month_j_m2"])
    image = mean.addBands(sums).addBands(raw.select("skin_temperature").count().rename("era5_hour_count"))
    native = ee.Image(raw.first()).select("skin_temperature").projection()
    pixels = ee.Image.pixelCoordinates(native).rename(["era5_pixel_x", "era5_pixel_y"])
    reduced = image.addBands(pixels).reduceRegions(centroid_grid(grid), ee.Reducer.first(), 11132, native, tileScale=4)
    return null_geometry(reduced, source="ERA5LAND_HOURLY", row_kind="MONTHLY", year=year, month=month,
                         image_count=raw.size(), aggregation="HOURLY_STATE_MEAN_ACCUMULATION_SUM",
                         coarse_mapping="NATIVE_PIXEL_CONTAINING_500M_CELL_CENTROID_NOT_500M_TRUTH")


def s2_task(grid: ee.FeatureCollection, year: int, month: int) -> ee.FeatureCollection:
    start, end = month_bounds(year, month)
    raw = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(grid.geometry()).filterDate(start, end)
    def prep(image):
        scl = image.select("SCL")
        clear = (scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(8))
                 .And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11)))
        green = image.select("B3").multiply(0.0001)
        red = image.select("B4").multiply(0.0001)
        nir = image.select("B8").multiply(0.0001)
        swir1 = image.select("B11").multiply(0.0001)
        return ee.Image.cat([
            nir.subtract(red).divide(nir.add(red)).rename("s2_ndvi"),
            swir1.subtract(nir).divide(swir1.add(nir)).rename("s2_ndbi"),
            nir.subtract(swir1).divide(nir.add(swir1)).rename("s2_ndmi"),
            green.subtract(swir1).divide(green.add(swir1)).rename("s2_mndwi"),
        ]).updateMask(clear)
    p = raw.map(prep)
    image = p.median().addBands(p.select("s2_ndvi").count().rename("s2_clear_obs"))
    dw_names = ["water", "trees", "grass", "flooded_vegetation", "crops", "shrub_and_scrub", "built", "bare", "snow_and_ice"]
    dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(grid.geometry()).filterDate(start, end)
    dw_img = dw.select(dw_names).mean().rename([f"dw_{name}_prob" for name in dw_names])
    dw_img = dw_img.addBands(dw.select("water").count().rename("dw_obs"))
    image = image.addBands(dw_img)
    reduced = image.reduceRegions(grid, ee.Reducer.mean(), 20, "EPSG:32648", tileScale=4)
    return null_geometry(reduced, source="SENTINEL2_SR_DW", row_kind="MONTHLY", year=year, month=month,
                         s2_scene_count=raw.size(), dw_scene_count=dw.size())


def task_collection(source: str, grid: ee.FeatureCollection, year: int, month: int) -> ee.FeatureCollection:
    if source == "LANDSAT_SCENE_QA":
        return landsat_task(grid, year, month)
    if source == "SENTINEL1":
        return s1_task(grid, year, month)
    if source == "MODIS_TERRA":
        return modis_task(grid, year, month, aqua=False)
    if source == "MODIS_AQUA":
        return modis_task(grid, year, month, aqua=True)
    if source == "ERA5LAND_HOURLY":
        return era5_task(grid, year, month)
    if source == "SENTINEL2_SR":
        return s2_task(grid, year, month)
    raise ValueError(f"Unknown locked source: {source}")


def initial_registry() -> dict:
    verify_locks()
    plan = pd.read_csv(TASK_PLAN)
    tasks = []
    for row in plan.itertuples(index=False):
        asset_id = f"{ASSET_FOLDER}/{row.task_key}"
        tasks.append({
            "task_key": row.task_key, "source": row.source, "year": int(row.year), "month": int(row.month),
            "asset_id": asset_id, "description": row.task_key, "status": "PENDING", "attempts": 0,
            "max_attempts": MAX_ATTEMPTS, "task_id": None, "remote_state": None, "error": None,
            "submitted_at_utc": None, "completed_at_utc": None, "download_path": None, "sha256": None,
            "row_count": None, "monthly_rows": None, "scene_rows": None, "batch_eecu_usage_seconds": None,
            "canary": (int(row.year), int(row.month)) == CANARY_MONTH,
        })
    return {"phase": 17, "project": PROJECT, "asset_folder": ASSET_FOLDER, "created_at_utc": now(),
            "locked_task_count": 72, "max_active": MAX_ACTIVE, "tasks": tasks}


def load_registry() -> dict:
    if not REGISTRY.exists():
        registry = initial_registry()
        write_json(REGISTRY, registry)
    registry = read_json(REGISTRY)
    keys = {t["task_key"] for t in registry["tasks"]}
    plan_keys = set(pd.read_csv(TASK_PLAN).task_key)
    if len(registry["tasks"]) != 72 or keys != plan_keys:
        raise RuntimeError("Registry diverges from locked 72-task plan")
    for task in registry["tasks"]:
        task.setdefault("active_description", task["description"])
    return registry


def save_registry(registry: dict, state: dict | None = None) -> None:
    registry["updated_at_utc"] = now()
    write_json(REGISTRY, registry)
    if state is not None:
        state["updated_at_utc"] = now()
        write_json(STATE, state)


def smoke() -> dict:
    initialize()
    verify_locks()
    grid = load_grid(limit=2)
    results = {}
    for source in pd.read_csv(TASK_PLAN).source.unique():
        try:
            fc = task_collection(source, grid, *CANARY_MONTH).limit(8)
            info = fc.getInfo()
            rows = [item.get("properties", {}) for item in info.get("features", [])]
            results[source] = {"status": "PASS", "returned_rows": len(rows),
                               "non_null_properties": sorted({k for row in rows for k, v in row.items() if v is not None}),
                               "sample": rows[:1]}
        except Exception as exc:
            results[source] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
    # Dynamic World is embedded in the locked Sentinel-2 task, but record its independent catalog smoke status.
    dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(grid.geometry()).filterDate("2022-01-01", "2022-02-01")
    results["DYNAMIC_WORLD_EMBEDDED"] = {"status": "PASS" if int(dw.size().getInfo()) else "FAIL",
                                          "image_count": int(dw.size().getInfo())}
    payload = {"status": "PASS" if all(x["status"] == "PASS" for x in results.values()) else "FAIL",
               "project": PROJECT, "scope": "2 locked cells; 2022-01; synchronous real reductions; no export",
               "generated_at_utc": now(), "sources": results}
    write_json(REPORT / "earth_engine_multisource_smoke.json", payload)
    return payload


def active_count(registry: dict) -> int:
    return sum(t["status"] in {"SUBMITTED", "READY", "RUNNING"} for t in registry["tasks"])


def refresh(registry: dict) -> None:
    remote = {item.get("id"): item for item in ee.data.getTaskList()}
    for task in registry["tasks"]:
        if task["status"] in TERMINAL:
            continue
        if not task.get("task_id"):
            matches = [item for item in remote.values() if item.get("description") == task["active_description"]]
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
        if state in {"READY", "RUNNING"}:
            task["status"] = state
        elif state == "COMPLETED" or asset_exists(task["asset_id"]):
            task["status"] = "REMOTE_COMPLETED"
            task["completed_at_utc"] = task.get("completed_at_utc") or now()
        elif state in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
            task["error"] = status.get("error_message")
            retryable = any(token in str(task["error"]).lower() for token in ["internal", "timeout", "429", "quota", "unavailable"])
            task["status"] = "FAILED_RETRYABLE" if retryable and task["attempts"] < MAX_ATTEMPTS else "FAILED_BLOCKED"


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
                with urlopen(url, timeout=600) as response, part.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                part.replace(csv_path)
                task["download_error"] = None
            except (HTTPError, URLError, TimeoutError, ConnectionError, OSError) as exc:
                part.unlink(missing_ok=True)
                attempts = int(task.get("download_attempts") or 0) + 1
                task.update(download_attempts=attempts, download_error=f"{type(exc).__name__}: {exc}",
                            download_last_failed_at_utc=now())
                if attempts >= 6:
                    task["status"] = "FAILED_BLOCKED"
                    task["error"] = f"Download retry limit reached: {task['download_error']}"
                else:
                    task["status"] = "DOWNLOAD_RETRY_PENDING"
                continue
        frame = pd.read_csv(csv_path)
        monthly = int(frame.row_kind.eq("MONTHLY").sum()) if "row_kind" in frame else 0
        scenes = int(frame.row_kind.eq("SCENE").sum()) if "row_kind" in frame else 0
        expected_monthly = 500
        if monthly != expected_monthly or frame.cell_id.astype(str).nunique() != 500:
            task["status"] = "FAILED_BLOCKED"
            task["error"] = f"QC row mismatch monthly={monthly}, unique_cells={frame.cell_id.nunique()}"
            continue
        parquet_path = RAW / f"{task['task_key']}.parquet"
        frame.to_parquet(parquet_path, index=False)
        task.update(status="QC_COMPLETED", download_path=str(parquet_path.relative_to(ROOT)), sha256=sha(parquet_path),
                    row_count=len(frame), monthly_rows=monthly, scene_rows=scenes, qc_completed_at_utc=now())


def submit_available(registry: dict, canary_only: bool) -> int:
    ensure_asset_folder()
    capacity = max(0, MAX_ACTIVE - active_count(registry))
    if not capacity:
        return 0
    submitted = 0
    grid = None
    for task in registry["tasks"]:
        if submitted >= capacity:
            break
        if canary_only and not task["canary"]:
            continue
        if task["status"] not in {"PENDING", "FAILED_RETRYABLE"}:
            continue
        if asset_exists(task["asset_id"]):
            task["status"] = "REMOTE_COMPLETED"
            continue
        grid = grid or load_grid()
        collection = task_collection(task["source"], grid, task["year"], task["month"])
        attempt = int(task["attempts"]) + 1
        active_description = task["description"] if attempt == 1 else f"{task['description']}_a{attempt}"
        export = ee.batch.Export.table.toAsset(collection=collection, description=active_description, assetId=task["asset_id"])
        export.start()
        task.update(status="SUBMITTED", remote_state="READY", task_id=export.id,
                    attempts=attempt, active_description=active_description, submitted_at_utc=now(), error=None)
        submitted += 1
    return submitted


def summary(registry: dict) -> dict:
    counts = pd.Series([t["status"] for t in registry["tasks"]]).value_counts().to_dict()
    return {"project": PROJECT, "task_statuses": counts, "planned": 72,
            "submitted_unique": sum(bool(t.get("task_id")) for t in registry["tasks"]),
            "completed": sum(t["status"] == "QC_COMPLETED" for t in registry["tasks"]),
            "failed_blocked": sum(t["status"] == "FAILED_BLOCKED" for t in registry["tasks"]),
            "rows_downloaded": sum(int(t.get("row_count") or 0) for t in registry["tasks"]),
            "eecu_seconds_reported": sum(float(t.get("batch_eecu_usage_seconds") or 0) for t in registry["tasks"])}


def run(canary_only: bool, max_runtime_minutes: int, poll_seconds: int) -> dict:
    initialize()
    verify_locks()
    registry = load_registry()
    state = read_json(STATE) if STATE.exists() else {"phase": 17, "status": "RUNNING", "created_at_utc": now()}
    deadline = time.monotonic() + max_runtime_minutes * 60 if max_runtime_minutes else None
    while True:
        refresh(registry)
        download_completed(registry)
        blocked = [t for t in registry["tasks"] if t["status"] == "FAILED_BLOCKED" and (t["canary"] or not canary_only)]
        if blocked:
            state.update(status="PAUSED_BLOCKED", blocker=[{"task_key": t["task_key"], "error": t["error"]} for t in blocked])
            save_registry(registry, state)
            return summary(registry) | {"scheduler_status": state["status"], "blocker": state["blocker"]}
        target = [t for t in registry["tasks"] if t["canary"]] if canary_only else registry["tasks"]
        if all(t["status"] == "QC_COMPLETED" for t in target):
            state.update(status="CANARY_COMPLETED" if canary_only else "ALL_TASKS_COMPLETED", completed_at_utc=now())
            save_registry(registry, state)
            return summary(registry) | {"scheduler_status": state["status"]}
        submit_available(registry, canary_only)
        state["status"] = "RUNNING_CANARY" if canary_only else "RUNNING_ALL"
        save_registry(registry, state)
        print(json.dumps(summary(registry), ensure_ascii=False), flush=True)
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
    save_registry(registry, read_json(STATE) if STATE.exists() else {"phase": 17, "status": "STATUS"})
    return summary(registry)


def repair_null_geometry_failures() -> dict:
    """Release only the known canary schema failure after the code fix."""
    registry = load_registry()
    repaired = []
    for task in registry["tasks"]:
        if task["status"] == "FAILED_BLOCKED" and task.get("error") == "Unable to export features with null geometry.":
            if int(task["attempts"]) >= MAX_ATTEMPTS:
                continue
            repaired.append(task["task_key"])
            task.update(status="PENDING", task_id=None, remote_state=None, error=None,
                        active_description=f"{task['description']}_a{int(task['attempts']) + 1}")
    save_registry(registry, read_json(STATE) if STATE.exists() else {"phase": 17, "status": "REPAIRED"})
    return {"status": "REPAIRED", "tasks": repaired, "count": len(repaired)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["smoke", "canary", "run", "status", "repair-null-geometry"])
    parser.add_argument("--max-runtime-minutes", type=int, default=30)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    if args.action == "smoke":
        result = smoke()
    elif args.action == "canary":
        result = run(True, args.max_runtime_minutes, args.poll_seconds)
    elif args.action == "run":
        result = run(False, args.max_runtime_minutes, args.poll_seconds)
    elif args.action == "status":
        result = status()
    else:
        result = repair_null_geometry_failures()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status", "PASS") != "FAIL" and not result.get("failed_blocked") else 2


if __name__ == "__main__":
    raise SystemExit(main())
