"""Approved Phase-17 supplemental Landsat QA execution.

The runner is bounded to the 12 logical tasks authorized by the immutable
proposal manifest.  It never touches the Phase-14 master, previous 72-task
registry, 2026 data, model checkpoints, PostgreSQL, or Vercel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import mapping


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/phase17_data_recovery"
PILOT = ROOT / "data/pilot/phase17_data_recovery"
RAW = PILOT / "supplemental_raw_tasks"
PROPOSAL = OUT / "supplemental_gee_manifest.json"
EXECUTION = OUT / "supplemental_execution_manifest.json"
CHANGE_LOG = OUT / "supplemental_manifest_change_log.json"
REGISTRY = OUT / "supplemental_task_registry.json"
DEV_SCENES = OUT / "frozen_development_scene_ids.json"
HELDOUT_SCENES = OUT / "frozen_heldout_scene_ids.json"
GEOMETRY_REGISTRY = OUT / "supplemental_geometry_registry.csv"
PREFLIGHT = OUT / "supplemental_preflight.json"
ACCEPTANCE = OUT / "qa_acceptance_gates.json"
MASTER = ROOT / "data/full_city/master/grid_month_features.parquet"
GRID = ROOT / "data/spatial/hcm_2025_grid_500m.parquet"
BOUNDARY = ROOT / "data/spatial/hcm_2025_boundary.geojson"
PROJECT = "urbancool-ai-huit-2026"
ASSET_FOLDER = f"projects/{PROJECT}/assets/phase17_qa_supplemental"
EXPECTED_PROPOSAL_SHA = "BCBD1AFBC7F9A2943AC22F5A3CE3C9B9AA79E79CEF6553D51F983896D62C3226"
EXPECTED_MASTER_SHA = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
MAX_ACTIVE = 2
MAX_ATTEMPTS = 3
FILL_VALUE = -9999
RECONSTRUCTION_TOLERANCE = {
    "per_cell_absolute_error_c_max": 0.25,
    "cohort_mae_c_max": 0.10,
    "finite_reconstruction_fraction_min": 1.0,
    "frozen_before_execution": True,
}
FORENSIC_SCENES = [
    "LC08_125052_20220924", "LC09_125053_20221002", "LC09_125052_20221018",
    "LC09_125053_20221018", "LC09_125053_20230717", "LC08_125052_20250511",
]
NINE_CASES = {
    "1338_2357", "1335_2364", "1336_2363", "1334_2365", "1334_2366",
    "1338_2363", "1376_2345", "1378_2346", "1376_2346",
}
PROFILES = [
    "original", "q0",
    *[f"qa_{value}" for value in (1, 2, 3, 4, 5, 6, 8, 10)],
    *[f"cdist_{label}" for label in ("0", "0p1", "0p25", "0p5", "1", "2")],
    *[f"emsd_{label}" for label in ("0p01", "0p02", "0p03", "0p05", "0p08")],
    "emis_present", "q1", "q2", "q3",
]
QA_VALUES = {"1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0, "5": 5.0, "6": 6.0, "8": 8.0, "10": 10.0}
CDIST_VALUES = {"0": 0.0, "0p1": 0.1, "0p25": 0.25, "0p5": 0.5, "1": 1.0, "2": 2.0}
EMSD_VALUES = {"0p01": 0.01, "0p02": 0.02, "0p03": 0.03, "0p05": 0.05, "0p08": 0.08}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    temp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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


def full_scene_id(short_id: str) -> str:
    collection = "LC08" if short_id.startswith("LC08_") else "LC09"
    return f"LANDSAT/{collection}/C02/T1_L2/{short_id}"


def verify_invariants() -> None:
    if sha(PROPOSAL) != EXPECTED_PROPOSAL_SHA:
        raise RuntimeError(f"Approved proposal checksum mismatch: {sha(PROPOSAL)}")
    if sha(MASTER) != EXPECTED_MASTER_SHA:
        raise RuntimeError(f"Master checksum mismatch: {sha(MASTER)}")


def local_geometry() -> tuple[gpd.GeoDataFrame, object]:
    grid = gpd.read_parquet(GRID)
    grid["cell_id"] = grid.cell_id.astype(str)
    boundary = gpd.read_file(BOUNDARY).to_crs(grid.crs).geometry.iloc[0]
    grid["clipped_geometry"] = grid.geometry.intersection(boundary)
    grid["full_geometry_wkb_sha256"] = grid.geometry.map(lambda item: hashlib.sha256(item.wkb).hexdigest().upper())
    grid["clipped_geometry_wkb_sha256"] = grid.clipped_geometry.map(lambda item: hashlib.sha256(item.wkb).hexdigest().upper())
    return grid, boundary


def select_development_scenes() -> dict:
    scene = pd.read_parquet(PILOT / "pilot_scene_level.parquet")
    scene = scene[scene.source.eq("LANDSAT")].copy()
    summaries = scene.groupby(["year", "month", "scene_id"], as_index=False).agg(
        cell_rows=("cell_id", "size"), q0_valid_cell_rows=("lst_q0_c_mean", lambda values: int(values.notna().sum()))
    )
    selected = (
        summaries.sort_values(["year", "month", "q0_valid_cell_rows", "scene_id"], ascending=[True, True, False, True])
        .groupby(["year", "month"], sort=True).head(3).copy()
    )
    selected["short_scene_id"] = selected.scene_id.str.rsplit("/", n=1).str[-1]
    return {
        "status": "LOCKED_DEVELOPMENT_ALREADY_INFLUENCED_PRIOR_QA",
        "locked_at_utc": now(),
        "selection_basis": "Top three prior-pilot scenes per locked development month by existing Q0 valid-cell count; development only, never independent evaluation.",
        "already_influenced_decisions": True,
        "prior_pilot_months": sorted({f"{int(row.year):04d}-{int(row.month):02d}" for row in selected.itertuples()}),
        "scene_count": len(selected),
        "scenes": selected.to_dict("records"),
    }


def ee_boundary_geometry() -> ee.Geometry:
    boundary = gpd.read_file(BOUNDARY).to_crs(4326).geometry.iloc[0]
    return ee.Geometry(mapping(boundary), geodesic=False)


def query_period_scene_ids(year: int, month: int) -> list[str]:
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")
    collection = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
        .filterBounds(ee_boundary_geometry()).filterDate(start, end)
        .filter(ee.Filter.eq("PROCESSING_LEVEL", "L2SP"))
        .sort("system:index")
    )
    return [str(value) for value in collection.aggregate_array("system:id").getInfo()]


def select_heldout_scenes() -> dict:
    development_ids = {item["scene_id"] for item in read_json(DEV_SCENES)["scenes"]}
    prior_all = set(pd.read_parquet(PILOT / "pilot_scene_level.parquet", columns=["scene_id"]).scene_id.dropna().astype(str))
    forensic = {full_scene_id(item) for item in FORENSIC_SCENES}
    selected: list[dict] = []
    for year, month in [(2024, 1), (2024, 4), (2024, 7), (2024, 10)]:
        ids = query_period_scene_ids(year, month)
        by_path_row: dict[str, list[str]] = {}
        for scene_id in ids:
            short = scene_id.rsplit("/", 1)[-1]
            path_row = short.split("_")[1]
            by_path_row.setdefault(path_row, []).append(scene_id)
        for path_row, candidates in sorted(by_path_row.items()):
            chosen = sorted(candidates)[0]
            if chosen not in prior_all and chosen not in forensic and chosen not in development_ids:
                selected.append({"year": year, "month": month, "path_row": path_row, "scene_id": chosen, "short_scene_id": chosen.rsplit("/", 1)[-1]})
    overlap = {item["scene_id"] for item in selected} & (prior_all | forensic | development_ids)
    if overlap or not selected:
        raise RuntimeError(f"Held-out selection invalid: overlap={sorted(overlap)}, count={len(selected)}")
    return {
        "status": "LOCKED_UNINSPECTED_QA_OUTCOMES",
        "locked_at_utc": now(),
        "selection_basis": "First lexicographic L2SP scene ID per WRS path/row in four non-pilot 2024 months; metadata-only selection before QA outcome access.",
        "qa_outcomes_inspected": False,
        "prior_pilot_scene_overlap": 0,
        "forensic_scene_overlap": 0,
        "development_scene_overlap": 0,
        "scene_count": len(selected),
        "scenes": selected,
    }


def period_scene_registry() -> dict[str, list[str]]:
    return {f"{year:04d}-{month:02d}": query_period_scene_ids(year, month) for year, month in [(2022, 9), (2022, 10), (2023, 7), (2025, 5)]}


def build_geometry_registry(grid: gpd.GeoDataFrame, cell_ids: set[str]) -> pd.DataFrame:
    selected = grid[grid.cell_id.isin(cell_ids)].copy()
    frame = pd.DataFrame({
        "cell_id": selected.cell_id,
        "crs": str(grid.crs),
        "full_area_m2": selected.geometry.area,
        "clipped_area_m2": selected.clipped_geometry.area,
        "boundary_intersection_ratio": selected.boundary_intersection_ratio,
        "full_geometry_wkb_sha256": selected.full_geometry_wkb_sha256,
        "clipped_geometry_wkb_sha256": selected.clipped_geometry_wkb_sha256,
        "full_geometry_valid": selected.geometry.is_valid,
        "clipped_geometry_valid": selected.clipped_geometry.is_valid,
        "clipped_geometry_empty": selected.clipped_geometry.is_empty,
    })
    if len(frame) != len(cell_ids) or frame.cell_id.duplicated().any() or frame.clipped_geometry_empty.any():
        raise RuntimeError("Supplemental geometry registry failed uniqueness/coverage checks")
    frame.sort_values("cell_id").to_csv(GEOMETRY_REGISTRY, index=False, encoding="utf-8-sig")
    return frame


def build_task_scope() -> tuple[list[dict], set[str]]:
    proposal = read_json(PROPOSAL)
    outliers = pd.read_csv(OUT / "target_forensic_audit.csv", dtype={"cell_id": str})
    controls = pd.read_csv(OUT / "corrected_target_control_cohort.csv", dtype={"cell_id": str})
    controls["matched_outlier_key"] = controls.matched_outlier_key.astype(str)
    pilot_cells = pd.read_csv(PILOT / "pilot_cells_500.csv", dtype={"cell_id": str}).cell_id.astype(str).tolist()
    all_cells = set(pilot_cells) | set(outliers.cell_id) | set(controls.cell_id)
    tasks: list[dict] = []
    for task in proposal["tasks"]:
        current = dict(task)
        if task["task_key"].startswith("P17SUP_AGG_"):
            subset_out = outliers[(outliers.year == task["year"]) & (outliers.month == task["month"])]
            keys = set(subset_out.cell_id.astype(str) + "|" + subset_out.year.astype(str) + "|" + subset_out.month.astype(str).str.zfill(2))
            subset_ctl = controls[controls.matched_outlier_key.isin(keys)]
            current["outlier_cell_ids"] = sorted(subset_out.cell_id.unique().tolist())
            current["control_cell_ids"] = sorted(subset_ctl.cell_id.unique().tolist())
            current["exact_scene_ids"] = []  # filled from metadata query below
            current["data_role"] = "FORENSIC_ONLY_NO_TUNING" if int(task["year"]) == 2025 else "QA_DEVELOPMENT_AND_FORENSIC"
        elif task["task_key"].startswith("P17SUP_PIXEL_"):
            short = task["scene_id"]
            full = full_scene_id(short)
            affected = outliers[outliers.retrieved_extreme_scene_ids.fillna("").str.contains(short, regex=False)]
            keys = set(affected.cell_id.astype(str) + "|" + affected.year.astype(str) + "|" + affected.month.astype(str).str.zfill(2))
            subset_ctl = controls[controls.matched_outlier_key.isin(keys)]
            current["exact_scene_ids"] = [full]
            current["outlier_cell_ids"] = sorted(affected.cell_id.unique().tolist())
            current["control_cell_ids"] = sorted(subset_ctl.cell_id.unique().tolist())
            current["data_role"] = "FORENSIC_2025_ADJUDICATION_ONLY" if "20250511" in short else "FORENSIC_PIXEL_EVIDENCE"
        elif task["role"] == "QA_THRESHOLD_DEVELOPMENT":
            current["exact_scene_ids"] = [item["scene_id"] for item in read_json(DEV_SCENES)["scenes"]]
            current["cell_ids"] = pilot_cells
            current["data_role"] = "QA_DEVELOPMENT_ALREADY_INFLUENCED"
        else:
            current["exact_scene_ids"] = [item["scene_id"] for item in read_json(HELDOUT_SCENES)["scenes"]]
            current["cell_ids"] = pilot_cells
            current["data_role"] = "HELDOUT_QA_EVALUATION_UNINSPECTED"
        current["status"] = "LOCKED_NOT_SUBMITTED"
        tasks.append(current)
    return tasks, all_cells


def prepare() -> dict:
    verify_invariants()
    initialize()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(DEV_SCENES, select_development_scenes())
    write_json(HELDOUT_SCENES, select_heldout_scenes())
    period_scenes = period_scene_registry()
    tasks, all_cells = build_task_scope()
    for task in tasks:
        if task["task_key"].startswith("P17SUP_AGG_"):
            task["exact_scene_ids"] = period_scenes[f"{int(task['year']):04d}-{int(task['month']):02d}"]
    grid, _ = local_geometry()
    geometry = build_geometry_registry(grid, all_cells)
    development_ids = set(read_json(DEV_SCENES)["scenes"][i]["scene_id"] for i in range(read_json(DEV_SCENES)["scene_count"]))
    heldout_ids = set(item["scene_id"] for item in read_json(HELDOUT_SCENES)["scenes"])
    if development_ids & heldout_ids:
        raise RuntimeError("Development/held-out scene leakage")

    execution = {
        "manifest_version": "phase17-supplemental-execution-1",
        "locked_at_utc": now(),
        "project": PROJECT,
        "authorization": "USER_APPROVED_MAXIMUM_12_LOGICAL_TASKS",
        "approved_proposal": {"path": str(PROPOSAL.relative_to(ROOT)), "sha256": sha(PROPOSAL)},
        "master_sha256": sha(MASTER),
        "task_count": len(tasks),
        "task_keys_unique": len({task["task_key"] for task in tasks}) == len(tasks),
        "source_collections": ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"],
        "date_limit": "2025-12-31; 2026 prohibited",
        "geometry_registry": {"path": str(GEOMETRY_REGISTRY.relative_to(ROOT)), "sha256": sha(GEOMETRY_REGISTRY), "rows": len(geometry)},
        "grid_source_sha256": sha(GRID),
        "boundary_source_sha256": sha(BOUNDARY),
        "development_scene_registry": {"path": str(DEV_SCENES.relative_to(ROOT)), "sha256": sha(DEV_SCENES), "count": len(development_ids), "already_influenced": True},
        "heldout_scene_registry": {"path": str(HELDOUT_SCENES.relative_to(ROOT)), "sha256": sha(HELDOUT_SCENES), "count": len(heldout_ids), "outcomes_inspected": False},
        "development_heldout_scene_overlap": 0,
        "geometry_factorial": {
            "A": "boundary-clipped geometry + original Phase-13 mask",
            "B": "full-cell geometry + original Phase-13 mask",
            "C": "boundary-clipped geometry + Phase-17 Q0 mask",
            "D": "full-cell geometry + Phase-17 Q0 mask",
            "cases": sorted(NINE_CASES),
            "complete_monthly_scene_stack": True,
            "reconstruction_tolerance": RECONSTRUCTION_TOLERANCE,
        },
        "profiles": PROFILES,
        "output_schemas": {
            "pixel": ["cell_id", "cohort", "geometry_variant", "scene_id", "acquisition_time_ms", "pixel_x", "pixel_y", "pixel_area_m2", "ST_B10", "QA_PIXEL", "QA_RADSAT", "ST_QA", "ST_CDIST", "ST_EMIS", "ST_EMSD", "ST_ATRAN", "ST_TRAD", "ST_URAD", "ST_DRAD", "source masks", "original_mask", "q0_mask"],
            "aggregate": ["cell_id", "cohort", "row_kind", "scene_id/year/month", "profile target means", "profile valid area sums", "analysis_geometry_area_m2", "scene_covered_area_m2"],
        },
        "tasks": tasks,
        "submission_authorized": True,
        "max_attempts_per_logical_task": MAX_ATTEMPTS,
    }
    write_json(EXECUTION, execution)
    write_json(CHANGE_LOG, {
        "generated_at_utc": now(),
        "proposal_sha256": sha(PROPOSAL),
        "execution_manifest_sha256": sha(EXECUTION),
        "original_proposal_preserved": True,
        "changes_required_by_user_approval": [
            "Corrected geometry factorial from duplicated A/C design to complete 2x2 geometry-by-mask comparison.",
            "Frozen exact scene IDs, cell IDs, geometry hashes, source collections, data roles and output schemas.",
            "Marked all prior-pilot development scenes as already decision-influencing and selected held-out scenes from non-pilot 2024 months using metadata only.",
            "Frozen reconstruction tolerance before source-pixel results.",
        ],
    })
    write_json(ACCEPTANCE, {
        "status": "FROZEN_BEFORE_DEVELOPMENT_RESULTS",
        "frozen_at_utc": now(),
        "development_candidate_gates": {
            "monthly_coverage_relative_q0_min": 0.60,
            "valid_area_retention_relative_q0_min": 0.50,
            "corrected_control_retention_relative_q0_min": 0.70,
            "minimum_region_coverage_relative_q0": 0.40,
            "minimum_season_coverage_relative_q0": 0.40,
            "median_absolute_target_shift_c_max": 2.0,
            "p95_absolute_target_shift_c_max": 8.0,
            "extreme_source_pixel_retention_max": 0.50,
        },
        "heldout_gates": {
            "monthly_coverage_relative_q0_min": 0.50,
            "valid_area_retention_relative_q0_min": 0.45,
            "minimum_month_coverage_relative_q0": 0.35,
            "median_absolute_target_shift_c_max": 2.0,
            "p95_absolute_target_shift_c_max": 8.0,
        },
        "justification": "Coverage, stability, geographic/seasonal support and forensic-extreme suppression are jointly required. Control retention is a comparison measure, not truth accuracy. No single outlier-removal or retention metric can select a profile.",
        "no_ground_truth_accuracy_claim": True,
    })
    registry = {
        "phase": 17, "project": PROJECT, "asset_folder": ASSET_FOLDER,
        "execution_manifest_sha256": sha(EXECUTION), "created_at_utc": now(),
        "tasks": [{
            "task_key": task["task_key"], "role": task["role"],
            "asset_id": f"{ASSET_FOLDER}/{task['task_key']}", "status": "PENDING",
            "attempts": 0, "max_attempts": MAX_ATTEMPTS, "task_id": None,
            "remote_state": None, "error": None, "attempt_history": [],
            "download_path": None, "sha256": None, "row_count": None,
            "batch_eecu_usage_seconds": None, "duration_seconds": None,
        } for task in tasks],
    }
    if REGISTRY.exists():
        existing = read_json(REGISTRY)
        if existing.get("execution_manifest_sha256") != sha(EXECUTION):
            raise RuntimeError("Existing supplemental registry belongs to a different execution manifest")
    else:
        write_json(REGISTRY, registry)
    return {"status": "PREPARED", "execution_manifest_sha256": sha(EXECUTION), "tasks": len(tasks), "development_scenes": len(development_ids), "heldout_scenes": len(heldout_ids), "geometry_rows": len(geometry)}


def landsat_image(scene_id: str) -> ee.Image:
    return ee.Image(scene_id)


def profile_masks(image: ee.Image) -> dict[str, ee.Image]:
    qa = image.select("QA_PIXEL")
    original = qa.bitwiseAnd(63).eq(0).And(image.select("QA_RADSAT").eq(0))
    q0 = original.And(image.select("ST_B10").gt(0))
    stqa = image.select("ST_QA").multiply(0.01)
    cdist = image.select("ST_CDIST").multiply(0.01)
    emsd = image.select("ST_EMSD").multiply(0.0001)
    emis = image.select("ST_EMIS").multiply(0.0001)
    masks = {"original": original, "q0": q0}
    masks.update({f"qa_{label}": q0.And(stqa.lte(value)) for label, value in QA_VALUES.items()})
    masks.update({f"cdist_{label}": q0.And(cdist.gte(value)) for label, value in CDIST_VALUES.items()})
    masks.update({f"emsd_{label}": q0.And(emsd.lte(value)) for label, value in EMSD_VALUES.items()})
    masks["emis_present"] = q0.And(emis.gt(0))
    masks["q1"] = q0.And(stqa.lte(3)).And(cdist.gte(0.5)).And(emsd.lte(0.03))
    masks["q2"] = q0.And(stqa.lte(2)).And(cdist.gte(1.0)).And(emsd.lte(0.02))
    masks["q3"] = q0.And(stqa.lte(1)).And(cdist.gte(2.0)).And(emsd.lte(0.01))
    return masks


def scaled_lst(image: ee.Image) -> ee.Image:
    return image.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15)


def source_features(cell_ids: list[str], *, include_full_nine: bool = False, cohort_lookup: dict[str, str] | None = None) -> ee.FeatureCollection:
    grid, _ = local_geometry()
    subset = grid[grid.cell_id.isin(set(cell_ids))]
    features = []
    for row in subset.itertuples(index=False):
        cohort = (cohort_lookup or {}).get(row.cell_id, "PILOT")
        clipped = ee.Geometry(mapping(row.clipped_geometry), proj="EPSG:32648", geodesic=False)
        props = {"cell_id": row.cell_id, "cohort": cohort, "geometry_variant": "CLIPPED", "analysis_geometry_area_m2": float(row.clipped_geometry.area)}
        features.append(ee.Feature(clipped, props))
        if include_full_nine and row.cell_id in NINE_CASES:
            full = ee.Geometry(mapping(row.geometry), proj="EPSG:32648", geodesic=False)
            features.append(ee.Feature(full, {**props, "geometry_variant": "FULL", "analysis_geometry_area_m2": float(row.geometry.area)}))
    return ee.FeatureCollection(features)


def centroid_geometry(collection: ee.FeatureCollection) -> ee.FeatureCollection:
    def one(raw):
        feature = ee.Feature(raw)
        return ee.Feature(feature.geometry().centroid(1), feature.toDictionary())
    return collection.map(one)


def exact_collection(scene_ids: list[str]) -> ee.ImageCollection:
    return ee.ImageCollection.fromImages([landsat_image(item) for item in scene_ids])


def monthly_images(scene_ids: list[str]) -> tuple[ee.Image, ee.Image, ee.Image]:
    collection = exact_collection(scene_ids)
    target_bands = []
    area_bands = []
    obs_bands = []
    for profile in PROFILES:
        values = collection.map(lambda image, name=profile: scaled_lst(ee.Image(image)).updateMask(profile_masks(ee.Image(image))[name]).rename("lst"))
        obs = values.count()
        target_bands.append(values.median().updateMask(obs.gte(1)).rename(f"lst_{profile}"))
        area_bands.append(ee.Image.pixelArea().updateMask(obs.gte(1)).rename(f"valid_area_{profile}"))
        obs_bands.append(obs.toFloat().rename(f"obs_{profile}"))
    coverage = collection.map(lambda image: ee.Image(image).select("ST_B10").mask()).max()
    area_bands.append(ee.Image.pixelArea().updateMask(coverage).rename("scene_covered_area_m2"))
    return ee.Image.cat(target_bands), ee.Image.cat(area_bands), ee.Image.cat(obs_bands)


def reduce_rows(image: ee.Image, features: ee.FeatureCollection, reducer: ee.Reducer, row_kind: str, properties: dict) -> ee.FeatureCollection:
    reduced = image.reduceRegions(features, reducer, 30, "EPSG:32648", tileScale=4)
    def tag(raw):
        feature = ee.Feature(raw)
        return ee.Feature(feature.geometry().centroid(1), feature.toDictionary()).set({"row_kind": row_kind, **properties})
    return reduced.map(tag)


def monthly_metric_rows(scene_ids: list[str], features: ee.FeatureCollection, properties: dict) -> ee.FeatureCollection:
    targets, areas, observations = monthly_images(scene_ids)
    return (
        reduce_rows(targets, features, ee.Reducer.mean(), "MONTHLY_TARGET", properties)
        .merge(reduce_rows(areas, features, ee.Reducer.sum(), "MONTHLY_AREA", properties))
        .merge(reduce_rows(observations, features, ee.Reducer.mean(), "MONTHLY_OBSERVATION", properties))
    )


def scene_metric_rows(scene_id: str, features: ee.FeatureCollection, properties: dict) -> ee.FeatureCollection:
    image = landsat_image(scene_id)
    masks = profile_masks(image)
    lst = scaled_lst(image)
    target_bands = [lst.updateMask(masks[name]).rename(f"lst_{name}") for name in PROFILES]
    area_bands = [ee.Image.pixelArea().updateMask(masks[name]).rename(f"valid_area_{name}") for name in PROFILES]
    source_coverage = image.select("ST_B10").mask()
    area_bands.append(ee.Image.pixelArea().updateMask(source_coverage).rename("scene_covered_area_m2"))
    q0 = masks["q0"]
    reject_qa = q0.And(image.select("ST_QA").multiply(0.01).gt(3))
    reject_cdist = q0.And(image.select("ST_CDIST").multiply(0.01).lt(0.5))
    reject_emsd = q0.And(image.select("ST_EMSD").multiply(0.0001).gt(0.03))
    overlaps = {
        "reject_qa_area_m2": reject_qa,
        "reject_cdist_area_m2": reject_cdist,
        "reject_emsd_area_m2": reject_emsd,
        "reject_qa_cdist_area_m2": reject_qa.And(reject_cdist),
        "reject_qa_emsd_area_m2": reject_qa.And(reject_emsd),
        "reject_cdist_emsd_area_m2": reject_cdist.And(reject_emsd),
        "reject_all_three_area_m2": reject_qa.And(reject_cdist).And(reject_emsd),
    }
    area_bands.extend([ee.Image.pixelArea().updateMask(mask).rename(name) for name, mask in overlaps.items()])
    quality = ee.Image.cat([
        image.select("ST_QA").multiply(0.01).updateMask(q0).rename("st_qa_k_q0"),
        image.select("ST_CDIST").multiply(0.01).updateMask(q0).rename("st_cdist_km_q0"),
        image.select("ST_EMIS").multiply(0.0001).updateMask(q0).rename("st_emis_q0"),
        image.select("ST_EMSD").multiply(0.0001).updateMask(q0).rename("st_emsd_q0"),
    ])
    metadata = {
        **properties, "scene_id": scene_id,
        "acquisition_time_ms": image.get("system:time_start"),
        "processing_level": image.get("PROCESSING_LEVEL"),
    }
    return (
        reduce_rows(ee.Image.cat(target_bands), features, ee.Reducer.mean(), "SCENE_TARGET", metadata)
        .merge(reduce_rows(ee.Image.cat(area_bands), features, ee.Reducer.sum(), "SCENE_AREA", metadata))
        .merge(reduce_rows(quality, features, ee.Reducer.mean(), "SCENE_QUALITY", metadata))
    )


def aggregate_task(task: dict) -> ee.FeatureCollection:
    out_ids = task["outlier_cell_ids"]
    ctl_ids = task["control_cell_ids"]
    lookup = {cell: "OUTLIER" for cell in out_ids} | {cell: "CORRECTED_CONTROL" for cell in ctl_ids}
    features = source_features(sorted(set(out_ids + ctl_ids)), cohort_lookup=lookup)
    props = {"year": int(task["year"]), "month": int(task["month"]), "data_role": task["data_role"], "scene_count": len(task["exact_scene_ids"]), "scene_ids_json": json.dumps(task["exact_scene_ids"], separators=(",", ":"))}
    rows = monthly_metric_rows(task["exact_scene_ids"], features, props)
    if int(task["year"]) == 2023 and int(task["month"]) == 7:
        factorial_features = source_features(sorted(NINE_CASES), include_full_nine=True, cohort_lookup={cell: "NINE_GEOMETRY_CASE" for cell in NINE_CASES})
        rows = rows.merge(monthly_metric_rows(task["exact_scene_ids"], factorial_features, {**props, "row_scope": "GEOMETRY_FACTORIAL"}))
    return rows


def pixel_task(task: dict) -> ee.FeatureCollection:
    scene_id = task["exact_scene_ids"][0]
    image = landsat_image(scene_id)
    out_ids = task["outlier_cell_ids"]
    ctl_ids = task["control_cell_ids"]
    lookup = {cell: "OUTLIER" for cell in out_ids} | {cell: "CORRECTED_CONTROL" for cell in ctl_ids}
    features = source_features(sorted(set(out_ids + ctl_ids)), include_full_nine=("20230717" in scene_id), cohort_lookup=lookup)
    raw_names = ["ST_B10", "QA_PIXEL", "QA_RADSAT", "ST_QA", "ST_CDIST", "ST_EMIS", "ST_EMSD", "ST_ATRAN", "ST_TRAD", "ST_URAD", "ST_DRAD"]
    raw = image.select(raw_names)
    raw_filled = raw.unmask(FILL_VALUE, False)
    source_masks = raw.mask().unmask(0, False).rename([f"source_mask_{name}" for name in raw_names])
    qa = image.select("QA_PIXEL")
    masks = profile_masks(image)
    decoded = ee.Image.cat([
        qa.bitwiseAnd(1).neq(0).rename("qa_fill"),
        qa.bitwiseAnd(2).neq(0).rename("qa_dilated_cloud"),
        qa.bitwiseAnd(4).neq(0).rename("qa_cirrus"),
        qa.bitwiseAnd(8).neq(0).rename("qa_cloud"),
        qa.bitwiseAnd(16).neq(0).rename("qa_shadow"),
        qa.bitwiseAnd(32).neq(0).rename("qa_snow"),
        masks["original"].rename("original_mask"), masks["q0"].rename("q0_mask"),
    ]).unmask(0, False)
    projection = image.select("ST_B10").projection()
    coordinates = ee.Image.pixelCoordinates(projection).rename(["pixel_x", "pixel_y"])
    stack = ee.Image.cat([
        raw_filled, source_masks, decoded,
        scaled_lst(image).unmask(FILL_VALUE, False).rename("lst_c"),
        ee.Image.pixelArea().rename("pixel_area_m2"), coordinates,
    ])
    sampled = stack.sampleRegions(features, scale=30, projection=projection, geometries=True, tileScale=4)
    def tag(raw_feature):
        feature = ee.Feature(raw_feature)
        return feature.set({
            "scene_id": scene_id, "acquisition_time_ms": image.get("system:time_start"),
            "processing_level": image.get("PROCESSING_LEVEL"), "spacecraft": image.get("SPACECRAFT_ID"),
            "projection_crs": projection.crs(), "projection_transform": projection.transform(),
            "distributed_raster_spacing_m": 30,
            "native_thermal_sensor_resolution_note": "L8_9_TIRS_THERMAL_SENSOR_NOMINAL_100M_RESAMPLED_DISTRIBUTED_30M",
            "fill_value_for_masked_source": FILL_VALUE,
            "data_role": task["data_role"],
        })
    return sampled.map(tag)


def qa_task(task: dict) -> ee.FeatureCollection:
    features = source_features(task["cell_ids"], cohort_lookup={cell: "PILOT" for cell in task["cell_ids"]})
    rows = ee.FeatureCollection([])
    scene_ids = task["exact_scene_ids"]
    for scene_id in scene_ids:
        rows = rows.merge(scene_metric_rows(scene_id, features, {"data_role": task["data_role"]}))
    grouped: dict[tuple[int, int], list[str]] = {}
    for scene_id in scene_ids:
        date = scene_id.rsplit("_", 1)[-1]
        grouped.setdefault((int(date[:4]), int(date[4:6])), []).append(scene_id)
    for (year, month), ids in sorted(grouped.items()):
        rows = rows.merge(monthly_metric_rows(ids, features, {"year": year, "month": month, "data_role": task["data_role"], "scene_count": len(ids), "scene_ids_json": json.dumps(ids, separators=(",", ":"))}))
    return rows


def build_collection(task: dict) -> ee.FeatureCollection:
    if task["task_key"].startswith("P17SUP_AGG_"):
        return aggregate_task(task)
    if task["task_key"].startswith("P17SUP_PIXEL_"):
        return pixel_task(task)
    return qa_task(task)


def task_lookup() -> dict[str, dict]:
    execution = read_json(EXECUTION)
    return {task["task_key"]: task for task in execution["tasks"]}


def preflight() -> dict:
    verify_invariants()
    initialize()
    execution = read_json(EXECUTION)
    if len(execution["tasks"]) != 12 or not execution["task_keys_unique"]:
        raise RuntimeError("Execution manifest is not the approved 12-task scope")
    config = ee.data.getProjectConfig()
    quota = ee.data.getAssetRootQuota(f"projects/{PROJECT}/assets")
    remote = ee.data.getTaskList()
    active = [task for task in remote if task.get("state") in {"READY", "RUNNING", "CANCEL_REQUESTED"}]
    required_bands = {"ST_B10", "QA_PIXEL", "QA_RADSAT", "ST_QA", "ST_CDIST", "ST_EMIS", "ST_EMSD", "ST_ATRAN", "ST_TRAD", "ST_URAD", "ST_DRAD"}
    scene_checks = []
    all_scene_ids = sorted({scene_id for task in execution["tasks"] for scene_id in task.get("exact_scene_ids", [])})
    for scene_id in all_scene_ids:
        info = ee.data.getAsset(scene_id)
        bands = {band["id"] for band in info.get("bands", [])}
        scene_checks.append({"scene_id": scene_id, "asset_exists": bool(info), "required_bands_present": required_bands <= bands, "missing_bands": sorted(required_bands - bands), "processing_level": info.get("properties", {}).get("PROCESSING_LEVEL")})
    grid = pd.read_csv(GEOMETRY_REGISTRY, dtype={"cell_id": str})
    tasks_old = [task for task in remote if str(task.get("description", "")).startswith("P17_") and not str(task.get("description", "")).startswith("P17SUP_")]
    checks = {
        "authentication": int(ee.Number(1).getInfo()) == 1,
        "registration_noncommercial": config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
        "quota_available": quota.get("asset_count", {}).get("usage", 0) < quota.get("asset_count", {}).get("limit", 0) and quota.get("asset_size", {}).get("usage", 0) < quota.get("asset_size", {}).get("limit", 0),
        "no_active_remote_tasks": len(active) == 0,
        "export_permission_prior_evidence": sum(task.get("state") == "COMPLETED" for task in tasks_old) >= 72,
        "all_scenes_exist_and_bands_present": all(item["asset_exists"] and item["required_bands_present"] and item["processing_level"] == "L2SP" for item in scene_checks),
        "geometry_unique_valid": len(grid) == grid.cell_id.nunique() and grid.full_geometry_valid.all() and grid.clipped_geometry_valid.all() and not grid.clipped_geometry_empty.any(),
        "local_storage_over_high_estimate": shutil.disk_usage(ROOT).free > 250 * 1024**2,
        "development_heldout_zero_overlap": execution["development_heldout_scene_overlap"] == 0,
        "manifest_hash_linked": execution["approved_proposal"]["sha256"] == EXPECTED_PROPOSAL_SHA,
        "master_unchanged": sha(MASTER) == EXPECTED_MASTER_SHA,
        "task_count_12": len(execution["tasks"]) == 12,
        "no_2026_scene": all("_2026" not in scene_id for scene_id in all_scene_ids),
    }
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checked_at_utc": now(), "project": PROJECT, "checks": checks,
        "registration_state": config.get("registrationState"), "quota": quota,
        "active_remote_tasks": len(active), "existing_remote_task_count": len(remote),
        "scene_checks": scene_checks, "scene_count": len(scene_checks),
        "asset_destination": ASSET_FOLDER,
        "credential_material_logged": False,
        "local_free_bytes": shutil.disk_usage(ROOT).free,
    }
    write_json(PREFLIGHT, result)
    if result["status"] != "PASS":
        raise RuntimeError(f"Supplemental preflight failed: {checks}")
    return result


def load_registry() -> dict:
    registry = read_json(REGISTRY)
    if registry.get("execution_manifest_sha256") != sha(EXECUTION) or len(registry.get("tasks", [])) != 12:
        raise RuntimeError("Supplemental registry/manifest mismatch")
    return registry


def save_registry(registry: dict) -> None:
    registry["updated_at_utc"] = now()
    write_json(REGISTRY, registry)


def remote_task_status(task_id: str) -> dict:
    return ee.data.getTaskStatus(task_id)[0]


def refresh(registry: dict) -> None:
    for task in registry["tasks"]:
        if not task.get("task_id") or task["status"] in {"QC_COMPLETED", "FAILED_BLOCKED"}:
            continue
        status = remote_task_status(task["task_id"])
        state = status.get("state")
        task["remote_state"] = state
        task["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
        task["error"] = status.get("error_message")
        task["duration_ms"] = status.get("duration_ms")
        if state in {"READY", "RUNNING"}:
            task["status"] = state
        elif state == "COMPLETED" or asset_exists(task["asset_id"]):
            task["status"] = "REMOTE_COMPLETED"
            task["completed_at_utc"] = task.get("completed_at_utc") or now()
            if not any(item.get("task_id") == task["task_id"] for item in task["attempt_history"]):
                task["attempt_history"].append({"task_id": task["task_id"], "state": state, "eecu_seconds": status.get("batch_eecu_usage_seconds"), "duration_ms": status.get("duration_ms"), "error": status.get("error_message")})
        elif state in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
            if not any(item.get("task_id") == task["task_id"] for item in task["attempt_history"]):
                task["attempt_history"].append({"task_id": task["task_id"], "state": state, "eecu_seconds": status.get("batch_eecu_usage_seconds"), "duration_ms": status.get("duration_ms"), "error": status.get("error_message")})
            transient = any(token in str(status.get("error_message", "")).lower() for token in ("internal", "timeout", "temporar", "socket", "rate", "capacity"))
            task["status"] = "FAILED_RETRYABLE" if transient and task["attempts"] < MAX_ATTEMPTS else "FAILED_BLOCKED"
    save_registry(registry)


def download_task(task: dict, expected: dict) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    csv_path = RAW / f"{task['task_key']}.csv"
    parquet_path = RAW / f"{task['task_key']}.parquet"
    if not csv_path.exists():
        partial = csv_path.with_suffix(".csv.part")
        url = ee.FeatureCollection(task["asset_id"]).getDownloadURL(filetype="CSV")
        try:
            with urlopen(url, timeout=900) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            partial.replace(csv_path)
        except (HTTPError, URLError, TimeoutError, OSError):
            partial.unlink(missing_ok=True)
            raise
    frame = pd.read_csv(csv_path)
    if frame.empty or frame.cell_id.astype(str).nunique() == 0:
        raise RuntimeError(f"Empty/unkeyed output for {task['task_key']}")
    if task["task_key"].startswith("P17SUP_PIXEL_"):
        required = {"ST_B10", "QA_PIXEL", "QA_RADSAT", "ST_QA", "ST_CDIST", "ST_EMIS", "ST_EMSD", "ST_ATRAN", "ST_TRAD", "ST_URAD", "ST_DRAD", "pixel_x", "pixel_y", "pixel_area_m2", "original_mask", "q0_mask", "source_mask_ST_B10", "lst_c"}
        missing = required - set(frame.columns)
        if missing:
            raise RuntimeError(f"Pixel schema missing {sorted(missing)}")
        observed = pd.to_numeric(frame.ST_B10, errors="coerce").ne(FILL_VALUE) & frame.source_mask_ST_B10.astype(float).eq(1)
        scaled = pd.to_numeric(frame.loc[observed, "ST_B10"], errors="coerce") * 0.00341802 + 149 - 273.15
        error = (scaled - pd.to_numeric(frame.loc[observed, "lst_c"], errors="coerce")).abs().max()
        if pd.isna(error) or error > 1e-6 or frame.pixel_area_m2.astype(float).le(0).any():
            raise RuntimeError(f"Pixel canary scale/area check failed: max_error={error}")
        if (frame.loc[frame.source_mask_ST_B10.astype(float).eq(0), "ST_B10"].astype(float) == 0).any():
            raise RuntimeError("Masked ST_B10 was converted to valid zero")
    else:
        if not {"row_kind", "analysis_geometry_area_m2"} <= set(frame.columns):
            raise RuntimeError("Aggregate/QA schema incomplete")
        if not frame.row_kind.isin(["MONTHLY_TARGET", "MONTHLY_AREA", "MONTHLY_OBSERVATION", "SCENE_TARGET", "SCENE_AREA", "SCENE_QUALITY"]).all():
            raise RuntimeError("Unexpected row_kind")
    frame.to_parquet(parquet_path, index=False)
    task.update({
        "status": "QC_COMPLETED", "download_path": str(parquet_path.relative_to(ROOT)),
        "download_csv_path": str(csv_path.relative_to(ROOT)), "sha256": sha(parquet_path),
        "row_count": len(frame), "unique_cells": int(frame.cell_id.astype(str).nunique()),
        "download_bytes": csv_path.stat().st_size, "qc_completed_at_utc": now(),
    })


def download_completed(registry: dict) -> None:
    lookup = task_lookup()
    for task in registry["tasks"]:
        if task["status"] != "REMOTE_COMPLETED":
            continue
        download_task(task, lookup[task["task_key"]])
        save_registry(registry)


def stage_keys(stage: str) -> set[str]:
    tasks = read_json(EXECUTION)["tasks"]
    if stage == "canary":
        return {"P17SUP_PIXEL_LC08_125052_20220924"}
    if stage == "forensic":
        return {task["task_key"] for task in tasks if task["task_key"].startswith("P17SUP_AGG_") or task["task_key"].startswith("P17SUP_PIXEL_")}
    if stage == "development":
        return {"P17SUP_QA_DEVELOPMENT_2022_2024"}
    if stage == "heldout":
        return {"P17SUP_QA_HELDOUT_PRE2025"}
    return {task["task_key"] for task in tasks}


def submit_one(task: dict, spec: dict) -> None:
    if task["attempts"] >= MAX_ATTEMPTS:
        task["status"] = "FAILED_BLOCKED"
        return
    if asset_exists(task["asset_id"]):
        task["status"] = "REMOTE_COMPLETED"
        return
    collection = build_collection(spec)
    attempt = int(task["attempts"]) + 1
    description = f"{task['task_key']}_a{attempt}"
    export = ee.batch.Export.table.toAsset(collection=collection, description=description, assetId=task["asset_id"])
    export.start()
    task.update({"attempts": attempt, "task_id": export.id, "status": "SUBMITTED", "remote_state": "READY", "submitted_at_utc": now(), "active_description": description, "error": None})


def run_stage(stage: str, poll_seconds: int = 20) -> dict:
    verify_invariants()
    initialize()
    ensure_asset_folder()
    pre = read_json(PREFLIGHT)
    if pre.get("status") != "PASS":
        raise RuntimeError("Preflight has not passed")
    if stage == "heldout":
        candidate = OUT / "locked_candidate_qa_contract.json"
        if not candidate.exists() or read_json(candidate).get("status") != "FROZEN_CANDIDATE_SELECTED":
            raise RuntimeError("Held-out submission prohibited until candidate QA contract is frozen")
    registry = load_registry()
    specs = task_lookup()
    selected = stage_keys(stage)
    while True:
        refresh(registry)
        download_completed(registry)
        relevant = [task for task in registry["tasks"] if task["task_key"] in selected]
        blocked = [task for task in relevant if task["status"] == "FAILED_BLOCKED"]
        if blocked:
            raise RuntimeError(f"Blocked supplemental tasks: {[(item['task_key'], item.get('error')) for item in blocked]}")
        if all(task["status"] == "QC_COMPLETED" for task in relevant):
            break
        active = sum(task["status"] in {"SUBMITTED", "READY", "RUNNING"} for task in registry["tasks"])
        capacity = max(0, MAX_ACTIVE - active)
        for task in relevant:
            if capacity <= 0:
                break
            if task["status"] in {"PENDING", "FAILED_RETRYABLE"}:
                submit_one(task, specs[task["task_key"]])
                capacity -= 1
                save_registry(registry)
        time.sleep(max(5, poll_seconds))
    return registry_summary(registry)


def registry_summary(registry: dict) -> dict:
    states = Counter(task["status"] for task in registry["tasks"])
    attempts = [entry for task in registry["tasks"] for entry in task.get("attempt_history", [])]
    return {
        "status_counts": dict(states), "logical_tasks": len(registry["tasks"]),
        "remote_attempts_recorded": len(attempts),
        "eecu_seconds_recorded": sum(float(item.get("eecu_seconds") or 0) for item in attempts),
        "download_bytes": sum(int(task.get("download_bytes") or 0) for task in registry["tasks"]),
        "master_sha256": sha(MASTER),
    }


def status() -> dict:
    initialize()
    registry = load_registry()
    refresh(registry)
    download_completed(registry)
    return registry_summary(registry)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "preflight", "canary", "run-forensic", "run-development", "run-heldout", "status"])
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare()
    elif args.action == "preflight":
        result = preflight()
    elif args.action == "canary":
        result = run_stage("canary", args.poll_seconds)
    elif args.action == "run-forensic":
        result = run_stage("forensic", args.poll_seconds)
    elif args.action == "run-development":
        result = run_stage("development", args.poll_seconds)
    elif args.action == "run-heldout":
        result = run_stage("heldout", args.poll_seconds)
    else:
        result = status()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
