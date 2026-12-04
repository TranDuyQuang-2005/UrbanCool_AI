"""Create traceable multispectral *evidence* for the existing QC reviewer.

The output deliberately separates spectral evidence from nine-class semantic
labels.  Open water retains the existing conservative consensus.  Vegetation,
mineral/impervious and moist mixed surfaces are evidence strata only: without
independent pixel masks they must not be renamed TREES/CROPS/GRASS/etc.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, shapes
from shapely.geometry import box, mapping, shape
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.validation.reference_imagery import DatasetPool  # noqa: E402
from prepare_auto_qc import (  # noqa: E402
    ASSETS,
    C_CLOUD,
    C_NODATA,
    C_OUTSIDE,
    C_SHADOW,
    C_UNCERTAIN,
    C_UNKNOWN,
    C_WATER,
    CATALOG,
    GRID,
    MANIFEST,
    OUTPUT as AUTO_OUTPUT,
    SCL_CLOUD,
    SCL_NODATA,
    SCL_SHADOW,
    SCL_UNCERTAIN,
    crop_grid,
    read_to_grid,
    write_json,
)

OUTPUT = ROOT / "multispectral_evidence"
PROVENANCE = "AUTO_DRAFT_UNAPPROVED"
SCHEMA = "urbancool-multispectral-evidence-v1"

EXTRA_ASSETS = ("blue", "rededge1", "rededge2", "rededge3", "nir08")
EVIDENCE_NAMES = {
    1: "SPECTRAL_AMBIGUOUS",
    2: "OPEN_WATER",
    3: "DENSE_GREEN_VEGETATION",
    4: "HERBACEOUS_OR_CROP_VEGETATION",
    5: "DRY_MINERAL_OR_IMPERVIOUS",
    6: "MOIST_MIXED_SURFACE",
    7: "CLOUD",
    8: "CLOUD_SHADOW",
    9: "NODATA",
    10: "QUALITY_UNCERTAIN",
}
COLORS = {
    1: (120, 120, 120, 65), 2: (0, 145, 255, 180),
    3: (0, 105, 40, 165), 4: (120, 210, 45, 155),
    5: (235, 145, 50, 165), 6: (25, 190, 175, 155),
    7: (255, 255, 255, 210), 8: (130, 60, 170, 205),
    9: (0, 0, 0, 225), 10: (255, 210, 0, 190),
}
CLUSTER_COLORS = np.array([
    (230, 25, 75, 130), (60, 180, 75, 130), (0, 130, 200, 130),
    (245, 130, 48, 130), (145, 30, 180, 130), (70, 240, 240, 130),
], dtype=np.uint8)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_grid() -> gpd.GeoDataFrame:
    grid = gpd.read_parquet(GRID, columns=["cell_id", "geometry"])
    grid["cell_id"] = grid.cell_id.astype(str)
    return grid.set_index("cell_id").to_crs(4326)


def safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def exact_evidence_area(codes: np.ndarray, transform, polygon) -> tuple[dict[str, float], list[dict[str, Any]]]:
    minx, miny, maxx, maxy = polygon.bounds
    dx, dy = (maxx - minx) / 10, (maxy - miny) / 10
    cells = []
    for row in range(10):
        for col in range(10):
            geom = polygon.intersection(box(minx + col * dx, maxy - (row + 1) * dy,
                                            minx + (col + 1) * dx, maxy - row * dy))
            cells.append({"row": row, "col": col, "geometry": geom,
                          "polygon_area_m2": float(geom.area), "areas": Counter()})
    for geom_mapping, value in shapes(codes.astype("uint8"), mask=codes != 0, transform=transform):
        region = shape(geom_mapping).intersection(polygon)
        if region.is_empty:
            continue
        rb = region.bounds
        c0 = max(0, min(9, int(math.floor((rb[0] - minx) / dx))))
        c1 = max(0, min(9, int(math.floor((rb[2] - minx - 1e-8) / dx))))
        r0 = max(0, min(9, int(math.floor((maxy - rb[3]) / dy))))
        r1 = max(0, min(9, int(math.floor((maxy - rb[1] - 1e-8) / dy))))
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                cell = cells[row * 10 + col]
                area = region.intersection(cell["geometry"]).area
                if area > 0:
                    cell["areas"][EVIDENCE_NAMES[int(value)]] += float(area)
    totals = Counter()
    serial = []
    for cell in cells:
        areas = dict(cell.pop("areas"))
        residual = max(0.0, cell["polygon_area_m2"] - sum(areas.values()))
        if residual > max(1e-7, cell["polygon_area_m2"] * 1e-9):
            areas["NODATA"] = areas.get("NODATA", 0.0) + residual
        totals.update(areas)
        total = cell["polygon_area_m2"]
        serial.append({
            "row": cell["row"], "col": cell["col"], "polygon_area_m2": total,
            "fractions": {k: v / total for k, v in sorted(areas.items())} if total else {},
            "areas_m2": areas,
        })
    return dict(totals), serial


def write_overlays(evidence: np.ndarray, clusters: np.ndarray, inside: np.ndarray, output_dir: Path) -> None:
    rgba = np.zeros((*evidence.shape, 4), dtype=np.uint8)
    cluster_rgba = np.zeros((*evidence.shape, 4), dtype=np.uint8)
    for code, color in COLORS.items():
        rgba[evidence == code] = color
    valid_clusters = (clusters >= 0) & inside
    cluster_rgba[valid_clusters] = CLUSTER_COLORS[clusters[valid_clusters] % len(CLUSTER_COLORS)]
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(output_dir / "evidence_overlay.png", optimize=True)
    Image.fromarray(cluster_rgba, "RGBA").save(output_dir / "cluster_overlay.png", optimize=True)


def classify_scene(sample: dict, scene: dict, item: dict, polygon_wgs84, pool: DatasetPool) -> dict[str, Any]:
    scene_id = scene["reference_scene_id"]
    output_dir = OUTPUT / "scenes" / sample["sample_id"] / scene_id
    asset_names = (*EXTRA_ASSETS, "green", "red", "nir", "swir16", "swir22", "scl", "visual")
    assets = {name: item.get("assets", {}).get(name, {}).get("href") for name in asset_names}
    missing = [name for name, href in assets.items() if not href]
    if missing:
        return {"scene_id": scene_id, "status": "SPECTRAL_ASSET_UNAVAILABLE", "missing": missing}

    dst_crs, dst_transform, width, height, polygon = crop_grid(
        item, polygon_wgs84, pool,
        (scene.get("cell_width"), scene.get("cell_height")) if scene.get("cell_width") else None,
    )
    inside = geometry_mask([mapping(polygon)], (height, width), dst_transform, invert=True)
    scl = read_to_grid(pool.open(assets["scl"]), dst_crs, dst_transform, height, width,
                       Resampling.nearest, "uint8")
    bands = {}
    for name in ("blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22"):
        bands[name] = read_to_grid(pool.open(assets[name]), dst_crs, dst_transform, height, width,
                                   Resampling.bilinear) / 10000.0

    blue, green, red = bands["blue"], bands["green"], bands["red"]
    re1, re2, re3 = bands["rededge1"], bands["rededge2"], bands["rededge3"]
    nir, nir08, swir1, swir2 = bands["nir"], bands["nir08"], bands["swir16"], bands["swir22"]
    ndvi = safe_ratio(nir, red)
    ndre = safe_ratio(nir08, re1)
    mndwi = safe_ratio(green, swir1)
    ndmi = safe_ratio(nir, swir1)
    ndbi = safe_ratio(swir1, nir)
    bsi = safe_ratio(swir1 + red, nir + blue)
    evi2 = 2.5 * (nir - red) / (nir + 2.4 * red + 1.0)
    awei = 4 * (green - swir1) - (0.25 * nir + 2.75 * swir2)
    brightness = (blue + green + red + nir + swir1 + swir2) / 6

    evidence = np.zeros((height, width), dtype=np.uint8)
    evidence[inside] = 1
    evidence[inside & np.isin(scl, list(SCL_UNCERTAIN))] = 10
    evidence[inside & np.isin(scl, list(SCL_SHADOW))] = 8
    evidence[inside & np.isin(scl, list(SCL_CLOUD))] = 7
    evidence[inside & np.isin(scl, list(SCL_NODATA))] = 9
    features = np.stack([blue, green, red, re1, re2, re3, nir, nir08, swir1, swir2,
                         ndvi, ndre, mndwi, ndmi, ndbi, bsi, evi2, brightness], axis=-1)
    finite = np.all(np.isfinite(features), axis=-1)
    observable = (evidence == 1) & finite

    # Strict open-water consensus retained verbatim from AUTO_QC v1.
    water = observable & (mndwi >= .25) & (ndvi <= .15) & (nir < .18) & (swir1 < .12) & (awei > 0)
    evidence[water] = 2

    remaining = observable & ~water
    # Evidence strata are intentionally broad, not Dynamic World class labels.
    dense_green = remaining & (ndvi >= .62) & (ndre >= .12) & (evi2 >= .38) & (mndwi < .10)
    herb_crop = remaining & ~dense_green & (ndvi >= .32) & (evi2 >= .20) & (mndwi < .15)
    dry_mineral = remaining & ~dense_green & ~herb_crop & (ndvi <= .22) & (mndwi < 0) & (bsi >= .08) & (brightness >= .07)
    moist_mixed = remaining & ~dense_green & ~herb_crop & ~dry_mineral & (ndvi >= .18) & ((ndmi >= .18) | (mndwi >= .08))
    evidence[dense_green] = 3
    evidence[herb_crop] = 4
    evidence[dry_mineral] = 5
    evidence[moist_mixed] = 6

    # Unsupervised spectral clusters help delineate boundaries but carry no class name.
    clusters = np.full((height, width), -1, dtype=np.int16)
    x = features[observable]
    cluster_centres = []
    if len(x) >= 30:
        scaler = RobustScaler(quantile_range=(10, 90)).fit(x)
        xs = np.clip(scaler.transform(x), -8, 8)
        n_clusters = min(6, max(2, len(x) // 25))
        model = MiniBatchKMeans(n_clusters=n_clusters, random_state=20261124, n_init=10,
                                batch_size=min(1024, len(x))).fit(xs)
        clusters[observable] = model.labels_
        centres = scaler.inverse_transform(model.cluster_centers_)
        for index, centre in enumerate(centres):
            cluster_centres.append({"cluster": index, "pixel_count": int(np.sum(model.labels_ == index)),
                                    "feature_medians_approx": {k: float(v) for k, v in zip(
                                        ["B2","B3","B4","B5","B6","B7","B8","B8A","B11","B12",
                                         "NDVI","NDRE","MNDWI","NDMI","NDBI","BSI","EVI2","BRIGHTNESS"], centre)}})

    totals, grid = exact_evidence_area(evidence, dst_transform, polygon)
    area = float(polygon.area)
    fractions = {name: float(totals.get(name, 0) / area) for name in EVIDENCE_NAMES.values()}
    write_overlays(evidence, clusters, inside, output_dir)
    result = {
        "schema_version": SCHEMA, "provenance": PROVENANCE,
        "sample_id": sample["sample_id"], "scene_id": scene_id,
        "acquisition_timestamp": scene["acquisition_timestamp"], "status": "EVIDENCE_READY",
        "semantic_status": "NOT_A_NINE_CLASS_CLASSIFICATION",
        "bands_used": ["B2","B3","B4","B5","B6","B7","B8","B8A","B11","B12"],
        "indices_used": ["NDVI","NDRE","MNDWI","NDMI","NDBI","BSI","EVI2","AWEI","BRIGHTNESS"],
        "threshold_status": "UNVALIDATED_CONSERVATIVE_EVIDENCE_STRATA",
        "evidence_fractions": fractions, "polygon_area_m2": area,
        "grid_10x10": grid, "cluster_centres": cluster_centres,
        "nine_class_area_fractions": {"WATER": fractions["OPEN_WATER"], "TREES": None,
            "GRASS": None, "FLOODED_VEGETATION": None, "CROPS": None,
            "SHRUB_SCRUB": None, "BUILT": None, "BARE": None, "SNOW_ICE": None},
        "candidate_mapping_requires_human_confirmation": {
            "DENSE_GREEN_VEGETATION": ["TREES", "CROPS"],
            "HERBACEOUS_OR_CROP_VEGETATION": ["GRASS", "CROPS", "SHRUB_SCRUB"],
            "DRY_MINERAL_OR_IMPERVIOUS": ["BARE", "BUILT"],
            "MOIST_MIXED_SURFACE": ["FLOODED_VEGETATION", "WATER", "TREES", "CROPS"],
        },
        "evidence_overlay_path": (output_dir / "evidence_overlay.png").relative_to(ROOT).as_posix(),
        "cluster_overlay_path": (output_dir / "cluster_overlay.png").relative_to(ROOT).as_posix(),
        "assets": assets, "generated_at_utc": now(),
    }
    write_json(output_dir / "metadata.json", result)
    return result


def build_calibration_queue(samples: list[dict]) -> dict:
    strata = ["DENSE_GREEN_VEGETATION", "HERBACEOUS_OR_CROP_VEGETATION",
              "DRY_MINERAL_OR_IMPERVIOUS", "MOIST_MIXED_SURFACE", "SPECTRAL_AMBIGUOUS"]
    candidates = {name: [] for name in strata}
    for sample in samples:
        if not sample.get("scenes"):
            continue
        scene = sample["scenes"][0]
        if scene.get("status") != "EVIDENCE_READY":
            continue
        for cell in scene["grid_10x10"]:
            fractions = cell["fractions"]
            observed = 1 - sum(fractions.get(k, 0) for k in ("CLOUD","CLOUD_SHADOW","NODATA","QUALITY_UNCERTAIN"))
            for stratum in strata:
                purity = fractions.get(stratum, 0)
                if observed >= .85 and purity >= .55:
                    candidates[stratum].append({
                        "sample_id": sample["sample_id"], "scene_id": scene["scene_id"],
                        "row": cell["row"], "col": cell["col"],
                        "selection_stratum": stratum, "selection_purity": purity,
                        "user_label": None, "user_confidence": None, "user_notes": "",
                    })
    selected = []
    for stratum in strata:
        # Deterministic spread by sample ID; no AI proposal or official review is used.
        rows = sorted(candidates[stratum], key=lambda r: (r["sample_id"], r["row"], r["col"]))
        seen = set()
        for row in rows:
            if row["sample_id"] in seen:
                continue
            selected.append(row)
            seen.add(row["sample_id"])
            if len(seen) == 30:
                break
    return {
        "schema_version": "urbancool-independent-calibration-queue-v1",
        "purpose": "Independent user-confirmed pixel/cell labels before any supervised training",
        "blinding": "No Dynamic World and no old AI proposal used for selection or label fields",
        "classes_allowed": ["WATER","TREES","GRASS","FLOODED_VEGETATION","CROPS",
                            "SHRUB_SCRUB","BUILT","BARE","SNOW_ICE","UNKNOWN"],
        "items": selected,
    }


def process_sample(job: tuple[dict, dict[str, dict], Any]) -> dict:
    sample, items, polygon = job
    if not sample.get("scenes"):
        return {"sample_id": sample["sample_id"], "status": "MISSING_REFERENCE", "scenes": []}
    scene_results = []
    # One pool per worker avoids sharing rasterio dataset handles across threads.
    with DatasetPool() as pool:
        for scene in sample["scenes"]:
            item = items.get(scene["reference_scene_id"])
            if not item:
                scene_results.append({"scene_id": scene["reference_scene_id"], "status": "STAC_ITEM_UNAVAILABLE"})
                continue
            try:
                scene_results.append(classify_scene(sample, scene, item, polygon, pool))
            except Exception as error:
                scene_results.append({"scene_id": scene["reference_scene_id"], "status": "PROCESSING_ERROR",
                                      "error": f"{type(error).__name__}: {error}"})
    status = "EVIDENCE_READY" if any(s.get("status") == "EVIDENCE_READY" for s in scene_results) else "EVIDENCE_FAILED"
    return {"sample_id": sample["sample_id"], "status": status, "scenes": scene_results}


def generate(sample_ids: set[str] | None = None) -> dict:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    items = {item["id"]: item for item in catalog["features"]}
    grid = load_grid()
    selected = [sample for sample in manifest["samples"] if not sample_ids or sample["sample_id"] in sample_ids]
    jobs = [(sample, items, grid.loc[sample["cell_id"]].geometry) for sample in selected]
    summaries = []
    # COG reads are latency-bound. Separate dataset pools keep six concurrent
    # workers isolated while preserving deterministic output order.
    with ThreadPoolExecutor(max_workers=16) as executor:
        for index, result in enumerate(executor.map(process_sample, jobs), start=1):
            summaries.append(result)
            print(f"[{index}/{len(selected)}] {result['sample_id']} {result['status']}", flush=True)
    path = OUTPUT / "multispectral_evidence.json"
    if sample_ids and path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))["samples"]
        replacements = {x["sample_id"]: x for x in summaries}
        summaries = [replacements.get(x["sample_id"], x) for x in previous]
    output = {"schema_version": SCHEMA, "provenance": PROVENANCE,
              "generated_at_utc": now(), "samples": summaries}
    write_json(path, output)
    write_json(OUTPUT / "independent_calibration_queue.json", build_calibration_queue(summaries))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-id", action="append", default=[])
    args = parser.parse_args()
    generate(set(args.sample_id) or None)


if __name__ == "__main__":
    main()
