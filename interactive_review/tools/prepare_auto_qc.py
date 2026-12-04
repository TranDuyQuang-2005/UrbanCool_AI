"""Prepare conservative, traceable QC aids for the offline land-cover reviewer.

This module deliberately does not produce a nine-class ground truth.  SCL is used
only for image-quality masking.  The only spectral class drafted automatically is
high-consensus open water; every other observable pixel remains UNKNOWN until a
person annotates it.  Outputs are always AUTO_DRAFT_UNAPPROVED.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
import requests
from PIL import Image
from pyproj import Transformer
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, shapes
from rasterio.warp import reproject
from requests.adapters import HTTPAdapter
from shapely.geometry import box, mapping, shape
from shapely.ops import transform as shapely_transform
from urllib3.util.retry import Retry


PROJECT = Path(__file__).resolve().parents[2]
TOOL_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.validation.reference_imagery import (  # noqa: E402
    ATTRIBUTION,
    COLLECTION,
    EARTH_SEARCH,
    LICENSE_NAME,
    LICENSE_URL,
    TARGET_END,
    TARGET_START,
    DatasetPool,
    _qa_from_scl,
    _pixel_points,
    _project_geometry,
    _read_visual,
)


MANIFEST = TOOL_ROOT / "manifest" / "offline_manifest.json"
CATALOG = PROJECT / "data" / "validation" / "reference_imagery" / "catalog_search.json"
GRID = PROJECT / "data" / "spatial" / "hcm_2025_grid_500m.parquet"
OUTPUT = TOOL_ROOT / "auto_qc"
PENDING_IDS = {"LC-1347_1922", "LC-1352_1927", "LC-1353_1927"}
GEOMETRY_SAMPLE_IDS = {
    "LC-1368_2380", "LC-1370_2380", "LC-1373_2380", "LC-1374_2380", "LC-1375_2380",
    "LC-1376_2380", "LC-1377_2380", "LC-1378_2380", "LC-1379_2380",
}
PROVENANCE = "AUTO_DRAFT_UNAPPROVED"
SCHEMA = "urbancool-auto-qc-aid-v1"

ASSETS = ("green", "red", "nir", "swir16", "swir22", "scl")
SCL_NODATA = {0, 1}
SCL_SHADOW = {3}
SCL_CLOUD = {8, 9, 10}
SCL_UNCERTAIN = {2, 7, 11}

# Mutually exclusive output codes.  SCL categories are quality states, not cover.
C_OUTSIDE = 0
C_UNKNOWN = 1
C_WATER = 2
C_CLOUD = 3
C_SHADOW = 4
C_NODATA = 5
C_UNCERTAIN = 6
CODE_NAMES = {
    C_UNKNOWN: "UNKNOWN",
    C_WATER: "WATER",
    C_CLOUD: "CLOUD",
    C_SHADOW: "CLOUD_SHADOW",
    C_NODATA: "NODATA",
    C_UNCERTAIN: "QUALITY_UNCERTAIN",
}
COLORS = {
    C_UNKNOWN: (128, 128, 128, 65),
    C_WATER: (0, 145, 255, 175),
    C_CLOUD: (255, 255, 255, 205),
    C_SHADOW: (130, 60, 170, 205),
    C_NODATA: (0, 0, 0, 220),
    C_UNCERTAIN: (255, 145, 0, 185),
}
SCL_COLORS = {
    0: (0, 0, 0, 220), 1: (170, 0, 0, 220), 2: (90, 55, 30, 170),
    3: (110, 55, 145, 210), 4: (55, 170, 70, 120), 5: (205, 170, 95, 120),
    6: (0, 120, 220, 130), 7: (255, 145, 0, 175), 8: (240, 240, 240, 190),
    9: (255, 255, 255, 220), 10: (180, 225, 255, 200), 11: (210, 240, 255, 180),
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def session() -> requests.Session:
    result = requests.Session()
    retry = Retry(total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset({"POST", "GET"}), raise_on_status=False)
    result.mount("https://", HTTPAdapter(max_retries=retry))
    return result


def load_grid() -> gpd.GeoDataFrame:
    grid = gpd.read_parquet(GRID, columns=["cell_id", "geometry"])
    grid["cell_id"] = grid.cell_id.astype(str)
    return grid.set_index("cell_id").to_crs(4326)


def search_pending() -> dict[str, Any]:
    """Search exact pending polygons and retain all rejection evidence."""
    grid = load_grid()
    client = session()
    report: dict[str, Any] = {"schema_version": SCHEMA, "generated_at_utc": now(), "samples": []}
    for sample_id in sorted(PENDING_IDS):
        cell_id = sample_id.removeprefix("LC-")
        polygon = grid.loc[cell_id].geometry
        minx, miny, maxx, maxy = polygon.bounds
        response = client.post(EARTH_SEARCH, json={
            "collections": [COLLECTION], "bbox": [minx, miny, maxx, maxy],
            "datetime": f"{TARGET_START}/{TARGET_END}", "limit": 500,
            "query": {"eo:cloud_cover": {"lt": 100}},
        }, timeout=90)
        response.raise_for_status()
        features = response.json().get("features", [])
        candidates = []
        for item in sorted(features, key=lambda row: row["properties"]["datetime"]):
            assets = item.get("assets", {})
            candidates.append({
                "scene_id": item["id"],
                "datetime": item["properties"]["datetime"],
                "tile": item["properties"].get("mgrs:utm_zone"),
                "catalog_cloud_percent": item["properties"].get("eo:cloud_cover"),
                "polygon_intersects_item": bool(shape(item["geometry"]).intersects(polygon)),
                "required_assets_available": all(name in assets for name in (*ASSETS, "visual")),
                "item_url": item.get("links", [{}])[0].get("href"),
                "assets": {name: assets.get(name, {}).get("href") for name in (*ASSETS, "visual")},
            })
        report["samples"].append({
            "sample_id": sample_id,
            "polygon_geojson": mapping(polygon),
            "returned_candidates": len(candidates),
            "candidates": candidates,
            "status": "CANDIDATES_FOUND_REQUIRES_PIXEL_QA" if candidates else "PENDING_REFERENCE",
        })
    write_json(OUTPUT / "pending_scene_search.json", report)
    print(json.dumps({row["sample_id"]: row["returned_candidates"] for row in report["samples"]}))
    return report


def qa_pending() -> dict[str, Any]:
    """Measure candidate quality inside each exact polygon; do not rely on scene cloud metadata."""
    search_path = OUTPUT / "pending_scene_search.json"
    if not search_path.exists():
        search_pending()
    report = json.loads(search_path.read_text(encoding="utf-8"))
    with DatasetPool() as pool:
        for sample in report["samples"]:
            polygon = shape(sample["polygon_geojson"])
            for candidate in sample["candidates"]:
                url = candidate.get("assets", {}).get("scl")
                if not url:
                    candidate["pixel_qa"] = {"status": "SCL_UNAVAILABLE"}
                    continue
                try:
                    qa = _qa_from_scl(pool.open(url), polygon)
                    candidate["pixel_qa"] = {"status": "MEASURED", **qa}
                except Exception as error:
                    candidate["pixel_qa"] = {"status": "SCL_UNAVAILABLE", "error": f"{type(error).__name__}: {error}"}
            qualified = [row for row in sample["candidates"] if row.get("pixel_qa", {}).get("status") == "MEASURED"
                         and row["pixel_qa"]["valid_coverage_percent"] >= 95
                         and row["pixel_qa"]["cloud_percent"] <= 15
                         and row["pixel_qa"]["cloud_shadow_percent"] <= 15]
            qualified.sort(key=lambda row: (
                abs((datetime.fromisoformat(row["datetime"].replace("Z", "+00:00")) - datetime(2024, 4, 1, tzinfo=timezone.utc)).total_seconds()),
                row["pixel_qa"]["cloud_percent"], row["scene_id"],
            ))
            sample["qualified_scene_ids"] = [row["scene_id"] for row in qualified[:2]]
            sample["status"] = "REFERENCE_CANDIDATES_QUALIFIED" if qualified else "PENDING_REFERENCE"
            print(sample["sample_id"], sample["status"], sample["qualified_scene_ids"], flush=True)
    report["pixel_qa_generated_at_utc"] = now()
    write_json(OUTPUT / "pending_scene_qa.json", report)
    return report


def audit_geometry() -> dict[str, Any]:
    """Audit source raster bounds and select an already-valid alternate scene without inventing pixels."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    items = {item["id"]: item for item in catalog["features"]}
    grid = load_grid()
    records = []
    for sample in manifest["samples"]:
        if sample["sample_id"] not in GEOMETRY_SAMPLE_IDS:
            continue
        polygon_wgs84 = grid.loc[sample["cell_id"]].geometry
        scenes = []
        for scene in sample["scenes"]:
            item = items[scene["reference_scene_id"]]
            asset = item["assets"]["visual"]
            transform = asset.get("proj:transform")
            shape_value = asset.get("proj:shape")
            epsg = item["properties"].get("proj:epsg")
            if not transform or not shape_value or not epsg:
                scenes.append({"scene_id": item["id"], "status": "SOURCE_GEOMETRY_METADATA_UNAVAILABLE"})
                continue
            aff = Affine(*transform[:6])
            height, width = shape_value
            left, top = aff * (0, 0)
            right, bottom = aff * (width, height)
            raster_bounds = box(min(left, right), min(bottom, top), max(left, right), max(bottom, top))
            projected = _project_geometry(polygon_wgs84, "EPSG:4326", f"EPSG:{epsg}")
            fraction = float(projected.intersection(raster_bounds).area / projected.area)
            scenes.append({
                "scene_id": item["id"], "tile": item["properties"].get("mgrs:tile"),
                "acquisition_timestamp": scene["acquisition_timestamp"],
                "source_crs": f"EPSG:{epsg}", "source_transform": transform,
                "source_shape": shape_value, "source_bounds": list(raster_bounds.bounds),
                "polygon_coverage_fraction": fraction,
                "status": "FULL_POLYGON_COVERAGE" if fraction >= 0.999999 else "POLYGON_CLIPPED_BY_SOURCE_RASTER",
                "source_item_url": scene["source_item_url"],
            })
        valid = [row for row in scenes if row["status"] == "FULL_POLYGON_COVERAGE"]
        failed = [row for row in scenes if row["status"] == "POLYGON_CLIPPED_BY_SOURCE_RASTER"]
        records.append({
            "sample_id": sample["sample_id"], "scenes": scenes,
            "failed_scene_ids": [row["scene_id"] for row in failed],
            "selected_primary_scene_id": valid[0]["scene_id"] if valid else None,
            "sample_qc_status": "RECOVERED_BY_EXISTING_FULL_COVERAGE_SCENE" if valid else "GEOMETRY_UNRESOLVED",
            "action": "Use the full-coverage alternate as primary; retain clipped scene provenance and do not close/draw a guessed border.",
        })
    report = {
        "schema_version": SCHEMA, "generated_at_utc": now(), "samples": records,
        "summary": dict(Counter(row["sample_qc_status"] for row in records)),
    }
    write_json(OUTPUT / "geometry_recovery_report.json", report)
    print(json.dumps(report["summary"]))
    return report


def crop_grid(item: dict[str, Any], polygon_wgs84, pool: DatasetPool, expected_size=None):
    visual = pool.open(item["assets"]["visual"]["href"])
    _, context_transform, projected_polygon = _read_visual(visual, polygon_wgs84)
    points = _pixel_points(projected_polygon, context_transform)
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    # This exactly reproduces src.validation.reference_imagery._write_images.
    x0 = max(0, int(math.floor(min(xs))) - 4)
    y0 = max(0, int(math.floor(min(ys))) - 4)
    # Use the actual existing crop dimensions where available; fallback is geometric.
    x1 = int(math.ceil(max(xs))) + 4
    y1 = int(math.ceil(max(ys))) + 4
    width, height = max(1, x1 - x0), max(1, y1 - y0)
    if expected_size:
        width, height = int(expected_size[0]), int(expected_size[1])
    transform = context_transform * Affine.translation(x0, y0)
    return visual.crs, transform, width, height, projected_polygon


def read_to_grid(dataset, dst_crs, dst_transform, height: int, width: int, resampling, dtype="float32"):
    destination = np.full((height, width), np.nan if dtype.startswith("float") else 0, dtype=dtype)
    reproject(
        source=rasterio.band(dataset, 1), destination=destination,
        src_transform=dataset.transform, src_crs=dataset.crs,
        dst_transform=dst_transform, dst_crs=dst_crs,
        src_nodata=dataset.nodata, dst_nodata=np.nan if dtype.startswith("float") else 0,
        resampling=resampling,
    )
    return destination


def exact_area_grid(codes: np.ndarray, transform: Affine, polygon) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Clip raster regions and 10x10 cells in projected CRS using exact intersections."""
    minx, miny, maxx, maxy = polygon.bounds
    dx, dy = (maxx - minx) / 10, (maxy - miny) / 10
    cells = []
    for row in range(10):
        y_top, y_bottom = maxy - row * dy, maxy - (row + 1) * dy
        for col in range(10):
            x_left, x_right = minx + col * dx, minx + (col + 1) * dx
            geom = polygon.intersection(box(x_left, y_bottom, x_right, y_top))
            cells.append({"row": row, "col": col, "geometry": geom, "valid_area_m2": float(geom.area), "areas": Counter()})

    for geom_mapping, code_value in shapes(codes.astype("uint8"), mask=codes != C_OUTSIDE, transform=transform):
        code = int(code_value)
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
                index = row * 10 + col
                area = region.intersection(cells[index]["geometry"]).area
                if area > 0:
                    cells[index]["areas"][CODE_NAMES[code]] += float(area)

    totals = Counter()
    serial = []
    for cell in cells:
        total = cell["valid_area_m2"]
        areas = dict(cell["areas"])
        represented = sum(areas.values())
        # A crop can end at a source-tile boundary.  The uncovered polygon area is
        # explicitly NODATA; it must never disappear from the denominator.
        residual = max(0.0, total - represented)
        if residual > max(1e-7, total * 1e-9):
            areas["NODATA"] = areas.get("NODATA", 0.0) + residual
        totals.update(areas)
        serial.append({
            "row": cell["row"], "col": cell["col"], "polygon_area_m2": total,
            "fractions": {key: value / total for key, value in sorted(areas.items())} if total else {},
            "areas_m2": areas,
        })
    return dict(totals), serial


def make_overlays(codes: np.ndarray, scl: np.ndarray, inside: np.ndarray, output_dir: Path) -> None:
    auto = np.zeros((*codes.shape, 4), dtype=np.uint8)
    scl_rgba = np.zeros((*codes.shape, 4), dtype=np.uint8)
    for code, color in COLORS.items():
        auto[codes == code] = color
    for value, color in SCL_COLORS.items():
        scl_rgba[(scl == value) & inside] = color
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(auto, "RGBA").save(output_dir / "auto_overlay.png", optimize=True)
    Image.fromarray(scl_rgba, "RGBA").save(output_dir / "scl_overlay.png", optimize=True)


def classify_scene(sample: dict[str, Any], scene: dict[str, Any], item: dict[str, Any], polygon_wgs84, pool: DatasetPool) -> dict[str, Any]:
    scene_id = scene["reference_scene_id"]
    out_dir = OUTPUT / "scenes" / sample["sample_id"] / scene_id
    required = {name: item.get("assets", {}).get(name, {}).get("href") for name in (*ASSETS, "visual")}
    if any(not value for value in required.values()):
        return {"scene_id": scene_id, "status": "SPECTRAL_ASSET_UNAVAILABLE", "missing": [k for k, v in required.items() if not v]}

    dst_crs, dst_transform, width, height, polygon = crop_grid(
        item, polygon_wgs84, pool, (scene.get("cell_width"), scene.get("cell_height"))
        if scene.get("cell_width") and scene.get("cell_height") else None,
    )
    inside = geometry_mask([mapping(polygon)], (height, width), dst_transform, invert=True)
    scl_ds = pool.open(required["scl"])
    scl = read_to_grid(scl_ds, dst_crs, dst_transform, height, width, Resampling.nearest, "uint8")
    bands = {}
    for name in ("green", "red", "nir", "swir16", "swir22"):
        bands[name] = read_to_grid(pool.open(required[name]), dst_crs, dst_transform, height, width, Resampling.bilinear)
        # Sentinel-2 L2A reflectance COGs are scaled by 10000.
        bands[name] = bands[name] / 10000.0

    codes = np.full((height, width), C_OUTSIDE, dtype=np.uint8)
    codes[inside] = C_UNKNOWN
    codes[inside & np.isin(scl, list(SCL_UNCERTAIN))] = C_UNCERTAIN
    codes[inside & np.isin(scl, list(SCL_SHADOW))] = C_SHADOW
    codes[inside & np.isin(scl, list(SCL_CLOUD))] = C_CLOUD
    codes[inside & np.isin(scl, list(SCL_NODATA))] = C_NODATA

    green, red, nir, swir1, swir2 = (bands[k] for k in ("green", "red", "nir", "swir16", "swir22"))
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
        mndwi = (green - swir1) / (green + swir1)
        awei = 4 * (green - swir1) - (0.25 * nir + 2.75 * swir2)
    observable = codes == C_UNKNOWN
    finite = np.isfinite(ndvi) & np.isfinite(mndwi) & np.isfinite(awei)
    # Conservative consensus.  This is an unvalidated support rule, not ground truth.
    water = observable & finite & (mndwi >= 0.25) & (ndvi <= 0.15) & (nir < 0.18) & (swir1 < 0.12) & (awei > 0.0)
    codes[water] = C_WATER

    totals, grid = exact_area_grid(codes, dst_transform, polygon)
    polygon_area = float(polygon.area)
    fractions = {name: float(totals.get(name, 0.0) / polygon_area) for name in CODE_NAMES.values()}
    known = fractions["WATER"]
    unresolved = fractions["UNKNOWN"] + fractions["CLOUD"] + fractions["CLOUD_SHADOW"] + fractions["NODATA"] + fractions["QUALITY_UNCERTAIN"]
    dominance = known > unresolved
    make_overlays(codes, scl, inside, out_dir)
    result = {
        "schema_version": SCHEMA, "provenance": PROVENANCE, "sample_id": sample["sample_id"],
        "scene_id": scene_id, "acquisition_timestamp": scene["acquisition_timestamp"],
        "status": "AUTO_DRAFT_AVAILABLE" if dominance else "AUTO_DRAFT_INSUFFICIENT_EVIDENCE",
        "method": "SCL_QUALITY_MASK_PLUS_CONSERVATIVE_MULTISPECTRAL_WATER_CONSENSUS",
        "method_validation": "NOT_VALIDATED_FOR_NINE_CLASS_SEGMENTATION",
        "scl_native_resolution_m": abs(float(scl_ds.transform.a)),
        "scl_resampling": "nearest-neighbor; display alignment does not increase native spatial accuracy",
        "spectral_resampling": "bilinear",
        "polygon_area_m2": polygon_area,
        "area_denominator": "FULL_POLYGON_AREA",
        "mutually_exclusive_area_fractions": fractions,
        "nine_class_area_fractions": {
            "WATER": fractions["WATER"], "TREES": None, "GRASS": None,
            "FLOODED_VEGETATION": None, "CROPS": None, "SHRUB_SCRUB": None,
            "BUILT": None, "BARE": None, "SNOW_ICE": None,
        },
        "valid_observable_fraction": 1.0 - fractions["CLOUD"] - fractions["CLOUD_SHADOW"] - fractions["NODATA"] - fractions["QUALITY_UNCERTAIN"],
        "classified_fraction": fractions["WATER"],
        "unclassified_fraction": fractions["UNKNOWN"],
        "dominant_class_draft": "WATER" if dominance else "UNRESOLVED",
        "dominance_proof": dominance,
        "dominance_rule": "WATER > all UNKNOWN and quality-limited area combined",
        "grid_10x10": grid,
        "assets": required,
        "source_item_url": scene["source_item_url"],
        "license": LICENSE_NAME, "license_url": LICENSE_URL, "attribution": ATTRIBUTION,
        "auto_overlay_path": (out_dir / "auto_overlay.png").relative_to(TOOL_ROOT).as_posix(),
        "scl_overlay_path": (out_dir / "scl_overlay.png").relative_to(TOOL_ROOT).as_posix(),
        "generated_at_utc": now(),
    }
    write_json(out_dir / "metadata.json", result)
    return result


def generate(sample_ids: set[str] | None = None) -> dict[str, Any]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    items = {item["id"]: item for item in catalog["features"]}
    grid = load_grid()
    summaries = []
    with DatasetPool() as pool:
        for index, sample in enumerate(manifest["samples"], start=1):
            if sample_ids and sample["sample_id"] not in sample_ids:
                continue
            if not sample.get("scenes"):
                summaries.append({"sample_id": sample["sample_id"], "status": "MISSING_REFERENCE", "scenes": []})
                continue
            polygon = grid.loc[sample["cell_id"]].geometry
            scene_results = []
            for scene in sample["scenes"]:
                scene_id = scene["reference_scene_id"]
                item = items.get(scene_id)
                if not item:
                    scene_results.append({"scene_id": scene_id, "status": "STAC_ITEM_UNAVAILABLE"})
                    continue
                try:
                    scene_results.append(classify_scene(sample, scene, item, polygon, pool))
                except Exception as error:  # preserve partial batch and exact failure
                    scene_results.append({"scene_id": scene_id, "status": "PROCESSING_ERROR", "error": f"{type(error).__name__}: {error}"})
            usable = [row for row in scene_results if row.get("status", "").startswith("AUTO_DRAFT")]
            primary = usable[0] if usable else None
            summaries.append({
                "sample_id": sample["sample_id"],
                "status": primary["status"] if primary else "AUTO_DRAFT_FAILED",
                "primary_scene_id": primary.get("scene_id") if primary else None,
                "dominant_class_draft": primary.get("dominant_class_draft") if primary else "UNRESOLVED",
                "scenes": scene_results,
            })
            print(f"[{index}/{len(manifest['samples'])}] {sample['sample_id']} {summaries[-1]['status']}", flush=True)
    if sample_ids and (OUTPUT / "auto_drafts.json").exists():
        previous = json.loads((OUTPUT / "auto_drafts.json").read_text(encoding="utf-8"))
        replacements = {row["sample_id"]: row for row in summaries}
        summaries = [replacements.get(row["sample_id"], row) for row in previous.get("samples", [])]
        known = {row["sample_id"] for row in summaries}
        summaries.extend(row for row in replacements.values() if row["sample_id"] not in known)
    output = {"schema_version": SCHEMA, "provenance": PROVENANCE, "generated_at_utc": now(), "samples": summaries}
    write_json(OUTPUT / "auto_drafts.json", output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("search-pending")
    sub.add_parser("qa-pending")
    sub.add_parser("audit-geometry")
    run = sub.add_parser("generate")
    run.add_argument("--sample-id", action="append", default=[])
    args = parser.parse_args()
    if args.command == "search-pending":
        search_pending()
    elif args.command == "qa-pending":
        qa_pending()
    elif args.command == "audit-geometry":
        audit_geometry()
    elif args.command == "generate":
        generate(set(args.sample_id) or None)


if __name__ == "__main__":
    main()
