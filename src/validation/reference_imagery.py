"""Bounded Sentinel-2 reference imagery preparation via Earth Search STAC/COGs."""
from __future__ import annotations

import hashlib
import json
import math
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from PIL import Image, ImageDraw
from rasterio.features import geometry_mask
from rasterio.transform import rowcol
from rasterio.windows import Window, from_bounds
from shapely.geometry import mapping, shape
from shapely.ops import transform as shapely_transform
from pyproj import Transformer
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.validation.landcover_review import sample_id


EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-l2a"
TARGET_START = "2024-01-01T00:00:00Z"
TARGET_END = "2024-06-30T23:59:59Z"
TARGET_MIDPOINT = datetime.fromisoformat("2024-04-01T00:00:00+00:00")
LICENSE_URL = "https://sentinel.esa.int/documents/247904/690755/Sentinel_Data_Legal_Notice"
LICENSE_NAME = "Copernicus Sentinel Data Legal Notice (free, full and open access)"
ATTRIBUTION = "Contains modified Copernicus Sentinel data 2024; accessed via Earth Search by Element 84."
DW_COLUMNS = [
    "dw_water_prob", "dw_trees_prob", "dw_grass_prob", "dw_flooded_vegetation_prob",
    "dw_crops_prob", "dw_shrub_and_scrub_prob", "dw_built_prob", "dw_bare_prob",
    "dw_snow_and_ice_prob",
]
REQUIRED_ASSETS = {"red", "green", "blue", "scl", "visual"}
SCL_INVALID = {0, 1}
SCL_SHADOW = {3}
SCL_CLOUD = {8, 9, 10}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


def directory_size(path: str | Path) -> int:
    root = Path(path)
    return sum(item.stat().st_size for item in root.rglob("*") if item.is_file()) if root.exists() else 0


def audit_protocol(queue_path: str | Path, observations_path: str | Path) -> dict[str, Any]:
    queue = pd.read_parquet(queue_path)
    observations = pd.read_parquet(observations_path)
    if len(queue) != 400 or queue.cell_id.nunique() != 400:
        raise ValueError("The validation queue must contain exactly 400 unique cell IDs")
    periods = observations[["year", "month"]].drop_duplicates().sort_values(["year", "month"])
    period_pairs = [(int(row.year), int(row.month)) for row in periods.itertuples()]
    if period_pairs != [(2024, month) for month in range(1, 7)]:
        status = "PENDING_TARGET_PERIOD"
        target_period = None
    else:
        status = "VERIFIED_TARGET_PERIOD"
        target_period = "2024-01-01/2024-06-30"

    means = observations.groupby(observations.cell_id.astype(str))[DW_COLUMNS].mean(numeric_only=True)
    queue_values = queue.assign(cell_id=queue.cell_id.astype(str)).set_index("cell_id")[DW_COLUMNS]
    aligned = queue_values.join(means, how="left", lsuffix="_queue", rsuffix="_obs")
    differences = [
        (aligned[f"{column}_queue"] - aligned[f"{column}_obs"]).abs().max(skipna=True)
        for column in DW_COLUMNS
    ]
    maximum_difference = float(np.nanmax(differences))
    if not math.isfinite(maximum_difference) or maximum_difference > 1e-10:
        raise ValueError("Queue Dynamic World probabilities do not match the audited observation aggregate")

    return {
        "generated_at_utc": utc_now(),
        "status": status,
        "sample_count": 400,
        "unique_cell_count": 400,
        "sample_ids_preserved": True,
        "sampling_design_preserved": True,
        "observation_periods": [f"{year:04d}-{month:02d}" for year, month in period_pairs],
        "target_period": target_period,
        "prediction_product": "Dynamic World six-month mean of monthly cell-level class probabilities",
        "prediction_label_rule": "argmax across the nine six-month mean class probabilities; used for sampling stratification and hidden until review save",
        "maximum_probability_reconstruction_difference": maximum_difference,
        "review_estimands": {
            "POINT": "independent label at the review point; not directly comparable to current cell aggregate",
            "DOMINANT_CELL": "dominant land-cover interpretation for the 500 m cell over the target period; categorical validation estimand",
            "CELL_FRACTIONS": "area fractions in the 500 m cell; probabilities are not treated as fractions and require a separate fraction prediction",
        },
        "categorical_metric_compatible_review_type": "DOMINANT_CELL",
        "sensor_independence_note": "Sentinel-2 interpretation is independent in human labeling, but not fully sensor-independent from Dynamic World.",
    }


def protocol_registry(queue: pd.DataFrame, audit: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "phase13-reference-target-1",
        "generated_at_utc": utc_now(),
        "protocol": audit,
        "samples": [
            {
                "sample_id": sample_id(row.cell_id),
                "cell_id": str(row.cell_id),
                "target_period_status": audit["status"],
                "target_period": audit["target_period"],
                "prediction_product": audit["prediction_product"],
            }
            for row in queue.itertuples()
        ],
    }


def representative_sample_ids(queue: pd.DataFrame, count: int = 10) -> list[str]:
    """Spatial/region pilot selection without consulting Dynamic World fields."""
    public = queue[["cell_id", "former_region", "spatial_block_id"]].copy()
    public["rank"] = public.cell_id.astype(str).map(
        lambda value: hashlib.sha256(f"reference-pilot|{value}".encode()).hexdigest()
    )
    groups = [group.sort_values("rank") for _, group in public.groupby("former_region", dropna=False)]
    chosen: list[str] = []
    cursor = 0
    while len(chosen) < count and groups:
        remaining = []
        for group in groups:
            if cursor < len(group) and len(chosen) < count:
                chosen.append(sample_id(group.iloc[cursor].cell_id))
            if cursor + 1 < len(group):
                remaining.append(group)
        groups = remaining
        cursor += 1
    return chosen


def search_catalog(queue: pd.DataFrame, session: requests.Session | None = None) -> dict[str, Any]:
    if session is None:
        session = requests.Session()
        retry = Retry(
            total=5,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"POST"}),
            raise_on_status=False,
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
    work = queue[["sample_longitude", "sample_latitude"]].copy()
    work["longitude_bin"] = np.floor(work.sample_longitude * 2) / 2
    work["latitude_bin"] = np.floor(work.sample_latitude * 2) / 2
    features: dict[str, dict[str, Any]] = {}
    searches: list[dict[str, Any]] = []
    for (longitude_bin, latitude_bin), group in work.groupby(["longitude_bin", "latitude_bin"]):
        bbox = [
            float(group.sample_longitude.min() - 0.02),
            float(group.sample_latitude.min() - 0.02),
            float(group.sample_longitude.max() + 0.02),
            float(group.sample_latitude.max() + 0.02),
        ]
        response = session.post(
            EARTH_SEARCH,
            json={
                "collections": [COLLECTION],
                "bbox": bbox,
                "datetime": f"{TARGET_START}/{TARGET_END}",
                "limit": 500,
                "query": {"eo:cloud_cover": {"lt": 70}},
            },
            timeout=90,
        )
        response.raise_for_status()
        payload = response.json()
        for item in payload.get("features", []):
            features[item["id"]] = item
        searches.append({
            "longitude_bin": longitude_bin,
            "latitude_bin": latitude_bin,
            "bbox": bbox,
            "number_matched": payload.get("numberMatched", payload.get("context", {}).get("matched")),
            "number_returned": len(payload.get("features", [])),
        })
    if not features:
        raise RuntimeError("Earth Search returned no Sentinel-2 L2A scenes")
    return {
        "type": "FeatureCollection",
        "stac_version": "1.0.0",
        "source": EARTH_SEARCH,
        "searches": searches,
        "numberReturned": len(features),
        "features": sorted(features.values(), key=lambda item: item["id"]),
    }


def _project_geometry(geometry, source_crs: str, target_crs) -> Any:
    transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)
    return shapely_transform(transformer.transform, geometry)


def _clamped_window(dataset: rasterio.DatasetReader, bounds: tuple[float, float, float, float]) -> Window:
    window = from_bounds(*bounds, transform=dataset.transform)
    full = Window(0, 0, dataset.width, dataset.height)
    return window.intersection(full).round_offsets().round_lengths()


def _qa_from_scl(dataset: rasterio.DatasetReader, polygon_wgs84) -> dict[str, float]:
    polygon = _project_geometry(polygon_wgs84, "EPSG:4326", dataset.crs)
    window = _clamped_window(dataset, polygon.bounds)
    scl = dataset.read(1, window=window)
    transform = dataset.window_transform(window)
    inside = geometry_mask([mapping(polygon)], out_shape=scl.shape, transform=transform, invert=True)
    values = scl[inside]
    if not values.size:
        return {"valid_coverage_percent": 0.0, "cloud_percent": 100.0, "cloud_shadow_percent": 100.0, "nodata_percent": 100.0}
    total = values.size
    nodata = np.isin(values, list(SCL_INVALID)).sum()
    cloud = np.isin(values, list(SCL_CLOUD)).sum()
    shadow = np.isin(values, list(SCL_SHADOW)).sum()
    return {
        "valid_coverage_percent": float(100 * (total - nodata) / total),
        "cloud_percent": float(100 * cloud / total),
        "cloud_shadow_percent": float(100 * shadow / total),
        "nodata_percent": float(100 * nodata / total),
    }


def _read_visual(dataset: rasterio.DatasetReader, polygon_wgs84, context_buffer_m: float = 500) -> tuple[np.ndarray, Any, Any]:
    polygon = _project_geometry(polygon_wgs84, "EPSG:4326", dataset.crs)
    context = polygon.buffer(context_buffer_m)
    window = _clamped_window(dataset, context.bounds)
    height = max(1, int(round(window.height)))
    width = max(1, int(round(window.width)))
    scale = min(1.0, 512 / max(height, width))
    out_shape = (dataset.count, max(1, int(height * scale)), max(1, int(width * scale)))
    data = dataset.read(window=window, out_shape=out_shape, resampling=rasterio.enums.Resampling.bilinear)
    if data.shape[0] < 3:
        raise ValueError("Visual COG does not contain three RGB bands")
    data = np.moveaxis(data[:3], 0, -1)
    if data.dtype != np.uint8:
        data = np.clip(data, 0, 255).astype(np.uint8)
    transform = dataset.window_transform(window) * rasterio.Affine.scale(window.width / out_shape[2], window.height / out_shape[1])
    return data, transform, polygon


def _pixel_points(polygon, transform) -> list[tuple[float, float]]:
    inverse = ~transform
    return [tuple(inverse * (float(x), float(y))) for x, y in polygon.exterior.coords]


def _write_images(dataset: rasterio.DatasetReader, polygon_wgs84, context_path: Path, cell_path: Path) -> dict[str, Any]:
    array, transform, polygon = _read_visual(dataset, polygon_wgs84)
    image = Image.fromarray(array, mode="RGB")
    points = _pixel_points(polygon, transform)
    draw = ImageDraw.Draw(image)
    draw.line(points, fill=(255, 215, 0), width=3, joint="curve")
    context_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(context_path, format="PNG", optimize=True)

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    box = (
        max(0, int(math.floor(min(xs))) - 4),
        max(0, int(math.floor(min(ys))) - 4),
        min(image.width, int(math.ceil(max(xs))) + 4),
        min(image.height, int(math.ceil(max(ys))) + 4),
    )
    cell = image.crop(box)
    shifted = [(x - box[0], y - box[1]) for x, y in points]
    cell_draw = ImageDraw.Draw(cell)
    cell_draw.line(shifted, fill=(255, 215, 0), width=3, joint="curve")
    cell.save(cell_path, format="PNG", optimize=True)
    return {
        "context_width": image.width,
        "context_height": image.height,
        "cell_width": cell.width,
        "cell_height": cell.height,
        "context_sha256": sha256_file(context_path),
        "cell_sha256": sha256_file(cell_path),
    }


def _item_datetime(item: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(item["properties"]["datetime"].replace("Z", "+00:00"))


def candidates_for_polygon(items: Iterable[dict[str, Any]], polygon_wgs84) -> list[dict[str, Any]]:
    candidates = []
    for item in items:
        if not REQUIRED_ASSETS.issubset(item.get("assets", {})):
            continue
        footprint = shape(item["geometry"])
        if not footprint.intersects(polygon_wgs84):
            continue
        acquisition = _item_datetime(item)
        candidates.append((
            abs((acquisition - TARGET_MIDPOINT).total_seconds()),
            float(item.get("properties", {}).get("eo:cloud_cover", 100)),
            item,
        ))
    candidates.sort(key=lambda value: (value[0], value[1], value[2]["id"]))
    return [item for _, _, item in candidates]


@dataclass
class PreparationLimits:
    max_scenes_per_sample: int = 2
    max_candidates_per_sample: int = 12
    minimum_valid_coverage: float = 95.0
    maximum_cloud_percent: float = 15.0
    maximum_shadow_percent: float = 15.0
    max_cache_bytes: int = 500 * 1024 * 1024


class DatasetPool:
    """Retain remote COG handles within a controlled single-process run."""

    def __init__(self):
        self.stack = ExitStack()
        self.datasets: dict[str, rasterio.DatasetReader] = {}
        self.environment = self.stack.enter_context(rasterio.Env(
            AWS_NO_SIGN_REQUEST="YES",
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            GDAL_HTTP_MULTIPLEX="YES",
            GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
            VSI_CACHE="TRUE",
            VSI_CACHE_SIZE=16 * 1024 * 1024,
        ))

    def open(self, url: str) -> rasterio.DatasetReader:
        if url not in self.datasets:
            self.datasets[url] = self.stack.enter_context(rasterio.open(url))
        return self.datasets[url]

    def close(self) -> None:
        self.stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def prepare_samples(
    queue: pd.DataFrame,
    grid_path: str | Path,
    catalog: dict[str, Any],
    output_root: str | Path,
    identifiers: Iterable[str],
    protocol: dict[str, Any],
    limits: PreparationLimits | None = None,
) -> dict[str, Any]:
    limits = limits or PreparationLimits()
    output_root = Path(output_root)
    if directory_size(output_root) > limits.max_cache_bytes:
        raise RuntimeError("REFERENCE_CACHE_LIMIT_REACHED")
    grid = gpd.read_parquet(grid_path, columns=["cell_id", "geometry"]).to_crs(4326)
    grid["cell_id"] = grid.cell_id.astype(str)
    polygons = grid.set_index("cell_id").geometry.to_dict()
    rows = queue.assign(sample_id=queue.cell_id.map(sample_id)).set_index("sample_id")
    results: list[dict[str, Any]] = []

    with DatasetPool() as pool:
        for identifier in identifiers:
            row = rows.loc[identifier]
            cell_id = str(row.cell_id)
            polygon = polygons[cell_id]
            candidates = candidates_for_polygon(catalog["features"], polygon)[:limits.max_candidates_per_sample]
            scenes: list[dict[str, Any]] = []
            errors: list[str] = []
            for item in candidates:
                if len(scenes) >= limits.max_scenes_per_sample:
                    break
                try:
                    scl_asset = item["assets"]["scl"]
                    visual_asset = item["assets"]["visual"]
                    scl = pool.open(scl_asset["href"])
                    qa = _qa_from_scl(scl, polygon)
                    qualified = (
                        qa["valid_coverage_percent"] >= limits.minimum_valid_coverage
                        and qa["cloud_percent"] <= limits.maximum_cloud_percent
                        and qa["cloud_shadow_percent"] <= limits.maximum_shadow_percent
                    )
                    if not qualified:
                        continue
                    scene_dir = output_root / identifier / item["id"]
                    context_path = scene_dir / "context.png"
                    cell_path = scene_dir / "cell_500m.png"
                    visual = pool.open(visual_asset["href"])
                    image_info = _write_images(visual, polygon, context_path, cell_path)
                    acquisition = _item_datetime(item)
                    metadata = {
                        "sample_id": identifier,
                        "cell_id": cell_id,
                        "reference_status": "VALID_REFERENCE_CANDIDATE",
                        "reference_product": "Sentinel-2 Level-2A true-colour image (TCI COG)",
                        "reference_scene_id": item["id"],
                        "acquisition_timestamp": acquisition.isoformat(),
                        "source_catalog": "Earth Search STAC v1 by Element 84",
                        "source_item_url": next((link["href"] for link in item.get("links", []) if link.get("rel") == "self"), None),
                        "source_asset_url": visual_asset["href"],
                        "scl_asset_url": scl_asset["href"],
                        "rgb_assets_verified": all(name in item["assets"] for name in ("red", "green", "blue")),
                        "license": LICENSE_NAME,
                        "license_url": LICENSE_URL,
                        "attribution": ATTRIBUTION,
                        "spatial_resolution_m": float(abs(visual.res[0])),
                        **qa,
                        "scene_cloud_cover_percent": float(item["properties"].get("eo:cloud_cover", 100)),
                        "target_period_status": protocol["status"],
                        "target_period": protocol["target_period"],
                        "temporal_difference_from_target_midpoint_days": abs((acquisition - TARGET_MIDPOINT).total_seconds()) / 86400,
                        "polygon_geojson": mapping(polygon),
                        "context_image": str(context_path.relative_to(output_root.parent.parent.parent)),
                        "cell_image": str(cell_path.relative_to(output_root.parent.parent.parent)),
                        **image_info,
                        "human_label_independence": "Independent human interpretation; not fully sensor-independent from Dynamic World because both use Sentinel-2.",
                        "full_scene_downloaded": False,
                        "windowed_cog_read": True,
                        "created_at_utc": utc_now(),
                    }
                    metadata_path = scene_dir / "metadata.json"
                    atomic_json(metadata_path, metadata)
                    metadata["metadata_file"] = str(metadata_path.relative_to(output_root.parent.parent.parent))
                    scenes.append(metadata)
                    if directory_size(output_root) > limits.max_cache_bytes:
                        raise RuntimeError("REFERENCE_CACHE_LIMIT_REACHED")
                except Exception as exc:  # record per-scene evidence; do not invent success
                    errors.append(f"{item.get('id')}: {type(exc).__name__}: {exc}")
            results.append({
                "sample_id": identifier,
                "cell_id": cell_id,
                "status": "REFERENCE_READY" if scenes else "PENDING_REFERENCE",
                "scene_count": len(scenes),
                "scenes": scenes,
                "errors": errors[-5:],
            })

    return {
        "schema_version": "phase13-reference-imagery-1",
        "generated_at_utc": utc_now(),
        "source": "Earth Search STAC / Sentinel-2 L2A COG",
        "target_period": protocol["target_period"],
        "samples_requested": len(results),
        "samples_ready": sum(result["status"] == "REFERENCE_READY" for result in results),
        "samples_pending": sum(result["status"] != "REFERENCE_READY" for result in results),
        "cache_bytes": directory_size(output_root),
        "cache_limit_bytes": limits.max_cache_bytes,
        "full_scene_downloads": 0,
        "samples": results,
    }
