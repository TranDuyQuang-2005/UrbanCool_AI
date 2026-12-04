"""Prepare, submit, monitor and download a guarded 12-task EE sample export queue."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import ee
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, mapping

from src.data.ee_batch_features import OUTPUT_COLUMNS, build_monthly_features

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/remote_sample_tasks.json"
ASSET_FOLDER = "projects/urbancool-ai-huit-2026/assets/urbancool_sample_exports"
POINTS = {
    "hcm_urban": (106.70, 10.78),
    "binh_duong": (106.6667, 10.9804),
    "vung_tau": (107.0843, 10.3460),
    "con_dao": (106.6090, 8.6864),
}
PERIODS = [(2024, 1), (2024, 4), (2023, 1)]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_queue() -> dict:
    return json.loads(QUEUE.read_text(encoding="utf-8")) if QUEUE.exists() else {"tasks": []}


def save_queue(queue: dict) -> None:
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    queue["updated_at_utc"] = now()
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")


def representative_tiles() -> dict[str, str]:
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    points = gpd.GeoSeries([Point(xy) for xy in POINTS.values()], index=POINTS.keys(), crs=4326).to_crs(grid.crs)
    result = {}
    for name, point in points.items():
        row = grid.iloc[grid.geometry.centroid.distance(point).argmin()]
        result[name] = f"T{row.grid_col // 40}_{row.grid_row // 40}"
    if len(set(result.values())) != len(result):
        raise RuntimeError(f"Representative points did not yield four distinct tiles: {result}")
    return result


def prepare() -> dict:
    tiles = representative_tiles()
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    grid["export_tile_id"] = "T" + (grid.grid_col // 40).astype(str) + "_" + (grid.grid_row // 40).astype(str)
    tasks = []
    for region_name, tile_id in tiles.items():
        cell_count = int(grid.export_tile_id.eq(tile_id).sum())
        for year, month in PERIODS:
            batch_id = f"sample_{region_name}_{tile_id}_{year}_{month:02d}"
            tasks.append({
                "batch_id": batch_id, "representative_region": region_name,
                "export_tile_id": tile_id, "year": year, "month": month,
                "expected_rows": cell_count, "asset_id": f"{ASSET_FOLDER}/{batch_id}",
                "local_status": "PENDING", "remote_state": None, "task_id": None,
                "attempts": 0, "max_attempts": 3, "submitted_at_utc": None,
                "completed_at_utc": None, "duration_ms": None, "batch_eecu_usage_seconds": None,
                "error_message": None, "output_csv": None, "sha256": None,
            })
    queue = {
        "project": "urbancool-ai-huit-2026", "asset_folder": ASSET_FOLDER,
        "max_active_tasks": 2, "max_total_sample_tasks": 12,
        "status": "PREPARED", "tiles": tiles, "tasks": tasks,
    }
    save_queue(queue)
    return queue


def ensure_folder() -> None:
    try:
        ee.data.getAsset(ASSET_FOLDER)
    except Exception:
        ee.data.createAsset({"type": "FOLDER"}, ASSET_FOLDER)


def asset_exists(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except Exception:
        return False


def ee_grid(tile_id: str) -> ee.FeatureCollection:
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    grid["export_tile_id"] = "T" + (grid.grid_col // 40).astype(str) + "_" + (grid.grid_row // 40).astype(str)
    tile = grid[grid.export_tile_id.eq(tile_id)].to_crs(4326)
    boundary = gpd.read_file(ROOT / "data/spatial/hcm_2025_boundary.geojson").geometry.iloc[0]
    features = []
    for row in tile.itertuples():
        geometry = row.geometry.intersection(boundary)
        properties = {
            "cell_id": row.cell_id,
            "area_m2": float(row.boundary_intersection_m2),
            "boundary_intersection_ratio": float(row.boundary_intersection_ratio),
            "spatial_block_id": row.spatial_block_id,
            "former_region": row.former_region,
            "region_assignment_method": getattr(row, "region_assignment_method", "unknown"),
            "region_assignment_distance_m": float(getattr(row, "region_assignment_distance_m", 0.0)),
            "region_assignment_confidence": getattr(row, "region_assignment_confidence", "unknown"),
        }
        features.append(ee.Feature(ee.Geometry(mapping(geometry)), properties))
    return ee.FeatureCollection(features)


def refresh(queue: dict) -> dict:
    for item in queue["tasks"]:
        if asset_exists(item["asset_id"]):
            item["local_status"] = "COMPLETED"
            item["remote_state"] = "COMPLETED"
            continue
        if item["task_id"]:
            status = ee.data.getTaskStatus(item["task_id"])[0]
            item["remote_state"] = status.get("state")
            item["duration_ms"] = status.get("duration_ms")
            item["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
            item["error_message"] = status.get("error_message")
            if item["remote_state"] in {"READY", "RUNNING"}:
                item["local_status"] = "ACTIVE"
            elif item["remote_state"] == "COMPLETED":
                item["local_status"] = "COMPLETED"
                item["completed_at_utc"] = now()
            elif item["remote_state"] in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
                item["local_status"] = "FAILED"
    save_queue(queue)
    return queue


def submit(queue: dict, max_new: int) -> dict:
    ensure_folder()
    queue = refresh(queue)
    active = sum(item["local_status"] == "ACTIVE" for item in queue["tasks"])
    submitted = 0
    for item in queue["tasks"]:
        if submitted >= max_new or active >= queue["max_active_tasks"]:
            break
        retryable = item["local_status"] in {"PENDING", "FAILED"} and item["attempts"] < item["max_attempts"]
        if not retryable:
            continue
        collection = build_monthly_features(ee_grid(item["export_tile_id"]), item["year"], item["month"])
        task = ee.batch.Export.table.toAsset(
            collection=collection,
            description=item["batch_id"],
            assetId=item["asset_id"],
        )
        task.start()
        item.update(
            task_id=task.id, local_status="ACTIVE", remote_state="READY",
            attempts=item["attempts"] + 1, submitted_at_utc=now(), error_message=None,
        )
        active += 1
        submitted += 1
        save_queue(queue)
    queue["status"] = "SAMPLE_TASKS_ACTIVE" if active else "NO_TASK_SUBMITTED"
    save_queue(queue)
    return queue


def download_completed(queue: dict) -> dict:
    out_dir = ROOT / "data/outputs/remote_sample_exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    queue = refresh(queue)
    for item in queue["tasks"]:
        if item["local_status"] != "COMPLETED" or item["output_csv"]:
            continue
        collection = ee.FeatureCollection(item["asset_id"])
        url = collection.getDownloadURL(filetype="CSV", selectors=OUTPUT_COLUMNS)
        target = out_dir / f"{item['batch_id']}.csv"
        with urlopen(url, timeout=300) as response, target.open("wb") as output:
            output.write(response.read())
        item["output_csv"] = str(target.relative_to(ROOT))
        item["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        item["downloaded_at_utc"] = now()
        save_queue(queue)
    return queue


def summary(queue: dict) -> dict:
    states = pd.Series([x["local_status"] for x in queue["tasks"]]).value_counts().to_dict()
    return {"queue_status": queue.get("status"), "task_count": len(queue["tasks"]), "states": states,
            "tasks": queue["tasks"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "submit", "status", "download"])
    parser.add_argument("--project", default="urbancool-ai-huit-2026")
    parser.add_argument("--max-new", type=int, default=2)
    args = parser.parse_args()
    ee.Initialize(project=args.project)
    queue = prepare() if args.action == "prepare" else load_queue()
    if args.action == "submit":
        queue = submit(queue, args.max_new)
    elif args.action == "status":
        queue = refresh(queue)
    elif args.action == "download":
        queue = download_completed(queue)
    print(json.dumps(summary(queue), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

