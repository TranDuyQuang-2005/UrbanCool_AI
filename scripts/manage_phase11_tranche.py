"""Prepare, submit, resume and download the guarded Phase-11 temporal tranche."""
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
from shapely.geometry import Point

from scripts.ee_fixed_grid import projected_ee_grid
from src.data.phase10_features import build_monthly_observations


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/phase11_tranche_tasks.json"
ASSET_FOLDER = "projects/urbancool-ai-huit-2026/assets/urbancool_phase11_tranche"
PERIODS = [(2024, 1), (2024, 2), (2024, 3)]
POINTS = {
    "hcm_urban": (106.70, 10.78),
    "binh_duong": (106.6667, 10.9804),
    "vung_tau": (107.0843, 10.3460),
    "con_dao": (106.6090, 8.6864),
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_queue() -> dict:
    if not QUEUE.exists():
        raise FileNotFoundError("Run prepare before submit/status/download")
    return json.loads(QUEUE.read_text(encoding="utf-8"))


def save_queue(queue: dict) -> None:
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    queue["updated_at_utc"] = now()
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")


def _representative_slices() -> dict[str, dict]:
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    grid["export_tile_id"] = "T" + (grid.grid_col // 40).astype(str) + "_" + (grid.grid_row // 40).astype(str)
    points = gpd.GeoSeries([Point(xy) for xy in POINTS.values()], index=POINTS.keys(), crs=4326).to_crs(grid.crs)
    slices = {}
    for name, point in points.items():
        nearest = grid.iloc[grid.geometry.centroid.distance(point).argmin()]
        tile_id = f"T{nearest.grid_col // 40}_{nearest.grid_row // 40}"
        tile = grid[grid.export_tile_id.eq(tile_id)].copy()
        tile["distance"] = tile.geometry.centroid.distance(point)
        limit = min(300, len(tile))
        selected = tile.sort_values(["distance", "cell_id"]).head(limit)
        slices[name] = {
            "export_tile_id": tile_id,
            "cell_ids": selected.cell_id.astype(str).tolist(),
            "cell_count": int(limit),
            "selection": "nearest cells to fixed representative point within existing tile",
        }
    if len({item["export_tile_id"] for item in slices.values()}) != 4:
        raise RuntimeError(f"Representative slices are not distinct: {slices}")
    return slices


def prepare() -> dict:
    if QUEUE.exists():
        queue = load_queue()
        if queue.get("tasks"):
            return queue
    slices = _representative_slices()
    tasks = []
    for region, spec in slices.items():
        for year, month in PERIODS:
            batch_id = f"phase11_{region}_{spec['export_tile_id']}_{year}_{month:02d}"
            tasks.append({
                "batch_id": batch_id, "representative_region": region,
                "export_tile_id": spec["export_tile_id"], "year": year, "month": month,
                "expected_rows": spec["cell_count"], "asset_id": f"{ASSET_FOLDER}/{batch_id}",
                "local_status": "PENDING", "remote_state": None, "task_id": None,
                "attempts": 0, "max_attempts": 3, "submitted_at_utc": None,
                "completed_at_utc": None, "duration_ms": None,
                "batch_eecu_usage_seconds": None, "error_message": None,
                "output_csv": None, "sha256": None,
            })
    queue = {
        "project": "urbancool-ai-huit-2026", "asset_folder": ASSET_FOLDER,
        "status": "PREPARED_NOT_SUBMITTED", "max_active_tasks": 2,
        "max_total_tasks": 12, "periods": ["2024-01", "2024-02", "2024-03"],
        "slices": slices, "tasks": tasks,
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


def refresh(queue: dict) -> dict:
    for item in queue["tasks"]:
        if asset_exists(item["asset_id"]):
            item["local_status"] = "COMPLETED"
            item["remote_state"] = "COMPLETED"
            continue
        if not item.get("task_id"):
            continue
        status = ee.data.getTaskStatus(item["task_id"])[0]
        item["remote_state"] = status.get("state")
        item["duration_ms"] = status.get("duration_ms")
        item["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
        item["error_message"] = status.get("error_message")
        if item["remote_state"] in {"READY", "RUNNING"}:
            item["local_status"] = "ACTIVE"
        elif item["remote_state"] == "COMPLETED":
            item["local_status"] = "COMPLETED"
            item["completed_at_utc"] = item.get("completed_at_utc") or now()
        elif item["remote_state"] in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
            item["local_status"] = "FAILED"
    completed = sum(item["local_status"] == "COMPLETED" for item in queue["tasks"])
    active = sum(item["local_status"] == "ACTIVE" for item in queue["tasks"])
    queue["status"] = "COMPLETED" if completed == len(queue["tasks"]) else ("ACTIVE" if active else "READY_TO_RESUME")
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
        if not retryable or asset_exists(item["asset_id"]):
            continue
        ids = set(queue["slices"][item["representative_region"]]["cell_ids"])
        collection = build_monthly_observations(projected_ee_grid(cell_ids=ids), item["year"], item["month"])
        task = ee.batch.Export.table.toAsset(collection=collection, description=item["batch_id"], assetId=item["asset_id"])
        task.start()
        item.update(task_id=task.id, local_status="ACTIVE", remote_state="READY",
                    attempts=item["attempts"] + 1, submitted_at_utc=now(), error_message=None)
        submitted += 1
        active += 1
        save_queue(queue)
    queue["status"] = "ACTIVE" if active else queue.get("status")
    save_queue(queue)
    return queue


def download(queue: dict) -> dict:
    out_dir = ROOT / "data/outputs/phase11_tranche_exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    queue = refresh(queue)
    for item in queue["tasks"]:
        if item["local_status"] != "COMPLETED" or item.get("output_csv"):
            continue
        target = out_dir / f"{item['batch_id']}.csv"
        url = ee.FeatureCollection(item["asset_id"]).getDownloadURL(filetype="CSV")
        with urlopen(url, timeout=300) as response, target.open("wb") as stream:
            stream.write(response.read())
        item["output_csv"] = str(target.relative_to(ROOT))
        item["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        item["downloaded_at_utc"] = now()
        save_queue(queue)
    return queue


def queue_summary(queue: dict) -> dict:
    states = pd.Series([item["local_status"] for item in queue["tasks"]]).value_counts().to_dict()
    return {"status": queue.get("status"), "task_count": len(queue["tasks"]), "states": states,
            "submitted": sum(bool(item.get("task_id")) for item in queue["tasks"]),
            "downloaded": sum(bool(item.get("output_csv")) for item in queue["tasks"]),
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
        queue = download(queue)
    print(json.dumps(queue_summary(queue), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
