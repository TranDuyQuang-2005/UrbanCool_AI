"""Prepare and manage a two-task first full-city core wave after Gates A--D."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd

import scripts.manage_phase12_temporal as lifecycle
from src.data.phase12_task_control import assert_unique_outputs, submission_fingerprint


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/core_wave_manifest.json"
ASSET_FOLDER = "projects/urbancool-ai-huit-2026/assets/urbancool_phase12_core_wave"
EXCLUDED_TILES = {"T34_59", "T34_60", "T36_57", "T33_48"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def configure() -> None:
    lifecycle.QUEUE = QUEUE
    lifecycle.ASSET_FOLDER = ASSET_FOLDER


def prepare() -> dict:
    if QUEUE.exists():
        queue = json.loads(QUEUE.read_text(encoding="utf-8"))
        if queue.get("wave") == "FIRST_LIMITED_CORE_WAVE":
            assert_unique_outputs(queue["tasks"])
            return queue
        # A pre-fix lifecycle binding could write the temporal queue to this
        # generated path. Rebuild it deterministically; never reuse the wrong
        # logical task set as a core wave.
    source = pd.read_csv(ROOT / "data/outputs/task_manifest.csv")
    candidates = source[
        source.year.eq(2024) & source.month.eq(1) & source.status.eq("PENDING")
        & source.cell_count.between(250, 350) & ~source.export_tile_id.isin(EXCLUDED_TILES)
    ].sort_values(["cell_count", "export_tile_id"])
    if len(candidates) < 2:
        raise RuntimeError("Fewer than two suitable non-overlapping core-wave tasks")
    selected = candidates.head(2)
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    grid["export_tile_id"] = "T" + (grid.grid_col // 40).astype(str) + "_" + (grid.grid_row // 40).astype(str)
    slices = {}
    tasks = []
    for row in selected.itertuples(index=False):
        cell_ids = grid.loc[grid.export_tile_id.eq(row.export_tile_id), "cell_id"].astype(str).tolist()
        if len(cell_ids) != row.cell_count:
            raise ValueError(f"Cell-count mismatch for {row.export_tile_id}")
        slices[row.export_tile_id] = {"export_tile_id": row.export_tile_id, "cell_ids": cell_ids, "cell_count": len(cell_ids), "selection": "existing full-city tile; outside Phase-11 representative tiles"}
        batch_id = f"phase12_core_{row.export_tile_id}_{row.year}_{row.month:02d}"
        task = {
            "batch_id": batch_id,
            "representative_region": row.export_tile_id,
            "export_tile_id": row.export_tile_id,
            "year": int(row.year),
            "month": int(row.month),
            "expected_rows": int(row.cell_count),
            "asset_id": f"{ASSET_FOLDER}/{batch_id}",
            "schema_version": "phase12-core-1",
            "local_status": "PENDING", "remote_state": None, "task_id": None,
            "attempts": 0, "max_attempts": 3, "attempt_history": [],
            "submitted_at_utc": None, "completed_at_utc": None, "duration_ms": None,
            "batch_eecu_usage_seconds": None, "error_message": None,
            "failure_classification": None, "retry_not_before_utc": None,
            "output_csv": None, "sha256": None,
        }
        task["submission_fingerprint"] = submission_fingerprint(task)
        tasks.append(task)
    assert_unique_outputs(tasks)
    queue = {
        "phase": 12, "wave": "FIRST_LIMITED_CORE_WAVE", "project": "urbancool-ai-huit-2026",
        "asset_folder": ASSET_FOLDER, "output_dir": "data/outputs/phase12_core_wave_exports",
        "status": "PREPARED_NOT_SUBMITTED", "max_active_tasks": 2, "max_total_tasks": 2,
        "selection_reason": "two existing non-representative tiles with 250-350 cells for January 2024 spatial completeness probing",
        "prepared_at_utc": now(), "slices": slices, "tasks": tasks,
    }
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    return queue


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "submit", "status", "download"])
    parser.add_argument("--project", default="urbancool-ai-huit-2026")
    parser.add_argument("--max-new", type=int, default=2)
    args = parser.parse_args()
    configure()
    if args.action == "prepare":
        queue = prepare()
    else:
        ee.Initialize(project=args.project)
        queue = lifecycle.load()
        if args.action == "submit":
            queue = lifecycle.submit(queue, min(args.max_new, 2))
        elif args.action == "status":
            queue = lifecycle.refresh(queue)
        else:
            queue = lifecycle.download(queue)
    print(json.dumps(lifecycle.summary(queue), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
