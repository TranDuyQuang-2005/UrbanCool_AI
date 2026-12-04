"""Create a resumable, bounded full-city Earth Engine task manifest without submission."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=Path, default=Path("data/spatial/hcm_2025_grid_500m.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/outputs/task_manifest.csv"))
    parser.add_argument("--start-year", type=int, default=2022)
    parser.add_argument("--end-year", type=int, default=2025)
    args = parser.parse_args()
    grid = gpd.read_parquet(args.grid)
    grid["export_tile_id"] = "T" + (grid.grid_col // 40).astype(str) + "_" + (grid.grid_row // 40).astype(str)
    tiles = grid.groupby("export_tile_id").agg(
        cell_count=("cell_id", "size"),
        min_grid_col=("grid_col", "min"), max_grid_col=("grid_col", "max"),
        min_grid_row=("grid_row", "min"), max_grid_row=("grid_row", "max"),
    ).reset_index()
    rows = []
    for tile in tiles.itertuples(index=False):
        for year in range(args.start_year, args.end_year + 1):
            for month in range(1, 13):
                batch_id = f"{tile.export_tile_id}_{year}_{month:02d}"
                rows.append({
                    "batch_id": batch_id,
                    "export_tile_id": tile.export_tile_id,
                    "year": year,
                    "month": month,
                    "cell_count": tile.cell_count,
                    "use_for_model_a": month <= 4,
                    "use_for_model_b": True,
                    "status": "PENDING",
                    "attempts": 0,
                    "max_attempts": 3,
                    "ee_task_id": "",
                    "output_path": f"data/raw/earth_engine/{year}/{month:02d}/{batch_id}.csv",
                    "last_error": "",
                    "updated_at_utc": "",
                })
    manifest = pd.DataFrame(rows).sort_values(["year", "month", "export_tile_id"])
    if manifest.batch_id.duplicated().any() or manifest.cell_count.max() > 1600:
        raise RuntimeError("Invalid task partition")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False, encoding="utf-8-sig")
    summary = {
        "status": "PREPARED_NOT_SUBMITTED",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tile_count": int(len(tiles)),
        "task_count": int(len(manifest)),
        "model_a_task_count": int(manifest.use_for_model_a.sum()),
        "model_b_task_count": int(manifest.use_for_model_b.sum()),
        "max_cells_per_task": int(manifest.cell_count.max()),
        "years": [args.start_year, args.end_year],
        "months": [1, 12],
        "retry_policy": "retry FAILED tasks only while attempts < 3; verify schema and expected keys before COMPLETED",
        "submission_guard": "No Earth Engine task is submitted by this script",
    }
    (args.output.parent / "task_manifest_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

