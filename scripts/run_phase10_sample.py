"""Run a bounded, synchronous sample of the phase-10 observation graph."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd

from scripts.ee_fixed_grid import projected_ee_grid
from src.data.phase10_features import build_monthly_observations


ROOT = Path(__file__).resolve().parents[1]
PROJECT = "urbancool-ai-huit-2026"
PERIODS = [(2023, 1), (2024, 1), (2024, 4)]


def representative_ids(per_region: int = 3) -> list[str]:
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    chosen: list[str] = []
    for _, group in grid.sort_values(["former_region", "spatial_block_id", "cell_id"]).groupby("former_region"):
        candidates = group[group.boundary_intersection_ratio >= 0.95].drop_duplicates("spatial_block_id")
        if len(candidates) < per_region:
            candidates = group.sort_values("boundary_intersection_ratio", ascending=False)
        positions = [round(i * (len(candidates) - 1) / max(per_region - 1, 1)) for i in range(per_region)]
        chosen.extend(candidates.iloc[positions].cell_id.astype(str).tolist())
    return sorted(set(chosen))


def collection_to_frame(collection: ee.FeatureCollection) -> pd.DataFrame:
    payload = collection.getInfo()
    return pd.DataFrame([feature["properties"] for feature in payload["features"]])


def main() -> int:
    ee.Initialize(project=PROJECT)
    ids = representative_ids()
    grid = projected_ee_grid(cell_ids=set(ids))
    frames = []
    for year, month in PERIODS:
        print(f"phase10 sample {year}-{month:02d}: {len(ids)} cells", flush=True)
        frames.append(collection_to_frame(build_monthly_observations(grid, year, month)))
    frame = pd.concat(frames, ignore_index=True)
    output_dir = ROOT / "data/processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "grid_month_observations.parquet"
    frame["dataset_scope"] = "BOUNDED_SAMPLE_ONLY"
    frame.to_parquet(out, index=False)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": PROJECT,
        "scope": "BOUNDED_SAMPLE_ONLY",
        "periods": [f"{year}-{month:02d}" for year, month in PERIODS],
        "cell_ids": ids,
        "rows": int(len(frame)),
        "unique_keys": int(frame[["cell_id", "year", "month"]].drop_duplicates().shape[0]),
        "missing": {name: int(frame[name].fillna(True).astype(bool).sum()) for name in [
            "lst_missing", "sr_missing", "dw_missing", "population_missing", "climate_missing"
        ]},
        "source_counts": {
            "dw": frame["dw_source"].value_counts(dropna=False).to_dict(),
            "climate": frame["climate_source"].value_counts(dropna=False).to_dict(),
        },
    }
    (ROOT / "reports/phase10_sample_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
