"""Write a reproducible provenance index for Phase-12 canonical artifacts."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/dataset_provenance.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(relative: str, keys: list[str] | None = None) -> dict:
    path = ROOT / relative
    item = {"path": relative, "exists": path.exists()}
    if not path.exists():
        return item
    item.update(bytes=path.stat().st_size, sha256=digest(path))
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
        item.update(rows=len(frame), columns=list(frame.columns))
        if keys:
            item["duplicate_keys"] = int(frame.duplicated(keys).sum())
    return item


def main() -> int:
    files = [
        artifact("data/processed/grid_month_observations.parquet", ["cell_id", "year", "month"]),
        artifact("data/processed/grid_month_features.parquet", ["cell_id", "year", "month"]),
        artifact("data/processed/grid_static_features.parquet", ["cell_id"]),
        artifact("data/modeling/forecasting/forecast_pairs_sample.parquet", ["cell_id", "forecast_issue_date", "target_date"]),
        artifact("data/processed/model_a_ready.parquet"),
        artifact("data/processed/model_b_ready.parquet"),
        artifact("data/processed/phase12_core_wave_observations.parquet", ["cell_id", "year", "month"]),
        artifact("data/outputs/task_manifest.json"),
        artifact("data/outputs/core_wave_manifest.json"),
        artifact("configs/feature_availability.json"),
    ]
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "urbancool-ai-huit-2026",
        "boundary": "post-merger 2025 HCMC boundary; audited 27,962-cell 500 m grid",
        "dataset_status": "SAMPLE_VERIFIED_NOT_FULL_CITY_COMPLETE",
        "target_policy": "observed Landsat LST only; never interpolate or estimate target",
        "source_policy": "retain nulls and explicit missing/provenance fields; no fabricated roads or validation labels",
        "sources": {
            "landsat": "USGS Collection 2 Tier 1 Level 2 (Landsat 8/9)",
            "dynamic_world": "GOOGLE/DYNAMICWORLD/V1 with same-month then <=90-day historical fallback",
            "climate": "ERA5-Land monthly with ERA5 global hourly fallback",
            "population": "WorldPop Global2 R2025A V1; retrospective only for 2024",
            "dem": "COPERNICUS/DEM/GLO30_2024_1",
            "lcz": "RUB/RUBCLIM/LCZ/global_lcz_map/latest; nominal 2018 static context",
            "roads": "ROAD_SOURCE_PENDING",
            "landcover_validation": "VALIDATION_DATA_PENDING",
        },
        "artifacts": files,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
