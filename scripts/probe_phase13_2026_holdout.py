"""Audit ended 2026 months before defining a protected evaluation set."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import ee
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase13_2026_holdout_availability.json"
MANIFEST = ROOT / "data/outputs/phase13_2026_holdout_manifest.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="urbancool-ai-huit-2026")
    args = parser.parse_args()
    ee.Initialize(project=args.project)
    aoi = ee.Geometry.Point([106.70, 10.78]).buffer(5000)
    rows = []
    for month in range(1, 5):
        start = ee.Date.fromYMD(2026, month, 1)
        end = start.advance(1, "month")
        l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(aoi).filterDate(start, end).filter(ee.Filter.eq("PROCESSING_LEVEL", "L2SP"))
        l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(aoi).filterDate(start, end).filter(ee.Filter.eq("PROCESSING_LEVEL", "L2SP"))
        dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(aoi).filterDate(start, end)
        era = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterBounds(aoi).filterDate(start, end)
        counts = ee.Dictionary({"landsat_8_l2sp": l8.size(), "landsat_9_l2sp": l9.size(), "dynamic_world": dw.size(), "era5_land_monthly": era.size()}).getInfo()
        rows.append({
            "year": 2026, "month": month, **{key: int(value) for key, value in counts.items()},
            "month_ended": True,
            "core_sources_observed": counts["landsat_8_l2sp"] + counts["landsat_9_l2sp"] > 0 and counts["dynamic_world"] > 0 and counts["era5_land_monthly"] > 0,
            "strict_asof_eligible": False,
            "strict_asof_blocker": "asset-level publication/availability timestamps at issue cutoff not captured",
        })
    worldpop = (ee.ImageCollection("WorldPop/GP/100m/R2025A/v1/pop")
                .filter(ee.Filter.eq("country", "VNM")).filter(ee.Filter.eq("year", 2026)))
    worldpop_2026_images = int(worldpop.size().getInfo())
    eligible = [f"2026-{row['month']:02d}" for row in rows if row["core_sources_observed"]]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "probe_scope": "5 km Ho Chi Minh City AOI; metadata counts; no export",
        "months": rows, "ended_core_source_months": eligible,
        "worldpop_2026_images": worldpop_2026_images,
        "worldpop_2026_available": worldpop_2026_images > 0,
        "protected_test_status": "PREPARED_NOT_EXPORTED" if eligible else "NO_ELIGIBLE_MONTHS",
        "strict_asof_rows": 0,
    }
    tiles = sorted(pd.read_csv(ROOT / "data/outputs/task_manifest.csv").export_tile_id.unique())
    tasks = [
        {"year": 2026, "month": month, "export_tile_id": tile, "status": "PROTECTED_HOLDOUT_NOT_SUBMITTED"}
        for month in range(1, 5) if f"2026-{month:02d}" in eligible for tile in tiles
    ]
    manifest = {
        "phase": 13, "role": "PROTECTED_2026_TEST_ONLY", "training_allowed": False,
        "periods": eligible, "task_count": len(tasks), "tasks": tasks,
        "guard": "Do not export until historical priority waves and quota permit; never merge into training rows",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
