"""Probe real Earth Engine source metadata without starting export tasks."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import ee


def _date(ms: int | None) -> str | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).date().isoformat()


def collection_probe(asset: str, aoi: ee.Geometry, start: str, end: str, filters=None) -> dict:
    collection = ee.ImageCollection(asset).filterBounds(aoi).filterDate(start, end)
    for filter_ in filters or []:
        collection = collection.filter(filter_)
    count = int(collection.size().getInfo())
    result = {
        "asset": asset,
        "accessible": True,
        "image_count": count,
        "query_start": start,
        "query_end_exclusive": end,
    }
    if count:
        first = ee.Image(collection.sort("system:time_start").first())
        result.update(
            bands=first.bandNames().getInfo(),
            first_observation=_date(collection.aggregate_min("system:time_start").getInfo()),
            last_observation=_date(collection.aggregate_max("system:time_start").getInfo()),
            first_image_id=first.get("system:id").getInfo(),
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="urbancool-ai-huit-2026")
    parser.add_argument("--output", type=Path, default=Path("reports/ee_source_probe.json"))
    args = parser.parse_args()
    ee.Initialize(project=args.project)
    aoi = ee.Geometry.Point([106.70, 10.78]).buffer(5000)
    probes = {}
    definitions = {
        "landsat_8": ("LANDSAT/LC08/C02/T1_L2", "2022-01-01", "2026-01-01", [ee.Filter.eq("PROCESSING_LEVEL", "L2SP")]),
        "landsat_9": ("LANDSAT/LC09/C02/T1_L2", "2022-01-01", "2026-01-01", [ee.Filter.eq("PROCESSING_LEVEL", "L2SP")]),
        "dynamic_world": ("GOOGLE/DYNAMICWORLD/V1", "2022-01-01", "2026-01-01", []),
        "worldpop_r2025a": ("WorldPop/GP/100m/R2025A/v1/pop", "2022-01-01", "2026-01-01", [ee.Filter.eq("country", "VNM")]),
        "era5_land_monthly": ("ECMWF/ERA5_LAND/MONTHLY_AGGR", "2022-01-01", "2026-01-01", []),
    }
    for name, (asset, start, end, filters) in definitions.items():
        try:
            probes[name] = collection_probe(asset, aoi, start, end, filters)
        except Exception as exc:
            probes[name] = {"asset": asset, "accessible": False, "error": f"{type(exc).__name__}: {exc}"}
    result = {
        "status": "READY" if all(x["accessible"] for x in probes.values()) else "PARTIAL",
        "project": args.project,
        "probe_scope": "5 km pilot AOI; metadata/server reads only; no export task started",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": probes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())

