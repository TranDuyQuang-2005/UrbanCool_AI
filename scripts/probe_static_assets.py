"""Probe current Earth Engine DEM and LCZ assets without exporting data."""
from __future__ import annotations

import json
from pathlib import Path

import ee


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "static_asset_probe.json"
PROJECT = "urbancool-ai-huit-2026"


def probe_collection(asset: str, point: ee.Geometry) -> dict:
    collection = ee.ImageCollection(asset).filterBounds(point)
    count = int(collection.size().getInfo())
    result = {"asset": asset, "type": "ImageCollection", "count": count}
    if count:
        image = ee.Image(collection.first())
        scale = image.select(0).projection().nominalScale()
        result.update(
            status="READY",
            bands=image.bandNames().getInfo(),
            nominal_scale_m=float(scale.getInfo()),
            properties=image.propertyNames().getInfo(),
            sample=image.reduceRegion(ee.Reducer.first(), point, scale).getInfo(),
        )
    else:
        result["status"] = "EMPTY"
    return result


def safe(asset: str, point: ee.Geometry) -> dict:
    try:
        return probe_collection(asset, point)
    except Exception as exc:
        return {"asset": asset, "status": "UNAVAILABLE", "error": str(exc)}


def main() -> int:
    ee.Initialize(project=PROJECT)
    hcm = ee.Geometry.Point([106.70, 10.78])
    con_dao = ee.Geometry.Point([106.6090, 8.6864])
    payload = {
        "scope": "Metadata and point probes only; not full-city export evidence.",
        "copernicus_dem_2024_hcm": safe("COPERNICUS/DEM/GLO30_2024_1", hcm),
        "copernicus_dem_2024_con_dao": safe("COPERNICUS/DEM/GLO30_2024_1", con_dao),
        "global_lcz_hcm": safe("RUB/RUBCLIM/LCZ/global_lcz_map/latest", hcm),
        "global_lcz_con_dao": safe("RUB/RUBCLIM/LCZ/global_lcz_map/latest", con_dao),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
