"""Run Earth Engine availability probes for the ten-source data phase."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import ee


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/phase10_source_probe.json"
PROJECT = "urbancool-ai-huit-2026"


def collection_probe(asset, start, end, point, filters=()):
    collection = ee.ImageCollection(asset).filterDate(start, end).filterBounds(point)
    for condition in filters:
        collection = collection.filter(condition)
    count = int(collection.size().getInfo())
    result = {"asset": asset, "count": count, "status": "READY" if count else "EMPTY"}
    if count:
        image = ee.Image(collection.first())
        result.update(
            bands=image.bandNames().getInfo(),
            first_time=ee.Date(image.get("system:time_start")).format("YYYY-MM-dd'T'HH:mm:ss").getInfo(),
            nominal_scale_m=float(image.select(0).projection().nominalScale().getInfo()),
        )
    return result


def image_probe(asset, point):
    image = ee.Image(asset)
    scale = image.select(0).projection().nominalScale()
    return {"asset": asset, "bands": image.bandNames().getInfo(),
            "nominal_scale_m": float(scale.getInfo()),
            "sample": image.reduceRegion(ee.Reducer.first(), point, scale).getInfo(), "status": "READY"}


def safe(callable_):
    try:
        return callable_()
    except Exception as exc:
        return {"status": "UNAVAILABLE", "error": str(exc)}


def main():
    ee.Initialize(project=PROJECT)
    points = {
        "hcm": ee.Geometry.Point([106.70, 10.78]),
        "vung_tau": ee.Geometry.Point([107.0843, 10.3460]),
        "con_dao": ee.Geometry.Point([106.6090, 8.6864]),
    }
    jan23 = ("2023-01-01", "2023-02-01")
    results = {
        "landsat8_l2sp": safe(lambda: collection_probe("LANDSAT/LC08/C02/T1_L2", *jan23, points["hcm"], [ee.Filter.eq("PROCESSING_LEVEL", "L2SP")])),
        "landsat8_l2sr": safe(lambda: collection_probe("LANDSAT/LC08/C02/T1_L2", *jan23, points["hcm"], [ee.Filter.eq("PROCESSING_LEVEL", "L2SR")])),
        "landsat9_l2sp": safe(lambda: collection_probe("LANDSAT/LC09/C02/T1_L2", *jan23, points["hcm"], [ee.Filter.eq("PROCESSING_LEVEL", "L2SP")])),
        "landsat9_l2sr": safe(lambda: collection_probe("LANDSAT/LC09/C02/T1_L2", *jan23, points["hcm"], [ee.Filter.eq("PROCESSING_LEVEL", "L2SR")])),
        "era5_hourly_con_dao": safe(lambda: collection_probe("ECMWF/ERA5/HOURLY", "2024-01-01", "2024-02-01", points["con_dao"])),
        "copernicus_dem": safe(lambda: collection_probe("COPERNICUS/DEM/GLO30", "2010-01-01", "2030-01-01", points["con_dao"])),
        "esa_worldcover": safe(lambda: image_probe("ESA/WorldCover/v200/2021", points["con_dao"])),
        "global_lcz": safe(lambda: image_probe("RUB/RUBCLIM/LCZ/global_lcz_map/latest", points["hcm"])),
    }
    if results["era5_hourly_con_dao"].get("status") == "READY":
        hourly = ee.ImageCollection("ECMWF/ERA5/HOURLY").filterDate("2024-01-01", "2024-02-01")
        temp = hourly.select("temperature_2m").mean().subtract(273.15)
        precip = hourly.select("total_precipitation").sum().multiply(1000)
        monthly = {}
        for name, point in points.items():
            monthly[name] = {
                "temp_c": temp.reduceRegion(ee.Reducer.first(), point, 27830).get("temperature_2m").getInfo(),
                "precip_mm": precip.reduceRegion(ee.Reducer.first(), point, 27830).get("total_precipitation").getInfo(),
            }
        results["era5_hourly_con_dao"]["monthly_points"] = monthly
    payload = {"project": PROJECT, "scope": "Metadata and point/month probes, not full-city export evidence.",
               "generated_at_utc": datetime.now(timezone.utc).isoformat(), "results": results}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
