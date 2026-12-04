"""Probe ERA5-Land mask and neighborhood support around Con Dao."""
import json

import ee


def main() -> int:
    ee.Initialize(project="urbancool-ai-huit-2026")
    point = ee.Geometry.Point([106.6090, 8.6864])
    image = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate("2024-01-01", "2024-02-01").first()
    band = ee.Image(image).select("temperature_2m")
    result = {"point": band.reduceRegion(ee.Reducer.first(), point, 1000).getInfo()}
    for radius_km in [10, 20, 30, 50, 75, 100, 125]:
        stats = band.reduceRegion(
            reducer=ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True),
            geometry=point.buffer(radius_km * 1000), scale=11132, maxPixels=100000,
        ).getInfo()
        result[f"radius_{radius_km}_km"] = stats
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
