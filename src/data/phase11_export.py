"""Earth Engine export adapter that restores grid geometry after table reduction."""
from __future__ import annotations

import ee

from src.data.phase10_features import build_monthly_observations


def build_exportable_observations(grid: ee.FeatureCollection, year: int, month: int) -> ee.FeatureCollection:
    observations = build_monthly_observations(grid, year, month)
    joined = ee.FeatureCollection(ee.Join.saveFirst("geometry_match").apply(
        observations, grid, ee.Filter.equals(leftField="cell_id", rightField="cell_id")
    ))

    def restore(raw):
        feature = ee.Feature(raw)
        match = ee.Feature(feature.get("geometry_match"))
        restored = ee.Feature(feature.setGeometry(match.geometry()))
        return restored.select(ee.List(restored.propertyNames()).remove("geometry_match"))

    return joined.map(restore)
