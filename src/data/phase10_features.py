"""Canonical leakage-safe phase-10 Earth Engine observation builder."""
from __future__ import annotations

import ee
from src.data.phase10_components import (
    DW_BANDS,
    prepare_landsat_lst,
    prepare_landsat_sr,
    _climate_stack,
    _dynamic_world_stack,
    _landsat_collections,
    _landsat_stack,
    _masked,
)


def build_monthly_observations(grid: ee.FeatureCollection, year: int, month: int) -> ee.FeatureCollection:
    """Build one bounded/full batch while preserving nulls and provenance."""
    aoi = grid.geometry()
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")
    lst_raw, sr_raw = _landsat_collections(aoi, start, end)
    dw_stack, dw_same, dw_history = _dynamic_world_stack(aoi, start, end)
    climate_stack, era_land, era_global = _climate_stack(aoi, start, end)
    stack = _landsat_stack(lst_raw, sr_raw).addBands(dw_stack).addBands(climate_stack)
    reduced = stack.reduceRegions(grid, ee.Reducer.mean(), 30, "EPSG:32648", tileScale=4)

    worldpop = (ee.ImageCollection("WorldPop/GP/100m/R2025A/v1/pop")
                .filter(ee.Filter.eq("country", "VNM"))
                .filter(ee.Filter.eq("year", year)).filterBounds(aoi))
    pop_image = ee.Image(ee.Algorithms.If(
        worldpop.size().gt(0), ee.Image(worldpop.first()).select("population"), _masked(["population"])
    ))
    population = pop_image.reduceRegions(
        grid, ee.Reducer.sum().combine(ee.Reducer.count(), sharedInputs=True),
        pop_image.projection().nominalScale(), pop_image.projection(), tileScale=4,
    )
    joined = ee.FeatureCollection(ee.Join.saveFirst("population_match").apply(
        reduced, population, ee.Filter.equals(leftField="cell_id", rightField="cell_id")
    ))
    latest_hist_ms = ee.Algorithms.If(
        dw_history.size().gt(0), dw_history.aggregate_max("system:time_start"), None
    )

    def finalize(raw):
        feature = ee.Feature(raw)
        pop = ee.Feature(feature.get("population_match"))
        same_fraction = ee.Number(feature.get("dw_valid_pixel")).subtract(
            ee.Number(feature.get("dw_fallback_pixel"))
        )
        fallback_fraction = ee.Number(feature.get("dw_fallback_pixel"))
        land_fraction = ee.Number(feature.get("climate_land_valid_pixel"))
        global_fraction = ee.Number(feature.get("climate_global_fallback_pixel"))
        population_total = pop.get("sum")
        area_km2 = ee.Number(feature.get("area_m2")).divide(1_000_000)
        result = feature.set({
            "year": year, "month": month,
            "landsat_lst_scenes": lst_raw.size(), "landsat_sr_scenes": sr_raw.size(),
            "dw_same_month_scenes": dw_same.size(), "dw_historical_scenes": dw_history.size(),
            "dw_same_month_fraction": same_fraction, "dw_fallback_fraction": fallback_fraction,
            "dw_source": ee.Algorithms.If(same_fraction.gt(0), "SAME_MONTH_OR_MIXED", ee.Algorithms.If(fallback_fraction.gt(0), "HISTORICAL_90D", "MISSING")),
            "dw_historical_latest_ms": latest_hist_ms,
            "dw_missing": ee.Algorithms.IsEqual(feature.get("dw_trees_prob"), None),
            "worldpop_images": worldpop.size(), "population_total": population_total,
            "population_density_per_km2": ee.Algorithms.If(area_km2.gt(0), ee.Number(population_total).divide(area_km2), None),
            "population_valid_pixels": pop.get("count"), "population_source_year": year,
            "population_missing": ee.Algorithms.IsEqual(population_total, None),
            "era5land_images": era_land.size(), "era5global_hourly_images": era_global.size(),
            "climate_source": ee.Algorithms.If(land_fraction.gt(0), "ERA5_LAND_OR_MIXED", ee.Algorithms.If(global_fraction.gt(0), "ERA5_GLOBAL_HOURLY", "MISSING")),
            "climate_missing": ee.Algorithms.IsEqual(feature.get("climate_temp_c"), None),
            "lst_missing": ee.Algorithms.IsEqual(feature.get("lst_median_c"), None),
            "sr_missing": ee.Algorithms.IsEqual(feature.get("ndvi"), None),
        })
        result = ee.Feature(ee.Feature(result).setGeometry(None))
        return result.select(ee.List(result.propertyNames()).remove("population_match"))

    return joined.map(finalize)
