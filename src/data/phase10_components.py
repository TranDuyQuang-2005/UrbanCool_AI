"""Leakage-safe Earth Engine feature graph for the ten-source data phase.

The graph deliberately keeps Landsat surface temperature and surface
reflectance in separate branches.  It never fills a missing observation with
zero and only permits historical (not future) Dynamic World fallback data.
"""
from __future__ import annotations

import ee


DW_BANDS = [
    "water", "trees", "grass", "flooded_vegetation", "crops",
    "shrub_and_scrub", "built", "bare", "snow_and_ice",
]


def _masked(names: list[str]) -> ee.Image:
    return ee.Image.constant([0] * len(names)).rename(names).updateMask(ee.Image.constant(0))


def _clear_mask(image: ee.Image) -> ee.Image:
    # QA_PIXEL bits 0..5: fill, dilated cloud, cirrus, cloud, shadow, snow.
    return image.select("QA_PIXEL").bitwiseAnd(63).eq(0).And(image.select("QA_RADSAT").eq(0))


def prepare_landsat_lst(image: ee.Image) -> ee.Image:
    """Return only calibrated LST; input collection must be L2SP."""
    lst = image.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15)
    return lst.rename("lst_c").updateMask(_clear_mask(image)).copyProperties(image, ["system:time_start"])


def prepare_landsat_sr(image: ee.Image) -> ee.Image:
    """Return SR indices independently of whether the thermal pixel is valid."""
    sr = image.select(["SR_B3", "SR_B4", "SR_B5", "SR_B6"]).multiply(0.0000275).add(-0.2)
    green, red, nir, swir1 = [sr.select(name) for name in ["SR_B3", "SR_B4", "SR_B5", "SR_B6"]]
    epsilon = ee.Image.constant(1e-6)

    def ratio(a: ee.Image, b: ee.Image, name: str) -> ee.Image:
        denominator = a.add(b)
        valid = denominator.abs().gt(epsilon)
        return a.subtract(b).divide(denominator).clamp(-1, 1).rename(name).updateMask(valid)

    indices = ratio(nir, red, "ndvi").addBands(ratio(swir1, nir, "ndbi")).addBands(
        ratio(green, swir1, "mndwi")
    )
    return indices.updateMask(_clear_mask(image)).copyProperties(image, ["system:time_start"])


def _landsat_collections(aoi: ee.Geometry, start: ee.Date, end: ee.Date) -> tuple[ee.ImageCollection, ee.ImageCollection]:
    raw = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
    ).filterBounds(aoi).filterDate(start, end)
    lst = raw.filter(ee.Filter.eq("PROCESSING_LEVEL", "L2SP"))
    # SR bands are usable in both L2SP and L2SR products.  Do not couple this
    # branch to ST_B10 availability.
    sr = raw.filter(ee.Filter.inList("PROCESSING_LEVEL", ["L2SP", "L2SR"]))
    return lst, sr


def _landsat_stack(lst_raw: ee.ImageCollection, sr_raw: ee.ImageCollection) -> ee.Image:
    lst = lst_raw.map(prepare_landsat_lst)
    sr = sr_raw.map(prepare_landsat_sr)
    has_lst = lst.size().gt(0)
    has_sr = sr.size().gt(0)
    lst_median = ee.Image(ee.Algorithms.If(has_lst, lst.median(), _masked(["lst_c"]))).rename("lst_median_c")
    lst_p90 = ee.Image(ee.Algorithms.If(
        has_lst, lst.reduce(ee.Reducer.percentile([90])), _masked(["lst_c_p90"])
    )).rename("lst_p90_c")
    lst_obs = ee.Image(ee.Algorithms.If(has_lst, lst.count(), ee.Image.constant(0))).rename("lst_obs_count")
    sr_median = ee.Image(ee.Algorithms.If(has_sr, sr.median(), _masked(["ndvi", "ndbi", "mndwi"])))
    sr_obs = ee.Image(ee.Algorithms.If(
        has_sr, sr.select("ndvi").count(), ee.Image.constant(0)
    )).rename("sr_obs_count")
    return (lst_median.addBands(lst_p90).addBands(lst_obs)
            .addBands(lst_obs.gte(1).rename("lst_valid_pixel"))
            .addBands(lst_obs.gte(3).rename("lst_obs_ge3_pixel"))
            .addBands(sr_median).addBands(sr_obs)
            .addBands(sr_obs.gte(1).rename("sr_valid_pixel")))


def _dynamic_world_stack(aoi: ee.Geometry, start: ee.Date, end: ee.Date) -> tuple[ee.Image, ee.ImageCollection, ee.ImageCollection]:
    all_dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(aoi)
    same = all_dw.filterDate(start, end)
    historical = all_dw.filterDate(start.advance(-90, "day"), start)
    names = [f"dw_{band}_prob" for band in DW_BANDS]
    same_mean = ee.Image(ee.Algorithms.If(
        same.size().gt(0), same.select(DW_BANDS).mean().rename(names), _masked(names)
    ))
    hist_mean = ee.Image(ee.Algorithms.If(
        historical.size().gt(0), historical.select(DW_BANDS).mean().rename(names), _masked(names)
    ))
    same_obs = ee.Image(ee.Algorithms.If(
        same.size().gt(0), same.select("trees").count(), ee.Image.constant(0)
    )).rename("dw_same_obs_count")
    hist_obs = ee.Image(ee.Algorithms.If(
        historical.size().gt(0), historical.select("trees").count(), ee.Image.constant(0)
    )).rename("dw_historical_obs_count")
    combined = same_mean.unmask(hist_mean)
    fallback_pixel = same_mean.select(0).mask().Not().And(hist_mean.select(0).mask()).rename("dw_fallback_pixel")
    valid_pixel = combined.select(0).mask().rename("dw_valid_pixel")
    return combined.addBands(same_obs).addBands(hist_obs).addBands(fallback_pixel).addBands(valid_pixel), same, historical


def _climate_stack(aoi: ee.Geometry, start: ee.Date, end: ee.Date) -> tuple[ee.Image, ee.ImageCollection, ee.ImageCollection]:
    land = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterBounds(aoi).filterDate(start, end)
    global_hourly = ee.ImageCollection("ECMWF/ERA5/HOURLY").filterBounds(aoi).filterDate(start, end)
    land_image = ee.Image(ee.Algorithms.If(
        land.size().gt(0),
        ee.Image(land.first()).select("temperature_2m").subtract(273.15).rename("era5land_temp_c").addBands(
            ee.Image(land.first()).select("total_precipitation_sum").multiply(1000).rename("era5land_precip_mm")
        ),
        _masked(["era5land_temp_c", "era5land_precip_mm"]),
    ))
    global_image = ee.Image(ee.Algorithms.If(
        global_hourly.size().gt(0),
        global_hourly.select("temperature_2m").mean().subtract(273.15).rename("era5global_temp_c").addBands(
            global_hourly.select("total_precipitation").sum().multiply(1000).rename("era5global_precip_mm")
        ),
        _masked(["era5global_temp_c", "era5global_precip_mm"]),
    ))
    final = land_image.select("era5land_temp_c").unmask(global_image.select("era5global_temp_c")).rename("climate_temp_c")
    final = final.addBands(
        land_image.select("era5land_precip_mm").unmask(global_image.select("era5global_precip_mm")).rename("climate_precip_mm")
    )
    land_valid = land_image.select(0).mask().rename("climate_land_valid_pixel")
    global_fallback = land_valid.Not().And(global_image.select(0).mask()).rename("climate_global_fallback_pixel")
    return final.addBands(land_image).addBands(global_image).addBands(land_valid).addBands(global_fallback), land, global_hourly


def build_monthly_observations(grid: ee.FeatureCollection, year: int, month: int) -> ee.FeatureCollection:
    """Build sample/full-batch observations with provenance and missingness."""
    aoi = grid.geometry()
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")
    lst_raw, sr_raw = _landsat_collections(aoi, start, end)
    dw_stack, dw_same, dw_history = _dynamic_world_stack(aoi, start, end)
    climate_stack, era_land, era_global = _climate_stack(aoi, start, end)
    stack = _landsat_stack(lst_raw, sr_raw).addBands(dw_stack).addBands(climate_stack)
    reduced = stack.reduceRegions(collection=grid, reducer=ee.Reducer.mean(), crs="EPSG:32648", scale=30, tileScale=4)

    worldpop = (ee.ImageCollection("WorldPop/GP/100m/R2025A/v1/pop")
                .filter(ee.Filter.eq("country", "VNM")).filter(ee.Filter.eq("year", year)).filterBounds(aoi))
    pop_image = ee.Image(ee.Algorithms.If(
        worldpop.size().gt(0), ee.Image(worldpop.first()).select("population"), _masked(["population"])
    ))
    population = pop_image.reduceRegions(
        collection=grid,
        reducer=ee.Reducer.sum().combine(ee.Reducer.count(), sharedInputs=True),
        crs=pop_image.projection(), scale=pop_image.projection().nominalScale(), tileScale=4,
    )
    joined = ee.FeatureCollection(ee.Join.saveFirst("population_match").apply(
        primary=reduced, secondary=population,
        condition=ee.Filter.equals(leftField="cell_id", rightField="cell_id"),
    ))

    latest_hist_ms = ee.Algorithms.If(dw_history.size().gt(0), dw_history.aggregate_max("system:time_start"), None)

    def finalize(feature: ee.Feature) -> ee.Feature:
        pop = ee.Feature(feature.get("population_match"))
        same_fraction = ee.Number(feature.get("dw_valid_pixel")).subtract(ee.Number(feature.get("dw_fallback_pixel")))
        fallback_fraction = feature.get("dw_fallback_pixel")
        land_fraction = feature.get("climate_land_valid_pixel")
        population_total = pop.get("sum")
        area_km2 = ee.Number(feature.get("area_m2")).divide(1_000_000)
        return feature.set({
            "year": year, "month": month,
            "landsat_lst_scenes": lst_raw.size(), "landsat_sr_scenes": sr_raw.size(),
            "dw_same_month_scenes": dw_same.size(), "dw_historical_scenes": dw_history.size(),
            "dw_same_month_fraction": same_fraction, "dw_fallback_fraction": fallback_fraction,
            "dw_source": ee.Algorithms.If(ee.Number(same_fraction).gt(0), "SAME_MONTH_OR_MIXED", ee.Algorithms.If(ee.Number(fallback_fraction).gt(0), "HISTORICAL_90D", "MISSING")),
            "dw_historical_latest_ms": latest_hist_ms,
            "dw_missing": ee.Algorithms.IsEqual(feature.get("dw_trees_prob"), None),
            "worldpop_images": worldpop.size(), "population_total": population_total,
            "population_density_per_km2": ee.Algorithms.If(area_km2.gt(0), ee.Number(population_total).divide(area_km2), None),
            "population_valid_pixels": pop.get("count"), "population_source_year": year,
            "population_missing": ee.Algorithms.IsEqual(population_total, None),
            "era5land_images": era_land.size(), "era5global_hourly_images": era_global.size(),
            "climate_source": ee.Algorithms.If(ee.Number(land_fraction).gt(0), "ERA5_LAND_OR_MIXED", ee.Algorithms.If(ee.Number(feature.get("climate_global_fallback_pixel")).gt(0), "ERA5_GLOBAL_HOURLY", "MISSING")),
            "climate_missing": ee.Algorithms.IsEqual(feature.get("climate_temp_c"), None),
            "lst_missing": ee.Algorithms.IsEqual(feature.get("lst_median_c"), None),
            "sr_missing": ee.Algorithms.IsEqual(feature.get("ndvi"), None),
        }).setGeometry(None).select(ee.List(feature.propertyNames()).remove("population_match"))

    return joined.map(finalize)
