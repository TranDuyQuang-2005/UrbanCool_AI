"""Shared Earth Engine feature graph for controlled full-city table batches."""
from __future__ import annotations

import ee


DW_BANDS = ["water", "trees", "grass", "flooded_vegetation", "crops", "shrub_and_scrub", "built", "bare", "snow_and_ice"]
INDEX_BANDS = ["lst_c", "ndvi", "ndbi", "mndwi"]
OUTPUT_COLUMNS = [
    "cell_id", "year", "month", "area_m2", "boundary_intersection_ratio", "spatial_block_id",
    "former_region", "region_assignment_method", "region_assignment_distance_m", "region_assignment_confidence",
    "lst_c", "lst_obs", "frac_lst_valid", "frac_obs_ge3", "ndvi", "ndbi", "mndwi",
    *[f"dw_{name}_prob" for name in DW_BANDS], "dw_obs", "frac_dw_valid", "population",
    "population_valid_pixels", "era5_air_temp_c", "era5_precip_mm", "landsat_scenes", "dw_scenes",
    "worldpop_images", "era5_images", "lst_missing", "dw_missing", "population_missing", "climate_missing",
]


def _masked(names: list[str]) -> ee.Image:
    return ee.Image.constant([0] * len(names)).rename(names).updateMask(ee.Image.constant(0))


def prepare_landsat(image: ee.Image) -> ee.Image:
    clear = image.select("QA_PIXEL").bitwiseAnd(63).eq(0)
    mask = clear.And(image.select("QA_RADSAT").eq(0))
    lst = image.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("lst_c")
    sr = image.select(["SR_B3", "SR_B4", "SR_B5", "SR_B6"]).multiply(0.0000275).add(-0.2)
    green, red, nir, swir1 = [sr.select(name) for name in ["SR_B3", "SR_B4", "SR_B5", "SR_B6"]]
    indices = [
        nir.subtract(red).divide(nir.add(red)).clamp(-1, 1).rename("ndvi"),
        swir1.subtract(nir).divide(swir1.add(nir)).clamp(-1, 1).rename("ndbi"),
        green.subtract(swir1).divide(green.add(swir1)).clamp(-1, 1).rename("mndwi"),
    ]
    return lst.addBands(indices).updateMask(mask).copyProperties(image, ["system:time_start"])


def build_monthly_features(grid: ee.FeatureCollection, year: int, month: int) -> ee.FeatureCollection:
    aoi = grid.geometry()
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")
    landsat_raw = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
    ).filterBounds(aoi).filterDate(start, end).filter(ee.Filter.eq("PROCESSING_LEVEL", "L2SP"))
    landsat = landsat_raw.map(prepare_landsat)
    dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(aoi).filterDate(start, end)
    worldpop = ee.ImageCollection("WorldPop/GP/100m/R2025A/v1/pop").filter(
        ee.Filter.eq("country", "VNM")
    ).filter(ee.Filter.eq("year", year)).filterBounds(aoi)
    era = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterBounds(aoi).filterDate(start, end)

    has_landsat = landsat.size().gt(0)
    lst_obs = ee.Image(ee.Algorithms.If(
        has_landsat, landsat.select("lst_c").count().unmask(0), ee.Image.constant(0)
    )).rename("lst_obs")
    stack = ee.Image(ee.Algorithms.If(has_landsat, landsat.median(), _masked(INDEX_BANDS))).select(INDEX_BANDS)
    stack = stack.addBands(lst_obs).addBands(lst_obs.gte(1).toFloat().rename("frac_lst_valid"))
    stack = stack.addBands(lst_obs.gte(3).toFloat().rename("frac_obs_ge3"))

    dw_names = [f"dw_{name}_prob" for name in DW_BANDS]
    has_dw = dw.size().gt(0)
    dw_mean = ee.Image(ee.Algorithms.If(has_dw, dw.select(DW_BANDS).mean().rename(dw_names), _masked(dw_names)))
    dw_obs = ee.Image(ee.Algorithms.If(
        has_dw, dw.select("trees").count().unmask(0), ee.Image.constant(0)
    )).rename("dw_obs")
    stack = stack.addBands(dw_mean).addBands(dw_obs).addBands(dw_obs.gte(1).toFloat().rename("frac_dw_valid"))

    climate_names = ["era5_air_temp_c", "era5_precip_mm"]
    climate = ee.Image(ee.Algorithms.If(
        era.size().gt(0),
        ee.Image(era.first()).select("temperature_2m").subtract(273.15).rename(climate_names[0]).addBands(
            ee.Image(era.first()).select("total_precipitation_sum").multiply(1000).rename(climate_names[1])
        ),
        _masked(climate_names),
    ))
    stack = stack.addBands(climate)
    reduced = stack.reduceRegions(collection=grid, reducer=ee.Reducer.mean(), crs="EPSG:32648", scale=30, tileScale=4)

    population_image = ee.Image(ee.Algorithms.If(
        worldpop.size().gt(0), ee.Image(worldpop.first()).select("population"), _masked(["population"])
    ))
    pop_projection = population_image.projection()
    population = population_image.reduceRegions(
        collection=grid, reducer=ee.Reducer.sum().combine(ee.Reducer.count(), sharedInputs=True),
        crs=pop_projection, scale=pop_projection.nominalScale(), tileScale=4,
    )
    joined = ee.FeatureCollection(ee.Join.saveFirst("population_match").apply(
        primary=reduced, secondary=population,
        condition=ee.Filter.equals(leftField="cell_id", rightField="cell_id"),
    ))

    def finalize(feature):
        pop = ee.Feature(feature.get("population_match"))
        feature = feature.set({
            "year": year, "month": month, "population": pop.get("sum"), "population_valid_pixels": pop.get("count"),
            "landsat_scenes": landsat_raw.size(), "dw_scenes": dw.size(), "worldpop_images": worldpop.size(),
            "era5_images": era.size(), "lst_missing": ee.Algorithms.IsEqual(feature.get("lst_c"), None),
            "dw_missing": ee.Algorithms.IsEqual(feature.get("dw_trees_prob"), None),
            "population_missing": ee.Algorithms.IsEqual(pop.get("sum"), None),
            "climate_missing": ee.Algorithms.IsEqual(feature.get("era5_air_temp_c"), None),
        })
        return feature.select(OUTPUT_COLUMNS)

    return joined.map(finalize)
