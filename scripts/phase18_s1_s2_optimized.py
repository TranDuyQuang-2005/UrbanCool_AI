"""Unsubmitted target-first S1/S2 graph builders for Phase 18.

The functions retain the frozen feature semantics.  They only reduce the
training graph to predeclared target-bearing cell/scene keys.  Full inference
coverage is a separate graph and must never be inferred from this cohort.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import ee

from scripts.run_phase18_controlled import clean_export_geometry, empty_band, prefixed


def target_key_scope(grid: ee.FeatureCollection, scene_id: str, eligible_cell_ids: Sequence[str]) -> ee.FeatureCollection:
    """Return only frozen eligible cells that also intersect the Landsat footprint."""
    landsat = ee.Image(scene_id)
    return grid.filter(ee.Filter.inList("cell_id", list(eligible_cell_ids))).filterBounds(landsat.geometry())


def _s1_composite(scene_id: str) -> ee.Image:
    landsat = ee.Image(scene_id)
    cutoff = ee.Date(landsat.get("system:time_start"))
    base = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(landsat.geometry())
        .filterDate(cutoff.advance(-30, "day"), cutoff)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    bands = []
    for orbit, label in [("ASCENDING", "asc"), ("DESCENDING", "desc")]:
        coll = base.filter(ee.Filter.eq("orbitProperties_pass", orbit))
        count = coll.size()

        def prep(raw):
            image = ee.Image(raw)
            vv = image.select("VV")
            vh = image.select("VH")
            stamp = ee.Image.constant(image.get("system:time_start")).toDouble().updateMask(vv.mask()).rename("latest_time_ms")
            return ee.Image.cat([vv.rename("vv_db"), vh.rename("vh_db"), vv.subtract(vh).rename("vv_minus_vh_db"), image.select("angle").rename("angle_deg"), stamp])

        prepared = coll.map(prep)
        vv = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("vv_db").median(), empty_band("vv_db")))
        vh = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("vh_db").median(), empty_band("vh_db")))
        diff = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("vv_minus_vh_db").median(), empty_band("vv_minus_vh_db")))
        angle = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("angle_deg").mean(), empty_band("angle_deg")))
        obs = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("vv_db").count(), empty_band("obs"))).rename("obs")
        latest = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("latest_time_ms").max(), empty_band("latest_time_ms")))
        age = ee.Image.constant(landsat.get("system:time_start")).subtract(latest).divide(3_600_000).rename("age_hours")
        bands.append(ee.Image.cat([vv, vh, diff, angle, obs, age]).rename([
            f"vv_{label}_db", f"vh_{label}_db", f"vv_minus_vh_{label}_db", f"angle_{label}_deg", f"obs_{label}", f"age_{label}_hours",
        ]))
    return ee.Image.cat(bands)


def _s2_composite(scene_id: str) -> ee.Image:
    landsat = ee.Image(scene_id)
    cutoff = ee.Date(landsat.get("system:time_start"))
    raw = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(landsat.geometry()).filterDate(cutoff.advance(-30, "day"), cutoff)
    count = raw.size()

    def prep(item):
        image = ee.Image(item)
        scl = image.select("SCL")
        clear = scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        green, red = image.select("B3").multiply(.0001), image.select("B4").multiply(.0001)
        nir, swir = image.select("B8").multiply(.0001), image.select("B11").multiply(.0001)
        stamp = ee.Image.constant(image.get("system:time_start")).toDouble().updateMask(clear).rename("latest_time_ms")
        return ee.Image.cat([
            nir.subtract(red).divide(nir.add(red)).rename("ndvi"),
            swir.subtract(nir).divide(swir.add(nir)).rename("ndbi"),
            nir.subtract(swir).divide(nir.add(swir)).rename("ndmi"),
            green.subtract(swir).divide(green.add(swir)).rename("mndwi"), stamp,
        ]).updateMask(clear)

    prepared = raw.map(prep)
    pieces = [ee.Image(ee.Algorithms.If(count.gt(0), prepared.select(name).median(), empty_band(name))) for name in ["ndvi", "ndbi", "ndmi", "mndwi"]]
    obs = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("ndvi").count(), empty_band("clear_obs"))).rename("clear_obs")
    latest = ee.Image(ee.Algorithms.If(count.gt(0), prepared.select("latest_time_ms").max(), empty_band("latest_time_ms")))
    age = ee.Image.constant(landsat.get("system:time_start")).subtract(latest).divide(3_600_000).rename("age_hours")
    return ee.Image.cat(pieces + [obs, age])


def target_first_feature_rows(
    source: str,
    grid: ee.FeatureCollection,
    eligible_keys: Mapping[str, Sequence[str]],
) -> ee.FeatureCollection:
    """Create long rows for target-bearing keys; no task is submitted here.

    ``eligible_keys`` must be frozen from Landsat target outputs, mapping exact
    scene ID to target-bearing cell IDs.  The acquisition cutoff remains exact.
    """
    outputs = []
    for scene_id, cell_ids in eligible_keys.items():
        scope = target_key_scope(grid, scene_id, cell_ids)
        image = _s1_composite(scene_id) if source == "S1" else _s2_composite(scene_id)
        scale = 20
        reduced = image.reduceRegions(collection=scope, reducer=ee.Reducer.mean(), crs="EPSG:32648", scale=scale, tileScale=4)
        landsat = ee.Image(scene_id)
        outputs.append(reduced.map(lambda feature: clean_export_geometry(
            feature,
            row_kind=f"SCENE_{source}_PRE_SCENE_TARGET_FIRST",
            scene_id=scene_id,
            acquisition_time_ms=landsat.get("system:time_start"),
            acquisition_window_days=30,
            post_scene_observations_allowed=False,
            scope_contract="TARGET_BEARING_TRAINING_KEYS_ONLY_NOT_INFERENCE_COVERAGE",
        )))
    return ee.FeatureCollection(outputs).flatten()

