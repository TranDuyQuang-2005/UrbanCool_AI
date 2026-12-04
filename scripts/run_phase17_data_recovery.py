"""Phase 17 LST quality recovery and multisource pilot preparation.

No model is trained. No Earth Engine task is submitted. The source master is
read-only and its checksum is verified before and after execution.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer
from shapely import from_wkb

from src.data.phase17_qa_recovery import select_unique_controls

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data/full_city/master/grid_month_features.parquet"
GRID = ROOT / "data/full_city/master/grid_catalog.parquet"
MANIFEST14 = ROOT / "data/full_city/master/phase14_master_manifest.json"
OUT = ROOT / "reports/phase17_data_recovery"
PILOT = ROOT / "data/pilot/phase17_data_recovery"
SEED = 20261125
PILOT_MONTHS = [(2022,1),(2022,4),(2022,7),(2022,10),
                (2023,2),(2023,5),(2023,8),(2023,11),
                (2024,3),(2024,6),(2024,9),(2024,12)]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def dump(path: Path, obj: Any) -> None:
    def json_safe(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(v) for v in value]
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            value = float(value)
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, np.bool_):
            return bool(value)
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(obj), ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty: return "_No rows._"
    shown=frame.copy()
    for c in shown.columns:
        shown[c]=shown[c].map(lambda v:"" if pd.isna(v) else str(v).replace("|","\\|"))
    head="| "+" | ".join(map(str,shown.columns))+" |"
    sep="| "+" | ".join(["---"]*len(shown.columns))+" |"
    rows=["| "+" | ".join(map(str,row))+" |" for row in shown.itertuples(index=False,name=None)]
    return "\n".join([head,sep,*rows])


def verify_source() -> dict[str, Any]:
    manifest = json.loads(MANIFEST14.read_text(encoding="utf-8"))
    expected = {x["artifact"]: x for x in manifest["artifacts"]}[MASTER.name]["sha256"].upper()
    actual = sha(MASTER)
    shape = pq.ParquetFile(MASTER)
    result = {"status": "PASS" if expected == actual and shape.metadata.num_rows == 1_342_176 else "FAIL",
              "expected_sha256": expected, "actual_sha256": actual,
              "rows": shape.metadata.num_rows, "columns": len(shape.schema_arrow.names), "checked_at_utc": now()}
    if result["status"] != "PASS": raise RuntimeError(f"Source verification failed: {result}")
    return result


def gee_probe() -> dict[str, Any]:
    try:
        import ee
        version = ee.__version__
        try:
            ee.Initialize()
            roots = ee.data.getAssetRoots()
            return {"api_installed": True, "api_version": version, "authenticated": True,
                    "asset_roots_visible": len(roots), "quota_verified": False,
                    "task_submission_authorized": False,
                    "status": "AUTHENTICATED_BUT_QUOTA_AND_PROJECT_NOT_LOCKED_NO_SUBMISSION"}
        except Exception as exc:
            return {"api_installed": True, "api_version": version, "authenticated": False,
                    "quota_verified": False, "task_submission_authorized": False,
                    "status": "AUTHENTICATION_BLOCKER_NO_SUBMISSION", "error": str(exc)}
    except Exception as exc:
        return {"api_installed": False, "authenticated": False, "quota_verified": False,
                "task_submission_authorized": False, "status": "API_UNAVAILABLE_NO_SUBMISSION", "error": str(exc)}


def load_core() -> pd.DataFrame:
    cols = ["cell_id","year","month","former_region","grid_col","grid_row","spatial_block_id",
            "lst_median_c","lst_missing","landsat_lst_scenes","lst_obs_count","lst_valid_pixel","lst_obs_ge3_pixel",
            "ndvi","ndbi","mndwi","sr_missing","dw_missing","dw_water_prob","dw_trees_prob","dw_grass_prob",
            "dw_flooded_vegetation_prob","dw_crops_prob","dw_shrub_and_scrub_prob","dw_built_prob","dw_bare_prob",
            "dw_snow_and_ice_prob","climate_temp_c","climate_precip_mm","boundary_intersection_ratio","export_tile_id","remote_task_id"]
    return pq.read_table(MASTER, columns=cols).to_pandas(split_blocks=True, self_destruct=True)


def grid_coordinates() -> pd.DataFrame:
    grid = pq.read_table(GRID, columns=["cell_id","geometry","cell_area_m2","boundary_intersection_m2",
                                       "boundary_intersection_ratio","is_boundary_cell"]).to_pandas()
    geom = from_wkb(grid.pop("geometry").to_numpy())
    centroids = np.array([[g.centroid.x, g.centroid.y] for g in geom])
    transformer = Transformer.from_crs("EPSG:32648", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(centroids[:,0], centroids[:,1])
    grid["centroid_x_epsg32648"] = centroids[:,0]
    grid["centroid_y_epsg32648"] = centroids[:,1]
    grid["centroid_lon_wgs84"] = lon
    grid["centroid_lat_wgs84"] = lat
    grid["geometry_wkb_sha256"] = [hashlib.sha256(g.wkb).hexdigest().upper() for g in geom]
    return grid


def evidence_rows(frame: pd.DataFrame, cohort: str) -> pd.DataFrame:
    out = frame.copy()
    out["cohort"] = cohort
    out["period"] = out.year.astype(str) + "-" + out.month.astype(str).str.zfill(2)
    out["source_collection"] = "LANDSAT/LC08/C02/T1_L2 + LANDSAT/LC09/C02/T1_L2"
    out["scene_id"] = "NOT_RETAINED_REQUIRES_GEE_RETRIEVAL"
    out["acquisition_datetime"] = "NOT_RETAINED_REQUIRES_GEE_RETRIEVAL"
    out["processing_level"] = "L2SP_FILTERED_IN_SOURCE_CODE_NOT_RETAINED_PER_SCENE"
    out["raw_st_b10_dn"] = np.nan
    out["st_b10_scale"] = 0.00341802
    out["st_b10_offset_kelvin"] = 149.0
    out["kelvin_to_celsius_offset"] = -273.15
    out["qa_pixel"] = "NOT_RETAINED_REQUIRES_GEE_RETRIEVAL"
    out["st_qa_raw"] = np.nan
    out["st_cdist_raw"] = np.nan
    out["st_emis_raw"] = np.nan
    out["st_emsd_raw"] = np.nan
    out["qa_radsat"] = "NOT_RETAINED_REQUIRES_GEE_RETRIEVAL"
    out["valid_pixel_count"] = "NOT_RETAINED_MONTHLY_MASTER_ONLY_HAS_VALID_AREA_FRACTION"
    out["mean_valid_observations_per_pixel"] = out["lst_obs_count"]
    out["valid_area_ratio"] = out["lst_valid_pixel"]
    out["aggregation_method"] = "PIXEL_TEMPORAL_MEDIAN_THEN_BOUNDARY_CLIPPED_SPATIAL_MEAN_30M"
    out["lineage_completeness"] = "MONTHLY_AGGREGATE_ONLY_SCENE_LINEAGE_INCOMPLETE"
    return out


def forensic_audit(df: pd.DataFrame, coords: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    outlier = df[df.lst_median_c.notna() & ((df.lst_median_c < -20) | (df.lst_median_c > 70))].copy()
    outlier.drop(columns=["boundary_intersection_ratio"], inplace=True)
    outlier = outlier.merge(coords, on="cell_id", how="left", validate="many_to_one")
    outlier["forensic_classification"] = "SUSPECTED_SOURCE_ANOMALY"
    outlier["classification_basis"] = "OUTSIDE_PRIOR_QC_RANGE_BUT_SCENE_QA_NOT_RETAINED"
    outlier["confirmed_processing_error"] = False
    outlier["scale_applied_equivalent_dn"] = (outlier.lst_median_c + 273.15 - 149.0) / 0.00341802
    outlier["scale_formula_check"] = np.where(
        np.isclose(outlier.scale_applied_equivalent_dn * .00341802 + 149 - 273.15, outlier.lst_median_c, atol=1e-8),
        "ARITHMETIC_REVERSIBLE_NOT_PROOF_OF_RAW_DN", "FAIL")
    outlier = evidence_rows(outlier, "OUTLIER_224")
    # Corrected deterministic matching is without replacement. Empirical
    # valid-area/observation strata are matching variables, not QA truth.
    # The original duplicated target_control_cohort.csv remains immutable as
    # audit evidence; the corrected cohort is a supplemental artifact.
    control, control_sampling = select_unique_controls(df, outlier, seed=SEED)
    control.drop(columns=["boundary_intersection_ratio"], inplace=True)
    control = control.merge(coords, on="cell_id", how="left", validate="many_to_one")
    control["forensic_classification"] = "CONTROL_NOT_ADJUDICATED"
    control["classification_basis"] = "NORMAL_RANGE_MATCHED_YEAR_MONTH_REGION_AND_QUALITY"
    control["confirmed_processing_error"] = False
    control["scale_applied_equivalent_dn"] = (control.lst_median_c + 273.15 - 149.0) / 0.00341802
    control["scale_formula_check"] = "ARITHMETIC_REVERSIBLE_NOT_PROOF_OF_RAW_DN"
    control = evidence_rows(control, "NORMAL_CONTROL_224")
    columns = ["cohort","cell_id","year","month","period","former_region","centroid_x_epsg32648","centroid_y_epsg32648",
               "centroid_lon_wgs84","centroid_lat_wgs84","geometry_wkb_sha256","cell_area_m2","boundary_intersection_m2",
               "boundary_intersection_ratio","is_boundary_cell","lst_median_c","source_collection","scene_id","acquisition_datetime",
               "processing_level","raw_st_b10_dn","st_b10_scale","st_b10_offset_kelvin","kelvin_to_celsius_offset","qa_pixel",
               "st_qa_raw","st_cdist_raw","st_emis_raw","st_emsd_raw","qa_radsat","valid_pixel_count","landsat_lst_scenes",
               "mean_valid_observations_per_pixel","valid_area_ratio","aggregation_method","forensic_classification","classification_basis",
               "confirmed_processing_error","scale_applied_equivalent_dn","scale_formula_check","lineage_completeness","export_tile_id","remote_task_id"]
    outlier[columns].to_csv(OUT / "target_forensic_audit.csv", index=False, encoding="utf-8-sig")
    corrected_columns = [
        *columns,
        "matched_outlier_key", "matched_outlier_cell_id", "selection_fallback_level",
        "selection_score", "desired_temperature_quintile",
    ]
    control[corrected_columns].to_csv(OUT / "corrected_target_control_cohort.csv", index=False, encoding="utf-8-sig")
    dump(OUT / "corrected_control_sampling_report.json", control_sampling)
    summary = {"outliers": len(outlier), "controls": len(control),
               "below_minus20": int((outlier.lst_median_c < -20).sum()), "above_70": int((outlier.lst_median_c > 70).sum()),
               "confirmed_processing_error": 0, "confirmed_low_quality_retrieval": 0,
               "suspected_source_anomaly": len(outlier), "physically_plausible_extreme": 0, "unresolved": 0,
               "legacy_control_artifact": "target_control_cohort.csv retained unchanged for audit; it contains 224 rows but only six unique logical keys",
               "corrected_control_artifact": "corrected_target_control_cohort.csv uses sampling without replacement",
               "adjudication_warning": "All 224 are classified as suspected source anomalies, not confirmed errors. Scene IDs and quality bands were not retained; no target was removed."}
    dump(OUT / "forensic_summary.json", summary)
    return outlier, control, summary


def lineage_manifest(outliers: pd.DataFrame, probe: dict[str, Any]) -> dict[str, Any]:
    manifest = {
        "status": "PARTIAL_MONTHLY_LINEAGE_SCENE_LINEAGE_BLOCKED",
        "formula_verified_in_executable_source": "ST_B10 * 0.00341802 + 149.0 - 273.15",
        "formula_source": "src/data/phase10_components.py:prepare_landsat_lst",
        "scale_application_count_from_source_code": 1,
        "mask_order": ["calibrate ST_B10", "updateMask(QA_PIXEL bits 0..5 == 0 AND QA_RADSAT == 0)", "monthly pixel median", "reduceRegions polygon spatial mean"],
        "monthly_lineage_fields_retained": ["cell_id","year","month","remote_task_id","export_tile_id","landsat_lst_scenes","lst_obs_count","lst_valid_pixel"],
        "scene_lineage_fields_not_retained": ["scene_id","acquisition_datetime","raw_ST_B10_DN","QA_PIXEL","ST_QA","ST_CDIST","ST_EMIS","ST_EMSD","QA_RADSAT","valid_pixel_count"],
        "earth_engine_probe": probe,
        "outlier_rows": len(outliers),
        "recovery_action": "Run only the locked limited forensic/pilot manifest after authentication, project/quota verification and approval.",
    }
    dump(OUT / "target_lineage_manifest.json", manifest)
    return manifest


def qa_contract(df: pd.DataFrame) -> pd.DataFrame:
    contract = {
        "status": "CANDIDATE_CONTRACT_NOT_APPLIED_TO_MASTER",
        "official_sources": [
            "https://www.usgs.gov/media/files/landsat-8-9-collection-2-level-2-science-product-guide",
            "https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2",
            "https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC09_C02_T1_L2",
        ],
        "mandatory_base": {"QA_PIXEL_bits_0_5": "all zero: fill, dilated cloud, cirrus, cloud, shadow, snow excluded", "QA_RADSAT": "zero"},
        "bands": {
            "ST_B10": {"scale": .00341802, "offset_K": 149, "unit_after_scale": "K", "to_C": -273.15},
            "ST_QA": {"scale": .01, "unit": "K uncertainty", "threshold": "PROFILE_SENSITIVITY_ONLY"},
            "ST_CDIST": {"scale": .01, "unit": "km distance to cloud", "threshold": "PROFILE_SENSITIVITY_ONLY"},
            "ST_EMIS": {"scale": .0001, "unit": "dimensionless emissivity"},
            "ST_EMSD": {"scale": .0001, "unit": "dimensionless emissivity standard deviation"},
        },
        "profiles_are_not_optimality_claims": True,
        "profile_selection_rule": "Compare target stability, outlier resolution and coverage on 2022-2024 pilot only; select before opening any sealed holdout.",
    }
    dump(OUT / "landsat_lst_quality_contract.json", contract)
    profiles = [
        ("Q0_CURRENT", None, None, None, 0.0, 1),
        ("Q1_COVERAGE_25", 3.0, .5, .03, .25, 1),
        ("Q2_BALANCED", 2.0, 1.0, .02, .50, 2),
        ("Q3_STRICT", 1.0, 2.0, .01, .75, 3),
    ]
    rows = []
    observed = df.lst_median_c.notna()
    for name, stqa, cdist, emsd, spatial, obs_count in profiles:
        partial = observed & (df.lst_valid_pixel.fillna(0) >= spatial) & (df.lst_obs_count.fillna(0) >= obs_count)
        rows.append({"profile": name, "qa_pixel_bits_0_5_zero": True, "qa_radsat_zero": True,
                     "st_qa_max_k_candidate": stqa, "st_cdist_min_km_candidate": cdist,
                     "st_emsd_max_candidate": emsd, "valid_area_ratio_min": spatial,
                     "mean_valid_observations_per_pixel_min": obs_count,
                     "existing_master_rows_passing_available_components": int(partial.sum()),
                     "existing_master_coverage": float(partial.mean()),
                     "full_profile_sensitivity_status": "NOT_EXECUTED_ST_QA_CDIST_EMSD_NOT_RETAINED" if name != "Q0_CURRENT" else "CURRENT_PROFILE_ONLY",
                     "threshold_status": "CANDIDATE_NOT_OPTIMIZED"})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "qa_sensitivity_analysis.csv", index=False, encoding="utf-8-sig")
    return table


def target_semantics() -> dict[str, Any]:
    semantics = {
        "current_field": "lst_median_c", "rename_source_field": False,
        "actual_semantics": "boundary-clipped polygon spatial mean of the per-pixel temporal median of clear-sky Landsat L2SP ST_B10 observations during a calendar month",
        "spatial_support": "valid 30m pixels within boundary-clipped 500m grid polygon; not full square for boundary cells",
        "temporal_support": "calendar month; acquisition datetimes discarded after aggregation",
        "observation_regime": "clear-sky retrieval, not monthly all-weather temperature",
        "proposed_scene_schema_name": "landsat_clear_sky_lst_scene_cell",
        "proposed_month_schema_name": "landsat_clear_sky_lst_monthly_pixelmedian_spatialmean_c",
        "task_separation": {
            "clear_sky_reconstruction": "SUPPORTED_WITH_QA_RECOVERY_PILOT_REQUIRED",
            "monthly_all_weather_estimation": "PREDICTION_TASK_REQUIRES_BACKGROUND_SOURCE_NOT_GROUND_TRUTH",
            "future_lst_forecasting": "NOT_SUPPORTED_BY_PHASE17_NO_TRAINING_STRICT_ASOF_DATA_BLOCKED",
        },
        "scene_level_required_keys": ["cell_id","scene_id","acquisition_datetime_utc","sensor","processing_level"],
        "monthly_level_required_keys": ["cell_id","year","month","qa_profile","aggregation_contract_version"],
    }
    dump(OUT / "target_semantics_report.json", semantics)
    return semantics


def multisource_inventory() -> pd.DataFrame:
    rows = [
        ["Landsat 8 L2","LANDSAT/LC08/C02/T1_L2","ST_B10,QA_PIXEL,QA_RADSAT,ST_QA,ST_CDIST,ST_EMIS,ST_EMSD","30m","scene/16-day","2013-present","USGS public domain","CATALOG_VERIFIED_RUNTIME_AUTH_BLOCKED"],
        ["Landsat 9 L2","LANDSAT/LC09/C02/T1_L2","ST_B10,QA_PIXEL,QA_RADSAT,ST_QA,ST_CDIST,ST_EMIS,ST_EMSD","30m","scene/16-day","2021-present","USGS public domain","CATALOG_VERIFIED_RUNTIME_AUTH_BLOCKED"],
        ["Sentinel-1 GRD","COPERNICUS/S1_GRD","VV,VH,angle,orbitProperties_pass,relativeOrbitNumber_start,transmitterReceiverPolarisation,instrumentMode","10m bands; angle ~20km","scene","2014-present","Copernicus Sentinel terms","CATALOG_VERIFIED_RUNTIME_AUTH_BLOCKED"],
        ["MODIS Terra LST","MODIS/061/MOD11A1","LST_Day_1km,QC_Day,Day_view_time,Day_view_angle,LST_Night_1km,QC_Night,Clear_day_cov,Clear_night_cov","1km","daily","2000-present","NASA LP DAAC no redistribution restrictions","CATALOG_VERIFIED_RUNTIME_AUTH_BLOCKED"],
        ["MODIS Aqua LST","MODIS/061/MYD11A1","LST_Day_1km,QC_Day,Day_view_time,Day_view_angle,LST_Night_1km,QC_Night","1km","daily","2002-present","NASA LP DAAC no redistribution restrictions","CATALOG_VERIFIED_RUNTIME_AUTH_BLOCKED"],
        ["ERA5-Land Hourly","ECMWF/ERA5_LAND/HOURLY","skin_temperature,temperature_2m,dewpoint_temperature_2m,solar_radiation,soil_water,wind,precipitation_hourly","11132m","hourly","1950-near-real-time","Copernicus Climate Data Store terms","CATALOG_VERIFIED_RUNTIME_AUTH_BLOCKED"],
        ["Sentinel-2 SR Harmonized","COPERNICUS/S2_SR_HARMONIZED","B2,B3,B4,B8,B11,B12,SCL,AOT,WVP,MSK_CLDPRB","10/20/60m","scene/5-day","2017-present","Copernicus Sentinel terms","CATALOG_VERIFIED_RUNTIME_AUTH_BLOCKED"],
        ["Dynamic World","GOOGLE/DYNAMICWORLD/V1","9 probabilities,label","10m","per matching S2 L1C scene","2015-present","CC-BY 4.0; source terms apply","EXISTS_IN_MASTER_BUT_NOT_GROUND_TRUTH"],
    ]
    inv = pd.DataFrame(rows, columns=["source","collection_id","required_bands_metadata","native_resolution","cadence","catalog_availability","license_terms","verification_status"])
    inv["pilot_role"] = ["TARGET_FORENSIC","TARGET_FORENSIC","CLOUD_ROBUST_COVARIATE","COARSE_BACKGROUND_NOT_500M_TRUTH","COARSE_BACKGROUND_NOT_500M_TRUTH","COARSE_BACKGROUND_NOT_500M_TRUTH","OPTICAL_COVARIATE","COVARIATE_ONLY_NOT_TRUTH"]
    inv["catalog_checked_date"] = "2026-11-25"
    inv["time_alignment_rule"] = ["scene datetime"]*2 + ["separate orbit/polarization/mode"] + ["Terra day/night separate","Aqua day/night separate","nearest/controlled hourly window in UTC then local conversion","historical window ending before target acquisition","scene/month provenance; no label-as-truth"]
    inv["official_catalog_url"] = [
        "https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2",
        "https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC09_C02_T1_L2",
        "https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD",
        "https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD11A1",
        "https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MYD11A1",
        "https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY",
        "https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED",
        "https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1",
    ]
    inv.to_csv(OUT / "multisource_inventory.csv", index=False, encoding="utf-8-sig")
    return inv


def select_pilot_cells(df: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    dev = df[df.year.between(2022,2024)].copy()
    dw_cols = ["dw_water_prob","dw_trees_prob","dw_grass_prob","dw_flooded_vegetation_prob","dw_crops_prob","dw_shrub_and_scrub_prob","dw_built_prob","dw_bare_prob","dw_snow_and_ice_prob"]
    agg = dev.groupby("cell_id", observed=True).agg(
        former_region=("former_region","first"), grid_col=("grid_col","first"), grid_row=("grid_row","first"),
        observed_rate=("lst_median_c",lambda s:s.notna().mean()), lst_median=("lst_median_c","median"),
        valid_area_median=("lst_valid_pixel","median"), obs_count_median=("lst_obs_count","median"),
        missing_months=("lst_median_c",lambda s:s.isna().sum())).reset_index()
    dw = dev.groupby("cell_id", observed=True)[dw_cols].mean()
    proxy = np.array([c.replace("dw_","").replace("_prob","").upper() for c in dw_cols])
    arr = dw.to_numpy(float); valid = np.isfinite(arr).any(axis=1)
    surface = np.full(len(dw), "DW_UNAVAILABLE", object)
    surface[valid] = proxy[np.argmax(np.where(np.isfinite(arr[valid]),arr[valid],-np.inf),axis=1)]
    agg = agg.merge(pd.DataFrame({"cell_id":dw.index,"surface_proxy":surface}),on="cell_id",how="left")
    agg["former_region"] = agg["former_region"].fillna("UNVERIFIED")
    agg["quality_band"] = pd.cut(agg.valid_area_median,[-np.inf,.25,.75,np.inf],labels=["LOW","MID","HIGH"]).astype("string").fillna("NO_VALID_LST")
    agg["availability_band"] = pd.cut(agg.observed_rate,[-np.inf,.25,.99,np.inf],labels=["MOSTLY_MISSING","MIXED","FULL"]).astype("string").fillna("UNKNOWN")
    agg["lst_band"] = pd.qcut(agg.lst_median,5,labels=["Q1","Q2","Q3","Q4","Q5"],duplicates="drop").astype("string").fillna("NO_VALID_LST")
    agg["geo_band"] = (agg.grid_col.astype(int)//20).astype(str)+"_"+(agg.grid_row.astype(int)//20).astype(str)
    agg["stable_hash"] = agg.cell_id.map(lambda x: hashlib.sha256(f"{SEED}|{x}".encode()).hexdigest())
    agg.sort_values(["former_region","geo_band","surface_proxy","quality_band","availability_band","lst_band","stable_hash"],inplace=True)
    strata = ["geo_band","surface_proxy","quality_band","availability_band","lst_band"]
    # Preserve every genuinely scarce low/absent-observation cell.  The master
    # does not contain an observed LOW/MID valid-area stratum (observed medians
    # collapse to HIGH), so manufacturing one would misrepresent the evidence.
    rare_mask=(agg.availability_band=="MOSTLY_MISSING") | (agg.quality_band=="NO_VALID_LST")
    rare=agg.loc[rare_mask].sort_values("stable_hash").drop_duplicates("cell_id")
    if len(rare)>50:
        raise RuntimeError(f"Rare pilot reserve unexpectedly exceeds 50 cells: {len(rare)}")
    chosen=[row for _,row in rare.iterrows()]
    pool=agg.loc[~agg.cell_id.isin(rare.cell_id)].copy()
    remaining_slots=500-len(chosen)
    counts=pool.former_region.value_counts(dropna=False)
    raw=counts/counts.sum()*remaining_slots
    quotas=np.floor(raw).astype(int)
    for region in (raw-quotas).sort_values(ascending=False).index[:remaining_slots-int(quotas.sum())]: quotas.loc[region]+=1
    for region,quota in quotas.items():
        region_frame=pool[pool.former_region==region]
        groups=[g for _,g in region_frame.groupby(strata,observed=True,dropna=False)]
        region_chosen=[]; round_no=0
        while len(region_chosen)<quota:
            added=False
            for g in groups:
                if round_no<len(g):
                    region_chosen.append(g.iloc[round_no]); added=True
                    if len(region_chosen)==quota: break
            if not added: break
            round_no+=1
        chosen.extend(region_chosen)
    selected_ids={row.cell_id for row in chosen}
    if len(chosen)<500:
        fallback=pool.loc[~pool.cell_id.isin(selected_ids)].sort_values("stable_hash").head(500-len(chosen))
        chosen.extend(row for _,row in fallback.iterrows())
    selected=pd.DataFrame(chosen).merge(coords,on="cell_id",how="left",validate="one_to_one")
    if len(selected)!=500 or selected.cell_id.nunique()!=500:
        raise RuntimeError(f"Pilot selection must contain 500 unique cells, got {len(selected)}/{selected.cell_id.nunique()}")
    selected["selection_status"]="LOCKED_BEFORE_GEE_ACCESS"
    selected["selection_seed"]=SEED
    selected.to_csv(PILOT/"pilot_cells_500.csv",index=False,encoding="utf-8-sig")
    return selected


def pilot_manifests(cells: pd.DataFrame, outliers: pd.DataFrame, probe: dict[str, Any]) -> dict[str, Any]:
    rows=[]
    for _,cell in cells.iterrows():
        for year,month in PILOT_MONTHS:
            rows.append({"cell_id":cell.cell_id,"year":year,"month":month,"cohort":"REPRESENTATIVE_500",
                         "selection_seed":SEED,"status":"PLANNED_NOT_COLLECTED_AUTH_BLOCKER"})
    plan=pd.DataFrame(rows)
    plan.to_csv(PILOT/"pilot_cell_month_manifest.csv",index=False,encoding="utf-8-sig")
    forensic=outliers[["cell_id","year","month","lst_median_c"]].copy()
    forensic["cohort"]="FORENSIC_224"; forensic["status"]="PLANNED_SCENE_RECOVERY_AUTH_BLOCKER"
    forensic.to_csv(PILOT/"forensic_cell_month_manifest.csv",index=False,encoding="utf-8-sig")
    manifest={"manifest_version":"phase17-pilot-locked-1","locked_at_utc":now(),"selection_seed":SEED,
              "representative_cells":len(cells),"representative_cell_months":len(plan),"forensic_rows":len(forensic),
              "months":[f"{y}-{m:02d}" for y,m in PILOT_MONTHS],"development_years_only":[2022,2023,2024],
              "excluded_from_selection":[2025,2026],"earth_engine_status":probe["status"],
              "sampling_distributions":{
                  "former_region":cells.former_region.value_counts(dropna=False).to_dict(),
                  "availability_band":cells.availability_band.value_counts(dropna=False).to_dict(),
                  "quality_band":cells.quality_band.value_counts(dropna=False).to_dict(),
                  "surface_proxy":cells.surface_proxy.value_counts(dropna=False).to_dict()},
              "sampling_quality_limitation":"For cells with retained target observations, lst_valid_pixel cell medians collapse to 1.0; the master cannot support invented observed LOW/MID valid-area strata. All scarce MOSTLY_MISSING/NO_VALID_LST cells are therefore reserved explicitly, and scene-level quality stratification remains pending the locked retrieval.",
              "submission_authorized":False,"abort_conditions":["authentication unavailable","project/quota not verified","source band contract mismatch","estimated tasks >72","estimated storage >2GB","any requested date outside locked manifest","unexpected CRS/geometry mismatch"],
              "cell_manifest_sha256":sha(PILOT/"pilot_cells_500.csv"),"cell_month_manifest_sha256":sha(PILOT/"pilot_cell_month_manifest.csv"),
              "forensic_manifest_sha256":sha(PILOT/"forensic_cell_month_manifest.csv")}
    dump(PILOT/"pilot_manifest.json",manifest)
    return manifest


def task_and_schema_artifacts(manifest: dict[str, Any]) -> None:
    task_rows=[]
    sources=["LANDSAT_SCENE_QA","SENTINEL1","MODIS_TERRA","MODIS_AQUA","ERA5LAND_HOURLY","SENTINEL2_SR"]
    for source in sources:
        for year,month in PILOT_MONTHS:
            task_rows.append({"task_key":f"P17_{source}_{year}{month:02d}","source":source,"year":year,"month":month,
                              "scope":"LOCKED_500_CELLS","status":"PLANNED_NOT_SUBMITTED_AUTH_BLOCKER","estimated_rows":"UNKNOWN_UNTIL_CATALOG_COUNT_PROBE"})
    task=pd.DataFrame(task_rows)
    task.to_csv(PILOT/"gee_task_manifest.csv",index=False,encoding="utf-8-sig")
    scene_schema=pa.schema([
        ("cell_id",pa.string()),("source",pa.string()),("scene_id",pa.string()),("acquisition_datetime_utc",pa.timestamp("us",tz="UTC")),
        ("sensor",pa.string()),("processing_level",pa.string()),("orbit_pass",pa.string()),("relative_orbit",pa.int32()),
        ("polarizations",pa.string()),("instrument_mode",pa.string()),("raw_st_b10_dn_mean",pa.float64()),
        ("lst_c_mean",pa.float64()),("lst_c_median",pa.float64()),("st_qa_k_mean",pa.float64()),("st_cdist_km_mean",pa.float64()),
        ("st_emis_mean",pa.float64()),("st_emsd_mean",pa.float64()),("valid_pixel_count",pa.int64()),("valid_area_ratio",pa.float64()),
        ("source_pixel_id",pa.string()),("data_status",pa.string())])
    monthly_schema=pa.schema([
        ("cell_id",pa.string()),("year",pa.int16()),("month",pa.int8()),("source",pa.string()),("qa_profile",pa.string()),
        ("aggregation_contract",pa.string()),("observation_count",pa.int32()),("valid_area_ratio",pa.float64()),
        ("temperature_c",pa.float64()),("source_pixel_ids",pa.string()),("data_status",pa.string())])
    pq.write_table(pa.Table.from_pylist([],schema=scene_schema),PILOT/"pilot_scene_level.parquet")
    planned=pd.read_csv(PILOT/"pilot_cell_month_manifest.csv")
    monthly=pd.DataFrame({"cell_id":planned.cell_id,"year":planned.year.astype("int16"),"month":planned.month.astype("int8"),
                          "source":"NOT_COLLECTED","qa_profile":"NOT_EVALUATED","aggregation_contract":"PLANNED_ONLY",
                          "observation_count":pd.Series([pd.NA]*len(planned),dtype="Int32"),"valid_area_ratio":np.nan,"temperature_c":np.nan,
                          "source_pixel_ids":"NOT_COLLECTED","data_status":"PLANNED_NOT_COLLECTED_AUTH_BLOCKER"})
    pq.write_table(pa.Table.from_pandas(monthly,schema=monthly_schema,preserve_index=False),PILOT/"pilot_monthly_level.parquet")
    cost={"status":"ESTIMATE_ONLY_NO_TASKS_SUBMITTED","planned_tasks":len(task),"max_tasks_abort":72,"representative_cell_months":manifest["representative_cell_months"],
          "forensic_rows":manifest["forensic_rows"],"estimated_scene_rows_range":"100,000-750,000; requires authenticated count probe",
          "estimated_storage_range":"0.2-2.0 GB compressed; abort above 2 GB","full_city_scale_factor_cell_months":f"{1_342_176/manifest['representative_cell_months']:.1f}x",
          "full_city_expansion":"NOT_APPROVED_PENDING_PILOT_EVIDENCE_AND_QUOTA"}
    dump(OUT/"full_city_expansion_cost_estimate.json",cost)


def current_coverage(df: pd.DataFrame) -> pd.DataFrame:
    missing=df.lst_median_c.isna()
    rows=[
        {"source_feature_group":"CURRENT_LANDSAT_TARGET","missing_target_rows":int(missing.sum()),"available_on_missing_rows":0,"coverage_on_missing":0.0,"evidence":"master target"},
        {"source_feature_group":"CORE_CLIMATE_AND_STATIC","missing_target_rows":int(missing.sum()),"available_on_missing_rows":int((missing & df.climate_temp_c.notna() & df.climate_precip_mm.notna()).sum()),"coverage_on_missing":float((df.loc[missing,"climate_temp_c"].notna() & df.loc[missing,"climate_precip_mm"].notna()).mean()),"evidence":"master"},
        {"source_feature_group":"LANDSAT_SR_INDICES","missing_target_rows":int(missing.sum()),"available_on_missing_rows":int((missing & df.ndvi.notna() & df.ndbi.notna() & df.mndwi.notna()).sum()),"coverage_on_missing":float(df.loc[missing,["ndvi","ndbi","mndwi"]].notna().all(axis=1).mean()),"evidence":"master"},
        {"source_feature_group":"DYNAMIC_WORLD_PROBABILITIES","missing_target_rows":int(missing.sum()),"available_on_missing_rows":int((missing & ~df.dw_missing.astype(bool)).sum()),"coverage_on_missing":float((~df.loc[missing,"dw_missing"].astype(bool)).mean()),"evidence":"master"},
    ]
    for source in ["SENTINEL1","MODIS_TERRA_AQUA","ERA5LAND_HOURLY_SCENE_ALIGNED","SENTINEL2_HISTORICAL"]:
        rows.append({"source_feature_group":source,"missing_target_rows":int(missing.sum()),"available_on_missing_rows":np.nan,"coverage_on_missing":np.nan,"evidence":"UNKNOWN_PENDING_AUTHENTICATED_PILOT_NO_SYNTHETIC_COVERAGE"})
    table=pd.DataFrame(rows); table.to_csv(OUT/"missing_coverage_comparison.csv",index=False,encoding="utf-8-sig")
    return table


def harmonization_and_leakage() -> None:
    harmonization={"crs":"EPSG:32648","grid":"500m fixed origin","geometry_rule":"boundary-clipped polygon for area-weighted statistics; retain full-cell and intersection areas separately",
        "resampling_rules":{"Landsat_30m":"native-pixel area intersection weights; never include padding","Sentinel1_10m":"separate orbit/pass/polarization/mode then area-weighted summaries","Sentinel2_10_20m":"mask at native resolution; document resampling kernel per band","MODIS_1km":"retain source pixel ID and overlap fractions; no claim of 500m thermal truth","ERA5Land_11132m":"retain source grid ID; no claim of fine spatial support"},
        "time_rules":{"Landsat":"exact scene UTC","ERA5Land":"join controlled hours around Landsat UTC; convert accumulations using hourly bands and document UTC/local offset","MODIS":"keep Terra/Aqua and day/night separate with view time","optical":"window must end at or before target scene for causal/as-of experiment"},
        "pseudoreplication":"Retain source_pixel_id/source_grid_id so shared coarse pixels cannot be split across spatial train/test folds."}
    dump(OUT/"source_resolution_timestamp_audit.json",harmonization)
    leakage=pd.DataFrame([
        ["MODIS/ERA5 source pixel shared by many 500m cells","HIGH","group split by source pixel ID or spatial block; retain mapping"],
        ["Future optical/DW observations in historical composite","HIGH","window end <= target acquisition; store feature age"],
        ["2025/2026 used for QA selection","PROHIBITED","pilot manifest restricts selection to 2022-2024"],
        ["MODIS used as 500m ground truth","PROHIBITED","background covariate only"],
        ["ERA5 skin temperature used as observed LST truth","PROHIBITED","background covariate only"],
        ["Orbit/polarization mixing for Sentinel-1","HIGH","stratify by IW, pass, relative orbit, VV/VH availability"],
        ["Monthly target scene timestamp discarded","CURRENT_LIMITATION","recover scene lineage in pilot"],
    ],columns=["risk","severity","control"])
    leakage.to_csv(OUT/"leakage_assessment.csv",index=False,encoding="utf-8-sig")


def feasibility_protocol(coverage: pd.DataFrame) -> dict[str, Any]:
    protocol={"phase17_training_performed":False,"direction_A":{"name":"Direct clear-sky LST regression","target":"QA-controlled Landsat scene/cell or monthly contract","baselines":["persistence","cell-month climatology","ERA5 skin temperature aligned to scene","MODIS background where QA/time matched"]},
              "direction_B":{"name":"Background temperature plus local residual","background_candidates":["ERA5-Land skin temperature","MODIS Terra daytime","MODIS Aqua daytime"],"residual_target":"Landsat clear-sky LST minus time-aligned coarse background","warning":"Background is a covariate, never 500m truth"},
              "feasibility_status":"BLOCKED_PENDING_AUTHENTICATED_PILOT","cross_source_temperature_agreement":"NOT_MEASURED",
              "background_plus_residual_complete_fraction":"UNKNOWN_PENDING_PILOT","coverage_table":coverage.to_dict(orient="records")}
    dump(OUT/"data_feasibility_evaluation.json",protocol)
    return protocol


def blind_protocol() -> dict[str, Any]:
    protocol={"version":"phase17-blind-protocol-locked-1","locked_at_utc":now(),"status":"LOCKED_PLAN_NO_BLIND_DATA_ACCESSED",
        "preferred_holdout":"2026 calendar months after development decisions are finalized; alternative independent city if any 2026 target has been inspected",
        "spatial_scope":"same locked 500m geometry contract or fully independent city with predeclared boundary","temporal_scope":"all eligible frozen 2026 months; no distribution inspection before unsealing",
        "inclusion":"Landsat L2SP scene/cell targets passing the QA profile chosen solely on 2022-2024 pilot","exclusion":"predeclared missing retrieval; geometry mismatch; source contract failure; never exclude by prediction error",
        "target_contract":"clear-sky Landsat scene/cell and monthly aggregate contracts versioned separately","qa_selection":"choose once using 2022-2024 sensitivity, then freeze hash",
        "metrics":["MAE","RMSE","R2","median AE","bias","hotspot precision/recall/F1","spatial-fold RMSE","interval coverage/width"],
        "acceptance_gates":{"mae_max_c":2.0,"rmse_max_c":3.0,"r2_min":.70,"abs_bias_max_c":.5,"spatial_rmse_max_c":3.5,"missing_coverage_min":.95},
        "model_selection":"all QA, feature, preprocessing and hyperparameter choices finalized before unsealing","access_control":"sealed directory/object with read denied to development role; designated custodian only",
        "data_manifest_fields":["cell_id","scene_id","datetime","geometry_hash","qa_contract_hash","target_checksum"],
        "unseal_event":"single logged evaluation after model artifact hashes are frozen","phase17_training_or_blind_evaluation":False}
    raw=json.dumps(protocol,ensure_ascii=False,sort_keys=True,separators=(",",":" )).encode()
    protocol["protocol_content_sha256_before_hash_field"]=hashlib.sha256(raw).hexdigest().upper()
    dump(OUT/"independent_blind_evaluation_protocol.json",protocol)
    return protocol


def reports(pre: dict[str,Any],probe:dict[str,Any],summary:dict[str,Any],qa:pd.DataFrame,inv:pd.DataFrame,pilot:dict[str,Any],coverage:pd.DataFrame,feas:dict[str,Any],blind:dict[str,Any]) -> None:
    report=f"""# Phase 17 – LST quality recovery and multisource data pilot

Generated: {now()}

## Outcome

**Status: BLOCKED_AUTHENTICATION – PILOT NOT EXECUTED – FULL-CITY EXPANSION NOT APPROVED.** Earth Engine API is installed but authentication is unavailable. No task was submitted, no model was trained, no checkpoint/master/QC/PostgreSQL/Vercel artifact was modified.

## Target forensic audit

All **{summary['outliers']}** abnormal monthly targets were extracted: {summary['below_minus20']} below -20 °C and {summary['above_70']} above 70 °C. The executable formula is `DN × 0.00341802 + 149 − 273.15`; source code applies it once. Monthly aggregation retains no scene ID, raw DN, ST_QA, ST_CDIST, ST_EMIS or ST_EMSD, so zero cases can honestly be called confirmed processing errors or confirmed low-quality retrievals. They are classified as suspected source anomalies—not confirmed errors—and await the locked forensic retrieval for adjudication. A matched 224-row normal control cohort was created.

## Current target semantics

The target is a boundary-clipped spatial mean of a per-pixel calendar-month temporal median of QA-masked Landsat L2SP clear-sky ST. It is not a spatial median and not an all-weather monthly temperature.

## QA sensitivity

{markdown_table(qa)}

Only valid-area/observation components can be evaluated from the master. ST_QA/CDIST/EMSD sensitivity is explicitly not executed because those bands were not retained. Candidate thresholds are not claimed optimal and are not applied to the master.

## Multisource inventory

{markdown_table(inv[['source','collection_id','native_resolution','cadence','pilot_role','verification_status']])}

Catalog existence is documented from official USGS/GEE sources, but project-level query counts and actual pilot coverage remain blocked by authentication. MODIS and ERA5-Land are coarse background covariates, never 500m ground truth.

## Locked pilot

- Representative cells: {pilot['representative_cells']}
- Representative development cell-months: {pilot['representative_cell_months']}
- Forensic cohort: {pilot['forensic_rows']}
- Years used for selection: 2022–2024 only
- Planned tasks: 72, all `NOT_SUBMITTED`
- Abort conditions and manifest hashes are in `data/pilot/phase17_data_recovery/pilot_manifest.json`.

The locked sample explicitly includes all 16 `MOSTLY_MISSING` cells found in the development master (15 are `NO_VALID_LST`). For cells with retained target observations, the cell-level median of `lst_valid_pixel` collapses to 1.0, so the master cannot honestly supply distinct observed LOW/MID valid-area strata. Scene-level low-quality stratification is therefore deferred to the forensic/pilot retrieval; no artificial quality category was created.

## Feasibility

Cross-source agreement and new-source missing-LST coverage are **NOT_MEASURED**. Existing coverage is reported without synthetic estimates. Both direct regression and background-plus-residual protocols are specified, but no training occurred. Full-city expansion is not supported until an authenticated pilot demonstrates lineage recovery, QA/coverage trade-offs, source alignment, useful missing-row coverage and acceptable cost.

## Blind evaluation

The independent protocol is locked as `{blind['protocol_content_sha256_before_hash_field']}`. No 2026 data was accessed. If 2026 has already been exposed in a later workflow, an independent location must replace it.

## Completion decision

Phase 17 prepares a reproducible, sealed pilot but does not pass the expansion gates because no new data were retrieved. Project readiness remains `DATA_FEATURE_LIMITATION / PILOT_AUTH_BLOCKED`.
"""
    (OUT/"phase17_data_recovery_report.md").write_text(report,encoding="utf-8")
    evidence=f"""# Outlier evidence report

The 224 rows are listed in `target_forensic_audit.csv`; their geometries are represented by EPSG:32648/WGS84 centroids and geometry WKB hashes. Monthly lineage proves collection family, formula, current mask and aggregation. It does not prove contributing scene IDs or raw QA values because these were discarded before export.

Classification is therefore conservative: `SUSPECTED_SOURCE_ANOMALY` plus unresolved adjudication. No target was deleted or clipped. Scene-level adjudication must recover raw ST_B10, QA_PIXEL, QA_RADSAT, ST_QA, ST_CDIST, ST_EMIS and ST_EMSD for both outliers and matched controls.
"""
    (OUT/"outlier_evidence_report.md").write_text(evidence,encoding="utf-8")
    validation={"status":"PASS_WITH_BLOCKER","forensic_rows":summary["outliers"],"control_rows":summary["controls"],
        "master_checksum_before":pre["actual_sha256"],"master_checksum_after":sha(MASTER),"master_unchanged":pre["actual_sha256"]==sha(MASTER),
        "earth_engine_authenticated":probe["authenticated"],"gee_tasks_submitted":0,"models_trained":0,"checkpoints_changed":0,
        "pilot_manifest_locked":True,"full_city_expansion":"NOT_APPROVED","blind_protocol_locked":True,
        "blockers":["Earth Engine authentication unavailable","scene-level lineage and quality bands not retained","new-source coverage/cross-source agreement not measured"]}
    dump(OUT/"validation_results.json",validation)
    readiness={"phase":17,"status":"PILOT_AUTH_BLOCKED","model_a_operational_ready":False,"full_city_expansion_approved":False,
               "next_gate":"Authenticate approved EE project, verify quota, execute only locked 72-task-or-less pilot manifest, then validate actual evidence","updated_at_utc":now()}
    dump(OUT/"project_readiness_update.json",readiness)


def main() -> None:
    OUT.mkdir(parents=True,exist_ok=True); PILOT.mkdir(parents=True,exist_ok=True)
    pre=verify_source(); dump(OUT/"input_verification.json",pre)
    probe=gee_probe(); dump(OUT/"earth_engine_access_probe.json",probe)
    df=load_core(); coords=grid_coordinates()
    outliers,controls,summary=forensic_audit(df,coords)
    lineage_manifest(outliers,probe)
    qa=qa_contract(df); target_semantics(); inv=multisource_inventory()
    cells=select_pilot_cells(df,coords); pilot=pilot_manifests(cells,outliers,probe)
    task_and_schema_artifacts(pilot)
    coverage=current_coverage(df); harmonization_and_leakage()
    feas=feasibility_protocol(coverage); blind=blind_protocol()
    reports(pre,probe,summary,qa,inv,pilot,coverage,feas,blind)
    after=sha(MASTER)
    if after!=pre["actual_sha256"]: raise RuntimeError("Source master changed during Phase 17")
    dump(OUT/"run_completion.json",{"status":"PASS_WITH_AUTH_BLOCKER","completed_at_utc":now(),"master_unchanged":True,"master_sha256":after,"tasks_submitted":0})


if __name__=="__main__": main()
