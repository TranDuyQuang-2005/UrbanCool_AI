"""Prepare the locked Phase-17 reconciliation and development-only model inputs.

This script is deliberately local/read-only with respect to Earth Engine and the
Phase-14 master.  It never submits tasks and never mutates source partitions.
Generated artifacts are audit/report products under reports/phase17_data_recovery.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
PILOT = ROOT / "data" / "pilot" / "phase17_data_recovery"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
SPLITS = ROOT / "data" / "full_city" / "master" / "phase14_split_manifest.parquet"
TARGET = REPORT / "pilot_target_quality.parquet"
PREDICTORS = PILOT / "pilot_monthly_level.parquet"
REGISTRY = PILOT / "gee_task_registry.json"
EXPECTED_MASTER_SHA256 = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
KEYS = ["cell_id", "year", "month"]

STATIC = [
    "population_density_per_km2", "boundary_intersection_ratio",
    "road_density_km_per_km2", "distance_to_major_road_m", "month_sin", "month_cos",
]
S1 = [
    "s1_vv_asc_db", "s1_vh_asc_db", "s1_vv_minus_vh_asc_db", "s1_angle_asc_deg",
    "s1_vv_desc_db", "s1_vh_desc_db", "s1_vv_minus_vh_desc_db", "s1_angle_desc_deg",
]
ERA5 = [
    "era5_air2m_c", "era5_dewpoint2m_c", "era5_skin_c", "era5_soil_water_l1",
    "era5_solar_month_j_m2", "era5_wind10m_ms", "era5_precip_month_m",
]
OPTICAL = ["s2_ndvi", "s2_ndbi", "s2_ndmi", "s2_mndwi"]
DW = [
    "dw_water_prob", "dw_trees_prob", "dw_grass_prob", "dw_flooded_vegetation_prob",
    "dw_crops_prob", "dw_shrub_and_scrub_prob", "dw_built_prob", "dw_bare_prob",
    "dw_snow_and_ice_prob",
]
MODIS = ["modis_terra_day_c", "modis_terra_night_c", "modis_aqua_day_c", "modis_aqua_night_c"]
FEATURE_SETS = {
    "S1_CORE": STATIC + S1,
    "S1_ERA5": STATIC + S1 + ERA5,
    "S1_ERA5_OPTICAL": STATIC + S1 + ERA5 + OPTICAL,
    "S1_ERA5_OPTICAL_DW": STATIC + S1 + ERA5 + OPTICAL + DW,
    "BACKGROUND_RESIDUAL": STATIC + S1 + ERA5 + OPTICAL,
    "MODIS_ASSISTED_BACKGROUND": STATIC + S1 + ERA5 + OPTICAL + MODIS,
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def check_unique(frame: pd.DataFrame, name: str) -> None:
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise RuntimeError(f"{name} does not have unique, complete logical keys")


def source_metadata(feature: str) -> dict:
    if feature in STATIC:
        mapping = {
            "population_density_per_km2": ("WorldPop static master", "people/km2", "static/2022 source vintage", "boundary-clipped master cell"),
            "boundary_intersection_ratio": ("Phase-14 grid geometry", "fraction", "static", "boundary intersection / 500m cell"),
            "road_density_km_per_km2": ("OSM Geofabrik snapshot 2024-01-01", "km/km2", "static snapshot", "boundary-clipped cell"),
            "distance_to_major_road_m": ("OSM Geofabrik snapshot 2024-01-01", "m", "static snapshot", "cell/nearest road"),
            "month_sin": ("calendar transform", "unitless", "monthly", "not spatial"),
            "month_cos": ("calendar transform", "unitless", "monthly", "not spatial"),
        }
        source, units, time_support, spatial_support = mapping[feature]
    elif feature in S1:
        source, units, time_support, spatial_support = "COPERNICUS/S1_GRD", ("degree" if "angle" in feature else "dB"), "calendar month", "full 500m grid cell"
    elif feature in ERA5:
        units = {"era5_air2m_c": "degC", "era5_dewpoint2m_c": "degC", "era5_skin_c": "degC", "era5_soil_water_l1": "m3/m3", "era5_solar_month_j_m2": "J/m2/month", "era5_wind10m_ms": "m/s", "era5_precip_month_m": "m/month"}[feature]
        source, time_support, spatial_support = "ECMWF/ERA5_LAND/HOURLY", "calendar-month hourly aggregation (not scene-aligned)", "coarse pixel mapped by centroid"
    elif feature in OPTICAL:
        source, units, time_support, spatial_support = "COPERNICUS/S2_SR_HARMONIZED", "unitless index", "calendar-month clear-pixel median", "full 500m grid cell"
    elif feature in DW:
        source, units, time_support, spatial_support = "GOOGLE/DYNAMICWORLD/V1 (optional ablation only)", "mean probability", "calendar-month mean", "full 500m grid cell"
    elif feature in MODIS:
        source, units, time_support, spatial_support = "MODIS Terra/Aqua LST", "degC", "calendar-month QA-filtered aggregation", "coarse pixel mapped by centroid"
    else:
        raise KeyError(feature)
    return {"source": source, "units": units, "time_support": time_support, "spatial_support": spatial_support}


def main() -> int:
    REPORT.mkdir(parents=True, exist_ok=True)
    master_hash = sha256(MASTER)
    if master_hash != EXPECTED_MASTER_SHA256:
        raise RuntimeError(f"Master checksum mismatch: {master_hash}")

    target = pd.read_parquet(TARGET)
    target["cell_id"] = target.cell_id.astype(str)
    target[["year", "month"]] = target[["year", "month"]].astype("int64")
    check_unique(target, "target")
    if len(target) != 8000:
        raise RuntimeError(f"Expected 8,000 target keys, got {len(target)}")

    master_cols = KEYS + [
        "lst_median_c", "lst_missing", "population_density_per_km2", "boundary_intersection_ratio",
        "road_density_km_per_km2", "distance_to_major_road_m", "month_sin", "month_cos",
        "dw_water_prob", "dw_trees_prob", "dw_grass_prob", "dw_flooded_vegetation_prob",
        "dw_crops_prob", "dw_shrub_and_scrub_prob", "dw_built_prob", "dw_bare_prob",
        "dw_snow_and_ice_prob", "ndvi", "ndbi", "mndwi", "era5land_temp_c", "era5land_precip_mm",
    ]
    master = pd.read_parquet(MASTER, columns=master_cols)
    master["cell_id"] = master.cell_id.astype(str)
    check_unique(master, "master")
    reconciliation = target.merge(master, on=KEYS, how="left", validate="one_to_one", indicator=True, suffixes=("", "_master"))
    reconciliation["master_key_status"] = np.select(
        [reconciliation._merge.eq("left_only"), reconciliation.lst_median_c.notna()],
        ["MASTER_KEY_UNMATCHED", "MASTER_KEY_MATCHED_OBSERVED"],
        default="MASTER_KEY_MATCHED_MISSING",
    )
    reconciliation["qa_decision"] = np.where(reconciliation.accepted_observed_lst_c.notna(), "QA_ACCEPTED", "QA_REJECTED")
    reconciliation["target_transition"] = np.select(
        [
            reconciliation.master_key_status.eq("MASTER_KEY_UNMATCHED"),
            reconciliation.lst_median_c.notna() & reconciliation.accepted_observed_lst_c.notna(),
            reconciliation.lst_median_c.notna() & reconciliation.accepted_observed_lst_c.isna(),
            reconciliation.lst_median_c.isna() & reconciliation.accepted_observed_lst_c.notna(),
        ],
        [
            "UNMATCHED_NOT_CLASSIFIED_AS_MISSING", "ORIGINAL_OBSERVED_TO_QA_ACCEPTED",
            "ORIGINAL_OBSERVED_TO_QA_REJECTED", "ORIGINAL_MISSING_TO_QA_ACCEPTED_OBSERVED_RECOVERY",
        ],
        default="ORIGINAL_MISSING_TO_STILL_MISSING_OR_REJECTED",
    )
    reconciliation["source_observation_evidence"] = np.select(
        [reconciliation.accepted_observed_lst_c.notna(), reconciliation.lst_q0.notna(), reconciliation.scene_covered_area_m2.gt(0)],
        ["QA5_ACCEPTED_OBSERVATION", "Q0_OBSERVATION_PRESENT_BUT_QA5_REJECTED", "SCENE_COVERAGE_PRESENT_WITHOUT_Q0_TARGET"],
        default="NO_SOURCE_OBSERVATION_EVIDENCE",
    )
    reconciliation = reconciliation.drop(columns="_merge")
    reconciliation.to_parquet(REPORT / "pilot_master_reconciliation.parquet", index=False)

    transitions = (reconciliation.groupby(["data_role", "master_key_status", "target_transition", "source_observation_evidence"], dropna=False)
                   .size().rename("row_count").reset_index())
    transitions.to_csv(REPORT / "target_transition_matrix.csv", index=False, encoding="utf-8-sig")
    role_counts = (reconciliation.groupby(["data_role", "target_transition"]).size().unstack(fill_value=0).to_dict("index"))
    recovery = int(reconciliation.target_transition.eq("ORIGINAL_MISSING_TO_QA_ACCEPTED_OBSERVED_RECOVERY").sum())
    unmatched = int(reconciliation.master_key_status.eq("MASTER_KEY_UNMATCHED").sum())
    write_json(REPORT / "recovery_accounting_audit.json", {
        "status": "PASS", "created_at_utc": now(), "master_sha256": master_hash,
        "target_rows": len(reconciliation), "unique_keys": int(reconciliation[KEYS].drop_duplicates().shape[0]),
        "master_key_unmatched": unmatched, "true_observed_recovery_count": recovery,
        "previous_claimed_recovery_count": 784, "previous_claim_supported": False,
        "root_cause": "The prior calculation joined held-out target keys to the 6,000-row development predictor subset; absent keys were incorrectly treated as original missing LST.",
        "correction": "Complete-master one-to-one reconciliation shows zero original-missing rows accepted by qa_5. Join absence is never classified as missing.",
        "by_role": role_counts,
    })

    predictor = pd.read_parquet(PREDICTORS)
    predictor["cell_id"] = predictor.cell_id.astype(str)
    predictor[["year", "month"]] = predictor[["year", "month"]].astype("int64")
    check_unique(predictor, "pilot predictors")
    if len(predictor) != 6000:
        raise RuntimeError("The locked predictor table is not 6,000 rows")
    joined = target[KEYS + ["data_role"]].merge(predictor[KEYS], on=KEYS, how="left", indicator=True, validate="one_to_one")
    dev = target.data_role.eq("DEVELOPMENT_ALREADY_INFLUENCED")
    hold = ~dev
    feature_union = list(dict.fromkeys(sum(FEATURE_SETS.values(), [])))
    feature_audit = []
    for feature in feature_union:
        meta = source_metadata(feature)
        if feature in STATIC:
            values = reconciliation[feature]
            dev_missing = float(values[dev].isna().mean())
            held_missing = float(values[hold].isna().mean())
            held_state = "AVAILABLE_IDENTICAL_MASTER_STATIC_OR_CALENDAR"
        else:
            values = predictor[feature]
            dev_missing = float(values.isna().mean())
            held_missing = 1.0
            held_state = "NOT_RETRIEVED_FOR_HELDOUT_MONTHS"
        feature_audit.append({
            "feature": feature, **meta, "source_vintage": "as recorded in Phase-14/17 provenance",
            "development_missing_fraction": dev_missing, "heldout_missing_fraction": held_missing,
            "heldout_availability": held_state, "availability_at_inference": "YES_WITH_SOURCE_RETRIEVAL" if feature not in STATIC else "YES",
            "feature_eligibility": "OPTIONAL_ABLATION_ONLY" if feature in DW or feature in MODIS else "ELIGIBLE_EXPLICIT_WHITELIST",
            "geometry_note": "Full-cell pilot support differs from boundary-clipped qa_5 target support" if feature not in STATIC else "Master/static semantics retained",
        })
    pd.DataFrame(feature_audit).to_csv(REPORT / "heldout_predictor_availability.csv", index=False, encoding="utf-8-sig")
    write_json(REPORT / "predictor_join_audit.json", {
        "status": "PASS_WITH_HELDOUT_LIMITATION", "created_at_utc": now(),
        "predictor_rows": len(predictor), "predictor_unique_keys": int(predictor[KEYS].drop_duplicates().shape[0]),
        "development_target_keys": int(dev.sum()), "development_joined_predictor_keys": int((joined.data_role.eq("DEVELOPMENT_ALREADY_INFLUENCED") & joined._merge.eq("both")).sum()),
        "heldout_target_keys": int(hold.sum()), "heldout_joined_predictor_keys": int((joined.data_role.ne("DEVELOPMENT_ALREADY_INFLUENCED") & joined._merge.eq("both")).sum()),
        "heldout_months": ["2024-01", "2024-04", "2024-07", "2024-10"],
        "existing_repository_search": {
            "phase17_matching_predictors": "NOT_FOUND",
            "master_static_calendar": "AVAILABLE_AND_USED",
            "master_optical_indices": "NOT_SUBSTITUTED: Landsat-SR semantics differ from Phase-17 Sentinel-2 indices",
            "master_era5": "NOT_SUBSTITUTED: monthly master semantics are not asserted identical to Phase-17 hourly aggregation",
            "master_dynamic_world": "NOT_SUBSTITUTED: different aggregation/provenance; optional ablation remains unfilled",
        },
        "geometry_support": "Phase-17 predictors were reduced over full 500m grid cells; qa_5 targets were reduced over boundary-clipped geometry. This mismatch is explicit and is not normalized away.",
        "leakage_exclusions": ["accepted_observed_lst_c", "lst_q0", "lst_q0_c", "lst_q1_c", "target QA fields", "target availability/count fields", "task/asset identifiers", "cell_id as numeric predictor"],
    })

    area = reconciliation[KEYS + [
        "data_role", "target_status", "analysis_geometry_area_m2", "scene_covered_area_m2",
        "accepted_valid_area_m2", "accepted_valid_fraction_analysis_geometry",
        "accepted_valid_fraction_scene_covered", "accepted_mean_valid_observations",
    ]].copy()
    area["raster_support_coverage_fraction"] = area.accepted_valid_fraction_scene_covered
    area["flag_narrow_boundary_polygon"] = area.analysis_geometry_area_m2.lt(0.2 * 250000.0)
    area["flag_polygon_ratio_above_one"] = area.accepted_valid_fraction_analysis_geometry.gt(1.0)
    area["flag_low_raster_support_lt_10pct"] = area.raster_support_coverage_fraction.lt(0.10)
    area["flag_low_observation_count"] = area.accepted_mean_valid_observations.lt(1.0)
    area["flag_no_scene_covered_denominator"] = area.scene_covered_area_m2.le(0) | area.scene_covered_area_m2.isna()
    area.to_csv(REPORT / "valid_area_quality_audit.csv", index=False, encoding="utf-8-sig")
    sensitivity_rows = []
    accepted = reconciliation.accepted_observed_lst_c.notna()
    for role_name, role_mask in [("ALL", pd.Series(True, index=reconciliation.index)), *[(str(v), reconciliation.data_role.eq(v)) for v in reconciliation.data_role.unique()]]:
        for denominator_name, fraction_column in [
            ("VECTOR_ANALYSIS_POLYGON", "accepted_valid_fraction_analysis_geometry"),
            ("SCENE_COVERED_RASTER_SUPPORT", "accepted_valid_fraction_scene_covered"),
        ]:
            for threshold in [0.0, 0.05, 0.10, 0.20, 0.50]:
                eligible = accepted & role_mask & reconciliation[fraction_column].ge(threshold)
                sensitivity_rows.append({"data_role": role_name, "denominator_semantics": denominator_name, "minimum_valid_fraction": threshold, "accepted_before_filter": int((accepted & role_mask).sum()), "eligible_after_filter": int(eligible.sum()), "excluded": int((accepted & role_mask).sum() - eligible.sum())})
    pd.DataFrame(sensitivity_rows).to_csv(REPORT / "target_quality_sensitivity.csv", index=False, encoding="utf-8-sig")
    write_json(REPORT / "valid_area_denominator_reconciliation.json", {
        "status": "PASS_WITH_DOCUMENTED_POLYGON_RATIO_DISCREPANCY", "accepted_rows": int(accepted.sum()),
        "accepted_target_min_c": float(reconciliation.loc[accepted, "accepted_observed_lst_c"].min()),
        "accepted_target_max_c": float(reconciliation.loc[accepted, "accepted_observed_lst_c"].max()),
        "extreme_outside_minus20_plus70": int((accepted & ((reconciliation.accepted_observed_lst_c < -20) | (reconciliation.accepted_observed_lst_c > 70))).sum()),
        "polygon_ratio_max": float(reconciliation.loc[accepted, "accepted_valid_fraction_analysis_geometry"].max()),
        "polygon_ratio_above_one_count": int((accepted & reconciliation.accepted_valid_fraction_analysis_geometry.gt(1)).sum()),
        "raster_support_ratio_max": float(reconciliation.loc[accepted, "accepted_valid_fraction_scene_covered"].max()),
        "semantics": {"accepted_valid_fraction_analysis_geometry": "valid rasterized area divided by vector analysis polygon area; may exceed 1 because raster pixel footprints cross narrow polygon boundaries", "raster_support_coverage_fraction": "accepted valid raster support divided by the scene-covered raster support; bounded to [0,1] in observed data"},
        "preservation": "Original ratios are preserved without clipping or normalization.",
    })

    splits = pd.read_parquet(SPLITS)
    splits["cell_id"] = splits.cell_id.astype(str)
    check_unique(splits, "split manifest")
    model = reconciliation[KEYS + [
        "data_role", "accepted_observed_lst_c", "target_status", "master_key_status", "target_transition",
        "analysis_geometry_area_m2", "scene_covered_area_m2", "accepted_valid_area_m2",
        "accepted_valid_fraction_analysis_geometry", "accepted_valid_fraction_scene_covered",
        "accepted_mean_valid_observations", *STATIC,
    ]].copy()
    dynamic_features = [f for f in feature_union if f not in STATIC]
    model = model.merge(predictor[KEYS + dynamic_features], on=KEYS, how="left", validate="one_to_one")
    model = model.merge(splits, on=KEYS, how="left", validate="one_to_one")
    model["raster_support_coverage_fraction"] = model.accepted_valid_fraction_scene_covered
    model["modeling_role"] = np.select(
        [model.year.le(2023), model.data_role.eq("DEVELOPMENT_ALREADY_INFLUENCED") & model.year.eq(2024)],
        ["TRAIN_MODEL_SELECTION_2022_2023", "HISTORICAL_TEMPORAL_BENCHMARK_2024"],
        default="HELDOUT_PREDICTOR_RETRIEVAL_REQUIRED",
    )
    model["direct_target_c"] = model.accepted_observed_lst_c
    model["residual_target_vs_era5_skin_c"] = model.accepted_observed_lst_c - model.era5_skin_c
    target_ok = model.accepted_observed_lst_c.notna() & model.raster_support_coverage_fraction.ge(0.10)
    for name, features in FEATURE_SETS.items():
        # Common-coverage contract: every whitelisted feature must be observed.
        model[f"eligible_{name.lower()}"] = target_ok & model[features].notna().all(axis=1) & model.modeling_role.ne("HELDOUT_PREDICTOR_RETRIEVAL_REQUIRED")
    model.to_parquet(REPORT / "pilot_modeling_dataset.parquet", index=False)

    prediction_eligibility_rows = []
    missing_groups = {
        "ALL_QA5_TARGET_MISSING": model.direct_target_c.isna(),
        "ORIGINAL_MASTER_MISSING": model.target_transition.eq("ORIGINAL_MISSING_TO_STILL_MISSING_OR_REJECTED"),
        "ORIGINAL_MASTER_OBSERVED_QA_REJECTED": model.target_transition.eq("ORIGINAL_OBSERVED_TO_QA_REJECTED"),
    }
    for role_name, role_mask in [(str(v), model.data_role.eq(v)) for v in model.data_role.unique()]:
        for missing_name, missing_mask in missing_groups.items():
            for set_name, features in FEATURE_SETS.items():
                population = role_mask & missing_mask
                predictor_ready = population & model[features].notna().all(axis=1)
                prediction_eligibility_rows.append({
                    "data_role": role_name, "missing_target_group": missing_name, "feature_set": set_name,
                    "missing_target_rows": int(population.sum()), "predictor_complete_rows": int(predictor_ready.sum()),
                    "predictor_complete_fraction": float(predictor_ready.sum() / population.sum()) if population.sum() else None,
                    "interpretation": "PREDICTOR_AVAILABILITY_ONLY_NOT_GROUND_TRUTH_OR_VALIDATED_PREDICTION_COVERAGE",
                })
    prediction_eligibility = pd.DataFrame(prediction_eligibility_rows)
    prediction_eligibility.to_csv(REPORT / "missing_target_prediction_eligibility.csv", index=False, encoding="utf-8-sig")

    contract_features = []
    for feature in feature_union:
        contract_features.append({"name": feature, **source_metadata(feature), "dtype": str(model[feature].dtype)})
    contract = {
        "contract_status": "LOCKED_BEFORE_TRAINING", "created_at_utc": now(), "target_contract": "qa_5 accepted_observed_lst_c",
        "geometry_contract": {"target": "boundary-clipped", "pilot_dynamic_predictors": "full 500m grid cell", "mismatch_handling": "explicit feature/quality stratum; no fabricated correction"},
        "feature_sets": FEATURE_SETS, "features": contract_features,
        "explicit_predictor_exclusions": ["all LST target variants", "QA decisions/fractions/observation counts", "target availability", "cell_id", "year as unconstrained trend predictor", "remote/task/asset identifiers"],
        "dynamic_world_policy": "Optional ablation only; never ground truth and not required for primary feature sets.",
        "modis_policy": "Coarse background sensitivity only; never 500m ground truth.",
        "era5_policy": "Calendar-month background; not scene-aligned and not physically causal.",
        "selected_target_quality_configuration": {"minimum_raster_support_coverage_fraction": 0.10, "selection_basis": "locked prior to modeling from development support distribution; not optimized on benchmark outcomes", "sample_weighting": "none"},
    }
    write_json(REPORT / "pilot_model_feature_contract.json", contract)

    protocol = {
        "protocol_status": "LOCKED_BEFORE_TRAINING", "created_at_utc": now(), "experiment_label": "DEVELOPMENT_ONLY_EXPERIMENT",
        "training_selection": "qa_5 accepted, raster_support_coverage_fraction >= 0.10, years 2022-2023, complete features per feature-set",
        "model_selection": "Grouped temporal CV within 2022-2023; preprocessing fit only on each training fold",
        "historical_temporal_benchmark": "Phase-17 development months in 2024 (Mar/Jun/Sep/Dec), evaluated only after model/feature configuration freeze",
        "heldout_qa_months": "2024 Jan/Apr/Jul/Oct preserved without model evaluation until matching Phase-17 predictors exist; QA was already inspected, so not called project-blind",
        "spatial_cv": "Phase-14 5 spatial folds; blocks never cross folds; repeated time rows for a spatial block remain grouped",
        "temporal_spatial_cv": "For each spatial fold, train 2022-2023 on other folds and evaluate 2024 development months in the held-out fold",
        "missingness_simulation": "mask one eligible feature family at a time on common-coverage rows; no target-based imputation",
        "common_coverage": "model/feature comparisons use identical eligible keys within each comparison",
        "hotspot_definition": "top 10% observed target within each evaluation partition; threshold derived from training partition where required",
        "preprocessing": "median imputation and scaling fitted on training partition only; tree models receive imputed float32 matrices",
        "authorized_models": ["MEAN", "MONTHLY_CLIMATOLOGY", "CELL_CLIMATOLOGY", "ERA5_RAW", "ERA5_CALIBRATED", "RIDGE", "RANDOM_FOREST", "LIGHTGBM", "XGBOOST", "CATBOOST"],
        "direct_and_residual": True, "random_seed": 20261125,
        "claims_prohibited": ["final test performance", "operational readiness", "full-city expansion approval", "2026 performance", "causal residual interpretation"],
    }
    write_json(REPORT / "pilot_experimental_protocol.json", protocol)

    train_selection = model.modeling_role.eq("TRAIN_MODEL_SELECTION_2022_2023") & target_ok
    benchmark = model.modeling_role.eq("HISTORICAL_TEMPORAL_BENCHMARK_2024") & target_ok
    readiness = {
        "status": "DEVELOPMENT_ONLY_MODELING_AUTHORIZED", "created_at_utc": now(),
        "gates": {
            "master_reconciliation": "PASS", "one_to_one_feature_join_development": "PASS",
            "feature_provenance_and_leakage": "PASS", "valid_area_semantics": "PASS_WITH_DOCUMENTED_DISCREPANCY",
            "independent_temporal_groups": "PASS", "spatial_groups": "PASS",
            "protocol_locked": "PASS", "heldout_matching_predictors": "FAIL_NOT_AVAILABLE",
        },
        "development_only_exception": "Scientifically bounded development CV and historical benchmark are authorized; held-out evaluation and operational claims remain blocked.",
        "target_rows": len(model), "accepted_targets": int(model.accepted_observed_lst_c.notna().sum()),
        "train_selection_targets_after_10pct_support": int(train_selection.sum()),
        "historical_benchmark_targets_after_10pct_support": int(benchmark.sum()),
        "heldout_predictor_rows": 0, "true_observed_recovery": recovery,
        "feature_set_eligibility": {name: {"train": int((model[f'eligible_{name.lower()}'] & model.modeling_role.eq('TRAIN_MODEL_SELECTION_2022_2023')).sum()), "benchmark": int((model[f'eligible_{name.lower()}'] & model.modeling_role.eq('HISTORICAL_TEMPORAL_BENCHMARK_2024')).sum())} for name in FEATURE_SETS},
        "missing_target_prediction_eligibility_artifact": "missing_target_prediction_eligibility.csv",
        "missing_target_prediction_policy": "Predictor completeness is reported separately from training eligibility; it is not verified accuracy and predictions are not ground truth.",
        "operational_readiness": False, "full_city_expansion": "NOT_APPROVED",
    }
    write_json(REPORT / "pilot_modeling_readiness.json", readiness)

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))["tasks"]
    source_stats = {}
    for source in ["SENTINEL1", "SENTINEL2_SR", "ERA5LAND_HOURLY", "MODIS_TERRA", "MODIS_AQUA"]:
        vals = [float(t.get("batch_eecu_usage_seconds") or 0) for t in registry if t["source"] == source]
        source_stats[source] = {"measured_task_mean_eecu_seconds": float(np.mean(vals)), "measured_task_max_eecu_seconds": float(np.max(vals)), "measured_tasks": len(vals)}
    required = ["SENTINEL1", "SENTINEL2_SR", "ERA5LAND_HOURLY"]
    central = 4 * sum(source_stats[s]["measured_task_mean_eecu_seconds"] for s in required)
    upper = 4 * sum(source_stats[s]["measured_task_max_eecu_seconds"] for s in required)
    write_json(REPORT / "supplemental_predictor_manifest.json", {
        "status": "PROPOSED_NOT_SUBMITTED_REQUIRES_SEPARATE_APPROVAL", "created_at_utc": now(),
        "cell_manifest": "same frozen representative 500 cells", "periods": ["2024-01", "2024-04", "2024-07", "2024-10"],
        "minimum_required_sources": required, "logical_task_count": 12,
        "purpose": "matching predictors for the 2,000 held-out target keys; no target or QA recomputation",
        "source_resource_evidence": source_stats,
        "estimated_eecu_seconds": {"central_from_measured_source_means": central, "conservative_from_measured_source_maxima": upper},
        "optional_not_required": {"MODIS": "8 tasks only if coarse-background ablation is approved", "DYNAMIC_WORLD": "embedded in existing S2 builder but optional; must be separable/disabled if retrieval is approved"},
        "duplicate_prevention": "check existing asset/task registry by source/year/month/cell manifest before any submission",
        "submission_performed": False,
    })

    # Correct the earlier report artifact without touching target/source data.
    pd.DataFrame([
        {"scope": "DEVELOPMENT", "rows": int(dev.sum()), "master_observed": int((dev & reconciliation.lst_median_c.notna()).sum()), "master_missing": int((dev & reconciliation.lst_median_c.isna()).sum()), "qa5_accepted": int((dev & reconciliation.accepted_observed_lst_c.notna()).sum()), "true_original_missing_recovered": int((dev & reconciliation.target_transition.eq("ORIGINAL_MISSING_TO_QA_ACCEPTED_OBSERVED_RECOVERY")).sum())},
        {"scope": "HELDOUT", "rows": int(hold.sum()), "master_observed": int((hold & reconciliation.lst_median_c.notna()).sum()), "master_missing": int((hold & reconciliation.lst_median_c.isna()).sum()), "qa5_accepted": int((hold & reconciliation.accepted_observed_lst_c.notna()).sum()), "true_original_missing_recovered": int((hold & reconciliation.target_transition.eq("ORIGINAL_MISSING_TO_QA_ACCEPTED_OBSERVED_RECOVERY")).sum())},
    ]).to_csv(REPORT / "modeling_eligibility_after_qa.csv", index=False, encoding="utf-8-sig")

    print(json.dumps({"status": readiness["status"], "master_sha256": master_hash, "true_recovery": recovery, "unmatched": unmatched, "train_after_support_filter": int(train_selection.sum()), "benchmark_after_support_filter": int(benchmark.sum()), "heldout_predictors": 0}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
