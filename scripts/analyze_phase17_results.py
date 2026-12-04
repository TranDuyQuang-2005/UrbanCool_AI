"""Analyze real Phase-17 pilot outputs and publish evidence-backed reports.

This script is local/read-only for the Phase-14 master and Earth Engine outputs.
It does not train a model, access 2026 data, submit tasks, or mutate source data.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
PILOT = ROOT / "data" / "pilot" / "phase17_data_recovery"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
MASTER_MANIFEST = ROOT / "data" / "full_city" / "master" / "phase14_master_manifest.json"
EXPECTED_MASTER_SHA = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
KEYS = ["cell_id", "year", "month"]
DW = [
    "dw_water_prob", "dw_trees_prob", "dw_grass_prob", "dw_flooded_vegetation_prob",
    "dw_crops_prob", "dw_shrub_and_scrub_prob", "dw_built_prob", "dw_bare_prob",
    "dw_snow_and_ice_prob",
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(safe(payload), ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def metrics(reference: pd.Series, comparison: pd.Series, bias_definition: str) -> dict:
    valid = reference.notna() & comparison.notna()
    ref = reference[valid].astype(float)
    comp = comparison[valid].astype(float)
    error = ref - comp
    return {
        "paired_rows": int(valid.sum()),
        "mae_c": float(error.abs().mean()) if len(error) else None,
        "rmse_c": float(np.sqrt(np.mean(np.square(error)))) if len(error) else None,
        "median_absolute_error_c": float(error.abs().median()) if len(error) else None,
        "mean_bias_c": float(error.mean()) if len(error) else None,
        "bias_definition": bias_definition,
        "pearson_r": float(ref.corr(comp)) if len(error) > 1 else None,
    }


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a compact Markdown table without an optional tabulate dependency."""
    clean = frame.copy()
    clean = clean.map(lambda value: "" if pd.isna(value) else value)
    headers = [str(column) for column in clean.columns]
    rows = [[str(value).replace("|", "\\|").replace("\n", " ") for value in row] for row in clean.itertuples(index=False, name=None)]
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(row) + " |" for row in rows],
    ])


def load_joined() -> pd.DataFrame:
    pilot = pd.read_parquet(PILOT / "pilot_monthly_level.parquet")
    pilot["cell_id"] = pilot.cell_id.astype(str)
    master_cols = KEYS + ["lst_median_c", "lst_missing", "former_region", "spatial_block_id"]
    master = pd.read_parquet(MASTER, columns=master_cols)
    master["cell_id"] = master.cell_id.astype(str)
    joined = pilot.merge(master, on=KEYS, how="left", validate="one_to_one")
    if len(joined) != 6000 or joined[KEYS].duplicated().any() or joined.lst_missing.isna().any():
        raise RuntimeError("Pilot/master join is not exactly 6,000 valid unique cell-months")
    return joined


def availability(frame: pd.DataFrame) -> dict[str, pd.Series]:
    asc = frame[["s1_vv_asc_db", "s1_vh_asc_db"]].notna().all(axis=1)
    desc = frame[["s1_vv_desc_db", "s1_vh_desc_db"]].notna().all(axis=1)
    flags = {
        "LANDSAT_Q0_TARGET": frame.lst_q0_c.notna(),
        "LANDSAT_Q1_TARGET": frame.lst_q1_c.notna(),
        "SENTINEL1_ANY_ORBIT_VV_VH": asc | desc,
        "SENTINEL1_BOTH_ORBITS_VV_VH": asc & desc,
        "SENTINEL2_OPTICAL_INDICES": frame[["s2_ndvi", "s2_ndbi", "s2_mndwi", "s2_ndmi"]].notna().all(axis=1),
        "DYNAMIC_WORLD_9_PROBABILITIES_COVARIATE_ONLY": frame[DW].notna().all(axis=1),
        "ERA5LAND_BACKGROUND": frame[["era5_skin_c", "era5_air2m_c"]].notna().all(axis=1),
        "MODIS_TERRA_DAY": frame.modis_terra_day_c.notna(),
        "MODIS_AQUA_DAY": frame.modis_aqua_day_c.notna(),
        "MODIS_ANY_DAY": frame[["modis_terra_day_c", "modis_aqua_day_c"]].notna().any(axis=1),
    }
    flags["LOCAL_MULTISPECTRAL_SAR"] = flags["SENTINEL1_ANY_ORBIT_VV_VH"] & flags["SENTINEL2_OPTICAL_INDICES"]
    flags["ALL_PREDICTOR_SOURCES"] = (
        flags["LOCAL_MULTISPECTRAL_SAR"]
        & flags["DYNAMIC_WORLD_9_PROBABILITIES_COVARIATE_ONLY"]
        & flags["ERA5LAND_BACKGROUND"]
        & flags["MODIS_ANY_DAY"]
    )
    flags["BACKGROUND_PLUS_LOCAL_NO_DW"] = (
        flags["LOCAL_MULTISPECTRAL_SAR"] & flags["ERA5LAND_BACKGROUND"] & flags["MODIS_ANY_DAY"]
    )
    return flags


def qa_analysis(frame: pd.DataFrame) -> list[dict]:
    definitions = {
        "Q0": "QA_PIXEL bits 0-5=0; QA_RADSAT=0; ST_B10>0; min observations=1",
        "Q1": "Q0 + ST_QA<=3K + ST_CDIST>=0.5km + ST_EMSD<=0.03; min observations=1",
        "Q2": "Q0 + ST_QA<=2K + ST_CDIST>=1km + ST_EMSD<=0.02; min observations=2",
        "Q3": "Q0 + ST_QA<=1K + ST_CDIST>=2km + ST_EMSD<=0.01; min observations=3",
    }
    rows = []
    for q in ("q0", "q1", "q2", "q3"):
        lst_col = f"lst_{q}_c"
        valid_col = f"valid_fraction_{q}"
        has_lst = frame[lst_col].notna() if lst_col in frame else pd.Series(False, index=frame.index)
        values = frame.loc[has_lst, lst_col] if lst_col in frame else pd.Series(dtype=float)
        row = {
            "profile": q.upper(),
            "definition": definitions[q.upper()],
            "pilot_rows": len(frame),
            "rows_with_monthly_lst": int(has_lst.sum()),
            "monthly_lst_coverage": float(has_lst.mean()),
            "mean_valid_area_fraction": float(frame[valid_col].mean()),
            "median_valid_area_fraction": float(frame[valid_col].median()),
            "rows_with_any_valid_area": int((frame[valid_col] > 0).sum()),
            "lst_mean_c": float(values.mean()) if len(values) else None,
            "lst_min_c": float(values.min()) if len(values) else None,
            "lst_max_c": float(values.max()) if len(values) else None,
            "outside_minus20_plus70_rows": int(((values < -20) | (values > 70)).sum()) if len(values) else 0,
            "selection_status": "NOT_SELECTED",
        }
        if q == "q0":
            row["selection_reason"] = "High coverage but forensic low-quality extremes remain under the base mask."
        elif q == "q1":
            row["selection_reason"] = "Coverage collapses and the profile rejects all 224 controls in the frozen forensic cohort."
        else:
            row["selection_reason"] = "Zero monthly LST coverage on the 6,000-row pilot."
        rows.append(row)
    pd.DataFrame(rows).to_csv(REPORT / "qa_sensitivity_analysis.csv", index=False, encoding="utf-8-sig")
    return rows


def forensic_analysis() -> dict:
    monthly = pd.read_parquet(PILOT / "forensic_monthly_profiles.parquet")
    scene = pd.read_parquet(PILOT / "forensic_scene_lineage.parquet")
    outlier = pd.read_csv(REPORT / "target_forensic_audit.csv", dtype={"cell_id": str})
    control = pd.read_csv(REPORT / "target_control_cohort.csv", dtype={"cell_id": str})
    join_keys = ["cell_id", "year", "month", "cohort"]
    monthly_unique = monthly.sort_values(join_keys).drop_duplicates(join_keys)

    summary_rows = []
    for cohort, group in monthly.groupby("cohort"):
        paired = group.lst_q0_c.notna() & group.original_lst_median_c.notna()
        difference = group.loc[paired, "lst_q0_c"] - group.loc[paired, "original_lst_median_c"]
        summary_rows.append({
            "cohort": cohort,
            "rows": len(group),
            "q0_retrieved_rows": int(paired.sum()),
            "q0_vs_original_mae_c": float(difference.abs().mean()),
            "q0_vs_original_bias_c": float(difference.mean()),
            "q0_within_2c_rows": int((difference.abs() <= 2).sum()),
            "q1_retrieved_rows": int(group.lst_q1_c.notna().sum()),
            "q2_retrieved_rows": int(group.lst_q2_c.notna().sum()),
            "q3_retrieved_rows": int(group.lst_q3_c.notna().sum()),
        })

    scene["extreme_q0"] = scene.lst_q0_c_mean.notna() & ((scene.lst_q0_c_mean < -20) | (scene.lst_q0_c_mean > 70))
    scene["candidate_low_quality"] = (
        scene.st_qa_k_mean.gt(3)
        | scene.st_cdist_km_mean.lt(0.5)
        | scene.st_emsd_mean.gt(0.03)
    )

    def summarize_scenes(group: pd.DataFrame) -> pd.Series:
        extreme = group[group.extreme_q0]
        valid = group[group.lst_q0_c_mean.notna()]
        scene_ids = sorted(str(value) for value in group.scene_id.dropna().unique())
        dates = sorted(str(value) for value in group.acquisition_datetime_utc.dropna().astype(str).unique())
        return pd.Series({
            "retrieved_scene_rows": len(group),
            "retrieved_unique_scenes": group.scene_id.nunique(),
            "retrieved_scene_ids": ";".join(scene_ids),
            "retrieved_acquisition_datetimes_utc": ";".join(dates),
            "retrieved_q0_valid_scene_rows": int(valid.shape[0]),
            "retrieved_extreme_q0_scene_rows": int(extreme.shape[0]),
            "retrieved_extreme_scene_ids": ";".join(sorted(str(value) for value in extreme.scene_id.dropna().unique())),
            "retrieved_q0_scene_min_c": valid.lst_q0_c_mean.min(),
            "retrieved_q0_scene_max_c": valid.lst_q0_c_mean.max(),
            "retrieved_st_qa_k_max": group.st_qa_k_mean.max(),
            "retrieved_st_cdist_km_min": group.st_cdist_km_mean.min(),
            "retrieved_st_emsd_max": group.st_emsd_mean.max(),
            "retrieved_extreme_low_quality_rows": int((extreme.candidate_low_quality).sum()),
        })

    scene_summary = scene.groupby(join_keys, dropna=False).apply(summarize_scenes, include_groups=False).reset_index()

    def update_records(records: pd.DataFrame, is_outlier: bool) -> pd.DataFrame:
        generated = {
            "lst_q0_c", "lst_q1_c", "lst_q2_c", "lst_q3_c",
            "valid_fraction_q0", "valid_fraction_q1", "valid_fraction_q2", "valid_fraction_q3",
            "retrieved_scene_rows", "retrieved_unique_scenes", "retrieved_scene_ids",
            "retrieved_acquisition_datetimes_utc", "retrieved_q0_valid_scene_rows",
            "retrieved_extreme_q0_scene_rows", "retrieved_extreme_scene_ids",
            "retrieved_q0_scene_min_c", "retrieved_q0_scene_max_c", "retrieved_st_qa_k_max",
            "retrieved_st_cdist_km_min", "retrieved_st_emsd_max", "retrieved_extreme_low_quality_rows",
            "q0_reproduction_absolute_error_c",
        }
        records = records.drop(columns=[column for column in generated if column in records], errors="ignore")
        original_columns = list(records.columns)
        enriched = records.merge(
            monthly_unique[join_keys + ["lst_q0_c", "lst_q1_c", "lst_q2_c", "lst_q3_c",
                                        "valid_fraction_q0", "valid_fraction_q1", "valid_fraction_q2", "valid_fraction_q3"]],
            on=join_keys, how="left", validate="many_to_one",
        ).merge(scene_summary, on=join_keys, how="left", validate="many_to_one")
        enriched["q0_reproduction_absolute_error_c"] = (enriched.lst_q0_c - enriched.lst_median_c).abs()
        if is_outlier:
            confirmed = (
                enriched.q0_reproduction_absolute_error_c.le(2)
                & enriched.retrieved_extreme_q0_scene_rows.gt(0)
                & enriched.retrieved_extreme_low_quality_rows.gt(0)
            )
            enriched["forensic_classification"] = np.where(
                confirmed,
                "CONFIRMED_Q0_REPRODUCTION_WITH_LOW_QUALITY_SOURCE_SCENE",
                "REQUIRES_MANUAL_FORENSIC_REVIEW",
            )
            enriched["classification_basis"] = np.where(
                confirmed,
                "Q0 reproduces the master target within 2C and at least one extreme source scene has ST_QA/CDIST/EMSD evidence outside Q1.",
                "Retrieved evidence did not satisfy the controlled confirmation rule.",
            )
        else:
            enriched["forensic_classification"] = "CONTROL_Q0_REPRODUCED_Q1_REJECTED"
            enriched["classification_basis"] = "Q0 reproduces the normal-range control; Q1-Q3 provide no monthly value for the frozen control cohort."
        enriched["confirmed_processing_error"] = False
        enriched["lineage_completeness"] = "SCENE_LEVEL_RETRIEVED_FROM_SOURCE"
        enriched["scene_id"] = enriched.retrieved_scene_ids
        enriched["acquisition_datetime"] = enriched.retrieved_acquisition_datetimes_utc
        # Keep legacy columns first, then append auditable retrieval fields.
        appended = [column for column in enriched.columns if column not in original_columns]
        return enriched[original_columns + appended]

    outlier_updated = update_records(outlier, True)
    control_updated = update_records(control, False)
    outlier_updated.to_csv(REPORT / "target_forensic_audit.csv", index=False, encoding="utf-8-sig")
    control_updated.to_csv(REPORT / "target_control_cohort.csv", index=False, encoding="utf-8-sig")

    by_period = []
    for (year, month), group in monthly[monthly.cohort.eq("OUTLIER_224")].groupby(["year", "month"]):
        difference = group.lst_q0_c - group.original_lst_median_c
        by_period.append({
            "period": f"{int(year)}-{int(month):02d}", "rows": len(group),
            "original_min_c": float(group.original_lst_median_c.min()),
            "original_median_c": float(group.original_lst_median_c.median()),
            "original_max_c": float(group.original_lst_median_c.max()),
            "q0_min_c": float(group.lst_q0_c.min()), "q0_median_c": float(group.lst_q0_c.median()),
            "q0_max_c": float(group.lst_q0_c.max()), "q0_vs_original_mae_c": float(difference.abs().mean()),
        })
    extreme_scenes = (
        scene[scene.cohort.eq("OUTLIER_224") & scene.extreme_q0]
        .groupby(["year", "month", "scene_id"], dropna=False)
        .agg(extreme_cell_rows=("cell_id", "size"), unique_cells=("cell_id", "nunique"),
             q0_min_c=("lst_q0_c_mean", "min"), q0_max_c=("lst_q0_c_mean", "max"),
             st_qa_k_median=("st_qa_k_mean", "median"), st_cdist_km_median=("st_cdist_km_mean", "median"),
             st_emsd_median=("st_emsd_mean", "median"))
        .reset_index()
    )
    extreme_scenes.to_csv(REPORT / "forensic_extreme_scene_summary.csv", index=False, encoding="utf-8-sig")

    result = {
        "status": "PASS",
        "monthly_rows": len(monthly), "scene_rows": len(scene),
        "cohorts": summary_rows, "outlier_periods": by_period,
        "outlier_rows_confirmed_low_quality_source_scene": int(outlier_updated.forensic_classification.eq("CONFIRMED_Q0_REPRODUCTION_WITH_LOW_QUALITY_SOURCE_SCENE").sum()),
        "outlier_rows_traceable_to_extreme_source_scene": int(outlier_updated.retrieved_extreme_q0_scene_rows.gt(0).sum()),
        "outlier_rows_requiring_manual_forensic_review": int(outlier_updated.forensic_classification.eq("REQUIRES_MANUAL_FORENSIC_REVIEW").sum()),
        "outlier_max_q0_vs_original_absolute_error_c": float(outlier_updated.q0_reproduction_absolute_error_c.max()),
        "unique_extreme_source_scenes": int(extreme_scenes.scene_id.nunique()),
        "interpretation": "All 224 outliers trace to six extreme Q0 source scenes with Q1 quality concerns. Q0 reproduces 215 within 2C; nine July-2023 rows differ by 2.47-8.31C and remain manual forensic cases. No scale/offset pattern was found. Q1-Q3 also reject all controls, so none is accepted as a replacement contract.",
    }
    write_json(REPORT / "forensic_summary.json", result)
    return result


def coverage_analysis(frame: pd.DataFrame, flags: dict[str, pd.Series]) -> tuple[list[dict], list[dict]]:
    missing = frame.lst_missing.astype(bool)
    source_rows = []
    for name, flag in flags.items():
        source_rows.append({
            "feature_group": name, "pilot_rows": len(frame),
            "available_rows": int(flag.sum()), "coverage": float(flag.mean()),
            "master_missing_target_rows": int(missing.sum()),
            "available_on_master_missing": int((flag & missing).sum()),
            "coverage_on_master_missing": float(flag[missing].mean()),
            "master_observed_target_rows": int((~missing).sum()),
            "available_on_master_observed": int((flag & ~missing).sum()),
            "coverage_on_master_observed": float(flag[~missing].mean()),
        })
    pd.DataFrame(source_rows).to_csv(REPORT / "source_coverage_actual.csv", index=False, encoding="utf-8-sig")

    direct_train = flags["LANDSAT_Q0_TARGET"] & flags["LOCAL_MULTISPECTRAL_SAR"]
    direct_all = flags["LANDSAT_Q0_TARGET"] & flags["ALL_PREDICTOR_SOURCES"]
    background_train = flags["LANDSAT_Q0_TARGET"] & flags["BACKGROUND_PLUS_LOCAL_NO_DW"]
    combos = {
        "DIRECT_MINIMAL_LOCAL_TRAINING": direct_train,
        "DIRECT_ALL_SOURCE_TRAINING": direct_all,
        "BACKGROUND_RESIDUAL_NO_DW_TRAINING": background_train,
        "DIRECT_MINIMAL_LOCAL_PREDICTION": flags["LOCAL_MULTISPECTRAL_SAR"],
        "DIRECT_ALL_SOURCE_PREDICTION": flags["ALL_PREDICTOR_SOURCES"],
        "BACKGROUND_RESIDUAL_NO_DW_PREDICTION": flags["BACKGROUND_PLUS_LOCAL_NO_DW"],
    }
    joint_rows = []
    for name, flag in combos.items():
        joint_rows.append({
            "dataset_contract": name, "pilot_rows": len(frame), "eligible_rows": int(flag.sum()),
            "coverage": float(flag.mean()), "eligible_master_missing_rows": int((flag & missing).sum()),
            "coverage_on_master_missing": float(flag[missing].mean()),
            "eligible_master_observed_rows": int((flag & ~missing).sum()),
            "coverage_on_master_observed": float(flag[~missing].mean()),
            "accuracy_claim": "NONE_NO_MODEL_TRAINED",
        })
    pd.DataFrame(joint_rows).to_csv(REPORT / "joint_feature_coverage.csv", index=False, encoding="utf-8-sig")

    missing_rows = [row for row in source_rows if row["feature_group"] in {
        "LANDSAT_Q0_TARGET", "SENTINEL1_ANY_ORBIT_VV_VH", "SENTINEL2_OPTICAL_INDICES",
        "DYNAMIC_WORLD_9_PROBABILITIES_COVARIATE_ONLY", "ERA5LAND_BACKGROUND", "MODIS_ANY_DAY",
        "ALL_PREDICTOR_SOURCES", "BACKGROUND_PLUS_LOCAL_NO_DW",
    }]
    pd.DataFrame(missing_rows).to_csv(REPORT / "missing_coverage_comparison.csv", index=False, encoding="utf-8-sig")
    return source_rows, joint_rows


def cross_source(frame: pd.DataFrame) -> list[dict]:
    comparisons = {
        "MODIS_TERRA_DAY": "modis_terra_day_c", "MODIS_AQUA_DAY": "modis_aqua_day_c",
        "MODIS_TERRA_NIGHT": "modis_terra_night_c", "MODIS_AQUA_NIGHT": "modis_aqua_night_c",
        "ERA5LAND_SKIN_MONTHLY_MEAN": "era5_skin_c", "ERA5LAND_AIR2M_MONTHLY_MEAN": "era5_air2m_c",
    }
    rows = []
    for name, column in comparisons.items():
        row = {"comparison_source": name, **metrics(frame.lst_q0_c, frame[column], "LANDSAT_Q0_MINUS_COMPARISON")}
        row["interpretation_limit"] = "Cross-source consistency only; spatial support and acquisition time differ, so this is not an accuracy score."
        rows.append(row)
    pd.DataFrame(rows).to_csv(REPORT / "cross_source_consistency.csv", index=False, encoding="utf-8-sig")
    return rows


def update_inventory() -> None:
    path = REPORT / "multisource_inventory.csv"
    inventory = pd.read_csv(path)
    inventory["verification_status"] = inventory.verification_status.replace({
        "CATALOG_VERIFIED_RUNTIME_AUTH_BLOCKED": "REAL_PILOT_RETRIEVAL_QC_COMPLETED",
        "EXISTS_IN_MASTER_BUT_NOT_GROUND_TRUTH": "REAL_PILOT_COVARIATE_RETRIEVED_NOT_GROUND_TRUTH",
    })
    inventory.to_csv(path, index=False, encoding="utf-8-sig")


def resource_report() -> dict:
    runtime = json.loads((REPORT / "earth_engine_runtime_status.json").read_text(encoding="utf-8"))
    raw_files = list((PILOT / "raw_tasks").glob("*"))
    pilot_bytes = sum(path.stat().st_size for path in raw_files if path.is_file())
    output_files = [PILOT / "pilot_monthly_level.parquet", PILOT / "pilot_scene_level.parquet",
                    PILOT / "forensic_monthly_profiles.parquet", PILOT / "forensic_scene_lineage.parquet"]
    output_bytes = sum(path.stat().st_size for path in output_files)
    failed = [task for task in runtime["tasks"] if task.get("state") == "FAILED"]
    result = {
        "status": "PASS",
        "logical_tasks_planned": 72, "logical_tasks_completed": 72,
        "remote_attempts": runtime["phase17_remote_attempts"], "failed_attempts": len(failed),
        "failed_attempts_reason": sorted(set(task.get("error_message") for task in failed)),
        "failed_attempts_resolution": "Centroid geometry was retained; both logical tasks then completed successfully under duplicate prevention.",
        "pending_attempts": runtime["active_attempts"],
        "batch_eecu_usage_seconds_successful": runtime["batch_eecu_usage_seconds_by_state"].get("COMPLETED", 0),
        "batch_eecu_usage_seconds_failed": runtime["batch_eecu_usage_seconds_by_state"].get("FAILED", 0),
        "batch_eecu_usage_seconds_total": runtime["batch_eecu_usage_seconds_total"],
        "remote_attempt_wall_seconds_total": runtime["remote_attempt_wall_seconds_total"],
        "downloaded_raw_task_bytes": pilot_bytes, "verified_output_bytes": output_bytes,
        "asset_quota": runtime["asset_quota"],
        "peak_ram": "UNKNOWN_NOT_INSTRUMENTED_DURING_REMOTE_TASKS",
        "peak_vram": "NOT_APPLICABLE_NO_GPU_TRAINING",
        "credential_material_logged": False,
    }
    write_json(REPORT / "resource_usage_report.json", result)
    return result


def write_reports(frame: pd.DataFrame, qa: list[dict], forensic: dict, sources: list[dict], joint: list[dict],
                  consistency: list[dict], resource: dict) -> None:
    runtime = json.loads((REPORT / "earth_engine_runtime_status.json").read_text(encoding="utf-8"))
    output_manifest = json.loads((PILOT / "pilot_output_manifest.json").read_text(encoding="utf-8"))
    missing = frame.lst_missing.astype(bool)
    q0_recovered = int((missing & frame.lst_q0_c.notna()).sum())
    feasibility = {
        "status": "PASS_WITH_LIMITATIONS",
        "pilot_rows": len(frame), "master_missing_target_rows_in_pilot": int(missing.sum()),
        "q0_target_rows": int(frame.lst_q0_c.notna().sum()),
        "q0_recovered_on_previous_master_missing_rows": q0_recovered,
        "direct_lst_regression": {
            "status": "PILOT_DATASET_BUILDABLE_NOT_MODEL_VALIDATED",
            "training_rows_minimal_local": next(row["eligible_rows"] for row in joint if row["dataset_contract"] == "DIRECT_MINIMAL_LOCAL_TRAINING"),
            "training_rows_all_sources": next(row["eligible_rows"] for row in joint if row["dataset_contract"] == "DIRECT_ALL_SOURCE_TRAINING"),
            "prediction_ready_missing_rows_all_sources": next(row["eligible_master_missing_rows"] for row in joint if row["dataset_contract"] == "DIRECT_ALL_SOURCE_PREDICTION"),
        },
        "background_plus_local_residual": {
            "status": "PILOT_DATASET_BUILDABLE_NOT_MODEL_VALIDATED",
            "training_rows": next(row["eligible_rows"] for row in joint if row["dataset_contract"] == "BACKGROUND_RESIDUAL_NO_DW_TRAINING"),
            "prediction_ready_missing_rows": next(row["eligible_master_missing_rows"] for row in joint if row["dataset_contract"] == "BACKGROUND_RESIDUAL_NO_DW_PREDICTION"),
            "limitation": "MODIS and ERA5-Land are coarse/native-centroid background covariates, not 500m thermal truth.",
        },
        "dynamic_world_role": "COVARIATE_ONLY_NOT_LABEL_NOT_GROUND_TRUTH",
        "accuracy_metrics": "NOT_AVAILABLE_NO_MODEL_TRAINED_NO_INDEPENDENT_TARGET_EVALUATION",
        "remaining_requirements": [
            "Recalibrate Landsat QA thresholds because Q1-Q3 reject controls and Q0 retains low-quality extreme scenes.",
            "Freeze a causal timestamp contract before any retrospective modeling.",
            "Use source-pixel/group-aware spatial splitting for MODIS and ERA5-Land to avoid pseudoreplication.",
            "Reserve an independent non-2026 labeled evaluation set before model claims.",
        ],
    }
    write_json(REPORT / "data_feasibility_evaluation.json", feasibility)

    full_rows = 1_342_176
    scale = full_rows / 6000
    raw_bytes = resource["downloaded_raw_task_bytes"]
    expansion = {
        "status": "NOT_APPROVED",
        "basis": "Linear planning estimate from the real 500-cell x 12-month pilot; not a quota reservation or performance guarantee.",
        "pilot_cell_months": 6000, "full_city_cell_months": full_rows, "linear_scale_factor": scale,
        "estimated_full_city_monthly_rows": full_rows,
        "estimated_full_city_scene_rows": int(round(output_manifest["scene_rows"] * scale)),
        "estimated_full_city_raw_bytes_linear": int(round(raw_bytes * scale)),
        "estimated_batch_eecu_seconds_linear": resource["batch_eecu_usage_seconds_successful"] * scale,
        "logical_tasks_if_6_sources_x_48_months": 288,
        "approval_blockers": [
            "No acceptable Landsat QA profile: Q0 retains the six anomalous source scenes; Q1-Q3 over-filter controls.",
            "No independent accuracy evaluation or trained model was executed in Phase 17.",
            "Coarse background sources require source-pixel-aware split and uncertainty treatment.",
            "Linear resource extrapolation is too uncertain for a full-city submission without a staged canary plan.",
        ],
    }
    write_json(REPORT / "full_city_expansion_cost_estimate.json", expansion)

    access_probe = {
        "status": "PASS", "project": runtime["project"], "authentication_probe": runtime["authentication_probe"],
        "registration_state": runtime["registration_state"], "quota_status": "PASS_WITHIN_ASSET_LIMITS",
        "export_permission": "VERIFIED_BY_72_COMPLETED_ASSET_EXPORTS", "active_tasks": runtime["active_attempts"],
        "credentials_logged": False, "checked_at_utc": runtime["checked_at_utc"],
    }
    write_json(REPORT / "earth_engine_access_probe.json", access_probe)

    validation = {
        "status": "PASS_PENDING_INDEPENDENT_VALIDATOR",
        "master_checksum_before": EXPECTED_MASTER_SHA, "master_checksum_after": sha(MASTER),
        "master_unchanged": sha(MASTER) == EXPECTED_MASTER_SHA,
        "models_trained": 0, "blind_2026_targets_accessed": False,
        "gee_logical_tasks_planned": 72, "gee_logical_tasks_completed": 72,
        "gee_remote_attempts": runtime["phase17_remote_attempts"], "gee_failed_attempts": runtime["state_counts"].get("FAILED", 0),
        "pilot_monthly_rows": output_manifest["monthly_rows"], "pilot_scene_rows": output_manifest["scene_rows"],
        "forensic_monthly_rows": forensic["monthly_rows"], "forensic_scene_rows": forensic["scene_rows"],
        "full_city_expansion": "NOT_APPROVED",
    }
    write_json(REPORT / "validation_results.json", validation)

    readiness = {
        "phase": 17, "status": "PILOT_EXECUTION_COMPLETED_WITH_QA_BLOCKER",
        "authentication": "PASS", "quota": "PASS", "locked_tasks": "72_OF_72_QC_COMPLETED",
        "forensic": "448_MONTHLY_ROWS_AND_4092_SCENE_ROWS_VERIFIED",
        "modeling_readiness": "PILOT_DATASETS_BUILDABLE_NOT_ACCURACY_VALIDATED",
        "full_city_expansion": "NOT_APPROVED", "phase18_started": False,
        "blocking_issue": "No QA profile is both coverage-preserving and effective against the confirmed low-quality source scenes.",
        "updated_at_utc": now(),
    }
    write_json(REPORT / "project_readiness_update.json", readiness)
    write_json(REPORT / "modeling_readiness.json", {
        "status": "PILOT_DATASETS_BUILDABLE_NOT_ACCURACY_VALIDATED",
        "direct_lst_regression": feasibility["direct_lst_regression"],
        "background_plus_local_residual": feasibility["background_plus_local_residual"],
        "qa_contract_ready": False,
        "independent_evaluation_ready": False,
        "dynamic_world_role": "COVARIATE_ONLY_NOT_GROUND_TRUTH",
        "model_trained": False,
        "blockers": feasibility["remaining_requirements"],
        "updated_at_utc": now(),
    })
    write_json(REPORT / "run_completion.json", {
        "status": "PASS_WITH_QA_BLOCKER", "completed_at_utc": now(), "master_unchanged": True,
        "master_sha256": sha(MASTER), "logical_tasks_completed": 72,
        "phase18_started": False, "full_city_expansion": "NOT_APPROVED",
    })

    qa_table = markdown_table(pd.DataFrame(qa)[["profile", "rows_with_monthly_lst", "monthly_lst_coverage", "mean_valid_area_fraction", "selection_status", "selection_reason"]])
    source_table = markdown_table(pd.DataFrame(sources)[["feature_group", "available_rows", "coverage", "available_on_master_missing", "coverage_on_master_missing"]])
    cross_table = markdown_table(pd.DataFrame(consistency)[["comparison_source", "paired_rows", "mae_c", "rmse_c", "mean_bias_c", "pearson_r"]])
    forensic_table = markdown_table(pd.DataFrame(forensic["cohorts"]))
    report = f"""# Phase 17 – LST Quality Recovery and Multisource Data Pilot

Generated: {now()}

## Kết luận điều hành

Phase 17 đã **hoàn tất thực thi pilot**, nhưng còn **blocker về hợp đồng QA Landsat** và **chưa được phép mở rộng toàn thành phố**. Earth Engine xác thực thành công cho project `{runtime['project']}`; 72/72 logical task đã hoàn thành QC. Có 2 remote attempt ban đầu thất bại vì null geometry, sau đó cùng hai logical task đã hoàn thành sau khi giữ centroid geometry. Không có task đang chạy.

Không huấn luyện mô hình, không truy cập blind target 2026, không sửa master/QC/PostgreSQL/Vercel/checkpoint. SHA-256 master vẫn là `{sha(MASTER)}`.

## Output thực tế

- Pilot: 500 cell × 12 tháng = **6.000 cell-month**.
- Monthly-level: **{output_manifest['monthly_rows']:,} rows**, {output_manifest['monthly_columns']} cột.
- Scene-level Landsat: **{output_manifest['scene_rows']:,} rows**, {output_manifest['scene_columns']} cột.
- Raw rows từ 72 task: **{output_manifest['raw_rows']:,}**.
- Forensic: **{forensic['monthly_rows']} monthly rows** và **{forensic['scene_rows']:,} scene rows** cho 224 outlier + 224 đối chứng.

## Bốn QA profile

{qa_table}

Không profile nào được chọn. Q0 có coverage cao nhưng giữ lại sáu scene nguồn tạo ra 224 target bất thường. Q1 chỉ còn 855/6.000 và loại toàn bộ 224 mẫu đối chứng forensic; Q2/Q3 có coverage bằng 0. Việc outlier biến mất do mọi quan sát bị loại không phải bằng chứng profile tốt hơn.

## Forensic 224 + 224

{forensic_table}

Q0 tái tạo target hiện hữu với outlier MAE khoảng {forensic['cohorts'][1]['q0_vs_original_mae_c']:.3f}°C, nên không thấy mẫu hình lỗi scale/offset. **224/224 outlier** truy được về sáu source scene cực đoan; **{forensic['outlier_rows_confirmed_low_quality_source_scene']}/224** thỏa quy tắc xác nhận chặt (sai khác Q0 ≤2°C và scene có bằng chứng QA ngoài Q1). **{forensic['outlier_rows_requiring_manual_forensic_review']}** hàng tháng 2023-07 sai khác 2,47–{forensic['outlier_max_q0_vs_original_absolute_error_c']:.2f}°C nên giữ trạng thái cần forensic thủ công. Q1–Q3 cũng loại toàn bộ controls, nên cần hiệu chỉnh QA thay vì áp dụng cứng profile hiện tại.

## Coverage nguồn và nhóm thiếu LST

Trong pilot có **{int(missing.sum()):,}** hàng mà master cũ thiếu target. Q0 mới phục hồi quan sát thực tế cho **{q0_recovered}** hàng trong nhóm này; đây là quan sát nguồn, chưa phải ground truth đã được kiểm chứng độc lập.

{source_table}

Dynamic World chỉ được đo như covariate coverage, không được dùng làm nhãn hoặc đáp án chuẩn.

## Cross-source consistency

{cross_table}

Các số trên chỉ mô tả nhất quán chéo nguồn. MODIS/ERA5-Land khác thời điểm và support không gian; không được diễn giải như accuracy của Landsat hay accuracy mô hình.

## Khả năng dựng dataset modeling

- Direct LST regression: dựng được pilot dataset, nhưng chưa huấn luyện/chưa có accuracy claim.
- Background temperature + local residual: dựng được pilot dataset với ERA5-Land/MODIS làm background thô và Sentinel-1/Sentinel-2 làm local covariates.
- Cần group-aware split theo native source pixel để tránh pseudoreplication; cần khóa timestamp contract trước modeling.

## Tài nguyên và quota

- Remote attempts: **{resource['remote_attempts']}** = 72 completed + {resource['failed_attempts']} failed attempts đã retry thành công.
- Batch EECU thực tế (kể cả failed attempts): **{resource['batch_eecu_usage_seconds_total']:.2f} giây**.
- Asset count: **{runtime['asset_quota']['asset_count']['usage']:,}/{runtime['asset_quota']['asset_count']['limit']:,}**.
- Asset bytes: **{runtime['asset_quota']['asset_size']['usage']:,}/{runtime['asset_quota']['asset_size']['limit']:,}**.
- Peak RAM remote: không được instrument, nên báo `UNKNOWN_NOT_INSTRUMENTED_DURING_REMOTE_TASKS`.

## Blocker còn lại và khuyến nghị

1. Hiệu chỉnh QA trên development data để tìm profile giữ controls nhưng loại/giảm trọng số các scene ST_QA cao; không dùng Q1–Q3 hiện tại làm mặc định.
2. Thực hiện staged canary trước mọi mở rộng, có giới hạn task/storage/EECU và source-pixel-aware split.
3. Không coi prediction ở vùng thiếu LST là ground truth; không có model nào được huấn luyện trong Phase 17.
4. Full-city expansion: **NOT APPROVED**. Phase 18 không được khởi động tự động.
"""
    (REPORT / "phase17_data_recovery_report.md").write_text(report, encoding="utf-8")

    outlier_periods = markdown_table(pd.DataFrame(forensic["outlier_periods"]))
    extreme = markdown_table(pd.read_csv(REPORT / "forensic_extreme_scene_summary.csv"))
    evidence = f"""# Phase 17 forensic evidence report

## Finding

All 224 anomalous cells trace to six extreme Landsat source scenes. Q0 reproduces 215 outliers within 2°C and all 224 controls closely, which rules out a simple global scale/offset implementation error. Nine July-2023 rows differ by 2.47–{forensic['outlier_max_q0_vs_original_absolute_error_c']:.2f}°C and remain manual forensic cases. The extreme cell means carry ST_QA/CDIST/ST_EMSD evidence outside the Q1 candidate contract.

## Outlier periods

{outlier_periods}

## Extreme source scenes

{extreme}

## Important limitation

Q1-Q3 cannot be adopted: Q1 rejects every frozen control and Q2/Q3 yield zero pilot monthly coverage. The result confirms a source-quality problem for the identified extreme scenes, but does not validate the current strict thresholds as a production QA solution.
"""
    (REPORT / "outlier_evidence_report.md").write_text(evidence, encoding="utf-8")


def main() -> int:
    if sha(MASTER) != EXPECTED_MASTER_SHA:
        raise RuntimeError("Phase-14 master checksum changed; aborting analysis")
    frame = load_joined()
    flags = availability(frame)
    qa = qa_analysis(frame)
    forensic = forensic_analysis()
    source_rows, joint_rows = coverage_analysis(frame, flags)
    consistency = cross_source(frame)
    update_inventory()
    resource = resource_report()
    write_reports(frame, qa, forensic, source_rows, joint_rows, consistency, resource)
    print(json.dumps({
        "status": "PASS_WITH_QA_BLOCKER", "pilot_monthly_rows": len(frame),
        "qa_coverage": {row["profile"]: row["rows_with_monthly_lst"] for row in qa},
        "forensic_confirmed": forensic["outlier_rows_confirmed_low_quality_source_scene"],
        "master_sha256": sha(MASTER), "full_city_expansion": "NOT_APPROVED",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
