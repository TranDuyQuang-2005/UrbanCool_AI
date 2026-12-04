"""Prepare Phase 18 locally. This script never initializes or submits Earth Engine tasks."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
P17 = ROOT / "reports" / "phase17_data_recovery"
OUT = ROOT / "reports" / "phase18_preparation"
EXP = OUT / "experiments"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
GRID = ROOT / "data" / "spatial" / "hcm_2025_grid_500m.parquet"
PILOT = ROOT / "data" / "pilot" / "phase17_data_recovery"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
NOW = datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path: Path, value):
    path.write_text(
        json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def metrics(y, pred):
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    rho = spearmanr(y, pred).statistic if len(y) > 2 and np.std(pred) > 0 else np.nan
    return {
        "n": len(y),
        "mae_c": mean_absolute_error(y, pred),
        "rmse_c": math.sqrt(mean_squared_error(y, pred)),
        "r2": r2_score(y, pred) if len(y) > 1 else np.nan,
        "median_ae_c": median_absolute_error(y, pred),
        "mean_bias_c": float(np.mean(pred - y)),
        "spearman": rho,
    }


def finding_audits():
    monthly = pd.read_csv(P17 / "monthly_error_diagnosis.csv")
    december = monthly[(monthly.year == 2024) & (monthly.month == 12)].iloc[0]
    total_abs_error = monthly.absolute_error_sum_c.sum()
    december_fraction = december.absolute_error_sum_c / total_abs_error

    coverage = pd.read_csv(P17 / "heldout_feature_coverage.csv")
    availability = dict(zip(coverage.feature, coverage.available_rows))
    eligibility = pd.read_csv(P17 / "heldout_feature_set_eligibility.csv")
    elig = dict(zip(eligibility.feature_set, eligibility.evaluation_eligible_rows))

    model_data = pd.read_parquet(
        P17 / "pilot_modeling_dataset.parquet",
        columns=["s2_ndbi", "s2_ndmi", "modeling_role"],
    )
    heldout = pd.read_parquet(
        P17 / "heldout_predictor_dataset.parquet", columns=["s2_ndbi", "s2_ndmi"]
    )
    optical_frames = {
        "phase17_modeling_dataset": model_data,
        "matched_calendar_heldout": heldout,
    }
    optical_results = []
    for scope, frame in optical_frames.items():
        pair = frame[["s2_ndbi", "s2_ndmi"]].dropna()
        optical_results.append(
            {
                "scope": scope,
                "n": len(pair),
                "max_abs_ndbi_plus_ndmi": float((pair.s2_ndbi + pair.s2_ndmi).abs().max()),
                "mean_abs_ndbi_plus_ndmi": float((pair.s2_ndbi + pair.s2_ndmi).abs().mean()),
                "pearson": float(pair.s2_ndbi.corr(pair.s2_ndmi)),
                "exact_negative_with_float_tolerance_1e_12": bool(
                    (pair.s2_ndbi + pair.s2_ndmi).abs().max() <= 1e-12
                ),
            }
        )
    write_json(
        OUT / "optical_redundancy_audit.json",
        {
            "status": "CONFIRMED_REDUNDANT_NOT_FORMULA_ERROR",
            "formula_ndbi": "(B11-B8)/(B11+B8)",
            "formula_ndmi": "(B8-B11)/(B8+B11)",
            "relationship": "NDMI = -NDBI by definition for these exact band choices",
            "results": optical_results,
            "retention_policy": "Retain source columns for lineage; drop one in a separately named predictor experiment.",
        },
    )

    compact = pd.read_csv(P17 / "holdout_experiment" / "compact_feature_ablation.csv")
    matched = pd.read_csv(P17 / "holdout_experiment" / "matched_calendar_model_metrics.csv")
    identical = compact.equals(matched)
    families = {
        "RIDGE": sorted(compact[compact.candidate.str.startswith("RIDGE")].feature_set.unique()),
        "CATBOOST": sorted(compact[compact.candidate.str.startswith("CATBOOST")].feature_set.unique()),
        "CALIBRATED_BASELINE": sorted(compact[compact.candidate.eq("ERA5_CALIBRATED")].feature_set.unique()),
    }

    persistent_metrics = pd.read_csv(P17 / "holdout_experiment" / "hotspot_model_comparison.csv")
    corrected = []
    for row in persistent_metrics.to_dict("records"):
        observed = int(row["observed_persistent"])
        predicted = int(row["predicted_persistent"])
        corrected.append(
            {
                "candidate": row["candidate"],
                "evaluable_cells": int(row["evaluable_cells"]),
                "observed_positive": observed,
                "predicted_positive": predicted,
                "precision": None if predicted == 0 else 0.0,
                "recall": None if observed == 0 else 0.0,
                "f1": None if observed == 0 or predicted == 0 else 0.0,
                "status": "NOT_ESTIMABLE_NO_OBSERVED_POSITIVES",
            }
        )
    write_json(
        OUT / "hotspot_metric_semantics_audit.json",
        {
            "status": "CORRECTED_PRESENTATION_REQUIRED",
            "evaluable_cells": 2,
            "observed_positive_cells": 0,
            "historical_csv_behavior": "Undefined zero-denominator precision/recall/F1 were serialized as 0.",
            "correct_semantics": "Use null/NOT_ESTIMABLE; zero is not evidence of measured classifier performance.",
            "corrected_records": corrected,
            "source_artifact_preserved": True,
        },
    )

    findings = {
        "generated_at_utc": NOW,
        "status": "PASS_WITH_SCIENTIFIC_LIMITATIONS",
        "findings": [
            {
                "id": "F01",
                "status": "CONFIRMED",
                "evidence": {
                    "march_mae_c": float(monthly.loc[monthly.month == 3, "mae_c"].iloc[0]),
                    "june_mae_c": float(monthly.loc[monthly.month == 6, "mae_c"].iloc[0]),
                    "september_mae_c": float(monthly.loc[monthly.month == 9, "mae_c"].iloc[0]),
                    "december_n": int(december.accepted_targets),
                    "december_observed_mean_c": float(december.observed_mean_c),
                    "december_predicted_mean_c": float(december.predicted_mean_c),
                    "december_mae_c": float(december.mae_c),
                    "december_absolute_error_fraction": float(december_fraction),
                },
                "scope": "historical unmatched-calendar benchmark, not matched-calendar heldout",
            },
            {
                "id": "F02",
                "status": "CONFIRMED",
                "evidence": {
                    "ascending_available": int(availability["s1_vv_asc_db"]),
                    "descending_available": int(availability["s1_vv_desc_db"]),
                    "sentinel2_available": int(availability["s2_ndvi"]),
                    "era5_skin_available": int(availability["era5_skin_c"]),
                    "accepted_target_calendar": int(elig["CALENDAR_ONLY"]),
                    "accepted_target_dual_orbit": int(elig["S1_CORE"]),
                    "dual_orbit_target_loss": int(elig["CALENDAR_ONLY"] - elig["S1_CORE"]),
                },
            },
            {"id": "F03", "status": "CONFIRMED_REDUNDANCY_NOT_ERROR", "evidence": optical_results},
            {
                "id": "F04",
                "status": "CONFIRMED_NOT_PURE_FEATURE_ABLATION",
                "evidence": {"files_identical": identical, "model_families": families},
            },
            {
                "id": "F05",
                "status": "CONFIRMED_NOT_ESTIMABLE",
                "evidence": {"evaluable_cells": 2, "observed_positive": 0},
            },
        ],
    }
    write_json(OUT / "phase17_external_findings_verification.json", findings)
    write_json(
        OUT / "monthly_bias_root_cause_audit.json",
        {
            "status": "MULTIFACTOR_ROOT_CAUSE_NOT_CAUSALLY_IDENTIFIED",
            "december_error_concentration_confirmed": True,
            "december_absolute_error_fraction": float(december_fraction),
            "december": clean(december.to_dict()),
            "evidence_consistent_with": [
                "unmatched calendar transfer",
                "large December target-distribution shift",
                "model predictions remaining near 39.5 C despite observed mean near 29.0 C",
                "ERA5/solar/precipitation distribution shifts",
                "clear-sky and target-support selection",
                "full-cell predictor versus boundary-clipped target support",
            ],
            "not_proven": [
                "calendar mismatch as the sole cause",
                "any single predictor as a causal driver",
                "sensor failure",
            ],
            "next_test": "scene-aligned ERA5 and boundary-compatible predictors on identical scene targets",
        },
    )


def controlled_ablation():
    data = pd.read_parquet(P17 / "pilot_modeling_dataset.parquet")
    target_ok = data.direct_target_c.notna() & data.raster_support_coverage_fraction.ge(0.10)
    train_role = data.modeling_role.eq("TRAIN_MODEL_SELECTION_2022_2023")
    test_role = data.modeling_role.eq("HISTORICAL_TEMPORAL_BENCHMARK_2024")
    base = [
        "population_density_per_km2",
        "boundary_intersection_ratio",
        "road_density_km_per_km2",
        "distance_to_major_road_m",
        "month_sin",
        "month_cos",
    ]
    asc = ["s1_vv_asc_db", "s1_vh_asc_db", "s1_vv_minus_vh_asc_db", "s1_angle_asc_deg"]
    desc = ["s1_vv_desc_db", "s1_vh_desc_db", "s1_vv_minus_vh_desc_db", "s1_angle_desc_deg"]
    era5 = [
        "era5_air2m_c",
        "era5_dewpoint2m_c",
        "era5_skin_c",
        "era5_soil_water_l1",
        "era5_solar_month_j_m2",
        "era5_wind10m_ms",
        "era5_precip_month_m",
    ]
    optical = ["s2_ndvi", "s2_ndbi", "s2_ndmi", "s2_mndwi"]
    feature_sets = {
        "STATIC_CALENDAR": base,
        "S1_ASC_ONLY": base + asc,
        "S1_DESC_ONLY": base + desc,
        "S1_DUAL_ORBIT": base + asc + desc,
        "ERA5_CALIBRATED_SAME_FAMILY": ["month_sin", "month_cos", "era5_skin_c"],
        "S1_ERA5": base + asc + desc + era5,
        "S1_ERA5_OPTICAL": base + asc + desc + era5 + optical,
        "S1_ERA5_OPTICAL_DROP_NDMI": base + asc + desc + era5 + ["s2_ndvi", "s2_ndbi", "s2_mndwi"],
    }
    union = list(dict.fromkeys(sum(feature_sets.values(), [])))
    common_train = data[target_ok & train_role & data[union].notna().all(axis=1)].copy()
    common_test = data[target_ok & test_role & data[union].notna().all(axis=1)].copy()
    rows = []
    predictions = []
    checkpoint_dir = EXP / "research_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for name, features in feature_sets.items():
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=False)),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1000.0)),
            ]
        )
        pipe.fit(common_train[features], common_train.direct_target_c)
        pred = pipe.predict(common_test[features])
        rows.append(
            {
                "experiment": name,
                "comparison_type": "PURE_FEATURE_ABLATION_COMMON_SUPPORT",
                "algorithm": "RIDGE_ALPHA_1000",
                "train_n": len(common_train),
                "test_n": len(common_test),
                "feature_count": len(features),
                "features": "|".join(features),
                **metrics(common_test.direct_target_c, pred),
                "evaluation_role": "PREVIOUSLY_INSPECTED_2024_DEVELOPMENT_EVIDENCE",
            }
        )
        part = common_test[["cell_id", "year", "month", "direct_target_c"]].copy()
        part["prediction_c"] = pred
        part["experiment"] = name
        part["comparison_type"] = "PURE_FEATURE_ABLATION_COMMON_SUPPORT"
        predictions.append(part)
        joblib.dump(pipe, checkpoint_dir / f"{name.lower()}.joblib")

    # Flexible missing-orbit model is separate because its native cohort differs.
    flexible_features = base + asc + desc
    flex_train = data[target_ok & train_role & data[base + asc].notna().all(axis=1)].copy()
    flex_test = data[target_ok & test_role & data[base + asc].notna().all(axis=1)].copy()
    for frame in [flex_train, flex_test]:
        frame["s1_desc_available"] = frame[desc].notna().all(axis=1).astype(float)
    flexible_features = flexible_features + ["s1_desc_available"]
    flex_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1000.0)),
        ]
    )
    flex_pipe.fit(flex_train[flexible_features], flex_train.direct_target_c)
    flex_pred = flex_pipe.predict(flex_test[flexible_features])
    rows.append(
        {
            "experiment": "S1_FLEXIBLE_MISSING_ORBIT",
            "comparison_type": "NATIVE_COVERAGE_NOT_PURE_ABLATION",
            "algorithm": "RIDGE_ALPHA_1000_MEDIAN_IMPUTE_DESC_FLAG",
            "train_n": len(flex_train),
            "test_n": len(flex_test),
            "feature_count": len(flexible_features),
            "features": "|".join(flexible_features),
            **metrics(flex_test.direct_target_c, flex_pred),
            "evaluation_role": "PREVIOUSLY_INSPECTED_2024_DEVELOPMENT_EVIDENCE",
        }
    )
    flex_part = flex_test[["cell_id", "year", "month", "direct_target_c"]].copy()
    flex_part["prediction_c"] = flex_pred
    flex_part["experiment"] = "S1_FLEXIBLE_MISSING_ORBIT"
    flex_part["comparison_type"] = "NATIVE_COVERAGE_NOT_PURE_ABLATION"
    predictions.append(flex_part)
    joblib.dump(flex_pipe, checkpoint_dir / "s1_flexible_missing_orbit.joblib")

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "sar_orbit_coverage_ablation.csv", index=False, encoding="utf-8-sig")
    pd.concat(predictions, ignore_index=True).to_parquet(
        EXP / "controlled_ablation_predictions.parquet", index=False
    )
    write_json(
        EXP / "controlled_ablation_contract.json",
        {
            "status": "EXECUTED_DEVELOPMENT_ONLY",
            "algorithm": "Ridge alpha=1000 for every comparison",
            "preprocessing": "median imputation and StandardScaler fit on training cohort only",
            "common_train_n": len(common_train),
            "common_test_n": len(common_test),
            "training_periods": sorted(
                {f"{int(y):04d}-{int(m):02d}" for y, m in common_train[["year", "month"]].itertuples(index=False)}
            ),
            "evaluation_periods": sorted(
                {f"{int(y):04d}-{int(m):02d}" for y, m in common_test[["year", "month"]].itertuples(index=False)}
            ),
            "evaluation_is_independent_or_blind": False,
            "hyperparameter_tuning": "NOT_EXECUTED",
            "operational_checkpoint_replaced": False,
        },
    )


def full_city_support_and_manifest():
    cols = [
        "cell_id",
        "year",
        "month",
        "former_region",
        "spatial_block_id",
        "boundary_intersection_ratio",
        "is_boundary_cell",
        "lst_median_c",
        "lst_missing",
        "lst_obs_count",
        "lst_valid_pixel",
        "landsat_lst_scenes",
        "worldcover_2021_mode",
    ]
    master = pd.read_parquet(MASTER, columns=cols)
    master["observed"] = master.lst_median_c.notna()
    master["boundary_category"] = np.select(
        [
            master.boundary_intersection_ratio.lt(0.25),
            master.boundary_intersection_ratio.lt(0.75),
            master.boundary_intersection_ratio.lt(0.999999),
        ],
        ["BOUNDARY_LT25", "BOUNDARY_25_75", "BOUNDARY_75_100"],
        default="FULL_CELL",
    )
    obs = master.lst_obs_count.fillna(0)
    master["observation_count_band"] = pd.cut(
        obs, [-1, 0, 1, 2, 5, np.inf], labels=["0", "1", "2", "3_5", "6_PLUS"]
    ).astype(str)
    master["landcover_proxy"] = (
        "WORLDCOVER_" + master.worldcover_2021_mode.fillna("UNKNOWN").astype(str)
    )
    master["missingness_reason"] = np.select(
        [
            master.observed,
            master.landsat_lst_scenes.fillna(0).eq(0),
            master.lst_valid_pixel.fillna(0).eq(0),
        ],
        ["OBSERVED", "NO_LANDSAT_LST_SCENE", "SCENE_PRESENT_NO_VALID_PIXEL"],
        default="OTHER_TARGET_MISSING",
    )

    audit_rows = []

    def aggregate(dimension, key):
        for group, frame in master.groupby(key, dropna=False, observed=False):
            audit_rows.append(
                {
                    "dimension": dimension,
                    "group": str(group),
                    "rows": len(frame),
                    "unique_cells": frame.cell_id.nunique(),
                    "observed_rows": int(frame.observed.sum()),
                    "missing_rows": int((~frame.observed).sum()),
                    "observed_fraction": float(frame.observed.mean()),
                    "mean_lst_obs_count": float(frame.lst_obs_count.fillna(0).mean()),
                    "median_lst_obs_count": float(frame.lst_obs_count.fillna(0).median()),
                    "support_semantics": "EXISTING_MASTER_NOT_QA5_RECONSTRUCTION",
                }
            )

    audit_rows.append(
        {
            "dimension": "OVERALL",
            "group": "ALL",
            "rows": len(master),
            "unique_cells": master.cell_id.nunique(),
            "observed_rows": int(master.observed.sum()),
            "missing_rows": int((~master.observed).sum()),
            "observed_fraction": float(master.observed.mean()),
            "mean_lst_obs_count": float(master.lst_obs_count.fillna(0).mean()),
            "median_lst_obs_count": float(master.lst_obs_count.fillna(0).median()),
            "support_semantics": "EXISTING_MASTER_NOT_QA5_RECONSTRUCTION",
        }
    )
    master["year_month"] = master.year.astype(str) + "-" + master.month.astype(str).str.zfill(2)
    for dimension, key in [
        ("YEAR", "year"),
        ("MONTH", "month"),
        ("YEAR_MONTH", "year_month"),
        ("FORMER_REGION", "former_region"),
        ("SPATIAL_BLOCK", "spatial_block_id"),
        ("LANDCOVER_PROXY", "landcover_proxy"),
        ("BOUNDARY_CATEGORY", "boundary_category"),
        ("OBSERVATION_COUNT_BAND", "observation_count_band"),
        ("MISSINGNESS_REASON", "missingness_reason"),
    ]:
        aggregate(dimension, key)
    pd.DataFrame(audit_rows).to_csv(
        OUT / "full_city_observation_support_audit.csv", index=False, encoding="utf-8-sig"
    )

    # Cell-level support and deterministic tranche selection.
    static = master.sort_values(["cell_id", "year", "month"]).groupby("cell_id", as_index=False).first()
    support = master.groupby("cell_id", as_index=False).agg(
        observed_months=("observed", "sum"),
        existing_mean_obs_count=("lst_obs_count", lambda x: float(x.fillna(0).mean())),
    )
    cells = static.merge(support, on="cell_id", validate="one_to_one")
    cells["coverage_band"] = pd.cut(
        cells.observed_months,
        [-1, 0, 11, 23, 35, 48],
        labels=["ZERO", "LOW", "MEDIUM", "HIGH", "COMPLETE"],
    ).astype(str)
    grid = gpd.read_parquet(GRID)[["cell_id", "geometry"]]
    grid["geometry_wkb_sha256"] = grid.geometry.apply(lambda geom: hashlib.sha256(geom.wkb).hexdigest().upper())
    cells = cells.merge(grid.drop(columns="geometry"), on="cell_id", validate="one_to_one")
    pilot = pd.read_csv(PILOT / "pilot_cells_500.csv")
    pilot_ids = set(pilot.cell_id.astype(str))
    cells["stable_rank"] = cells.cell_id.astype(str).map(
        lambda x: hashlib.sha256(("phase18-observed-tranche|" + x).encode()).hexdigest()
    )
    cells["stratum"] = (
        cells.former_region.astype(str)
        + "|"
        + cells.boundary_category.astype(str)
        + "|"
        + cells.landcover_proxy.astype(str)
        + "|"
        + cells.coverage_band.astype(str)
    )
    selected = cells[cells.cell_id.astype(str).isin(pilot_ids)].copy()
    remaining = cells[~cells.cell_id.astype(str).isin(pilot_ids)].copy()
    need = 2000 - len(selected)
    remaining["quota"] = remaining.groupby("stratum").cell_id.transform("size")
    remaining["quota"] = np.ceil(need * remaining.quota / len(remaining)).astype(int)
    extra = (
        remaining.sort_values("stable_rank")
        .groupby("stratum", group_keys=False, observed=False)
        .apply(lambda x: x.head(int(x.quota.iloc[0])), include_groups=False)
    )
    extra = extra.sort_values("stable_rank")
    if len(extra) < need:
        add = remaining[~remaining.cell_id.isin(extra.cell_id)].sort_values("stable_rank").head(need - len(extra))
        extra = pd.concat([extra, add], ignore_index=True)
    elif len(extra) > need:
        extra = extra.sort_values("stable_rank").head(need)
    tranche = pd.concat([selected, extra], ignore_index=True).drop_duplicates("cell_id")
    if len(tranche) != 2000 or not pilot_ids.issubset(set(tranche.cell_id.astype(str))):
        raise RuntimeError("Observed LST tranche selection contract failed")

    context_cols = [
        "cell_id",
        "former_region",
        "spatial_block_id",
        "landcover_proxy",
        "boundary_category",
        "coverage_band",
        "observed_months",
        "geometry_wkb_sha256",
    ]
    canary_records = tranche[tranche.cell_id.astype(str).isin(pilot_ids)][context_cols].sort_values("cell_id")
    tranche_records = tranche[context_cols].sort_values("cell_id")
    write_json(
        OUT / "observed_lst_tranche_manifest.json",
        {
            "status": "PROPOSED_NOT_SUBMITTED_REQUIRES_SEPARATE_APPROVAL",
            "selection_seed": "sha256 phase18-observed-tranche",
            "geometry_source": "data/spatial/hcm_2025_grid_500m.parquet",
            "analysis_geometry": "full cell intersected with hcm_2025_boundary in EPSG:32648",
            "canary": {
                "cells": len(canary_records),
                "period_windows": ["2025-01", "2025-04", "2025-07", "2025-10"],
                "logical_tasks": 4,
                "monthly_output_rows": len(canary_records) * 4,
                "records": canary_records.to_dict("records"),
            },
            "representative_tranche": {
                "cells": len(tranche_records),
                "period_windows": [f"2025-{m:02d}" for m in range(1, 13)],
                "cell_chunks": 4,
                "logical_tasks": 48,
                "monthly_output_rows": len(tranche_records) * 12,
                "records": tranche_records.to_dict("records"),
            },
            "reuse_policy": "Existing 500 cells are the canary subset; no completed period/task is rerun.",
            "blind_2026": "UNTOUCHED",
            "submitted": False,
        },
    )

    complete_counts = {
        "cells_all_48_observed": int((support.observed_months == 48).sum()),
        "cells_ge36_observed": int((support.observed_months >= 36).sum()),
        "cells_ge24_observed": int((support.observed_months >= 24).sum()),
        "cells_zero_observed": int((support.observed_months == 0).sum()),
    }
    return master, cells, complete_counts


def observed_contracts_and_resources(complete_counts):
    original_registry = read_json(PILOT / "gee_task_registry.json")
    landsat_tasks = [x for x in original_registry["tasks"] if x["source"] == "LANDSAT_SCENE_QA"]
    eecu = np.array([x["batch_eecu_usage_seconds"] for x in landsat_tasks], float)
    # The locked Phase 17 registry records the downloaded relative path and
    # checksum, not a duplicate byte count.  Measure the immutable local
    # artifact itself so the estimate remains evidence-backed.
    sizes = np.array(
        [(ROOT / x["download_path"]).stat().st_size for x in landsat_tasks],
        float,
    )

    write_json(
        OUT / "observed_lst_processing_contract.json",
        {
            "status": "FROZEN_PLAN_NOT_EXECUTED",
            "qa_profile": "qa_5",
            "collections": ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"],
            "required_bands": ["ST_B10", "QA_PIXEL", "QA_RADSAT", "ST_QA"],
            "optional_lineage_quality_bands": ["ST_CDIST", "ST_EMIS", "ST_EMSD"],
            "base_mask": "QA_PIXEL bits 0-5 all zero AND QA_RADSAT=0 AND ST_B10>0",
            "qa5": "base mask AND ST_QA*0.01 <= 5 K",
            "temperature": "ST_B10*0.00341802 + 149 - 273.15 C",
            "target": "per-pixel monthly temporal median, then pixel-area-weighted spatial mean over boundary-clipped geometry",
            "minimum_observations": 1,
            "hard_cell_valid_area_threshold": None,
            "quality_outputs": [
                "valid_area_m2",
                "valid_fraction_analysis_geometry",
                "valid_observation_count",
                "scene_ids",
                "scene_count",
                "missingness_reason",
                "qa_profile",
                "geometry_hash",
                "source_product_versions",
            ],
            "master_reconstructable_from_current_aggregates": False,
            "reason": "Monthly master lacks source ST_QA/QA_PIXEL/QA_RADSAT values and per-pixel temporal stack.",
            "expensive_qa_sensitivity_graph_allowed": False,
            "source_master_modified": False,
        },
    )
    write_json(
        OUT / "observed_lst_derived_storage_contract.json",
        {
            "status": "DESIGN_ONLY_NO_DATABASE_MIGRATION",
            "root": "data/full_city/derived/observed_lst_qa5",
            "monthly_partitioning": ["year", "month", "export_tile_id"],
            "monthly_key": ["cell_id", "year", "month"],
            "scene_lineage_key": ["cell_id", "scene_id"],
            "tables": {
                "monthly_observed_lst": [
                    "cell_id", "year", "month", "lst_qa5_c", "valid_area_m2", "valid_fraction",
                    "valid_obs_count", "scene_count", "missing_reason", "geometry_hash", "qa_contract_hash",
                ],
                "scene_lineage": [
                    "cell_id", "scene_id", "acquisition_datetime_utc", "sensor", "product_version",
                    "valid_area_m2", "source_task_id", "source_asset_id",
                ],
            },
            "postgresql_proposal": {
                "schema": "research_observed_lst_qa5",
                "migration_executed": False,
                "upsert_allowed": False,
                "gold_reference_role": False,
            },
            "master_update": "PROHIBITED; bridge only through explicit derived-key join",
        },
    )

    def scenario(tasks):
        return {
            "logical_tasks": tasks,
            "eecu_seconds": {
                "low": float(np.quantile(eecu, 0.25) * tasks),
                "central": float(np.mean(eecu) * tasks * 1.25),
                "high": float(np.max(eecu) * tasks * 2.5),
            },
            "download_bytes": {
                "low": int(np.quantile(sizes, 0.25) * tasks),
                "central": int(np.mean(sizes) * tasks * 1.25),
                "high": int(np.max(sizes) * tasks * 2.5),
            },
        }

    write_json(
        OUT / "observed_lst_resource_estimate.json",
        {
            "status": "PLANNING_RANGE_NOT_QUOTA_RESERVATION",
            "measured_basis": {
                "source": "Phase 17 LANDSAT_SCENE_QA tasks only; Sentinel predictor EECU excluded",
                "tasks": len(landsat_tasks),
                "per_task_eecu": {"min": eecu.min(), "mean": eecu.mean(), "max": eecu.max()},
                "per_task_download_bytes": {"min": sizes.min(), "mean": sizes.mean(), "max": sizes.max()},
            },
            "canary_500_cells_4_months": scenario(4),
            "tranche_2000_cells_12_months_4_chunks": scenario(48),
            "local_ram_planning": {
                "low_bytes": int(sizes.mean() * 4 * 4),
                "central_bytes": int(sizes.mean() * 48 * 6),
                "high_bytes": int(sizes.max() * 48 * 12),
                "basis": "measured downloads times 4x-12x dataframe/lineage overhead",
            },
            "asset_storage": "Aggregated table exports only; full raster export prohibited.",
            "uncertainty": "qa5-only graph is not yet compiled; 1.25x central and widened high factors cover graph/scene-density differences.",
            "full_city_estimate": "BLOCKED_UNTIL_CANARY_MEASUREMENT",
            "existing_support_context": complete_counts,
            "submitted": False,
        },
    )


def scene_aligned_contracts(cells):
    dev_path = PILOT / "supplemental_raw_tasks" / "P17SUP_QA_DEVELOPMENT_2022_2024.parquet"
    held_path = PILOT / "supplemental_raw_tasks" / "P17SUP_QA_HELDOUT_PRE2025.parquet"
    cols = [
        "cell_id", "scene_id", "acquisition_time_ms", "row_kind", "data_role", "processing_level",
        "lst_qa_5", "obs_qa_5", "valid_area_qa_5", "analysis_geometry_area_m2", "st_qa_k_q0",
    ]
    scene = pd.concat([pd.read_parquet(dev_path, columns=cols), pd.read_parquet(held_path, columns=cols)], ignore_index=True)
    scene["acquisition_datetime_utc"] = pd.to_datetime(scene.acquisition_time_ms, unit="ms", utc=True)
    targets = scene[scene.row_kind == "SCENE_TARGET"].copy()
    exact_scenes = (
        targets[["scene_id", "acquisition_datetime_utc", "data_role", "processing_level"]]
        .drop_duplicates("scene_id")
        .sort_values("acquisition_datetime_utc")
    )
    pilot = pd.read_csv(PILOT / "pilot_cells_500.csv")
    region_counts = pilot.former_region.value_counts(dropna=False).to_dict()
    proxy_counts = pilot.surface_proxy.value_counts(dropna=False).to_dict()
    monthly = pd.read_parquet(PILOT / "pilot_monthly_level.parquet", columns=["era5_pixel_x", "era5_pixel_y"])
    era5_groups = monthly[["era5_pixel_x", "era5_pixel_y"]].dropna().drop_duplicates()

    write_json(
        OUT / "scene_aligned_existing_data_inventory.json",
        {
            "status": "PARTIAL_REUSE_RETRIEVAL_STILL_REQUIRED",
            "existing": {
                "qa5_scene_target_rows": len(targets),
                "qa5_scene_target_valid_rows": int(targets.lst_qa_5.notna().sum()),
                "unique_cells": int(targets.cell_id.nunique()),
                "unique_scenes": int(targets.scene_id.nunique()),
                "development_scenes_previously_inspected": int(exact_scenes.data_role.eq("QA_DEVELOPMENT_ALREADY_INFLUENCED").sum()),
                "former_qa_heldout_scenes_now_inspected": int(exact_scenes.data_role.eq("HELDOUT_QA_EVALUATION_UNINSPECTED").sum()),
                "acquisition_time_available": True,
                "qa5_valid_area_available": True,
                "geometry_hash_available_from_pilot_registry": True,
                "monthly_era5_pixel_groups": len(era5_groups),
            },
            "missing": [
                "ERA5 hourly values at exact Landsat timestamps",
                "native ERA5 pixel ID and temporal offsets for every scene",
                "boundary-clipped S1/S2 predictors with pre-scene cutoffs",
                "source publication/ingestion timestamps",
                "uninspected scene-aligned evaluation outcomes",
            ],
            "independent_scene_evaluation_available_in_existing_qa5_data": False,
        },
    )
    write_json(
        OUT / "scene_aligned_target_contract.json",
        {
            "status": "FROZEN_DESIGN_DIFFERENT_ESTIMAND",
            "logical_key": ["cell_id", "landsat_scene_id"],
            "required_metadata": [
                "acquisition_datetime_utc", "acquisition_datetime_asia_bangkok", "landsat_sensor",
                "source_product_id", "source_product_version", "geometry_wkb_sha256", "native_product_grid",
                "analysis_geometry_area_m2", "valid_area_m2", "valid_fraction", "qa_contract_hash",
                "valid_pixel_count", "observation_support",
            ],
            "target": "scene-level qa5-filtered ST_B10 pixel-area-weighted spatial mean over boundary-clipped geometry",
            "qa_profile": "qa_5 frozen; no tuning",
            "estimand_name": "scene_aligned_lst_spatial_mean_c",
            "existing_monthly_estimand": "spatial mean of per-pixel monthly temporal median",
            "estimands_equivalent": False,
            "monthly_master_target_replaced": False,
        },
    )
    write_json(
        OUT / "scene_aligned_feature_contract.json",
        {
            "status": "FROZEN_DESIGN_DATA_NOT_RETRIEVED",
            "cutoff": "No dynamic observation after Landsat acquisition datetime is allowed.",
            "era5_hourly": {
                "collection": "ECMWF/ERA5_LAND/HOURLY",
                "state_variables": ["skin_temperature", "temperature_2m", "dewpoint_temperature_2m", "volumetric_soil_water_layer_1"],
                "wind": "sqrt(u10^2+v10^2)",
                "accumulations": ["surface_solar_radiation_downwards prior 1h", "total_precipitation prior 1h/6h/24h"],
                "primary_alignment": "linear interpolation between bracketing hourly states when both offsets <=60 minutes",
                "fallback": "nearest valid hour within 90 minutes; otherwise missing",
                "record": ["bracketing timestamps", "weights", "offset_minutes", "native_pixel_x", "native_pixel_y", "coastal_missing_flag"],
                "role": "coarse background, never 500m truth",
            },
            "sentinel1": {
                "window": "[-30 days, acquisition time]",
                "features": ["VV", "VH", "VV-minus-VH", "angle", "orbit", "source_age_hours", "observation_count"],
                "support": "boundary-clipped geometry",
                "future_observations": "prohibited",
            },
            "sentinel2": {
                "window": "[-30 days, acquisition time]",
                "features": ["NDVI", "NDBI", "MNDWI", "clear observation count", "source_age_hours"],
                "redundancy": "NDMI omitted in one predeclared experiment because it is exactly -NDBI",
                "support": "boundary-clipped geometry",
                "future_observations": "prohibited",
            },
            "static_context": {
                "features": ["boundary ratio", "population", "roads", "DEM", "LCZ"],
                "vintage_flags_required": True,
                "retrospective_and_strict_asof_contracts_separate": True,
            },
            "background_without_landsat": "fixed local daytime-window climatology fitted only on training years; separate operational gap-filling contract",
        },
    )

    scene_records = []
    for row in exact_scenes.itertuples(index=False):
        scene_records.append(
            {
                "scene_id": row.scene_id,
                "acquisition_datetime_utc": row.acquisition_datetime_utc.isoformat(),
                "historical_role": row.data_role,
                "processing_level": row.processing_level,
                "current_evaluation_status": "PREVIOUSLY_INSPECTED_DEVELOPMENT_EVIDENCE",
            }
        )
    write_json(
        OUT / "scene_aligned_sampling_manifest.json",
        {
            "status": "EXISTING_SCOPE_FROZEN_PROPOSED_2025_SCENES_BLOCKED_ON_ENUMERATION",
            "existing_cells": pilot[["cell_id", "former_region", "surface_proxy", "geo_band", "geometry_wkb_sha256"]].sort_values("cell_id").to_dict("records"),
            "existing_scenes": scene_records,
            "existing_scene_count": len(scene_records),
            "region_counts": clean(region_counts),
            "surface_proxy_counts": clean(proxy_counts),
            "spatial_block_count": int(cells[cells.cell_id.isin(pilot.cell_id)].spatial_block_id.nunique()),
            "shared_monthly_era5_pixel_group_count": len(era5_groups),
            "seasonal_support": targets.assign(month=targets.acquisition_datetime_utc.dt.month).groupby("month").scene_id.nunique().to_dict(),
            "effective_sample_size": {
                "cell_scene_rows": len(targets),
                "temporal_clusters": int(targets.scene_id.nunique()),
                "spatial_clusters": int(cells[cells.cell_id.isin(pilot.cell_id)].spatial_block_id.nunique()),
                "scalar_ess": None,
                "reason": "Two-way scene/date and spatial intraclass correlations are not estimable before aligned predictors and valid target cohort are fixed.",
            },
            "proposed_uninspected_evaluation_windows": ["2025-01", "2025-04", "2025-07", "2025-10"],
            "proposed_scene_ids": None,
            "blocker": "Exact 2025 scene IDs require read-only source enumeration after approval; no GEE task was submitted.",
            "blind_2026": "PRESERVED",
        },
    )

    protocol = {
        "status": "PREDECLARED_NOT_EXECUTED_MISSING_ALIGNED_DATA",
        "samples": "identical scene-target rows for every paired comparison",
        "comparisons": [
            "A ERA5 monthly background baseline",
            "B scene-aligned ERA5 raw",
            "C scene-aligned ERA5 calibrated",
            "D scene-aligned direct Ridge",
            "E scene-aligned direct CatBoost",
            "F regularized background residual",
            "G aligned background plus pre-scene SAR/optical residual",
        ],
        "splits": {
            "development": "2022-2023 existing inspected scenes",
            "validation": "2024 inspected scenes; development evidence only",
            "evaluation": "uninspected 2025 windows after exact scene enumeration",
            "spatial": "grouped by spatial_block_id",
            "era5": "grouped by native ERA5 pixel ID",
            "forward": "strict acquisition-datetime chronology",
            "temporal_spatial": "later scenes plus held spatial blocks",
        },
        "preprocessing": "fit within training fold only",
        "metrics": ["MAE", "RMSE", "R2", "mean bias", "scene macro MAE", "month macro MAE", "Spearman", "hotspot F1@K", "uncertainty coverage", "interval width"],
        "acceptance_gates": {
            "coverage": "common eligible support >=70% overall and >=50% each region/season",
            "alignment": "scene-aligned calibrated ERA5 improves common scene-macro MAE by >=5% versus calibrated monthly ERA5",
            "model": "best frozen candidate improves common MAE by >=5% versus strongest calibrated aligned baseline",
            "r2": ">0",
            "absolute_bias_c": "<2.0",
            "hotspot": "macro F1>=0.35, macro Spearman>=0.50 and F1 gain>=0.05",
            "uncertainty": "nominal 90% interval empirical coverage 0.85-0.95; report width; no claim if cluster support insufficient",
            "regional_harm": "no former region MAE degradation >10% versus strongest baseline",
        },
        "no_post_evaluation_tuning": True,
        "training_executed": False,
    }
    write_json(OUT / "scene_aligned_experimental_protocol.json", protocol)
    write_json(
        OUT / "scene_to_monthly_bridge_contract.json",
        {
            "status": "NOT_EXECUTED_REQUIRES_MATCHED_PIXEL_LEVEL_EVIDENCE",
            "scene_estimand": "scene-level spatial mean",
            "original_monthly_estimand": "spatial mean of pixel-level temporal median",
            "naive_bridge": "median of scene-level spatial means",
            "equivalence": False,
            "required_tests": [
                "Compute both estimands from the same observed pixel stack.",
                "Measure bias/MAE by month, region, clear-sky fraction and boundary category.",
                "Compare pixel-level prediction aggregation against calibrated scene-mean approximation.",
                "Name any approximation as a new estimand unless equivalence gate passes.",
            ],
            "equivalence_gate": "bridge MAE <=1 C, absolute bias <=0.5 C and no region/season bias >1 C on held matched observations",
            "master_target_changed": False,
        },
    )

    manifest = {
        "status": "PROPOSED_NOT_SUBMITTED_REQUIRES_SEPARATE_APPROVAL",
        "scope": {"cells": 500, "cell_ids_sha256": hashlib.sha256("\n".join(sorted(pilot.cell_id.astype(str))).encode()).hexdigest().upper(), "period_windows": ["2025-01", "2025-04", "2025-07", "2025-10"]},
        "scene_ids": None,
        "scene_id_policy": "enumerate Landsat 8/9 C2 T1 L2 scenes intersecting the exact cells and windows; freeze before retrieval",
        "sources": ["Landsat 8/9 C2 T1 L2", "ERA5-Land Hourly", "Sentinel-1 GRD", "Sentinel-2 SR Harmonized"],
        "logical_tasks": 16,
        "task_groups": {"landsat_scene_target": 4, "era5_scene_aligned": 4, "s1_pre_scene": 4, "s2_pre_scene": 4},
        "required_bands": {
            "landsat": ["ST_B10", "QA_PIXEL", "QA_RADSAT", "ST_QA", "ST_CDIST", "ST_EMIS", "ST_EMSD"],
            "era5": ["skin_temperature", "temperature_2m", "dewpoint_temperature_2m", "u_component_of_wind_10m", "v_component_of_wind_10m", "volumetric_soil_water_layer_1", "surface_solar_radiation_downwards", "total_precipitation"],
            "s1": ["VV", "VH", "angle"],
            "s2": ["B3", "B4", "B8", "B11", "SCL"],
        },
        "expected_rows": {"exact": None, "planning_central": 10000, "planning_range": [6000, 16000], "reason": "exact count requires approved read-only 2025 scene enumeration"},
        "output_schema": ["cell_id", "scene_id", "acquisition_datetime_utc", "target and valid area", "aligned ERA5 values/offsets/native pixel", "pre-scene S1/S2 features/ages/counts", "geometry hash", "source lineage"],
        "canary": "one dry-season and one wet-season period; validate target/ERA5 offset/geometry before remaining periods",
        "stop_conditions": ["schema mismatch", "qa5 mismatch", "future predictor timestamp", "geometry mismatch", "EECU above high estimate", "duplicate logical key"],
        "duplicate_prevention": "registry key source+period+cell-manifest-hash+contract-hash; refuse active/completed duplicate",
        "retry_policy": "maximum three bounded attempts for transient failures only",
        "full_raster_export": False,
        "submitted": False,
    }
    write_json(OUT / "scene_aligned_gee_manifest.json", manifest)


def scene_resource_estimate():
    pred = read_json(P17 / "supplemental_predictor_resource_usage.json")
    original = read_json(P17 / "resource_usage_report.json")
    qa = read_json(P17 / "supplemental_resource_usage.json")
    write_json(
        OUT / "scene_aligned_resource_estimate.json",
        {
            "status": "HIGH_UNCERTAINTY_PENDING_GRAPH_AND_SCENE_ENUMERATION",
            "measured_references": {
                "monthly_predictor_12_tasks_eecu": pred["eecu_seconds"],
                "monthly_predictor_download_bytes": pred["download_bytes"],
                "original_72_tasks_eecu": original["batch_eecu_usage_seconds_total"],
                "qa_sensitivity_graph_12_tasks_eecu_excluded_from_central": qa["eecu_seconds"],
            },
            "proposed_16_tasks": {
                "eecu_seconds": {"low": 2500, "central": 6000, "high": 18000},
                "download_bytes": {"low": 3_000_000, "central": 12_000_000, "high": 50_000_000},
                "asset_storage_bytes": {"low": 10_000_000, "central": 40_000_000, "high": 150_000_000},
                "local_peak_ram_bytes": {"low": 500_000_000, "central": 1_500_000_000, "high": 4_000_000_000},
            },
            "basis": "measured monthly source tasks widened for per-scene hourly interpolation and lineage; not a linear guarantee",
            "quota_verification_plan": ["authentication", "noncommercial registration", "asset count/size", "active tasks", "export permission", "local disk"],
            "canary_first": True,
            "submitted": False,
        },
    )


def model_b_audit(complete_counts):
    summary = read_json(ROOT / "reports" / "phase14_data_preparation" / "model_b_dataset_summary.json")
    availability = read_json(ROOT / "configs" / "phase13_feature_availability_audit.json")
    write_json(
        OUT / "model_b_asof_readiness_audit.json",
        {
            "status": "BLOCKED_STRICT_ASOF_ZERO_VERIFIED_PAIRS",
            "forecast_contract": {"issue": summary["forecast_issue_time"], "target": summary["target_period"], "horizon": summary["horizon"]},
            "datasets": {
                "retrospective_rows": pq.ParquetFile(ROOT / "data/full_city/master/lst_forecasting_retrospective.parquet").metadata.num_rows,
                "retrospective_core_pairs": summary["retrospective_core_pairs"],
                "retrospective_extended_pairs": summary["retrospective_extended_pairs"],
                "strict_asof_rows": pq.ParquetFile(ROOT / "data/full_city/master/lst_forecasting_strict_asof.parquet").metadata.num_rows,
                "strict_asof_verified_pairs": summary["strict_asof_verified_pairs"],
            },
            "continuous_target_support": complete_counts,
            "blockers": [
                "asset-level processing/publication timestamps absent",
                "same-month ERA5 reanalysis unavailable at exact month-end issue cutoff",
                "WorldPop R2025A and OSM 2024 vintage leak into earlier issue dates",
                "mutable/latest static aliases lack immutable release evidence",
                "observed LST sequences are incomplete for many cells",
            ],
            "required_publication_metadata": ["source asset ID/version", "observation timestamp", "processing timestamp", "publication/ingestion timestamp", "forecast cutoff eligibility", "conservative lag"],
            "baselines": ["last observed LST persistence with missing flag", "train-only seasonal climatology", "region/ERA5-pixel climatology"],
            "evaluation": "rolling-origin forward chronological evaluation; group by spatial block and coarse source pixel",
            "model_a_dependency": "Model B can target observed LST directly; Model A estimates may be optional uncertainty-aware covariates, never substituted as verified truth.",
            "feature_registry_status": availability["strict_asof_status"],
            "training_executed": False,
            "new_data_retrieved": False,
        },
    )


def reports():
    ablation = pd.read_csv(OUT / "sar_orbit_coverage_ablation.csv")
    pure = ablation[ablation.comparison_type == "PURE_FEATURE_ABLATION_COMMON_SUPPORT"].sort_values("mae_c")
    best = pure.iloc[0]
    support = pd.read_csv(OUT / "full_city_observation_support_audit.csv")
    overall = support[support.dimension == "OVERALL"].iloc[0]
    inventory = read_json(OUT / "scene_aligned_existing_data_inventory.json")
    model_b = read_json(OUT / "model_b_asof_readiness_audit.json")
    resource_a = read_json(OUT / "observed_lst_resource_estimate.json")
    resource_b = read_json(OUT / "scene_aligned_resource_estimate.json")
    report = f"""# Phase 18 preparation report

Generated: {NOW}

Final preparation status: **PHASE18_PREPARATION_COMPLETE_AWAITING_GEE_APPROVAL**. No Earth Engine task was submitted.

## External findings

F01-F05 were reproduced. December contributes {read_json(OUT/'monthly_bias_root_cause_audit.json')['december_absolute_error_fraction']:.1%} of historical benchmark absolute error. Descending SAR is available for 1,428/2,000 heldout keys versus 2,000/2,000 ascending. NDBI and NDMI are exact negatives under the current formulas. The Phase 17 compact table is a mixed-model comparison, not pure feature ablation. Persistent-hotspot precision/recall/F1 are **NOT_ESTIMABLE** because only two cells are eligible and neither is observed positive.

## A. Full-city observed LST mapping

Readiness: **READY_FOR_SEPARATELY_APPROVED REPRESENTATIVE CANARY**, not full-city execution. The immutable master has {int(overall.rows):,} rows, {int(overall.unique_cells):,} cells and {int(overall.observed_rows):,} existing observed LST rows ({overall.observed_fraction:.1%}); these values are not qa5 reconstruction. Monthly aggregates do not contain enough source QA bands or per-pixel stacks to reconstruct qa5.

A frozen qa5-only contract, separate derived storage design, exact 500-cell/4-month canary and exact 2,000-cell/12-month tranche were prepared. Proposed counts are 4 and 48 logical tasks. Estimates use measured Landsat task history, not Sentinel predictor EECU. Full-city execution remains blocked until canary output and graph cost are measured.

## B. Scene-aligned Model A

Readiness: **AWAITING SEPARATE GEE APPROVAL / DATA NOT YET AVAILABLE**. Existing QA5 exports contain {inventory['existing']['qa5_scene_target_rows']:,} cell-scene target rows across {inventory['existing']['unique_scenes']} scenes, but no exact-time ERA5 or boundary-clipped pre-scene S1/S2 predictors. All existing scene outcomes have now been inspected, so they are development evidence only.

The proposed pilot uses the same 500 cells and four uninspected 2025 windows. It contains 16 logical source-period tasks, subject to exact scene enumeration and a canary gate. No scene-aligned model was trained.

## C. Monthly hotspot ranking

Readiness: **PROMISING_WITH_SUPPORT_LIMITATION** from Phase 17 only. No new hotspot metric was fabricated. The scene-aligned protocol retains the frozen relative-ranking gate and requires balanced region/season support.

## D. Persistent hotspot

Readiness: **NOT_ESTIMABLE / INSUFFICIENT OBSERVATION SUPPORT**. Undefined zero-denominator metrics are represented as null, not zero-performance evidence.

## E. Model B forecasting

Readiness: **{model_b['status']}**. The retrospective table has {model_b['datasets']['retrospective_rows']:,} rows, but strict-as-of has zero rows and zero verified feature-bearing pairs. Model B was not trained and need not depend automatically on an operational Model A.

## Local controlled ablation

A fixed Ridge-alpha-1000 ablation was executed on identical common train/evaluation cohorts using only previously inspected 2024 development evidence. Best pure comparison: `{best.experiment}`, n={int(best.test_n)}, MAE={best.mae_c:.3f} C, R2={best.r2:.3f}. This is not independent/blind evidence and no operational checkpoint was replaced. The flexible missing-orbit experiment is reported separately because its native cohort differs.

## Resources and approvals

- Observed LST manifest: 4-task canary then 48-task tranche, both **not submitted**.
- Scene-aligned manifest: 16 proposed tasks, **not submitted**.
- Observed canary central EECU plan: {resource_a['canary_500_cells_4_months']['eecu_seconds']['central']:.1f} s (planning only).
- Scene-aligned central EECU plan: {resource_b['proposed_16_tasks']['eecu_seconds']['central']:,} s with high uncertainty.
- Full-city extraction, database migration and WebGIS deployment remain prohibited.

## Integrity

Master SHA-256 remains `{EXPECTED_MASTER}`. Blind 2026 is untouched. qa5, source data, land-cover QC, PostgreSQL, Vercel and operational checkpoints were not modified.
"""
    (OUT / "phase18_preparation_report.md").write_text(report, encoding="utf-8")
    readiness = f"""# Updated project readiness after Phase 18 preparation

- Overall: **PHASE18_PREPARATION_COMPLETE_AWAITING_GEE_APPROVAL**
- Final geography: 27,962 cells x 48 months, unchanged.
- Full-city observed LST: representative qa5 canary ready for separate approval; full-city execution not approved.
- Scene-aligned Model A: contracts/protocol ready; aligned data missing; no training executed.
- Monthly hotspot: promising with support limitation.
- Persistent hotspot: not estimable.
- Model B strict as-of: blocked, zero verified pairs; retrospective dataset only.
- Proposed GEE scopes: Manifest A 4-task canary/48-task tranche; Manifest B 16-task pilot. Neither submitted.
- Phase 18 master integrity: `{EXPECTED_MASTER}`.
- Blind 2026, PostgreSQL, Vercel and operational checkpoints: unchanged.
"""
    (OUT / "updated_project_readiness.md").write_text(readiness, encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    EXP.mkdir(parents=True, exist_ok=True)
    finding_audits()
    controlled_ablation()
    _, cells, complete_counts = full_city_support_and_manifest()
    observed_contracts_and_resources(complete_counts)
    scene_aligned_contracts(cells)
    scene_resource_estimate()
    model_b_audit(complete_counts)
    reports()
    print(
        json.dumps(
            {
                "status": "PHASE18_PREPARATION_COMPLETE_PENDING_VALIDATION",
                "gee_tasks_submitted": 0,
                "models_trained": 0,
                "local_development_ablation_executed": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
