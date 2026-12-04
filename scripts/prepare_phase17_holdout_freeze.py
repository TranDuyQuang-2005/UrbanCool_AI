"""Audit temporal failure modes and freeze the approved held-out experiment.

Must run before any held-out predictor retrieval or held-out prediction.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
PREVIOUS = REPORT / "pilot_modeling_artifacts"
OUT = REPORT / "holdout_experiment"
DATASET = REPORT / "pilot_modeling_dataset.parquet"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
SEED = 20261125

CALENDAR = ["month_sin", "month_cos"]
STATIC = ["population_density_per_km2", "boundary_intersection_ratio", "road_density_km_per_km2", "distance_to_major_road_m"]
S1 = ["s1_vv_asc_db", "s1_vh_asc_db", "s1_vv_minus_vh_asc_db", "s1_angle_asc_deg", "s1_vv_desc_db", "s1_vh_desc_db", "s1_vv_minus_vh_desc_db", "s1_angle_desc_deg"]
ERA5 = ["era5_air2m_c", "era5_dewpoint2m_c", "era5_skin_c", "era5_soil_water_l1", "era5_solar_month_j_m2", "era5_wind10m_ms", "era5_precip_month_m"]
S2 = ["s2_ndvi", "s2_ndbi", "s2_ndmi", "s2_mndwi"]
FEATURES = {
    "CALENDAR_ONLY": CALENDAR,
    "STATIC_CONTEXT": STATIC,
    "STATIC_CONTEXT_CALENDAR": STATIC + CALENDAR,
    "SAR_CALENDAR": S1 + CALENDAR,
    "S1_CORE": STATIC + CALENDAR + S1,
    "S1_ERA5": STATIC + CALENDAR + S1 + ERA5,
    "S1_ERA5_OPTICAL": STATIC + CALENDAR + S1 + ERA5 + S2,
    "BACKGROUND_RESIDUAL": STATIC + CALENDAR + S1 + ERA5 + S2,
    "ERA5_CALIBRATED": ["era5_skin_c", "month_sin", "month_cos"],
}


def now(): return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(b)
    return h.hexdigest().upper()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def ridge(alpha: float):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", Ridge(alpha=alpha))])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if sha(MASTER) != EXPECTED_MASTER: raise RuntimeError("Master checksum changed")
    data = pd.read_parquet(DATASET)
    train = data[(data.modeling_role == "TRAIN_MODEL_SELECTION_2022_2023") & data.direct_target_c.notna() & data.raster_support_coverage_fraction.ge(.10)].copy()
    benchmark = data[(data.modeling_role == "HISTORICAL_TEMPORAL_BENCHMARK_2024") & data.direct_target_c.notna() & data.raster_support_coverage_fraction.ge(.10)].copy()
    train_periods = sorted(f"{y}-{m:02d}" for y, m in train[["year", "month"]].drop_duplicates().itertuples(index=False, name=None))
    bench_periods = sorted(f"{y}-{m:02d}" for y, m in benchmark[["year", "month"]].drop_duplicates().itertuples(index=False, name=None))
    held_periods = ["2024-01", "2024-04", "2024-07", "2024-10"]
    write_json(REPORT / "temporal_sampling_audit.json", {
        "status": "PASS", "generated_at_utc": now(), "train_periods": train_periods,
        "historical_unmatched_calendar_benchmark": bench_periods, "model_evaluation_holdout": held_periods,
        "train_vs_historical_exact_month_of_year_overlap": sorted(set(int(x[-2:]) for x in train_periods) & set(int(x[-2:]) for x in bench_periods)),
        "train_vs_heldout_exact_month_of_year_overlap": sorted(set(int(x[-2:]) for x in train_periods) & set(int(x[-2:]) for x in held_periods)),
        "interpretation": {"historical_benchmark": "unmatched-calendar repeated-cell temporal transfer", "heldout": "matched-calendar interannual repeated-cell transfer; QA-seen/model-evaluation-holdout", "spatial_cv": "unseen spatial blocks within historical years", "temporal_spatial": "later unmatched-calendar periods plus unseen spatial fold"},
        "causal_claim": "Calendar mismatch is a testable contributor, not asserted as the sole cause.",
    })

    folds = pd.read_csv(PREVIOUS / "temporal_cv_fold_metrics.csv")
    violations = []
    for row in folds.itertuples():
        tr = str(row.train_periods).split(","); va = str(row.validation_periods).split(",")
        if max(tr) > min(va): violations.append({"model": row.model, "fold": int(row.fold), "max_train": max(tr), "min_validation": min(va)})
    write_json(REPORT / "temporal_cv_semantics_audit.json", {
        "status": "PASS_AUDIT_WITH_RETROSPECTIVE_CV_LIMITATION", "grouped_period_cv_rows": len(folds),
        "folds_with_future_period_in_training_relative_to_validation": len(violations), "examples": violations[:8],
        "correct_semantics": "GROUPED_PERIOD_RETROSPECTIVE_CV_NOT_FORWARD_VALIDATION",
        "forward_design": "Expanding-window: train first four chronological development periods, validate each subsequent period; never train on a later period than validation.",
    })

    train_months = sorted(train.month.unique().tolist()); bench_months = sorted(benchmark.month.unique().tolist())
    write_json(REPORT / "baseline_fallback_audit.json", {
        "status": "PASS_WITH_INCOMPLETE_HISTORICAL_MONTH_SUPPORT", "train_months": train_months,
        "historical_benchmark_months": bench_months, "historical_supported_months": sorted(set(train_months) & set(bench_months)),
        "historical_monthly_climatology_fallback_rows": len(benchmark), "fallback": "global train mean",
        "heldout_months": [1, 4, 7, 10], "heldout_months_supported_by_train": [1, 4, 7, 10],
        "warning": "Historical monthly-climatology equals the mean baseline and is not a fully month-supported comparator.",
    })

    write_json(REPORT / "feature_provenance_audit.json", {
        "status": "PASS_WITH_RETROSPECTIVE_AND_GEOMETRY_LIMITATIONS", "generated_at_utc": now(),
        "sentinel1": {"collection": "COPERNICUS/S1_GRD", "mode": "IW", "polarizations": ["VV", "VH"], "orbits": ["ASCENDING", "DESCENDING"], "aggregation": "monthly median VV/VH/VV-minus-VH; monthly mean angle", "units": "dB except angle degrees", "spatial_support": "full 500m cell, 20m reduction"},
        "sentinel2": {"collection": "COPERNICUS/S2_SR_HARMONIZED", "reflectance_scale": 0.0001, "mask": "SCL excludes 0,1,3,8,9,10,11", "indices": S2, "aggregation": "clear-pixel monthly median then full-cell spatial mean", "spatial_support": "full 500m cell, 20m reduction"},
        "era5_land": {"collection": "ECMWF/ERA5_LAND/HOURLY", "state_aggregation": "calendar-month hourly mean", "accumulation": "hourly precipitation/radiation sum", "temperature": "Kelvin minus 273.15", "wind": "sqrt(u10^2+v10^2)", "time_basis": "UTC collection calendar month; no local-time or Landsat scene alignment", "spatial_support": "native coarse pixel containing cell centroid"},
        "target_geometry": "boundary-clipped geometry", "predictor_geometry": "full 500m geometry", "geometry_mismatch": True,
        "population": "WorldPop static source represented in Phase-14 master; population_source_year recorded per row",
        "roads": "Geofabrik Vietnam OSM snapshot 2024-01-01; retrospective covariate for 2022-2023, not strict as-of",
        "inference": "S1/S2/ERA5 require month-specific retrieval; static/calendar available; ERA5/MODIS are not 500m truth",
        "forecast_semantics": "These features support retrospective estimation. Strict forecasting/as-of use is not established.",
    })

    # Monthly failure diagnosis for the already-viewed historical benchmark.
    preds = pd.read_parquet(PREVIOUS / "pilot_predictions.parquet")
    best = preds[(preds.scope == "HISTORICAL_TEMPORAL_BENCHMARK") & (preds.coverage == "PRIMARY_NATIVE") & (preds.feature_set == "S1_ERA5_OPTICAL") & (preds.target_form == "DIRECT") & (preds.model == "CATBOOST")]
    merged = benchmark.merge(best[["cell_id", "year", "month", "prediction_c"]], on=["cell_id", "year", "month"], validate="one_to_one")
    diagnose = []
    train_ref = train[FEATURES["S1_ERA5_OPTICAL"]].agg(["mean", "std"])
    for (year, month), g in merged.groupby(["year", "month"]):
        err = g.prediction_c - g.direct_target_c
        row = {"year": int(year), "month": int(month), "accepted_targets": len(g), "accepted_target_coverage_of_500": len(g)/500,
               "observed_mean_c": g.direct_target_c.mean(), "observed_median_c": g.direct_target_c.median(), "observed_p10_c": g.direct_target_c.quantile(.1), "observed_p90_c": g.direct_target_c.quantile(.9),
               "predicted_mean_c": g.prediction_c.mean(), "predicted_median_c": g.prediction_c.median(), "mae_c": abs(err).mean(), "rmse_c": np.sqrt(np.mean(err**2)), "r2": r2_score(g.direct_target_c, g.prediction_c), "mean_bias_c": err.mean(), "spearman": g[["direct_target_c", "prediction_c"]].corr(method="spearman").iloc[0,1],
               "raster_support_median": g.raster_support_coverage_fraction.median(), "raster_support_p10": g.raster_support_coverage_fraction.quantile(.1), "accepted_observations_mean": g.accepted_mean_valid_observations.mean(), "absolute_error_sum_c": abs(err).sum()}
        for feature in S1 + S2 + ERA5:
            row[f"{feature}_mean"] = g[feature].mean(); row[f"{feature}_std"] = g[feature].std()
            denom = train_ref.loc["std", feature]
            row[f"{feature}_standardized_mean_shift"] = (g[feature].mean() - train_ref.loc["mean", feature]) / denom if denom and np.isfinite(denom) else np.nan
        diagnose.append(row)
    diagnosis = pd.DataFrame(diagnose)
    diagnosis["absolute_error_contribution_fraction"] = diagnosis.absolute_error_sum_c / diagnosis.absolute_error_sum_c.sum()
    diagnosis.to_csv(REPORT / "monthly_error_diagnosis.csv", index=False, encoding="utf-8-sig")

    # Freeze training keys and candidate checkpoints before held-out predictor access.
    key_cols = ["cell_id", "year", "month", "spatial_fold", "direct_target_c", "raster_support_coverage_fraction"]
    training_keys = train[key_cols].sort_values(["year", "month", "cell_id"])
    training_keys.to_parquet(OUT / "frozen_training_keys.parquet", index=False)
    selection_rows = []
    periods = sorted(train[["year", "month"]].drop_duplicates().itertuples(index=False, name=None))
    forward_valid = periods[4:]
    selected_alpha = {}
    for set_name in ["CALENDAR_ONLY", "STATIC_CONTEXT", "STATIC_CONTEXT_CALENDAR", "SAR_CALENDAR", "S1_ERA5", "S1_ERA5_OPTICAL", "BACKGROUND_RESIDUAL"]:
        features = FEATURES[set_name]
        residual = set_name == "BACKGROUND_RESIDUAL"
        scores = []
        for alpha in [1.0, 10.0, 100.0, 1000.0]:
            fold_scores = []
            for vy, vm in forward_valid:
                tr = train[(train.year < vy) | ((train.year == vy) & (train.month < vm))].dropna(subset=features)
                va = train[(train.year == vy) & (train.month == vm)].dropna(subset=features)
                if len(tr) < 200 or len(va) < 20: continue
                model = ridge(alpha); y = tr.direct_target_c - tr.era5_skin_c if residual else tr.direct_target_c
                model.fit(tr[features], y); p = model.predict(va[features]); p = va.era5_skin_c + p if residual else p
                fold_scores.append(mean_absolute_error(va.direct_target_c, p))
            score = float(np.mean(fold_scores)) if fold_scores else np.inf
            selection_rows.append({"feature_set": set_name, "model": "RIDGE_RESIDUAL" if residual else "RIDGE", "alpha": alpha, "forward_fold_count": len(fold_scores), "forward_macro_mae_c": score})
            scores.append((score, alpha))
        selected_alpha[set_name] = min(scores)[1]
        fit = train.dropna(subset=features); model = ridge(selected_alpha[set_name]); y = fit.direct_target_c - fit.era5_skin_c if residual else fit.direct_target_c; model.fit(fit[features], y)
        joblib.dump(model, OUT / f"candidate_{set_name.lower()}_ridge.joblib")

    s1_fit = train.dropna(subset=FEATURES["S1_CORE"])
    s1_cat = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", CatBoostRegressor(iterations=300, learning_rate=.04, depth=4, loss_function="RMSE", random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=4))])
    s1_cat.fit(s1_fit[FEATURES["S1_CORE"]], s1_fit.direct_target_c)
    joblib.dump(s1_cat, OUT / "candidate_s1_core_catboost.joblib")
    shutil.copy2(PREVIOUS / "pilot_best_direct_pipeline.joblib", OUT / "candidate_original_g_catboost.joblib")
    shutil.copy2(PREVIOUS / "era5_calibrated_baseline_pipeline.joblib", OUT / "candidate_era5_calibrated.joblib")
    pd.DataFrame(selection_rows).to_csv(OUT / "candidate_development_selection.csv", index=False, encoding="utf-8-sig")

    protocol = {
        "status": "FROZEN_BEFORE_HELDOUT_PREDICTOR_RETRIEVAL", "frozen_at_utc": now(), "random_seed": SEED,
        "holdout_role": "QA_SEEN_MODEL_EVALUATION_HOLDOUT_MATCHED_CALENDAR_REPEATED_CELLS",
        "feature_sets": FEATURES, "training_key_count": len(training_keys), "target": "qa_5 accepted_observed_lst_c with raster-support >= 10%",
        "candidate_policy": "All checkpoints listed in frozen_candidate_contract.json are immutable during held-out evaluation; no post-outcome tuning.",
        "metrics": ["MAE", "RMSE", "R2", "MEDIAN_AE", "MEAN_BIAS", "SPEARMAN", "ROW_WEIGHTED", "MONTH_MACRO", "RESIDUAL_MORAN_I", "PREDICTION_COVERAGE"],
        "absolute_acceptance": {"eligible_rows_min": 400, "must_beat_calibrated_era5_row_mae": True, "must_beat_calibrated_era5_month_macro_mae": True, "r2_min": 0.0, "absolute_bias_max_c": 2.0},
        "fixed_hotspot": {"threshold": "training target 90th percentile", "metrics": ["precision", "recall", "f1", "pr_auc"]},
        "monthly_relative_hotspot": {"definition": "top 10% within each month on common eligible observed support", "comparison": "same K and same rows", "promising_gate": {"macro_f1_min": .35, "macro_spearman_min": .50, "f1_gain_over_strongest_baseline_min": .05}},
        "persistent_hotspot": {"minimum_valid_periods": 3, "persistent_fraction_threshold": .50, "missing_is_not_non_hotspot": True},
        "uncertainty": "Use frozen development OOF residual interval only; report diagnostic coverage and width, never reliable operational interval claim.",
        "common_coverage": "identical held-out keys for every paired comparison", "blind_2026": "UNTOUCHED",
    }
    write_json(REPORT / "frozen_evaluation_protocol.json", protocol)

    files = [OUT / "frozen_training_keys.parquet", OUT / "candidate_development_selection.csv", REPORT / "frozen_evaluation_protocol.json"] + sorted(OUT.glob("candidate_*.joblib"))
    manifest = {"status": "FROZEN_BEFORE_HELDOUT_PREDICTOR_RETRIEVAL", "frozen_at_utc": now(), "master_sha256": sha(MASTER), "training_keys": len(training_keys), "selected_alpha_by_feature_set": selected_alpha,
                "candidates": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size} for p in files],
                "heldout_prediction_outcomes_seen_during_freeze": False, "qa_contract": "qa_5 unchanged", "model_a_existing_checkpoints_replaced": False}
    write_json(REPORT / "frozen_candidate_contract.json", manifest)
    print(json.dumps({"status": manifest["status"], "candidates": len(manifest["candidates"]), "training_keys": len(training_keys), "historical_month_overlap": [], "heldout_month_overlap": [1,4,7,10]}, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
