"""Run the locked Phase-17 DEVELOPMENT_ONLY_EXPERIMENT.

The script consumes only locally reconciled Phase-17 artifacts.  It does not
access Earth Engine, does not touch 2026, and does not replace Model-A/B assets.
"""
from __future__ import annotations

import json
import math
import os
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
OUT = REPORT / "pilot_modeling_artifacts"
DATASET = REPORT / "pilot_modeling_dataset.parquet"
CONTRACT = REPORT / "pilot_model_feature_contract.json"
PROTOCOL = REPORT / "pilot_experimental_protocol.json"
READINESS = REPORT / "pilot_modeling_readiness.json"
SEED = 20261125
TRAIN_ROLE = "TRAIN_MODEL_SELECTION_2022_2023"
BENCH_ROLE = "HISTORICAL_TEMPORAL_BENCHMARK_2024"
PRIMARY = "S1_ERA5_OPTICAL"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_json(path: Path, obj: object) -> None:
    def clean(v):
        if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)): return [clean(x) for x in v]
        if isinstance(v, np.integer): return int(v)
        if isinstance(v, np.floating): v = float(v)
        if isinstance(v, float) and not math.isfinite(v): return None
        if isinstance(v, np.bool_): return bool(v)
        return v
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float); pred = np.asarray(pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(pred)
    y = y[ok]; pred = pred[ok]
    if not len(y):
        return {k: np.nan for k in ["mae", "rmse", "r2", "median_ae", "mean_bias", "spearman_rho"]} | {"n": 0}
    rho = spearmanr(y, pred).statistic if len(y) > 2 else np.nan
    return {
        "n": int(len(y)), "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)) if len(y) > 1 else np.nan,
        "median_ae": float(median_absolute_error(y, pred)),
        "mean_bias": float(np.mean(pred - y)), "spearman_rho": float(rho),
    }


def estimator(name: str, params: dict) -> Pipeline:
    if name == "RIDGE":
        model = Ridge(alpha=params["alpha"])
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", model)])
    if name == "RANDOM_FOREST":
        model = RandomForestRegressor(random_state=SEED, n_jobs=4, **params)
    elif name == "LIGHTGBM":
        model = LGBMRegressor(random_state=SEED, n_jobs=4, verbosity=-1, **params)
    elif name == "XGBOOST":
        model = XGBRegressor(random_state=SEED, n_jobs=4, objective="reg:squarederror", tree_method="hist", verbosity=0, **params)
    elif name == "CATBOOST":
        model = CatBoostRegressor(random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=4, **params)
    else:
        raise KeyError(name)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


CANDIDATES = {
    "RIDGE": [{"alpha": 1.0}, {"alpha": 10.0}, {"alpha": 100.0}],
    "RANDOM_FOREST": [
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.7},
        {"n_estimators": 350, "max_depth": 12, "min_samples_leaf": 5, "max_features": 1.0},
    ],
    "LIGHTGBM": [
        {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 20},
        {"n_estimators": 350, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 30},
    ],
    "XGBOOST": [
        {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 3, "subsample": 0.8, "colsample_bytree": 0.8},
        {"n_estimators": 350, "learning_rate": 0.03, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8},
    ],
    "CATBOOST": [
        {"iterations": 300, "learning_rate": 0.04, "depth": 4, "loss_function": "RMSE"},
        {"iterations": 350, "learning_rate": 0.04, "depth": 6, "loss_function": "RMSE"},
    ],
}


def temporal_cv(frame: pd.DataFrame, features: list[str], name: str, params: dict, residual: bool = False):
    groups = frame.year.astype(str) + "-" + frame.month.astype(str).str.zfill(2)
    cv = GroupKFold(n_splits=4)
    pred = pd.Series(np.nan, index=frame.index, dtype=float)
    rows = []
    durations = []
    for fold, (tr_pos, va_pos) in enumerate(cv.split(frame, groups=groups), 1):
        tr = frame.iloc[tr_pos]; va = frame.iloc[va_pos]
        model = estimator(name, params)
        y_train = tr.direct_target_c - tr.era5_skin_c if residual else tr.direct_target_c
        start = time.perf_counter(); model.fit(tr[features], y_train); durations.append(time.perf_counter() - start)
        fold_pred = model.predict(va[features])
        if residual: fold_pred = va.era5_skin_c.to_numpy() + fold_pred
        pred.loc[va.index] = fold_pred
        rows.append({"fold": fold, "train_periods": ",".join(sorted(groups.iloc[tr_pos].unique())), "validation_periods": ",".join(sorted(groups.iloc[va_pos].unique())), **metrics(va.direct_target_c, fold_pred)})
    return pred, rows, float(sum(durations))


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str], name: str, params: dict, residual: bool = False):
    model = estimator(name, params)
    y = train.direct_target_c - train.era5_skin_c if residual else train.direct_target_c
    start = time.perf_counter(); model.fit(train[features], y); fit_seconds = time.perf_counter() - start
    start = time.perf_counter(); pred = model.predict(test[features]); infer_seconds = time.perf_counter() - start
    if residual: pred = test.era5_skin_c.to_numpy() + pred
    return model, pred, fit_seconds, infer_seconds


def add_predictions(store: list[pd.DataFrame], base: pd.DataFrame, pred: np.ndarray, **labels) -> None:
    part = base[["cell_id", "year", "month", "spatial_fold", "direct_target_c", "raster_support_coverage_fraction", "accepted_mean_valid_observations"]].copy()
    part["prediction_c"] = pred
    part["residual_c"] = part.prediction_c - part.direct_target_c
    for key, value in labels.items(): part[key] = value
    store.append(part)


def moran_knn(frame: pd.DataFrame, k: int = 4) -> dict:
    results = []
    for (year, month), group in frame.groupby(["year", "month"]):
        if len(group) < k + 2: continue
        xy = np.array([[int(x.split("_")[0]), int(x.split("_")[1])] for x in group.cell_id])
        r = group.residual_c.to_numpy(float); z = r - np.mean(r)
        dist = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2).astype(float)
        np.fill_diagonal(dist, np.inf)
        neighbours = np.argpartition(dist, kth=k-1, axis=1)[:, :k]
        numerator = sum(z[i] * z[j] for i in range(len(z)) for j in neighbours[i])
        denominator = float(np.sum(z * z)); w = len(z) * k
        value = (len(z) / w) * numerator / denominator if denominator else np.nan
        results.append({"year": int(year), "month": int(month), "n": len(group), "k": k, "morans_i": value})
    vals = [r["morans_i"] for r in results if np.isfinite(r["morans_i"])]
    return {"method": "k-nearest cells in grid-index space, row-standardized directed weights", "by_month": results, "mean_morans_i": float(np.mean(vals)) if vals else None}


def main() -> int:
    readiness = json.loads(READINESS.read_text(encoding="utf-8"))
    if readiness["status"] != "DEVELOPMENT_ONLY_MODELING_AUTHORIZED":
        raise RuntimeError("Development-only modeling gate is not authorized")
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if contract["contract_status"] != "LOCKED_BEFORE_TRAINING" or protocol["protocol_status"] != "LOCKED_BEFORE_TRAINING":
        raise RuntimeError("Feature contract/protocol not locked")
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(DATASET)
    if data.year.max() > 2024 or len(data) != 8000:
        raise RuntimeError("Unexpected dataset scope")
    feature_sets = contract["feature_sets"]
    primary_features = feature_sets[PRIMARY]
    train = data[data.modeling_role.eq(TRAIN_ROLE) & data[f"eligible_{PRIMARY.lower()}"]].copy()
    benchmark = data[data.modeling_role.eq(BENCH_ROLE) & data[f"eligible_{PRIMARY.lower()}"]].copy()
    if len(train) < 1000 or len(benchmark) < 500:
        raise RuntimeError("Insufficient locked primary feature coverage")

    process = psutil.Process(os.getpid())
    initial_ram = process.memory_info().rss
    peak_ram = initial_ram
    total_start = time.perf_counter()
    tuning_rows = []
    selected = {}
    temporal_cv_predictions = {}
    temporal_cv_folds = []
    for model_name, candidates in CANDIDATES.items():
        best = None
        for candidate_id, params in enumerate(candidates, 1):
            pred, folds, duration = temporal_cv(train, primary_features, model_name, params)
            score = metrics(train.direct_target_c, pred)
            tuning_rows.append({"model": model_name, "candidate_id": candidate_id, "params_json": json.dumps(params, sort_keys=True), "fit_seconds": duration, **score})
            if best is None or score["mae"] < best[0]: best = (score["mae"], params, pred, folds)
            peak_ram = max(peak_ram, process.memory_info().rss)
        selected[model_name] = best[1]
        temporal_cv_predictions[model_name] = best[2]
        for row in best[3]: temporal_cv_folds.append({"model": model_name, **row})
    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(OUT / "training_history_temporal_tuning.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(temporal_cv_folds).to_csv(OUT / "temporal_cv_fold_metrics.csv", index=False, encoding="utf-8-sig")
    best_model_name = tuning.sort_values("mae").iloc[0].model
    best_params = selected[best_model_name]

    metric_rows = []
    prediction_parts = []
    resource_rows = []
    fitted_candidates = {}
    for model_name, params in selected.items():
        model, pred, fit_s, infer_s = fit_predict(train, benchmark, primary_features, model_name, params)
        fitted_candidates[model_name] = model
        m = metrics(benchmark.direct_target_c, pred)
        metric_rows.append({"scope": "HISTORICAL_TEMPORAL_BENCHMARK", "coverage": "PRIMARY_NATIVE", "feature_set": PRIMARY, "target_form": "DIRECT", "model": model_name, **m})
        resource_rows.append({"experiment": f"{PRIMARY}_{model_name}_DIRECT", "train_rows": len(train), "eval_rows": len(benchmark), "fit_seconds": fit_s, "inference_seconds": infer_s})
        add_predictions(prediction_parts, benchmark, pred, scope="HISTORICAL_TEMPORAL_BENCHMARK", coverage="PRIMARY_NATIVE", feature_set=PRIMARY, target_form="DIRECT", model=model_name)
        peak_ram = max(peak_ram, process.memory_info().rss)

    # Baselines on the exact primary benchmark support.
    ymean = float(train.direct_target_c.mean())
    baseline_preds = {"MEAN": np.full(len(benchmark), ymean), "ERA5_RAW": benchmark.era5_skin_c.to_numpy()}
    month_means = train.groupby("month").direct_target_c.mean()
    baseline_preds["MONTHLY_CLIMATOLOGY"] = benchmark.month.map(month_means).fillna(ymean).to_numpy()
    cell_means = train.groupby("cell_id").direct_target_c.mean()
    baseline_preds["CELL_CLIMATOLOGY"] = benchmark.cell_id.map(cell_means).fillna(ymean).to_numpy()
    era5_cal = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
    cal_features = ["era5_skin_c", "month_sin", "month_cos"]
    start = time.perf_counter(); era5_cal.fit(train[cal_features], train.direct_target_c); cal_fit = time.perf_counter() - start
    start = time.perf_counter(); baseline_preds["ERA5_CALIBRATED"] = era5_cal.predict(benchmark[cal_features]); cal_inf = time.perf_counter() - start
    resource_rows.append({"experiment": "ERA5_CALIBRATED", "train_rows": len(train), "eval_rows": len(benchmark), "fit_seconds": cal_fit, "inference_seconds": cal_inf})
    for name, pred in baseline_preds.items():
        metric_rows.append({"scope": "HISTORICAL_TEMPORAL_BENCHMARK", "coverage": "PRIMARY_NATIVE", "feature_set": PRIMARY, "target_form": "BASELINE", "model": name, **metrics(benchmark.direct_target_c, pred)})
        add_predictions(prediction_parts, benchmark, pred, scope="HISTORICAL_TEMPORAL_BENCHMARK", coverage="PRIMARY_NATIVE", feature_set=PRIMARY, target_form="BASELINE", model=name)

    # Native-coverage ablations with frozen algorithm and hyperparameters.
    native_models = {}
    for set_name, features in feature_sets.items():
        tr = data[data.modeling_role.eq(TRAIN_ROLE) & data[f"eligible_{set_name.lower()}"]].copy()
        te = data[data.modeling_role.eq(BENCH_ROLE) & data[f"eligible_{set_name.lower()}"]].copy()
        residual = set_name == "BACKGROUND_RESIDUAL"
        model, pred, fit_s, infer_s = fit_predict(tr, te, features, best_model_name, best_params, residual=residual)
        native_models[set_name] = model
        form = "RESIDUAL_VS_ERA5_SKIN" if residual else "DIRECT"
        metric_rows.append({"scope": "HISTORICAL_TEMPORAL_BENCHMARK", "coverage": "NATIVE", "feature_set": set_name, "target_form": form, "model": best_model_name, **metrics(te.direct_target_c, pred)})
        resource_rows.append({"experiment": f"NATIVE_{set_name}_{form}", "train_rows": len(tr), "eval_rows": len(te), "fit_seconds": fit_s, "inference_seconds": infer_s})
        add_predictions(prediction_parts, te, pred, scope="HISTORICAL_TEMPORAL_BENCHMARK", coverage="NATIVE", feature_set=set_name, target_form=form, model=best_model_name)

    # Direct versus residual on identical primary samples.
    residual_model, residual_pred, fit_s, infer_s = fit_predict(train, benchmark, primary_features, best_model_name, best_params, residual=True)
    metric_rows.append({"scope": "HISTORICAL_TEMPORAL_BENCHMARK", "coverage": "PRIMARY_NATIVE", "feature_set": PRIMARY, "target_form": "RESIDUAL_VS_ERA5_SKIN", "model": best_model_name, **metrics(benchmark.direct_target_c, residual_pred)})
    resource_rows.append({"experiment": f"{PRIMARY}_{best_model_name}_RESIDUAL", "train_rows": len(train), "eval_rows": len(benchmark), "fit_seconds": fit_s, "inference_seconds": infer_s})
    add_predictions(prediction_parts, benchmark, residual_pred, scope="HISTORICAL_TEMPORAL_BENCHMARK", coverage="PRIMARY_NATIVE", feature_set=PRIMARY, target_form="RESIDUAL_VS_ERA5_SKIN", model=best_model_name)

    # Common coverage for A-D; this prevents invalid metric comparison across supports.
    compare_sets = ["S1_CORE", "S1_ERA5", "S1_ERA5_OPTICAL", "S1_ERA5_OPTICAL_DW"]
    union = list(dict.fromkeys(sum([feature_sets[s] for s in compare_sets], [])))
    target_ok = data.direct_target_c.notna() & data.raster_support_coverage_fraction.ge(0.10)
    common_train = data[data.modeling_role.eq(TRAIN_ROLE) & target_ok & data[union].notna().all(axis=1)].copy()
    common_bench = data[data.modeling_role.eq(BENCH_ROLE) & target_ok & data[union].notna().all(axis=1)].copy()
    for set_name in compare_sets:
        features = feature_sets[set_name]
        model, pred, fit_s, infer_s = fit_predict(common_train, common_bench, features, best_model_name, best_params)
        metric_rows.append({"scope": "HISTORICAL_TEMPORAL_BENCHMARK", "coverage": "COMMON_A_TO_D", "feature_set": set_name, "target_form": "DIRECT", "model": best_model_name, **metrics(common_bench.direct_target_c, pred)})
        resource_rows.append({"experiment": f"COMMON_{set_name}", "train_rows": len(common_train), "eval_rows": len(common_bench), "fit_seconds": fit_s, "inference_seconds": infer_s})
        add_predictions(prediction_parts, common_bench, pred, scope="HISTORICAL_TEMPORAL_BENCHMARK", coverage="COMMON_A_TO_D", feature_set=set_name, target_form="DIRECT", model=best_model_name)

    # Spatial CV within 2022-2023 and temporal-spatial evaluation on 2024 benchmark.
    spatial_parts = []
    temporal_spatial_parts = []
    for fold in sorted(train.spatial_fold.dropna().unique()):
        tr = train[train.spatial_fold.ne(fold)]; va = train[train.spatial_fold.eq(fold)]
        model, pred, fit_s, infer_s = fit_predict(tr, va, primary_features, best_model_name, best_params)
        metric_rows.append({"scope": "SPATIAL_CV_2022_2023", "coverage": f"FOLD_{int(fold)}", "feature_set": PRIMARY, "target_form": "DIRECT", "model": best_model_name, **metrics(va.direct_target_c, pred)})
        add_predictions(spatial_parts, va, pred, scope="SPATIAL_CV_2022_2023", coverage=f"FOLD_{int(fold)}", feature_set=PRIMARY, target_form="DIRECT", model=best_model_name)
        te = benchmark[benchmark.spatial_fold.eq(fold)]
        if len(te):
            start = time.perf_counter(); p2 = model.predict(te[primary_features]); inf2 = time.perf_counter() - start
            metric_rows.append({"scope": "TEMPORAL_SPATIAL_CV", "coverage": f"FOLD_{int(fold)}", "feature_set": PRIMARY, "target_form": "DIRECT", "model": best_model_name, **metrics(te.direct_target_c, p2)})
            add_predictions(temporal_spatial_parts, te, p2, scope="TEMPORAL_SPATIAL_CV", coverage=f"FOLD_{int(fold)}", feature_set=PRIMARY, target_form="DIRECT", model=best_model_name)
            resource_rows.append({"experiment": f"SPATIAL_FOLD_{int(fold)}", "train_rows": len(tr), "eval_rows": len(va) + len(te), "fit_seconds": fit_s, "inference_seconds": infer_s + inf2})
    prediction_parts.extend(spatial_parts); prediction_parts.extend(temporal_spatial_parts)
    for scope, parts in [("SPATIAL_CV_2022_2023_COMBINED", spatial_parts), ("TEMPORAL_SPATIAL_CV_COMBINED", temporal_spatial_parts)]:
        combined = pd.concat(parts, ignore_index=True)
        metric_rows.append({"scope": scope, "coverage": "ALL_5_FOLDS", "feature_set": PRIMARY, "target_form": "DIRECT", "model": best_model_name, **metrics(combined.direct_target_c, combined.prediction_c)})

    # Missing-family simulation uses the already fitted primary model; it is a robustness diagnostic only.
    best_direct = fitted_candidates[best_model_name]
    families = {"S1": [f for f in primary_features if f.startswith("s1_")], "ERA5": [f for f in primary_features if f.startswith("era5_")], "OPTICAL": [f for f in primary_features if f.startswith("s2_")], "STATIC": [f for f in primary_features if not f.startswith(("s1_", "era5_", "s2_"))]}
    missing_rows = []
    for family, cols in families.items():
        masked = benchmark[primary_features].copy(); masked[cols] = np.nan
        pred = best_direct.predict(masked)
        missing_rows.append({"masked_family": family, "masked_feature_count": len(cols), **metrics(benchmark.direct_target_c, pred)})
    pd.DataFrame(missing_rows).to_csv(OUT / "missingness_simulation.csv", index=False, encoding="utf-8-sig")

    predictions = pd.concat(prediction_parts, ignore_index=True)
    predictions.to_parquet(OUT / "pilot_predictions.parquet", index=False)
    metric_frame = pd.DataFrame(metric_rows)
    metric_frame.to_csv(OUT / "pilot_metrics.csv", index=False, encoding="utf-8-sig")
    safe_json(OUT / "pilot_metrics.json", {"experiment_label": "DEVELOPMENT_ONLY_EXPERIMENT", "metrics": metric_rows})

    # Detailed diagnostics for the frozen best primary model on the historical benchmark.
    best_pred = predictions[(predictions.scope == "HISTORICAL_TEMPORAL_BENCHMARK") & (predictions.coverage == "PRIMARY_NATIVE") & (predictions.feature_set == PRIMARY) & (predictions.target_form == "DIRECT") & (predictions.model == best_model_name)].copy()
    detailed_rows = []
    seasons = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
    best_pred["season"] = best_pred.month.map(seasons)
    best_pred["quality_stratum"] = pd.cut(best_pred.raster_support_coverage_fraction, [0.1, 0.2, 0.5, 0.8, 1.000001], include_lowest=True).astype(str)
    for dimension, column in [("MONTH", "month"), ("SEASON", "season"), ("SPATIAL_FOLD", "spatial_fold"), ("TARGET_QUALITY", "quality_stratum")]:
        for value, group in best_pred.groupby(column, dropna=False):
            detailed_rows.append({"dimension": dimension, "group": str(value), **metrics(group.direct_target_c, group.prediction_c)})
    pd.DataFrame(detailed_rows).to_csv(OUT / "error_stratification.csv", index=False, encoding="utf-8-sig")

    threshold = float(train.direct_target_c.quantile(0.90))
    true_hot = best_pred.direct_target_c.ge(threshold); pred_hot = best_pred.prediction_c.ge(threshold)
    tp = int((true_hot & pred_hot).sum()); fp = int((~true_hot & pred_hot).sum()); fn = int((true_hot & ~pred_hot).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / (tp + fn) if tp + fn else 0.0
    hotspot = {"definition": "observed/predicted LST >= training-set 90th percentile", "training_threshold_c": threshold, "n": len(best_pred), "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    safe_json(OUT / "hotspot_metrics.json", hotspot)

    best_oof = temporal_cv_predictions[best_model_name]
    conformal_q = float(np.quantile(np.abs(train.direct_target_c - best_oof), 0.90))
    coverage = float(((best_pred.direct_target_c >= best_pred.prediction_c - conformal_q) & (best_pred.direct_target_c <= best_pred.prediction_c + conformal_q)).mean())
    safe_json(OUT / "uncertainty_interval.json", {"method": "symmetric absolute-residual interval from grouped temporal OOF predictions", "nominal_coverage": 0.90, "half_width_c": conformal_q, "historical_benchmark_coverage": coverage, "mean_width_c": 2 * conformal_q, "status": "DEVELOPMENT_ONLY_NOT_CALIBRATED_FOR_HELDOUT_OR_OPERATIONAL_USE"})
    safe_json(OUT / "residual_spatial_autocorrelation.json", moran_knn(best_pred))
    safe_json(OUT / "landcover_error_status.json", {"status": "NOT_EVALUATED", "reason": "No independently verified land-cover group is present in the locked modeling table; Dynamic World probabilities are predictors only and are not treated as truth."})

    # Permutation importance is evaluated only on the historical benchmark and is descriptive.
    perm = permutation_importance(best_direct, benchmark[primary_features], benchmark.direct_target_c, scoring="neg_mean_absolute_error", n_repeats=10, random_state=SEED, n_jobs=1)
    importance = pd.DataFrame({"feature": primary_features, "permutation_importance_mae_mean": perm.importances_mean, "permutation_importance_mae_std": perm.importances_std}).sort_values("permutation_importance_mae_mean", ascending=False)
    importance.to_csv(OUT / "feature_importance.csv", index=False, encoding="utf-8-sig")

    # Persist actual pilot candidates without replacing any Phase-15/16 checkpoint.
    joblib.dump(best_direct, OUT / "pilot_best_direct_pipeline.joblib")
    joblib.dump(residual_model, OUT / "pilot_best_residual_pipeline.joblib")
    joblib.dump(best_direct.named_steps["imputer"], OUT / "pilot_best_direct_preprocessor.joblib")
    joblib.dump(era5_cal, OUT / "era5_calibrated_baseline_pipeline.joblib")
    safe_json(OUT / "pilot_training_configuration.json", {"experiment_label": "DEVELOPMENT_ONLY_EXPERIMENT", "random_seed": SEED, "primary_feature_set": PRIMARY, "best_model_by_grouped_temporal_cv": best_model_name, "selected_hyperparameters": selected, "feature_contract": str(CONTRACT.relative_to(ROOT)), "protocol": str(PROTOCOL.relative_to(ROOT))})

    # Plots.
    plt.figure(figsize=(6, 6)); plt.scatter(best_pred.direct_target_c, best_pred.prediction_c, s=9, alpha=.45); lo=min(best_pred.direct_target_c.min(), best_pred.prediction_c.min()); hi=max(best_pred.direct_target_c.max(), best_pred.prediction_c.max()); plt.plot([lo, hi], [lo, hi], "k--"); plt.xlabel("Observed qa_5 LST (°C)"); plt.ylabel("Predicted LST (°C)"); plt.title("Development-only historical benchmark"); plt.tight_layout(); plt.savefig(OUT / "actual_vs_predicted.png", dpi=160); plt.close()
    plt.figure(figsize=(7, 4)); plt.hist(best_pred.residual_c, bins=40); plt.axvline(0, color="k", linestyle="--"); plt.xlabel("Prediction - observed (°C)"); plt.ylabel("Count"); plt.tight_layout(); plt.savefig(OUT / "residual_distribution.png", dpi=160); plt.close()
    month_err = best_pred.assign(abs_error=lambda x: abs(x.residual_c)).groupby("month").abs_error.mean()
    plt.figure(figsize=(7, 4)); month_err.plot(kind="bar"); plt.ylabel("MAE (°C)"); plt.title("Error by month"); plt.tight_layout(); plt.savefig(OUT / "error_by_month.png", dpi=160); plt.close()
    xy = np.array([[int(x.split("_")[0]), int(x.split("_")[1])] for x in best_pred.cell_id]); plt.figure(figsize=(7, 6)); sc=plt.scatter(xy[:, 0], xy[:, 1], c=best_pred.residual_c, cmap="coolwarm", s=18); plt.colorbar(sc, label="Residual (°C)"); plt.xlabel("Grid column"); plt.ylabel("Grid row"); plt.title("Historical benchmark residuals (all four months)"); plt.tight_layout(); plt.savefig(OUT / "spatial_error_map.png", dpi=160); plt.close()
    top = importance.head(15).sort_values("permutation_importance_mae_mean"); plt.figure(figsize=(8, 6)); plt.barh(top.feature, top.permutation_importance_mae_mean); plt.xlabel("Increase in MAE after permutation (°C)"); plt.tight_layout(); plt.savefig(OUT / "feature_importance.png", dpi=160); plt.close()
    abl = metric_frame[(metric_frame.scope == "HISTORICAL_TEMPORAL_BENCHMARK") & (metric_frame.coverage == "NATIVE")].sort_values("mae"); plt.figure(figsize=(9, 5)); plt.bar(abl.feature_set, abl.mae); plt.xticks(rotation=35, ha="right"); plt.ylabel("MAE (°C)"); plt.title("Native-coverage ablations (supports differ)"); plt.tight_layout(); plt.savefig(OUT / "ablation_comparison.png", dpi=160); plt.close()

    peak_ram = max(peak_ram, process.memory_info().rss)
    total_seconds = time.perf_counter() - total_start
    pd.DataFrame(resource_rows).to_csv(OUT / "training_resource_detail.csv", index=False, encoding="utf-8-sig")
    safe_json(OUT / "training_resource_report.json", {
        "cpu": platform.processor(), "platform": platform.platform(), "logical_cpu_count": psutil.cpu_count(),
        "gpu_used": False, "vram_peak_bytes": 0, "initial_process_ram_bytes": initial_ram,
        "observed_process_peak_ram_bytes": peak_ram, "total_wall_seconds": total_seconds,
        "note": "Peak RAM is the process high-water/RSS observed at experiment boundaries; no GPU path was used.",
    })

    final = {
        "status": "DEVELOPMENT_ONLY_MODELING_COMPLETED", "completed_at_utc": now(),
        "best_model_selected_by_grouped_temporal_cv": best_model_name, "primary_feature_set": PRIMARY,
        "train_rows": len(train), "historical_benchmark_rows": len(benchmark),
        "common_a_to_d_train_rows": len(common_train), "common_a_to_d_benchmark_rows": len(common_bench),
        "best_historical_benchmark_metrics": metrics(best_pred.direct_target_c, best_pred.prediction_c),
        "heldout_model_evaluation": "NOT_RUN_MISSING_MATCHING_PREDICTORS", "true_observed_recovery": 0,
        "model_a_operational_ready": False, "full_city_expansion": "NOT_APPROVED", "phase18_started": False,
    }
    safe_json(OUT / "pilot_modeling_completion.json", final)
    print(json.dumps(final, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
