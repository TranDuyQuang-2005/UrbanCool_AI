"""Controlled local Model-A scene-aligned experiment for Phase 18 continuation.

The script first evaluates the frozen alignment/coverage gates.  It fits no
candidate model unless those gates pass on the predeclared 2024 validation
partition.  July/October 2025 remain final chronological evaluation only.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_continuation"
MODEL = OUT / "scene_aligned_model"
DATA = OUT / "scene_aligned_era5_dataset.parquet"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
SEED = 20261126
FEATURES = [
    "era5_skin_cutoff_c", "era5_air2m_cutoff_c", "era5_dewpoint2m_cutoff_c",
    "era5_soil_water_l1_cutoff", "era5_wind10m_cutoff_ms",
    "era5_precip_prior_1h_m", "era5_precip_prior_6h_m", "era5_precip_prior_24h_m",
    "era5_solar_prior_1h_j_m2", "month_sin", "month_cos",
]
TARGET = "scene_aligned_lst_spatial_mean_c"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def dump_json(path: Path, value) -> None:
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating,)): x = float(x)
        if isinstance(x, float) and not math.isfinite(x): return None
        return x
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def metric(y: pd.Series, pred: np.ndarray, frame: pd.DataFrame) -> dict:
    yv = np.asarray(y, dtype=float)
    pv = np.asarray(pred, dtype=float)
    residual = pv - yv
    per_scene = pd.DataFrame({"scene": frame.scene_id.values, "abs": np.abs(residual)}).groupby("scene").abs.mean()
    per_month = pd.DataFrame({"period": frame.period.values, "abs": np.abs(residual)}).groupby("period").abs.mean()
    hotspot_f1, correlations = [], []
    for _, idx in frame.groupby("scene_id").groups.items():
        loc = frame.index.get_indexer(idx)
        yt, yp = yv[loc], pv[loc]
        if len(yt) >= 10:
            k = max(1, int(np.ceil(len(yt) * 0.10)))
            truth = set(np.argpartition(yt, -k)[-k:])
            guess = set(np.argpartition(yp, -k)[-k:])
            hotspot_f1.append(len(truth & guess) / k)
        if len(yt) >= 5 and np.std(yt) > 0 and np.std(yp) > 0:
            correlations.append(float(spearmanr(yt, yp).statistic))
    return {
        "n": len(yv), "mae": mean_absolute_error(yv, pv),
        "rmse": mean_squared_error(yv, pv) ** 0.5,
        "r2": r2_score(yv, pv), "mean_bias_error": float(residual.mean()),
        "scene_macro_mae": float(per_scene.mean()), "month_macro_mae": float(per_month.mean()),
        "macro_hotspot_f1_top10pct": float(np.mean(hotspot_f1)) if hotspot_f1 else None,
        "macro_spearman": float(np.mean(correlations)) if correlations else None,
    }


def calibrated_predictions(train: pd.DataFrame, test: pd.DataFrame, feature: str) -> tuple[np.ndarray, LinearRegression]:
    fit = train[[feature, TARGET]].dropna()
    model = LinearRegression().fit(fit[[feature]], fit[TARGET])
    return model.predict(test[[feature]]), model


def prepare() -> pd.DataFrame:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    frame = pd.read_parquet(DATA)
    frame["year"] = pd.to_numeric(frame.year, errors="coerce").astype("Int64")
    frame["month"] = pd.to_numeric(frame.month, errors="coerce").astype("Int64")
    frame["month_sin"] = np.sin(2 * np.pi * frame.month.astype(float) / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame.month.astype(float) / 12)
    monthly = pd.read_parquet(MASTER, columns=["cell_id", "year", "month", "era5land_temp_c"])
    monthly["cell_id"] = monthly.cell_id.astype(str)
    monthly["year"] = pd.to_numeric(monthly.year, errors="coerce").astype("Int64")
    monthly["month"] = pd.to_numeric(monthly.month, errors="coerce").astype("Int64")
    if monthly.duplicated(["cell_id", "year", "month"]).any():
        raise RuntimeError("Monthly ERA5 join keys are not unique")
    frame = frame.merge(monthly, on=["cell_id", "year", "month"], how="left", validate="many_to_one")
    frame["season"] = np.where(frame.month.isin([12, 1, 2, 3, 4]), "DRY", "WET")
    frame["partition"] = np.select(
        [frame.year.isin([2022, 2023]).fillna(False).to_numpy(dtype=bool),
         frame.year.eq(2024).fillna(False).to_numpy(dtype=bool),
         frame.period.isin(["2025-01", "2025-04"]).fillna(False).to_numpy(dtype=bool),
         frame.period.isin(["2025-07", "2025-10"]).fillna(False).to_numpy(dtype=bool)],
        ["TRAIN_2022_2023", "VALIDATION_2024", "DEVELOPMENT_2025_JAN_APR", "EVALUATION_2025_JUL_OCT"],
        default="OUT_OF_PROTOCOL",
    )
    return frame


def coverage_gate(frame: pd.DataFrame) -> dict:
    target = frame[frame.target_available.fillna(False)].copy()
    target["eligible"] = target.era5_cutoff_available.fillna(False) & target.era5land_temp_c.notna()
    strata = []
    for keys in [["former_region"], ["season"], ["period", "former_region"]]:
        for values, group in target.groupby(keys, dropna=False):
            if not isinstance(values, tuple): values = (values,)
            strata.append({"stratum": "/".join(map(str, values)), "kind": "+".join(keys), "target_n": len(group), "eligible_n": int(group.eligible.sum()), "coverage": float(group.eligible.mean())})
    minimum = min((x["coverage"] for x in strata if x["target_n"] > 0), default=0)
    overall = float(target.eligible.mean()) if len(target) else 0
    return {"overall": overall, "minimum_stratum": minimum, "strata": strata, "pass": overall >= .70 and minimum >= .50}


def alignment_gate(frame: pd.DataFrame) -> tuple[dict, dict]:
    train = frame[(frame.partition == "TRAIN_2022_2023") & frame.target_available & frame.era5_cutoff_available & frame.era5land_temp_c.notna()].copy()
    validation = frame[(frame.partition == "VALIDATION_2024") & frame.target_available & frame.era5_cutoff_available & frame.era5land_temp_c.notna()].copy()
    monthly_pred, monthly_model = calibrated_predictions(train, validation, "era5land_temp_c")
    aligned_pred, aligned_model = calibrated_predictions(train, validation, "era5_skin_cutoff_c")
    monthly_metric = metric(validation[TARGET], monthly_pred, validation)
    aligned_metric = metric(validation[TARGET], aligned_pred, validation)
    improvement = (monthly_metric["scene_macro_mae"] - aligned_metric["scene_macro_mae"]) / monthly_metric["scene_macro_mae"]
    return {
        "partition": "VALIDATION_2024_PREDECLARED",
        "monthly_calibrated": monthly_metric,
        "aligned_calibrated": aligned_metric,
        "scene_macro_mae_relative_improvement": improvement,
        "pass": improvement >= .05,
    }, {"monthly": monthly_model, "aligned": aligned_model}


def ridge(alpha: float, residual: bool = False):
    reg = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", Ridge(alpha=alpha))])
    return TransformedTargetRegressor(regressor=reg) if False else reg


def model_experiment(frame: pd.DataFrame) -> dict:
    train = frame[(frame.partition == "TRAIN_2022_2023") & frame.aligned_model_eligible].copy()
    validation = frame[(frame.partition == "VALIDATION_2024") & frame.aligned_model_eligible].copy()
    development = frame[frame.partition.isin(["TRAIN_2022_2023", "VALIDATION_2024", "DEVELOPMENT_2025_JAN_APR"]) & frame.aligned_model_eligible].copy()
    evaluation = frame[(frame.partition == "EVALUATION_2025_JUL_OCT") & frame.aligned_model_eligible & frame.era5land_temp_c.notna()].copy()
    if min(len(train), len(validation), len(evaluation)) == 0:
        raise RuntimeError("Empty modeling partition")

    candidates = []
    fitted_validation = {}
    for alpha in [0.1, 1.0, 10.0, 100.0]:
        model = ridge(alpha).fit(train[FEATURES], train[TARGET])
        pred = model.predict(validation[FEATURES])
        candidates.append({"candidate": f"DIRECT_RIDGE_A{alpha:g}", "family": "DIRECT_RIDGE", **metric(validation[TARGET], pred, validation)})
        fitted_validation[f"DIRECT_RIDGE_A{alpha:g}"] = (model, pred)
        residual_model = ridge(alpha).fit(train[FEATURES], train[TARGET] - train.era5_skin_cutoff_c)
        residual_pred = validation.era5_skin_cutoff_c.to_numpy() + residual_model.predict(validation[FEATURES])
        candidates.append({"candidate": f"RESIDUAL_RIDGE_A{alpha:g}", "family": "RESIDUAL_RIDGE", **metric(validation[TARGET], residual_pred, validation)})
        fitted_validation[f"RESIDUAL_RIDGE_A{alpha:g}"] = (residual_model, residual_pred)

    for depth, iterations in [(4, 300), (6, 300)]:
        model = CatBoostRegressor(iterations=iterations, depth=depth, learning_rate=.04, loss_function="MAE", random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=4)
        model.fit(train[FEATURES], train[TARGET])
        pred = model.predict(validation[FEATURES])
        name = f"DIRECT_CATBOOST_D{depth}_I{iterations}"
        candidates.append({"candidate": name, "family": "DIRECT_CATBOOST", **metric(validation[TARGET], pred, validation)})
        fitted_validation[name] = (model, pred)

    candidates.sort(key=lambda x: x["mae"])
    selected = candidates[0]["candidate"]
    family = candidates[0]["family"]
    validation_model, validation_pred = fitted_validation[selected]
    conformal_half_width = float(np.quantile(np.abs(validation[TARGET].to_numpy() - validation_pred), .90, method="higher"))

    if family == "DIRECT_RIDGE":
        alpha = float(selected.split("A")[-1])
        final_model = ridge(alpha).fit(development[FEATURES], development[TARGET])
        final_pred = final_model.predict(evaluation[FEATURES])
    elif family == "RESIDUAL_RIDGE":
        alpha = float(selected.split("A")[-1])
        final_model = ridge(alpha).fit(development[FEATURES], development[TARGET] - development.era5_skin_cutoff_c)
        final_pred = evaluation.era5_skin_cutoff_c.to_numpy() + final_model.predict(evaluation[FEATURES])
    else:
        depth = int(selected.split("_D")[1].split("_")[0])
        iterations = int(selected.split("_I")[1])
        final_model = CatBoostRegressor(iterations=iterations, depth=depth, learning_rate=.04, loss_function="MAE", random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=4)
        final_model.fit(development[FEATURES], development[TARGET])
        final_pred = final_model.predict(evaluation[FEATURES])

    monthly_pred, monthly_cal = calibrated_predictions(development, evaluation, "era5land_temp_c")
    aligned_pred, aligned_cal = calibrated_predictions(development, evaluation, "era5_skin_cutoff_c")
    evaluation_metrics = {
        "RAW_MONTHLY_ERA5": metric(evaluation[TARGET], evaluation.era5land_temp_c.to_numpy(), evaluation),
        "CALIBRATED_MONTHLY_ERA5": metric(evaluation[TARGET], monthly_pred, evaluation),
        "RAW_ALIGNED_ERA5": metric(evaluation[TARGET], evaluation.era5_skin_cutoff_c.to_numpy(), evaluation),
        "CALIBRATED_ALIGNED_ERA5": metric(evaluation[TARGET], aligned_pred, evaluation),
        selected: metric(evaluation[TARGET], final_pred, evaluation),
    }
    eval_model = evaluation_metrics[selected]
    aligned_base = evaluation_metrics["CALIBRATED_ALIGNED_ERA5"]
    model_improvement = (aligned_base["mae"] - eval_model["mae"]) / aligned_base["mae"]
    lower, upper = final_pred - conformal_half_width, final_pred + conformal_half_width
    uncertainty_coverage = float(((evaluation[TARGET].to_numpy() >= lower) & (evaluation[TARGET].to_numpy() <= upper)).mean())

    regional = []
    regional_harm = False
    for region, idx in evaluation.groupby("former_region", dropna=False).groups.items():
        loc = evaluation.index.get_indexer(idx)
        if len(loc) < 10: continue
        model_mae = mean_absolute_error(evaluation.loc[idx, TARGET], final_pred[loc])
        base_mae = mean_absolute_error(evaluation.loc[idx, TARGET], aligned_pred[loc])
        degradation = (model_mae - base_mae) / base_mae if base_mae else np.nan
        regional.append({"region": str(region), "n": len(loc), "model_mae": model_mae, "baseline_mae": base_mae, "relative_degradation": degradation})
        regional_harm |= bool(np.isfinite(degradation) and degradation > .10)

    gate = {
        "model_mae_improvement_ge_5pct": model_improvement >= .05,
        "r2_gt_0": eval_model["r2"] > 0,
        "absolute_bias_lt_2c": abs(eval_model["mean_bias_error"]) < 2,
        "hotspot_f1_ge_0_35": (eval_model["macro_hotspot_f1_top10pct"] or 0) >= .35,
        "spearman_ge_0_50": (eval_model["macro_spearman"] or 0) >= .50,
        "hotspot_f1_gain_ge_0_05": (eval_model["macro_hotspot_f1_top10pct"] or 0) - (aligned_base["macro_hotspot_f1_top10pct"] or 0) >= .05,
        "uncertainty_coverage_0_85_to_0_95": .85 <= uncertainty_coverage <= .95,
        "no_regional_harm_gt_10pct": not regional_harm,
    }
    MODEL.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL / "selected_scene_model.joblib")
    joblib.dump(monthly_cal, MODEL / "monthly_era5_calibration.joblib")
    joblib.dump(aligned_cal, MODEL / "aligned_era5_calibration.joblib")
    prediction = evaluation[["cell_id", "scene_id", "period", "former_region", "spatial_block_id", TARGET]].copy()
    prediction["selected_candidate"] = selected
    prediction["prediction_c"] = final_pred
    prediction["calibrated_aligned_baseline_c"] = aligned_pred
    prediction["interval_lower_90_c"] = lower
    prediction["interval_upper_90_c"] = upper
    prediction.to_parquet(MODEL / "evaluation_predictions.parquet", index=False)
    pd.DataFrame(candidates).to_csv(MODEL / "validation_candidate_metrics.csv", index=False)
    pd.DataFrame([{"candidate": k, **v} for k, v in evaluation_metrics.items()]).to_csv(MODEL / "evaluation_metrics.csv", index=False)
    return {
        "training_executed": True, "selected_candidate": selected,
        "partitions": {"train": len(train), "validation": len(validation), "development_refit": len(development), "evaluation": len(evaluation)},
        "validation_candidates": candidates, "evaluation_metrics": evaluation_metrics,
        "model_mae_improvement_vs_calibrated_aligned": model_improvement,
        "conformal_90_half_width_c": conformal_half_width,
        "conformal_evaluation_coverage": uncertainty_coverage,
        "regional_comparison": regional, "acceptance_gates": gate,
        "all_acceptance_gates_pass": all(gate.values()),
        "operational_checkpoint_replaced": False,
    }


def main() -> None:
    MODEL.mkdir(parents=True, exist_ok=True)
    frame = prepare()
    coverage = coverage_gate(frame)
    alignment, calibration = alignment_gate(frame)
    pre_gates = {"coverage": coverage["pass"], "alignment_validation_improvement_ge_5pct": alignment["pass"]}
    if all(pre_gates.values()):
        result = model_experiment(frame)
        status = "EXPERIMENT_COMPLETED_ACCEPTED" if result["all_acceptance_gates_pass"] else "EXPERIMENT_COMPLETED_NOT_ACCEPTED"
    else:
        result = {"training_executed": False, "reason": "pre-training scientific gate failed", "operational_checkpoint_replaced": False}
        status = "TRAINING_NOT_EXECUTED_GATES_FAILED"
    payload = {
        "status": status, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "master_sha256": EXPECTED_MASTER, "seed": SEED, "features": FEATURES,
        "retrospective_after_scene_features_used": False, "identifier_predictors_used": False,
        "coverage_gate": coverage, "alignment_gate": alignment, "pre_training_gates": pre_gates,
        "experiment": result, "blind_2026_touched": False,
        "dynamic_world_used": False, "s1_s2_used": False,
    }
    dump_json(MODEL / "scene_aligned_model_results.json", payload)
    dump_json(MODEL / "training_configuration.json", {
        "seed": SEED, "features": FEATURES, "target": TARGET,
        "partitions": "2022-23 train; 2024 validation; 2025 Jan/Apr development refit; 2025 Jul/Oct final evaluation",
        "preprocessing": "median imputation and scaling fit inside each training partition for Ridge; CatBoost native missing handling",
        "selection": "lowest 2024 validation MAE; no 2025 evaluation tuning",
    })
    print(json.dumps({k: payload[k] for k in ["status", "coverage_gate", "alignment_gate", "pre_training_gates", "experiment"]}, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
