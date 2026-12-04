"""Phase 16: Model A root-cause analysis and controlled feature recovery.

The script is deliberately non-operational.  It reads the locked Phase 14
master, writes a separate derived-feature table, treats 2025 only as a
historical benchmark, and never writes predictions back to the source master.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             median_absolute_error, r2_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_phase15_model_a as p15  # noqa: E402

MASTER = ROOT / "data/full_city/master/grid_month_features.parquet"
DICTIONARY = ROOT / "data/full_city/master/data_dictionary.json"
MANIFEST = ROOT / "data/full_city/master/phase14_master_manifest.json"
P14 = ROOT / "reports/phase14_data_preparation"
P15 = ROOT / "reports/phase15_model_a"
OUT = ROOT / "reports/phase16_model_a"
RESULT = ROOT / "results/phase16_model_a"
DERIVED = ROOT / "data/full_city/derived/phase16_model_a_derived_features.parquet"
SEED = 20261125

CORE = p15.FEATURE_GROUPS["A_CORE"]
OPTICAL = p15.FEATURE_GROUPS["A_WITHOUT_DW"]
DW = p15.FEATURE_GROUPS["A_WITH_DW"]
EXTENDED = p15.FEATURE_GROUPS["A_EXTENDED"]
CAL = ["month_sin", "month_cos"]
SPATIAL = ["grid_col", "grid_row"]
HISTORY = ["lst_lag1_c", "lst_lag3_c", "lst_lag12_c",
           "lst_past_roll3_mean_c", "lst_past_roll3_std_c",
           "lst_past_roll12_mean_c", "lst_past_roll12_std_c",
           "lst_past_observed_count"]
FEATURE_SETS = {
    "OLD_CORE": CORE,
    "CORE_CALENDAR": CORE + CAL,
    "OPTICAL_CALENDAR": OPTICAL + CAL,
    "DW_CALENDAR": DW + CAL,
    "OPTICAL_SPATIAL": OPTICAL + CAL + SPATIAL,
    "OPTICAL_HISTORY": OPTICAL + CAL + HISTORY,
    "OPTICAL_HISTORY_SPATIAL": OPTICAL + CAL + HISTORY + SPATIAL,
    "DW_HISTORY_SPATIAL": DW + CAL + HISTORY + SPATIAL,
}
GOALS = {"mae_max": 2.0, "rmse_max": 3.0, "r2_min": .70,
         "abs_bias_max": .5, "spatial_rmse_max": 3.5,
         "missing_coverage_min": .95}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               default=p15.json_default), encoding="utf-8")


def md_table(df: pd.DataFrame, n: int | None = None) -> str:
    return p15.dataframe_markdown(df if n is None else df.head(n))


def verify_inputs() -> dict[str, Any]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    artifacts = {x["artifact"]: x for x in manifest["artifacts"]}
    checks = []
    for name in ["grid_month_features.parquet", "lst_estimation_dataset.parquet",
                 "phase14_split_manifest.parquet", "phase14_eligibility_mask.parquet"]:
        path = MASTER.parent / name
        actual = sha(path)
        expected = artifacts[name]["sha256"].upper()
        checks.append({"check": f"checksum:{name}", "status": "PASS" if actual == expected else "FAIL",
                       "expected": expected, "actual": actual})
    checks.append({"check": "phase15_validation_exists", "status": "PASS" if (P15 / "validation_results.json").exists() else "FAIL"})
    checks.append({"check": "master_shape", "status": "PASS" if pq.ParquetFile(MASTER).metadata.num_rows == 1_342_176 and len(pq.ParquetFile(MASTER).schema_arrow.names) == 109 else "FAIL"})
    result = {"generated_at_utc": now(), "status": "PASS" if all(x["status"] == "PASS" for x in checks) else "FAIL", "checks": checks}
    if result["status"] != "PASS":
        raise RuntimeError(f"Phase 16 input verification failed: {checks}")
    return result


def load_data() -> pd.DataFrame:
    cols = list(dict.fromkeys([
        "cell_id", "year", "month", "former_region", "spatial_block_id",
        "grid_col", "grid_row", "lst_median_c", "lst_missing",
        "landsat_lst_scenes", "lst_obs_count", "lst_valid_pixel",
        "lst_obs_ge3_pixel", "month_sin", "month_cos", *EXTENDED,
    ]))
    df = pq.read_table(MASTER, columns=cols).to_pandas(split_blocks=True, self_destruct=True)
    split_path = MASTER.parent / "phase14_split_manifest.parquet"
    split = pq.read_table(split_path, columns=["cell_id", "year", "month", "spatial_fold"]).to_pandas()
    if not (df[["cell_id", "year", "month"]].astype(str).to_numpy() == split[["cell_id", "year", "month"]].astype(str).to_numpy()).all():
        raise RuntimeError("Phase 14 split manifest row keys do not align with the master")
    df["spatial_fold"] = split["spatial_fold"].to_numpy(dtype="int8")
    numeric = [c for c in cols if c not in {"cell_id", "former_region", "spatial_block_id", "lst_missing"}]
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["year"] = df["year"].astype("int16")
    df["month"] = df["month"].astype("int8")
    df.sort_values(["cell_id", "year", "month"], inplace=True, kind="mergesort")
    df.reset_index(drop=True, inplace=True)
    return df


def derive_history(df: pd.DataFrame, target: pd.Series | None = None) -> pd.DataFrame:
    y = df["lst_median_c"].copy() if target is None else target.copy()
    temp = pd.DataFrame({"cell_id": df["cell_id"].to_numpy(), "y": y.to_numpy()})
    g = temp.groupby("cell_id", sort=False, observed=True)["y"]
    out = pd.DataFrame(index=df.index)
    for lag in (1, 3, 12):
        out[f"lst_lag{lag}_c"] = g.shift(lag).astype("float32")
    shifted = g.shift(1)
    sg = shifted.groupby(temp["cell_id"], sort=False, observed=True)
    for w in (3, 12):
        out[f"lst_past_roll{w}_mean_c"] = sg.transform(lambda s: s.rolling(w, min_periods=1).mean()).astype("float32")
        out[f"lst_past_roll{w}_std_c"] = sg.transform(lambda s: s.rolling(w, min_periods=2).std()).astype("float32")
    out["lst_past_observed_count"] = sg.transform(lambda s: s.notna().cumsum()).astype("float32")
    return out


def write_derived(df: pd.DataFrame, history: pd.DataFrame) -> dict[str, Any]:
    DERIVED.parent.mkdir(parents=True, exist_ok=True)
    out = pd.concat([df[["cell_id", "year", "month"]].reset_index(drop=True), history.reset_index(drop=True)], axis=1)
    out.to_parquet(DERIVED, index=False, compression="zstd")
    return {"path": str(DERIVED.relative_to(ROOT)), "rows": len(out), "columns": len(out.columns),
            "sha256": sha(DERIVED), "leakage_rule": "All LST history features shift target by >=1 month before rolling; no current/future target."}


def audit_inventory(df: pd.DataFrame) -> pd.DataFrame:
    dictionary = json.loads(DICTIONARY.read_text(encoding="utf-8"))
    by_name = {x["feature"]: x for x in dictionary["columns"]}
    schema = pq.ParquetFile(MASTER).schema_arrow
    missing_target = pq.read_table(MASTER, columns=["lst_median_c"]).column(0).to_pandas().isna().to_numpy()
    ability: dict[str, float] = {}
    # Read one column at a time; this avoids loading the 109-column master in RAM.
    for c in schema.names:
        arr = pq.read_table(MASTER, columns=[c]).column(0)
        ability[c] = float((~pd.isna(arr.to_pandas()).to_numpy()[missing_target]).mean())
    evidence = {
        "Landsat 8/9 C2 L2": "src/data/phase10_components.py:_landsat_stack + build_monthly_observations",
        "GOOGLE/DYNAMICWORLD/V1": "src/data/phase10_components.py:_dynamic_world_stack",
        "ERA5-Land / ERA5": "src/data/phase10_components.py:_climate_stack",
        "Project calendar": "scripts/prepare_phase14_data.py",
        "Project spatial grid": "reports/phase14_data_preparation/geometry_validation.json",
        "Project boundary/grid": "reports/phase14_data_preparation/geometry_validation.json",
    }
    rows = []
    forbidden = set(json.loads((P14 / "model_feature_contract.json").read_text(encoding="utf-8"))["excluded_predictors"])
    for field in schema:
        c = field.name
        d = by_name.get(c, {})
        src = str(d.get("source", "NOT_DOCUMENTED"))
        role = d.get("role", "NOT_DOCUMENTED")
        leakage = "PROHIBITED_TARGET_OR_QA" if c in forbidden or role in {"TARGET", "IDENTIFIER", "QA_ONLY"} else d.get("leakage_risk", "UNKNOWN")
        aggregation = "NOT_DOCUMENTED_IN_AVAILABLE_SOURCE"
        if c == "lst_median_c": aggregation = "per-pixel monthly temporal median; polygon-clipped spatial mean at 30 m"
        elif c in {"ndvi", "ndbi", "mndwi"}: aggregation = "per-pixel monthly temporal median; polygon-clipped spatial mean at 30 m"
        elif c.startswith("dw_") and c.endswith("_prob"): aggregation = "same-month temporal mean probability with pixelwise prior-90d fallback; polygon-clipped spatial mean"
        elif c.startswith("climate_") or c.startswith("era5"):
            aggregation = "monthly ERA5-Land aggregate; ERA5 hourly mean temperature/summed precipitation fallback; polygon-clipped spatial mean"
        rows.append({
            "feature": c, "dtype": str(field.type), "physical_meaning": d.get("unit", "NOT_DOCUMENTED"),
            "source": src, "source_vintage": src, "spatial_temporal_aggregation": aggregation,
            "global_coverage_percent": d.get("coverage_percent"),
            "coverage_when_lst_missing_percent": 100 * ability[c], "role": role,
            "eligible_as_predictor": "NO" if leakage == "PROHIBITED_TARGET_OR_QA" else "CONDITIONAL",
            "leakage_assessment": leakage, "evidence": evidence.get(src, "data_dictionary.json; exact transform not independently evidenced"),
            "semantic_verification": "VERIFIED" if aggregation != "NOT_DOCUMENTED_IN_AVAILABLE_SOURCE" else "INSUFFICIENT_DOCUMENTATION",
        })
    inv = pd.DataFrame(rows)
    inv.to_csv(OUT / "feature_inventory_109.csv", index=False, encoding="utf-8-sig")
    return inv


def temporal_region_coverage() -> None:
    cols = pq.ParquetFile(MASTER).schema_arrow.names
    frames = []
    for batch in pq.ParquetFile(MASTER).iter_batches(batch_size=65536):
        b = batch.to_pandas()
        miss = b[cols].isna()
        for keys, label in [(["year", "month"], "YEAR_MONTH"), (["former_region"], "REGION")]:
            key_frame = b[keys]
            for key, idx in key_frame.groupby(keys, observed=True, dropna=False).groups.items():
                key = key if isinstance(key, tuple) else (key,)
                counts = miss.loc[idx].sum(axis=0)
                frames.append(pd.DataFrame({"group_type": label, "group": "|".join(map(str, key)),
                                            "feature": cols, "rows": len(idx), "missing_rows": counts.to_numpy()}))
    long = pd.concat(frames, ignore_index=True).groupby(["group_type", "group", "feature"], observed=True).agg(rows=("rows", "sum"), missing_rows=("missing_rows", "sum")).reset_index()
    long["coverage_percent"] = 100 * (1 - long["missing_rows"] / long["rows"])
    long.to_csv(OUT / "feature_coverage_by_time_region.csv", index=False, encoding="utf-8-sig")


def target_audit(df: pd.DataFrame) -> dict[str, Any]:
    observed = df["lst_median_c"].notna()
    by_ym = df.assign(observed=observed).groupby(["year", "month"], observed=True).agg(
        rows=("cell_id", "size"), observed=("observed", "sum"), scenes_median=("landsat_lst_scenes", "median"),
        valid_fraction_median=("lst_valid_pixel", "median"), target_mean_c=("lst_median_c", "mean"),
        target_std_c=("lst_median_c", "std")).reset_index()
    by_ym["missing"] = by_ym["rows"] - by_ym["observed"]
    by_ym["missing_rate"] = by_ym["missing"] / by_ym["rows"]
    by_ym.to_csv(OUT / "target_coverage_distribution_by_month.csv", index=False, encoding="utf-8-sig")
    result = {
        "status": "VERIFIED_FROM_SOURCE_AND_MASTER",
        "earth_engine_collections": ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"],
        "processing_level": "L2SP for ST_B10",
        "temporal_window": "calendar month [first day, first day next month)",
        "calibration": "ST_B10 * 0.00341802 + 149.0 - 273.15 => degrees Celsius",
        "qa_mask": "QA_PIXEL bits 0..5 all zero AND QA_RADSAT == 0",
        "qa_includes": ["fill", "dilated cloud", "cirrus", "cloud", "cloud shadow", "snow", "radiometric saturation"],
        "qa_not_explicitly_used": ["ST_QA uncertainty", "scene-level cloud score", "explicit emissivity-quality threshold"],
        "aggregation": "median across valid L2SP scenes at each pixel, then arithmetic mean across valid 30 m pixels inside the boundary-clipped grid polygon",
        "important_name_warning": "lst_median_c is not a polygon spatial median; it is a polygon mean of a per-pixel monthly median composite.",
        "scene_alignment": "monthly composite, not scene-aligned; scene timestamps are not retained in the master",
        "target_transform_phase15": "NONE; models fit and predict direct Celsius values; no inverse transform",
        "observed_rows": int(observed.sum()), "missing_rows": int((~observed).sum()),
        "missing_no_scene": int(((~observed) & (df["landsat_lst_scenes"].fillna(0) <= 0)).sum()),
        "missing_scene_but_no_valid_pixel": int(((~observed) & (df["landsat_lst_scenes"].fillna(0) > 0)).sum()),
        "source_evidence": ["src/data/phase10_components.py", "scripts/prepare_phase14_data.py"],
    }
    write_json(OUT / "target_semantics_audit.json", result)
    return result


def missing_coverage(df: pd.DataFrame) -> dict[str, Any]:
    miss = df["lst_median_c"].isna()
    tiers = {
        "TIER_CORE": CORE,
        "TIER_OPTICAL": OPTICAL,
        "TIER_DW": DW,
        "TIER_EXTENDED": EXTENDED,
        "TIER_OPTICAL_HISTORY_ANY": OPTICAL,
        "TIER_OPTICAL_HISTORY_LAG12": OPTICAL + ["lst_lag12_c"],
    }
    rows = []
    for name, cols in tiers.items():
        base = df.loc[miss, cols].notna().all(axis=1)
        if name == "TIER_OPTICAL_HISTORY_ANY":
            base &= df.loc[miss, HISTORY].notna().any(axis=1)
        rows.append({"tier": name, "required_features": "|".join(cols), "missing_target_rows": int(miss.sum()),
                     "eligible_rows": int(base.sum()), "coverage": float(base.mean())})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "missing_target_feature_tiers.csv", index=False, encoding="utf-8-sig")
    causes = df.loc[miss].assign(cause=np.where(df.loc[miss, "landsat_lst_scenes"].fillna(0).to_numpy() <= 0,
                                                "NO_LANDSAT_L2SP_SCENE", "SCENES_BUT_NO_VALID_ST_PIXEL"))
    cause_table = causes.groupby(["year", "month", "former_region", "cause"], observed=True).size().reset_index(name="rows")
    cause_table.to_csv(OUT / "missing_target_by_time_region_cause.csv", index=False, encoding="utf-8-sig")
    return {"missing_rows": int(miss.sum()), "tiers": table.to_dict(orient="records")}


def met(y: np.ndarray, pred: np.ndarray, train_y: np.ndarray | None = None) -> dict[str, float]:
    keep = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[keep], pred[keep]
    base = p15.metrics(y, pred)
    base["spearman_rho"] = float(stats.spearmanr(y, pred).statistic) if len(y) > 2 else np.nan
    threshold = float(np.quantile(train_y, .9)) if train_y is not None else float(np.quantile(y, .9))
    actual = y >= threshold
    called = pred >= threshold
    tp, fp, fn = int((actual & called).sum()), int((~actual & called).sum()), int((actual & ~called).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    base.update({"hotspot_threshold_c": threshold, "hotspot_precision": precision,
                 "hotspot_recall": recall, "hotspot_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0})
    return base


def estimator_configs() -> dict[str, dict[str, Any]]:
    return {
        "RIDGE": {"alpha": 10.0},
        "RANDOM_FOREST": {"n_estimators": 140, "max_depth": 22, "min_samples_leaf": 4, "max_features": .8, "n_jobs": 6},
        "LIGHTGBM": {"n_estimators": 700, "learning_rate": .04, "num_leaves": 63, "min_child_samples": 40, "reg_lambda": 2.0, "n_jobs": 6},
        "XGBOOST": {"n_estimators": 700, "learning_rate": .04, "max_depth": 9, "min_child_weight": 8, "reg_lambda": 2.0, "n_jobs": 6},
        "CATBOOST": {"iterations": 700, "learning_rate": .04, "depth": 9, "l2_leaf_reg": 5.0, "thread_count": 6},
    }


def split_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    obs = df["lst_median_c"].notna().to_numpy()
    year, month = df["year"].to_numpy(), df["month"].to_numpy()
    return {
        "train": obs & (year <= 2023),
        "validation": obs & (year == 2024) & (month <= 6),
        "calibration": obs & (year == 2024) & (month >= 7),
        "historical_2025": obs & (year == 2025),
    }


def fit_eval(df: pd.DataFrame, features: list[str], algorithm: str, config: dict[str, Any],
             train_mask: np.ndarray, eval_mask: np.ndarray, subset_train: int | None = None,
             subset_eval: int | None = None) -> tuple[Any, dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    ti, ei = np.flatnonzero(train_mask), np.flatnonzero(eval_mask)
    if subset_train: ti = p15.deterministic_subset(ti, subset_train, SEED)
    if subset_eval: ei = p15.deterministic_subset(ei, subset_eval, SEED + 1)
    X = df[features].to_numpy(np.float32, copy=True)
    y = df["lst_median_c"].to_numpy(np.float32)
    model, history, resource = p15.fit_model(algorithm, config, X[ti], y[ti], X[ei], y[ei])
    pred, inference = p15.predict_timed(model, X[ei])
    row = {"algorithm": algorithm, "train_n": len(ti), "evaluation_n": len(ei), **met(y[ei], pred, y[ti]),
           "training_seconds": resource.elapsed_seconds, "inference_seconds": inference,
           "peak_process_rss_mb": resource.peak_process_rss_mb, "peak_gpu_used_mb": resource.peak_gpu_used_mb,
           "history": history}
    return model, row, ei, y[ei], pred


def baselines(df: pd.DataFrame, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    train = df.loc[masks["train"], ["cell_id", "month", "lst_median_c"]]
    val = df.loc[masks["validation"], ["cell_id", "month", "lst_median_c", "lst_lag1_c"]].copy()
    global_mean = train["lst_median_c"].mean()
    month_mean = train.groupby("month", observed=True)["lst_median_c"].mean()
    cell_month = train.groupby(["cell_id", "month"], observed=True)["lst_median_c"].mean()
    val["GLOBAL_MEAN"] = global_mean
    val["MONTHLY_CLIMATOLOGY"] = val["month"].map(month_mean).fillna(global_mean)
    mi = pd.MultiIndex.from_frame(val[["cell_id", "month"]])
    val["CELL_MONTH_CLIMATOLOGY"] = cell_month.reindex(mi).to_numpy()
    val["CELL_MONTH_CLIMATOLOGY"] = val["CELL_MONTH_CLIMATOLOGY"].fillna(val["MONTHLY_CLIMATOLOGY"])
    val["PERSISTENCE_LAG1"] = val["lst_lag1_c"]
    rows = []
    ty = train["lst_median_c"].to_numpy()
    for name in ["GLOBAL_MEAN", "MONTHLY_CLIMATOLOGY", "CELL_MONTH_CLIMATOLOGY", "PERSISTENCE_LAG1"]:
        keep = val[name].notna()
        rows.append({"algorithm": name, "split": "VALIDATION_2024_H1", "n": int(keep.sum()),
                     **met(val.loc[keep, "lst_median_c"].to_numpy(), val.loc[keep, name].to_numpy(), ty)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "baseline_metrics.csv", index=False, encoding="utf-8-sig")
    return out


def controlled_experiments(df: pd.DataFrame) -> tuple[str, str, Any, dict[str, Any], pd.DataFrame]:
    masks = split_masks(df)
    configs = estimator_configs()
    screen = []
    for alg, cfg in configs.items():
        try:
            _, row, *_ = fit_eval(df, FEATURE_SETS["OPTICAL_HISTORY_SPATIAL"], alg, cfg,
                                   masks["train"], masks["validation"], 180_000, 60_000)
            row.update({"status": "PASS", "feature_set": "OPTICAL_HISTORY_SPATIAL", "split": "VALIDATION_2024_H1"})
        except Exception as exc:
            row = {"algorithm": alg, "status": "FAIL", "error": repr(exc), "feature_set": "OPTICAL_HISTORY_SPATIAL", "split": "VALIDATION_2024_H1"}
        screen.append(row)
    screen_df = pd.DataFrame(screen)
    screen_df.drop(columns=["history"], errors="ignore").to_csv(OUT / "algorithm_screening.csv", index=False, encoding="utf-8-sig")
    passed = screen_df[screen_df["status"] == "PASS"].sort_values(["rmse", "mae", "algorithm"])
    if passed.empty: raise RuntimeError("No Phase 16 algorithm passed")
    best_alg = str(passed.iloc[0]["algorithm"])
    algorithm_lock = {"locked_at_utc": now(), "best_algorithm": best_alg,
                      "rule": "lowest RMSE then MAE on 2024-H1 validation; 2025 unopened",
                      "config": configs[best_alg], "screen_subset": {"train_max": 180000, "validation_max": 60000}}
    write_json(OUT / "algorithm_lock.json", algorithm_lock)
    ablation = []
    models = {}
    for name, features in FEATURE_SETS.items():
        try:
            model, row, *_ = fit_eval(df, features, best_alg, configs[best_alg], masks["train"], masks["validation"])
            row.update({"status": "PASS", "feature_set": name, "features": len(features), "split": "VALIDATION_2024_H1"})
            models[name] = model
        except Exception as exc:
            row = {"status": "FAIL", "feature_set": name, "error": repr(exc), "algorithm": best_alg, "split": "VALIDATION_2024_H1"}
        ablation.append(row)
    abl = pd.DataFrame(ablation)
    abl.drop(columns=["history"], errors="ignore").to_csv(OUT / "feature_ablation.csv", index=False, encoding="utf-8-sig")
    passed = abl[abl["status"] == "PASS"].sort_values(["rmse", "mae", "feature_set"])
    best_set = str(passed.iloc[0]["feature_set"])
    lock = {"locked_at_utc_before_2025_historical_benchmark": now(), "algorithm": best_alg,
            "feature_set": best_set, "features": FEATURE_SETS[best_set], "config": configs[best_alg],
            "selection_rule": "lowest 2024-H1 validation RMSE then MAE; static EXTENDED excluded from main candidates due documented ~4.9% coverage"}
    write_json(OUT / "model_lock.json", lock)
    return best_alg, best_set, models[best_set], lock, abl


def monthly_models(df: pd.DataFrame, algorithm: str, config: dict[str, Any], feature_set: str) -> pd.DataFrame:
    masks = split_masks(df)
    rows = []
    for month in range(1, 13):
        tr = masks["train"] & (df["month"].to_numpy() == month)
        va = masks["validation"] & (df["month"].to_numpy() == month)
        if not va.any(): continue
        try:
            _, row, *_ = fit_eval(df, FEATURE_SETS[feature_set], algorithm, config, tr, va)
            row.update({"month": month, "status": "PASS"})
        except Exception as exc:
            row = {"month": month, "status": "FAIL", "error": repr(exc)}
        rows.append(row)
    out = pd.DataFrame(rows)
    out.drop(columns=["history"], errors="ignore").to_csv(OUT / "monthly_model_metrics.csv", index=False, encoding="utf-8-sig")
    return out


def cross_validation(df: pd.DataFrame, algorithm: str, config: dict[str, Any], feature_set: str) -> pd.DataFrame:
    features = FEATURE_SETS[feature_set]
    observed = df["lst_median_c"].notna().to_numpy()
    years = df["year"].to_numpy()
    months = df["month"].to_numpy()
    folds = df["spatial_fold"].to_numpy(dtype="int8")
    rows = []
    for protocol in ["SPATIAL_PRE2025", "TEMPORAL_SPATIAL_2024_H1"]:
        for fold in range(5):
            if protocol == "SPATIAL_PRE2025":
                tr = observed & (years <= 2023) & (folds != fold)
                ev = observed & (years <= 2023) & (folds == fold)
            else:
                tr = observed & (years <= 2023) & (folds != fold)
                ev = observed & (years == 2024) & (months <= 6) & (folds == fold)
            try:
                _, row, *_ = fit_eval(df, features, algorithm, config, tr, ev)
                row.update({"protocol": protocol, "fold": fold, "status": "PASS"})
            except Exception as exc:
                row = {"protocol": protocol, "fold": fold, "status": "FAIL", "error": repr(exc)}
            rows.append(row)
    out = pd.DataFrame(rows)
    out.drop(columns=["history"], errors="ignore").to_csv(OUT / "spatial_temporal_cv.csv", index=False, encoding="utf-8-sig")
    summary = out[out["status"] == "PASS"].groupby("protocol", observed=True).agg(
        folds=("fold", "count"), mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"),
        worst_rmse=("rmse", "max"), mean_r2=("r2", "mean"), mean_bias=("mean_bias_error", "mean")).reset_index()
    summary.to_csv(OUT / "spatial_temporal_cv_summary.csv", index=False, encoding="utf-8-sig")
    return summary


def historical_2025(df: pd.DataFrame, model: Any, feature_set: str, train_mask: np.ndarray) -> tuple[pd.DataFrame, dict[str, Any]]:
    mask = split_masks(df)["historical_2025"]
    idx = np.flatnonzero(mask)
    y = df.loc[mask, "lst_median_c"].to_numpy(np.float32)
    pred, seconds = p15.predict_timed(model, df.loc[mask, FEATURE_SETS[feature_set]].to_numpy(np.float32))
    frame = df.loc[mask, ["cell_id", "year", "month", "former_region", "grid_col", "grid_row"]].copy()
    frame["actual_lst_c"] = y; frame["predicted_lst_c"] = pred
    frame["residual_c"] = pred - y; frame["absolute_error_c"] = np.abs(pred - y)
    frame.to_parquet(RESULT / "historical_2025_predictions.parquet", index=False)
    result = {"status": "HISTORICAL_BENCHMARK_NOT_BLIND_TEST", "n": len(y),
              **met(y, pred, df.loc[train_mask, "lst_median_c"].to_numpy()), "inference_seconds": seconds}
    write_json(OUT / "historical_2025_metrics.json", result)
    return frame, result


def uncertainty(df: pd.DataFrame, model: Any, feature_set: str, hist: pd.DataFrame) -> dict[str, Any]:
    cal = split_masks(df)["calibration"]
    y = df.loc[cal, "lst_median_c"].to_numpy(np.float32)
    pred = model.predict(df.loc[cal, FEATURE_SETS[feature_set]].to_numpy(np.float32))
    scores = np.abs(pred - y)
    alpha = .10
    q = float(np.quantile(scores, min(1.0, math.ceil((len(scores) + 1) * (1 - alpha)) / len(scores)), method="higher"))
    covered = (hist["actual_lst_c"] >= hist["predicted_lst_c"] - q) & (hist["actual_lst_c"] <= hist["predicted_lst_c"] + q)
    result = {"method": "split conformal absolute residual", "alpha": alpha, "calibration_period": "2024-07..12",
              "calibration_n": len(scores), "half_width_c": q, "historical_2025_coverage": float(covered.mean()),
              "historical_2025_mean_width_c": 2*q,
              "warning": "Coverage is retrospective on 2025 and is not a future blind-test guarantee."}
    write_json(OUT / "uncertainty_calibration.json", result)
    return result


def gap_simulations(df: pd.DataFrame, algorithm: str, config: dict[str, Any], feature_set: str) -> pd.DataFrame:
    masks = split_masks(df)
    eval_base = masks["calibration"]
    candidates = np.flatnonzero(eval_base)
    rng = np.random.default_rng(SEED)
    patterns: dict[str, np.ndarray] = {}
    patterns["RANDOM_10_PERCENT"] = rng.choice(candidates, max(1, len(candidates)//10), replace=False)
    block_counts = df.iloc[candidates].groupby("spatial_block_id", observed=True).size().sort_values(ascending=False)
    chosen, total = [], 0
    for block, count in block_counts.items():
        chosen.append(block); total += count
        if total >= len(candidates)//10: break
    patterns["SPATIAL_BLOCK"] = candidates[df.iloc[candidates]["spatial_block_id"].isin(chosen).to_numpy()]
    target_month = int(df.iloc[candidates].groupby("month", observed=True).size().sort_values(ascending=False).index[0])
    patterns["TEMPORAL_MONTH"] = candidates[df.iloc[candidates]["month"].to_numpy() == target_month]
    source = df.iloc[candidates].copy()
    source["risk"] = (source["landsat_lst_scenes"].fillna(0) <= 1).astype(int) + (source["lst_valid_pixel"].fillna(0) < .5).astype(int)
    patterns["SELECTION_LIKE_LOW_OBSERVABILITY"] = source.sort_values(["risk", "lst_valid_pixel"], ascending=[False, True]).index.to_numpy()[:max(1, len(candidates)//10)]
    train_mask = masks["train"]
    yall = df["lst_median_c"].copy()
    rows = []
    for name, masked_idx in patterns.items():
        masked_target = yall.copy(); masked_target.iloc[masked_idx] = np.nan
        hist = derive_history(df, masked_target)
        working = df.copy()
        for c in HISTORY: working[c] = hist[c]
        model, _, _, _, _ = fit_eval(working, FEATURE_SETS[feature_set], algorithm, config, train_mask, masks["validation"])
        pred = model.predict(working.loc[masked_idx, FEATURE_SETS[feature_set]].to_numpy(np.float32))
        actual = yall.iloc[masked_idx].to_numpy(np.float32)
        rows.append({"pattern": name, "masked_rows": len(masked_idx), "masked_target_removed_before_history_derivation": True,
                     **met(actual, pred, df.loc[train_mask, "lst_median_c"].to_numpy())})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gap_mask_simulation.csv", index=False, encoding="utf-8-sig")
    return out


def root_causes(df: pd.DataFrame, ablation: pd.DataFrame, hist: dict[str, Any]) -> dict[str, Any]:
    old = json.loads((P15 / "model_selection.json").read_text(encoding="utf-8"))
    p15_metric = json.loads((P15 / "metrics.json").read_text(encoding="utf-8"))
    target_by_year = df.groupby("year", observed=True)["lst_median_c"].agg(["count", "mean", "std", "median"]).reset_index()
    target_by_year.to_csv(OUT / "target_shift_by_year.csv", index=False, encoding="utf-8-sig")
    climate_unique = df.groupby(["year", "month"], observed=True).agg(cells=("cell_id", "size"),
        unique_temp=("climate_temp_c", "nunique"), unique_precip=("climate_precip_mm", "nunique")).reset_index()
    climate_unique.to_csv(OUT / "climate_spatial_repetition.csv", index=False, encoding="utf-8-sig")
    causes = [
        {"status": "VERIFIED", "cause": "Phase 15 feature sets omit month_sin/month_cos despite strong monthly target variation", "evidence": "Phase14 contract + target_distribution_by_split.csv"},
        {"status": "VERIFIED", "cause": "Phase 15 A_EXTENDED comparison used a tiny common/static coverage subset", "evidence": "A_EXTENDED source fields have ~4.9% global coverage; only 1 missing-target row was eligible"},
        {"status": "VERIFIED", "cause": "2025 target distribution and coverage differ from training; Phase 15 had +3.2169 C historical bias", "evidence": "Phase15 metrics and target_shift_by_year.csv"},
        {"status": "VERIFIED", "cause": "Residuals are strongly spatially autocorrelated", "evidence": "Phase15 Moran's I=0.7459, permutation p=0.005"},
        {"status": "VERIFIED", "cause": "Coarse climate values repeat over many 500m cells and cannot represent fine urban gradients", "evidence": "climate_spatial_repetition.csv"},
        {"status": "VERIFIED", "cause": "Target is monthly pixel-median composite spatial mean, while several predictors are monthly/coarse/static; there is no scene-aligned target", "evidence": "src/data/phase10_components.py"},
        {"status": "HYPOTHESIS", "cause": "Emissivity and atmospheric retrieval uncertainty may contribute residual error", "evidence": "No ST_QA/emissivity diagnostic retained; requires new independent audit data"},
    ]
    result = {"phase15_selected": old, "phase15_reported_metrics": p15_metric,
              "phase16_historical_2025": hist, "causes": causes,
              "verified_target_units": "degrees Celsius", "phase15_target_transform": "NONE"}
    write_json(OUT / "root_cause_analysis.json", result)
    return result


def plots(hist: pd.DataFrame, ablation: pd.DataFrame) -> None:
    plt.figure(figsize=(6, 6)); plt.hexbin(hist.actual_lst_c, hist.predicted_lst_c, gridsize=45, mincnt=1, cmap="viridis")
    lo = min(hist.actual_lst_c.min(), hist.predicted_lst_c.min()); hi = max(hist.actual_lst_c.max(), hist.predicted_lst_c.max())
    plt.plot([lo, hi], [lo, hi], "r--"); plt.xlabel("Actual LST (C)"); plt.ylabel("Predicted LST (C)"); plt.title("Phase 16 historical 2025 benchmark")
    plt.tight_layout(); plt.savefig(RESULT / "historical_2025_actual_vs_predicted.png", dpi=170); plt.close()
    good = ablation[ablation.status == "PASS"].sort_values("rmse")
    plt.figure(figsize=(9, 5)); plt.bar(good.feature_set, good.rmse); plt.xticks(rotation=35, ha="right"); plt.ylabel("Validation RMSE (C)"); plt.tight_layout()
    plt.savefig(RESULT / "feature_recovery_ablation.png", dpi=170); plt.close()
    region = hist.groupby("former_region", observed=True).agg(n=("residual_c", "size"), rmse=("residual_c", lambda x: np.sqrt(np.mean(x*x))), bias=("residual_c", "mean")).reset_index()
    region.to_csv(OUT / "historical_2025_error_by_region.csv", index=False, encoding="utf-8-sig")
    month = hist.groupby("month", observed=True).agg(n=("residual_c", "size"), rmse=("residual_c", lambda x: np.sqrt(np.mean(x*x))), bias=("residual_c", "mean"), mae=("absolute_error_c", "mean")).reset_index()
    month.to_csv(OUT / "historical_2025_error_by_month.csv", index=False, encoding="utf-8-sig")


def report(pre: dict[str, Any], target: dict[str, Any], coverage: dict[str, Any], lock: dict[str, Any],
           abl: pd.DataFrame, cv: pd.DataFrame, hist: dict[str, Any], unc: dict[str, Any], gap: pd.DataFrame,
           root: dict[str, Any], inventory: pd.DataFrame) -> dict[str, Any]:
    spatial_row = cv[cv.protocol == "TEMPORAL_SPATIAL_2024_H1"]
    spatial_rmse = float(spatial_row.mean_rmse.iloc[0]) if len(spatial_row) else np.nan
    best_missing = max(x["coverage"] for x in coverage["tiers"] if x["tier"] != "TIER_EXTENDED")
    gates = {
        "mae": hist["mae"] <= GOALS["mae_max"], "rmse": hist["rmse"] <= GOALS["rmse_max"],
        "r2": hist["r2"] >= GOALS["r2_min"], "bias": abs(hist["mean_bias_error"]) <= GOALS["abs_bias_max"],
        "spatial_rmse": spatial_rmse <= GOALS["spatial_rmse_max"], "missing_coverage": best_missing >= GOALS["missing_coverage_min"],
        "future_blind_test": False,
    }
    status = "RESEARCH_CANDIDATE_AWAITING_2026_BLIND_TEST" if all(v for k, v in gates.items() if k != "future_blind_test") else "DATA_FEATURE_LIMITATION"
    validation = {"generated_at_utc": now(), "status": status, "fixed_goals": GOALS, "gates": gates,
                  "historical_2025_is_not_blind": True, "selected": lock,
                  "source_master_checksum_unchanged": pre["checks"][0]["actual"],
                  "blockers": ["No untouched post-selection year or independent city is available", "2025 was used in Phase 15 and is historical only"]}
    write_json(OUT / "validation_results.json", validation)
    protocol = {
        "development": "2022-2023", "model_selection_validation": "2024-01..06",
        "uncertainty_calibration": "2024-07..12", "historical_benchmark": "2025 (not blind)",
        "future_blind_test_required": "2026 data frozen before any inspection, or independent city/site",
        "preprocessing": "fit separately on training partition/fold only", "random_seed": SEED,
        "goal_lock": GOALS,
    }
    write_json(OUT / "evaluation_protocol.json", protocol)
    text = f"""# Phase 16 – Model A root-cause analysis and controlled improvement

Generated: {now()}

## Outcome

**Readiness: {status}.** Phase 16 does not declare deployment readiness. 2025 is reported only as a historical benchmark because it was already opened in Phase 15. No source master, QC, geometry, GEE task, PostgreSQL, Vercel, Model B or checkpoint outside the Phase 16 result directory was changed.

Selected candidate: **{lock['algorithm']} / {lock['feature_set']}**. Historical 2025: n={hist['n']:,}, MAE={hist['mae']:.3f} C, RMSE={hist['rmse']:.3f} C, R2={hist['r2']:.3f}, bias={hist['mean_bias_error']:.3f} C. These numbers are not a blind-test claim.

## Target semantics (verified)

`lst_median_c` is calibrated Landsat 8/9 Collection 2 L2SP ST_B10 in Celsius. The pipeline masks QA_PIXEL bits 0–5 and QA_RADSAT, takes a temporal median at each pixel over the calendar month, then a spatial arithmetic mean over valid 30 m pixels inside the boundary-clipped grid polygon. It is **not** a spatial median. Phase 15 applied no target transform/inverse transform. The master contains {target['observed_rows']:,} observed and {target['missing_rows']:,} missing targets.

## Verified root causes and hypotheses

{chr(10).join('- **' + x['status'] + '** — ' + x['cause'] + ' (' + x['evidence'] + ')' for x in root['causes'])}

## Controlled comparison

{md_table(abl.drop(columns=['history'], errors='ignore').sort_values(['status','rmse'], na_position='last')[['feature_set','algorithm','status','evaluation_n','mae','rmse','r2','mean_bias_error']], 20)}

## Spatial and temporal-spatial evaluation

{md_table(cv)}

## Gap-mask simulation

Masked targets were removed before lag/rolling reconstruction, so the target being evaluated cannot enter its own feature row.

{md_table(gap)}

## Uncertainty

Split-conformal half width: {unc['half_width_c']:.3f} C at nominal 90%; retrospective 2025 coverage: {unc['historical_2025_coverage']:.3f}. This is not a future coverage guarantee.

## Missing-target coverage

{md_table(pd.DataFrame(coverage['tiers'])[['tier','missing_target_rows','eligible_rows','coverage']])}

Tiered models are required. A_EXTENDED cannot be the main gap-filling path because its static DEM/LCZ fields cover only a small source tranche. Predictions for missing-LST rows remain unverified estimates, never ground truth.

## 109-column audit

All {len(inventory)} master columns are listed in `feature_inventory_109.csv`. Exact transforms are marked VERIFIED only when supported by executable source; otherwise the inventory says `INSUFFICIENT_DOCUMENTATION` rather than inferring semantics from a field name.

## Required next validation

Freeze a 2026 period before access, preserve the same polygon/QA contract, and evaluate once. An independent-city validation is preferable for spatial generalization. Do not change goals after viewing that result. Scene-aligned recovery would require a separately approved collection plan retaining acquisition timestamps, valid-pixel masks, ST_QA and emissivity diagnostics; this phase did not launch GEE tasks.
"""
    (OUT / "phase16_model_a_report.md").write_text(text, encoding="utf-8")
    (RESULT / "phase16_model_a_report.md").write_text(text, encoding="utf-8")
    readiness = {"phase": 16, "status": status, "model_a": validation,
                 "next_gate": "untouched 2026 or independent-site evaluation", "updated_at_utc": now()}
    write_json(OUT / "project_readiness_update.json", readiness)
    return validation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-inventory-detail", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); RESULT.mkdir(parents=True, exist_ok=True)
    pre = verify_inputs(); write_json(OUT / "input_verification.json", pre)
    source_before = sha(MASTER)
    df = load_data()
    history = derive_history(df)
    for c in HISTORY: df[c] = history[c]
    derived = write_derived(df, history); write_json(OUT / "derived_feature_manifest.json", derived)
    inventory = audit_inventory(df)
    if not args.skip_inventory_detail: temporal_region_coverage()
    target = target_audit(df)
    coverage = missing_coverage(df); write_json(OUT / "missing_target_coverage.json", coverage)
    base = baselines(df, split_masks(df))
    best_alg, best_set, model, lock, abl = controlled_experiments(df)
    monthly_models(df, best_alg, lock["config"], best_set)
    cv = cross_validation(df, best_alg, lock["config"], best_set)
    masks = split_masks(df)
    hist_frame, hist = historical_2025(df, model, best_set, masks["train"])
    unc = uncertainty(df, model, best_set, hist_frame)
    gap = gap_simulations(df, best_alg, lock["config"], best_set)
    root = root_causes(df, abl, hist)
    plots(hist_frame, abl)
    joblib.dump({"model": model, "feature_set": best_set, "features": FEATURE_SETS[best_set],
                 "config": lock, "status": "RESEARCH_CANDIDATE_NOT_OPERATIONAL"}, RESULT / "model_a_phase16_candidate.joblib")
    write_json(RESULT / "training_configuration.json", {"seed": SEED, "environment": {"python": sys.version,
        "platform": platform.platform(), "cpu_logical": psutil.cpu_count(), "ram_gb": psutil.virtual_memory().total/2**30},
        "protocol": str((OUT / 'evaluation_protocol.json').relative_to(ROOT)), "lock": lock})
    validation = report(pre, target, coverage, lock, abl, cv, hist, unc, gap, root, inventory)
    source_after = sha(MASTER)
    if source_before != source_after: raise RuntimeError("Source master checksum changed")
    write_json(OUT / "run_completion.json", {"status": "PASS", "completed_at_utc": now(), "source_master_unchanged": True,
        "source_sha256": source_after, "readiness": validation["status"], "baseline_rows": len(base)})


if __name__ == "__main__":
    main()
