"""Phase 15 controlled Model A training and evaluation.

This script is intentionally self-contained and conservative:
- it verifies Phase 14 hashes/contracts before reading model data;
- it never changes the Phase 14 master, targets, QC or split manifests;
- every preprocessor is fit on the corresponding training rows only;
- validation is used for pilot/configuration selection, test is evaluated only
  after configurations are locked;
- native-coverage and common-coverage comparisons are kept distinct;
- missing-LST predictions are written as unverified inference, never targets.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except Exception:  # pragma: no cover - recorded in environment report
    lgb = None

try:
    import xgboost as xgb
except Exception:  # pragma: no cover
    xgb = None

try:
    from catboost import CatBoostRegressor
except Exception:  # pragma: no cover
    CatBoostRegressor = None


ROOT = Path(__file__).resolve().parents[1]
MASTER_DIR = ROOT / "data" / "full_city" / "master"
PHASE14_REPORT = ROOT / "reports" / "phase14_data_preparation"
MODEL_DATA = MASTER_DIR / "lst_estimation_dataset.parquet"
MASTER = MASTER_DIR / "grid_month_features.parquet"
MANIFEST = MASTER_DIR / "phase14_master_manifest.json"
CONTRACT = PHASE14_REPORT / "model_feature_contract.json"
READINESS = PHASE14_REPORT / "readiness_summary.json"
VALIDATION14 = PHASE14_REPORT / "validation_results.json"
SEED = 20261124

FEATURE_GROUPS: dict[str, list[str]] = {
    "A_CORE": [
        "climate_temp_c",
        "climate_precip_mm",
        "population_density_per_km2",
        "boundary_intersection_ratio",
        "road_density_km_per_km2",
        "distance_to_major_road_m",
    ],
    "A_WITHOUT_DW": [
        "climate_temp_c",
        "climate_precip_mm",
        "population_density_per_km2",
        "boundary_intersection_ratio",
        "road_density_km_per_km2",
        "distance_to_major_road_m",
        "ndvi",
        "ndbi",
        "mndwi",
    ],
    "A_WITH_DW": [
        "climate_temp_c",
        "climate_precip_mm",
        "population_density_per_km2",
        "boundary_intersection_ratio",
        "road_density_km_per_km2",
        "distance_to_major_road_m",
        "ndvi",
        "ndbi",
        "mndwi",
        "dw_water_prob",
        "dw_trees_prob",
        "dw_grass_prob",
        "dw_flooded_vegetation_prob",
        "dw_crops_prob",
        "dw_shrub_and_scrub_prob",
        "dw_built_prob",
        "dw_bare_prob",
        "dw_snow_and_ice_prob",
    ],
    "A_EXTENDED": [
        "climate_temp_c",
        "climate_precip_mm",
        "population_density_per_km2",
        "boundary_intersection_ratio",
        "road_density_km_per_km2",
        "distance_to_major_road_m",
        "ndvi",
        "ndbi",
        "mndwi",
        "dw_water_prob",
        "dw_trees_prob",
        "dw_grass_prob",
        "dw_flooded_vegetation_prob",
        "dw_crops_prob",
        "dw_shrub_and_scrub_prob",
        "dw_built_prob",
        "dw_bare_prob",
        "dw_snow_and_ice_prob",
        "elevation_m_mean",
        "slope_deg_mean",
        "LCZ_Filter_mode",
    ],
}

ELIGIBILITY = {
    "A_CORE": "eligible_a_core",
    "A_WITHOUT_DW": "eligible_a_without_dw",
    "A_WITH_DW": "eligible_a_with_dw",
    "A_EXTENDED": "eligible_a_extended",
}

DW_FEATURES = [c for c in FEATURE_GROUPS["A_WITH_DW"] if c.startswith("dw_")]
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")


def dataframe_markdown(frame: pd.DataFrame) -> str:
    """Render a compact Markdown table without pandas' optional tabulate dependency."""
    if frame.empty:
        return "_No rows._"
    display = frame.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda v: "" if pd.isna(v) else f"{float(v):.5g}")
        else:
            display[col] = display[col].map(lambda v: "" if pd.isna(v) else str(v).replace("|", "\\|"))
    header = "| " + " | ".join(map(str, display.columns)) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in display.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(type(value).__name__)


def package_version(module: Any) -> str | None:
    return getattr(module, "__version__", None) if module is not None else None


@dataclass
class ResourceResult:
    elapsed_seconds: float
    peak_process_rss_mb: float
    peak_system_used_ram_mb: float
    peak_gpu_used_mb: float | None
    gpu_poll_status: str


class ResourceMonitor:
    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self.process = psutil.Process(os.getpid())
        self.start_time = 0.0
        self.peak_rss = 0
        self.peak_system = 0
        self.peak_gpu: float | None = None
        self.gpu_status = "NOT_POLLED"
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def _poll_gpu(self) -> None:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                values = [float(v.strip()) for v in proc.stdout.splitlines() if v.strip()]
                used = max(values) if values else 0.0
                self.peak_gpu = used if self.peak_gpu is None else max(self.peak_gpu, used)
                self.gpu_status = "PASS"
            else:
                self.gpu_status = "UNAVAILABLE"
        except Exception:
            self.gpu_status = "UNAVAILABLE"

    def _run(self) -> None:
        gpu_counter = 0
        while not self.stop_event.wait(self.interval):
            with contextlib.suppress(Exception):
                rss = self.process.memory_info().rss
                self.peak_rss = max(self.peak_rss, rss)
                vm = psutil.virtual_memory()
                self.peak_system = max(self.peak_system, vm.total - vm.available)
            gpu_counter += 1
            if gpu_counter % 8 == 0:
                self._poll_gpu()

    def __enter__(self) -> "ResourceMonitor":
        self.start_time = time.perf_counter()
        self.peak_rss = self.process.memory_info().rss
        vm = psutil.virtual_memory()
        self.peak_system = vm.total - vm.available
        self._poll_gpu()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)

    def result(self) -> ResourceResult:
        return ResourceResult(
            elapsed_seconds=time.perf_counter() - self.start_time,
            peak_process_rss_mb=self.peak_rss / 2**20,
            peak_system_used_ram_mb=self.peak_system / 2**20,
            peak_gpu_used_mb=self.peak_gpu,
            gpu_poll_status=self.gpu_status,
        )


def verify_phase14() -> dict[str, Any]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    validation = json.loads(VALIDATION14.read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []
    expected_groups = manifest["model_a_feature_groups"]
    for name, cols in FEATURE_GROUPS.items():
        checks.append({"check": f"feature_group:{name}", "status": "PASS" if expected_groups[name] == cols else "FAIL"})
    expected_artifacts = {a["artifact"]: a for a in manifest["artifacts"]}
    for filename in ["grid_month_features.parquet", "lst_estimation_dataset.parquet", "phase14_split_manifest.parquet", "phase14_eligibility_mask.parquet"]:
        path = MASTER_DIR / filename
        actual = sha256_file(path)
        expected = expected_artifacts[filename]["sha256"]
        checks.append({"check": f"sha256:{filename}", "status": "PASS" if actual == expected else "FAIL", "expected": expected, "actual": actual})
    schema_cols = set(pq.ParquetFile(MODEL_DATA).schema_arrow.names)
    forbidden = set(contract["excluded_predictors"])
    used = {f for values in FEATURE_GROUPS.values() for f in values}
    checks.append({"check": "no_forbidden_predictor", "status": "PASS" if not (used & forbidden) else "FAIL", "intersection": sorted(used & forbidden)})
    checks.append({"check": "all_predictors_exist", "status": "PASS" if used <= schema_cols else "FAIL", "missing": sorted(used - schema_cols)})
    checks.append({"check": "phase14_validation", "status": validation.get("status", "FAIL")})
    checks.append({"check": "master_rows_columns", "status": "PASS" if (pq.ParquetFile(MASTER).metadata.num_rows == 1_342_176 and len(pq.ParquetFile(MASTER).schema_arrow.names) == 109) else "FAIL"})
    status = "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL"
    if status != "PASS":
        raise RuntimeError(f"Phase 14 prerequisite verification failed: {checks}")
    return {
        "generated_at_utc": utc_now(),
        "status": status,
        "source_signature": manifest["source_signature"],
        "master_rows": pq.ParquetFile(MASTER).metadata.num_rows,
        "master_columns": len(pq.ParquetFile(MASTER).schema_arrow.names),
        "checks": checks,
    }


def load_model_data() -> pd.DataFrame:
    meta = ["cell_id", "year", "month", "former_region", "spatial_block_id", "temporal_split", "spatial_fold", "lst_median_c"]
    eligible = list(ELIGIBILITY.values())
    cols = list(dict.fromkeys(meta + eligible + FEATURE_GROUPS["A_EXTENDED"]))
    df = pq.read_table(MODEL_DATA, columns=cols).to_pandas(split_blocks=True, self_destruct=True)
    for c in FEATURE_GROUPS["A_EXTENDED"] + ["lst_median_c"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in eligible:
        df[c] = df[c].astype(bool)
    df["year"] = df["year"].astype("int16")
    df["month"] = df["month"].astype("int8")
    df["spatial_fold"] = df["spatial_fold"].astype("int8")
    split_map = {
        "TRAIN_2022_2023": "train",
        "VALIDATION_2024": "validation",
        "TEST_2025": "test",
    }
    df["temporal_split"] = df["temporal_split"].map(split_map).fillna(df["temporal_split"])
    observed = set(df["temporal_split"].dropna().unique())
    if observed != {"train", "validation", "test"}:
        raise RuntimeError(f"Unexpected temporal split labels after normalization: {sorted(observed)}")
    return df


def finite_audit(df: pd.DataFrame, out: Path) -> dict[str, Any]:
    rows = []
    numeric_cols = FEATURE_GROUPS["A_EXTENDED"] + ["lst_median_c"]
    for c in numeric_cols:
        s = df[c].astype("float64")
        finite = np.isfinite(s.to_numpy())
        present = s.notna().to_numpy()
        vals = s.to_numpy()[finite]
        q = np.quantile(vals, [0, .01, .05, .5, .95, .99, 1]) if len(vals) else [np.nan] * 7
        rows.append({
            "feature": c,
            "dtype": str(df[c].dtype),
            "rows": len(df),
            "missing": int((~present).sum()),
            "positive_infinity": int(np.isposinf(s.to_numpy()).sum()),
            "negative_infinity": int(np.isneginf(s.to_numpy()).sum()),
            "mean": float(np.mean(vals)) if len(vals) else np.nan,
            "std": float(np.std(vals)) if len(vals) else np.nan,
            "min": q[0], "p01": q[1], "p05": q[2], "median": q[3], "p95": q[4], "p99": q[5], "max": q[6],
        })
    audit = pd.DataFrame(rows)
    audit.to_csv(out / "feature_distribution_audit.csv", index=False, encoding="utf-8-sig")
    target_rows = []
    for split, group in df.groupby("temporal_split", observed=True):
        s = group["lst_median_c"].dropna().astype(float)
        target_rows.append({"split": split, "n": len(s), "mean": s.mean(), "std": s.std(), "min": s.min(), "p05": s.quantile(.05), "median": s.median(), "p95": s.quantile(.95), "max": s.max()})
    pd.DataFrame(target_rows).to_csv(out / "target_distribution_by_split.csv", index=False, encoding="utf-8-sig")
    inf_count = int(audit["positive_infinity"].sum() + audit["negative_infinity"].sum())
    return {"status": "PASS" if inf_count == 0 else "FAIL", "infinity_count": inf_count, "features_audited": len(rows)}


def selection_bias_audit(out: Path) -> dict[str, Any]:
    cols = [
        "cell_id", "year", "month", "grid_col", "grid_row", "former_region", "lst_median_c", "lst_missing",
        "climate_temp_c", "climate_precip_mm", "population_density_per_km2", "boundary_intersection_ratio",
        "road_density_km_per_km2", "distance_to_major_road_m", "ndvi", "ndbi", "mndwi",
        "dw_water_prob", "dw_trees_prob", "dw_built_prob", "dw_bare_prob",
    ]
    data = pq.read_table(MASTER, columns=cols).to_pandas(split_blocks=True, self_destruct=True)
    data["observed_lst"] = data["lst_median_c"].notna()
    by_month = data.groupby(["year", "month"], observed=True)["observed_lst"].agg(["count", "sum", "mean"]).reset_index()
    by_month["missing"] = by_month["count"] - by_month["sum"]
    by_month["missing_rate"] = 1 - by_month["mean"]
    by_month.to_csv(out / "selection_bias_by_month.csv", index=False, encoding="utf-8-sig")
    by_region = data.groupby("former_region", observed=True)["observed_lst"].agg(["count", "sum", "mean"]).reset_index()
    by_region["missing"] = by_region["count"] - by_region["sum"]
    by_region["missing_rate"] = 1 - by_region["mean"]
    by_region.to_csv(out / "selection_bias_by_region.csv", index=False, encoding="utf-8-sig")
    env_cols = [c for c in cols if c not in {"cell_id", "year", "month", "grid_col", "grid_row", "former_region", "lst_median_c", "lst_missing"}]
    comparisons = []
    for c in env_cols:
        obs = pd.to_numeric(data.loc[data["observed_lst"], c], errors="coerce").dropna().astype(float)
        miss = pd.to_numeric(data.loc[~data["observed_lst"], c], errors="coerce").dropna().astype(float)
        pooled = math.sqrt((obs.var(ddof=1) + miss.var(ddof=1)) / 2) if len(obs) > 1 and len(miss) > 1 else np.nan
        smd = (obs.mean() - miss.mean()) / pooled if pooled and np.isfinite(pooled) and pooled > 0 else np.nan
        comparisons.append({
            "feature": c, "observed_n": len(obs), "missing_target_n": len(miss),
            "observed_mean": obs.mean(), "missing_target_mean": miss.mean(),
            "observed_median": obs.median(), "missing_target_median": miss.median(),
            "standardized_mean_difference": smd,
            "observed_feature_missing_rate": 1 - len(obs) / max(int(data["observed_lst"].sum()), 1),
            "missing_target_feature_missing_rate": 1 - len(miss) / max(int((~data["observed_lst"]).sum()), 1),
        })
    comp = pd.DataFrame(comparisons)
    comp.to_csv(out / "selection_bias_environment.csv", index=False, encoding="utf-8-sig")
    spatial = data.groupby(["grid_col", "grid_row"], observed=True)["observed_lst"].mean().reset_index(name="observed_rate")
    spatial.to_parquet(out / "selection_bias_spatial_coverage.parquet", index=False)
    plt.figure(figsize=(8, 5))
    pivot = by_month.pivot(index="year", columns="month", values="missing_rate")
    plt.imshow(pivot.values, aspect="auto", cmap="magma", vmin=0, vmax=max(.5, float(np.nanmax(pivot.values))))
    plt.colorbar(label="Missing LST rate")
    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xlabel("Month"); plt.ylabel("Year"); plt.title("Observed-target selection: missing LST rate")
    plt.tight_layout(); plt.savefig(out / "selection_bias_by_month.png", dpi=170); plt.close()
    result = {
        "rows": len(data), "observed": int(data["observed_lst"].sum()), "missing": int((~data["observed_lst"]).sum()),
        "overall_missing_rate": float((~data["observed_lst"]).mean()),
        "max_abs_environment_smd": float(comp["standardized_mean_difference"].abs().max()),
        "largest_smd_feature": str(comp.loc[comp["standardized_mean_difference"].abs().idxmax(), "feature"]),
        "status": "BIAS_PRESENT_REQUIRES_CAUTION",
    }
    del data
    return result


def coverage_mask(df: pd.DataFrame, group: str, coverage: str) -> np.ndarray:
    if coverage == "NATIVE":
        return df[ELIGIBILITY[group]].to_numpy(bool)
    if coverage == "COMMON_ALL":
        return df[ELIGIBILITY["A_EXTENDED"]].to_numpy(bool)
    if coverage == "COMMON_DW":
        return df[ELIGIBILITY["A_WITH_DW"]].to_numpy(bool)
    raise ValueError(coverage)


def deterministic_subset(indices: np.ndarray, n: int, seed: int) -> np.ndarray:
    if len(indices) <= n:
        return indices
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, size=n, replace=False))


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    residual = pred - y
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(math.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
        "median_absolute_error": float(median_absolute_error(y, pred)),
        "mean_bias_error": float(np.mean(residual)),
    }


class MeanBaseline:
    def __init__(self) -> None:
        self.mean_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, **_: Any) -> "MeanBaseline":
        self.mean_ = float(np.mean(y)); return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.mean_, dtype=np.float32)


class ClimatologyBaseline:
    def __init__(self) -> None:
        self.month_means_: dict[int, float] = {}
        self.global_mean_: float | None = None

    def fit(self, months: np.ndarray, y: np.ndarray, **_: Any) -> "ClimatologyBaseline":
        self.global_mean_ = float(np.mean(y))
        for m in range(1, 13):
            values = y[months == m]
            self.month_means_[m] = float(np.mean(values)) if len(values) else self.global_mean_
        return self

    def predict(self, months: np.ndarray) -> np.ndarray:
        return np.array([self.month_means_.get(int(m), self.global_mean_) for m in months], dtype=np.float32)


def build_estimator(name: str, config: dict[str, Any]) -> Any:
    if name == "RIDGE":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=config["alpha"])),
        ])
    if name == "RANDOM_FOREST":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestRegressor(
                n_estimators=config["n_estimators"], max_depth=config["max_depth"],
                min_samples_leaf=config["min_samples_leaf"], max_features=config["max_features"],
                n_jobs=config.get("n_jobs", 6), random_state=SEED,
            )),
        ])
    if name == "LIGHTGBM":
        if lgb is None: raise RuntimeError("lightgbm unavailable")
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", lgb.LGBMRegressor(
                n_estimators=config["n_estimators"], learning_rate=config["learning_rate"],
                num_leaves=config["num_leaves"], max_depth=config.get("max_depth", -1),
                min_child_samples=config.get("min_child_samples", 30), subsample=.85,
                colsample_bytree=.9, reg_lambda=config.get("reg_lambda", 1.0),
                random_state=SEED, n_jobs=config.get("n_jobs", 6), verbosity=-1,
            )),
        ])
    if name == "XGBOOST":
        if xgb is None: raise RuntimeError("xgboost unavailable")
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", xgb.XGBRegressor(
                n_estimators=config["n_estimators"], learning_rate=config["learning_rate"],
                max_depth=config["max_depth"], min_child_weight=config.get("min_child_weight", 5),
                subsample=.85, colsample_bytree=.9, reg_lambda=config.get("reg_lambda", 1.0),
                objective="reg:squarederror", eval_metric="rmse", tree_method="hist", device="cpu",
                random_state=SEED, n_jobs=config.get("n_jobs", 6),
            )),
        ])
    if name == "CATBOOST":
        if CatBoostRegressor is None: raise RuntimeError("catboost unavailable")
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", CatBoostRegressor(
                iterations=config["iterations"], learning_rate=config["learning_rate"],
                depth=config["depth"], l2_leaf_reg=config.get("l2_leaf_reg", 3.0),
                loss_function="RMSE", random_seed=SEED, thread_count=config.get("thread_count", 6),
                task_type="CPU", verbose=False, allow_writing_files=False,
            )),
        ])
    raise ValueError(name)


def fit_model(name: str, config: dict[str, Any], X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> tuple[Any, dict[str, Any], ResourceResult]:
    model = build_estimator(name, config)
    history: dict[str, Any] = {"status": "NOT_SUPPORTED_OR_NOT_CAPTURED"}
    with ResourceMonitor() as monitor:
        if name in {"LIGHTGBM", "XGBOOST", "CATBOOST"} and X_val is not None and y_val is not None:
            imputer = model.named_steps["imputer"]
            estimator = model.named_steps["model"]
            Xt = imputer.fit_transform(X_train)
            Xv = imputer.transform(X_val)
            if name == "LIGHTGBM":
                evals: dict[str, Any] = {}
                estimator.fit(Xt, y_train, eval_set=[(Xv, y_val)], eval_metric="rmse", callbacks=[lgb.early_stopping(50, verbose=False), lgb.record_evaluation(evals)])
                history = {"status": "CAPTURED", "evals_result": evals, "best_iteration": int(estimator.best_iteration_ or config["n_estimators"])}
            elif name == "XGBOOST":
                estimator.set_params(early_stopping_rounds=50)
                estimator.fit(Xt, y_train, eval_set=[(Xv, y_val)], verbose=False)
                history = {"status": "CAPTURED", "evals_result": estimator.evals_result(), "best_iteration": int(estimator.best_iteration)}
            else:
                estimator.fit(Xt, y_train, eval_set=(Xv, y_val), early_stopping_rounds=50, use_best_model=True, verbose=False)
                history = {"status": "CAPTURED", "evals_result": estimator.get_evals_result(), "best_iteration": int(estimator.get_best_iteration())}
        else:
            model.fit(X_train, y_train)
    return model, history, monitor.result()


def predict_timed(model: Any, X: np.ndarray) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    pred = np.asarray(model.predict(X), dtype=np.float32)
    return pred, time.perf_counter() - start


PILOT_CONFIGS: dict[str, list[dict[str, Any]]] = {
    "RIDGE": [{"alpha": 1.0}, {"alpha": 10.0}, {"alpha": 100.0}],
    "RANDOM_FOREST": [
        {"n_estimators": 80, "max_depth": 18, "min_samples_leaf": 5, "max_features": .8, "n_jobs": 6},
        {"n_estimators": 100, "max_depth": 24, "min_samples_leaf": 3, "max_features": .8, "n_jobs": 6},
    ],
    "LIGHTGBM": [
        {"n_estimators": 700, "learning_rate": .05, "num_leaves": 31, "min_child_samples": 30, "reg_lambda": 1.0, "n_jobs": 6},
        {"n_estimators": 700, "learning_rate": .04, "num_leaves": 63, "min_child_samples": 40, "reg_lambda": 2.0, "n_jobs": 6},
    ],
    "XGBOOST": [
        {"n_estimators": 700, "learning_rate": .05, "max_depth": 8, "min_child_weight": 5, "reg_lambda": 1.0, "n_jobs": 6},
        {"n_estimators": 700, "learning_rate": .04, "max_depth": 10, "min_child_weight": 8, "reg_lambda": 2.0, "n_jobs": 6},
    ],
    "CATBOOST": [
        {"iterations": 700, "learning_rate": .05, "depth": 8, "l2_leaf_reg": 3.0, "thread_count": 6},
        {"iterations": 700, "learning_rate": .04, "depth": 10, "l2_leaf_reg": 5.0, "thread_count": 6},
    ],
}


def run_pilot(df: pd.DataFrame, out: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    base = coverage_mask(df, "A_CORE", "NATIVE")
    train_idx = np.flatnonzero(base & (df["temporal_split"].to_numpy() == "train"))
    val_idx = np.flatnonzero(base & (df["temporal_split"].to_numpy() == "validation"))
    train_idx = deterministic_subset(train_idx, 120_000, SEED)
    val_idx = deterministic_subset(val_idx, 50_000, SEED + 1)
    X = df[FEATURE_GROUPS["A_CORE"]].to_numpy(dtype=np.float32, copy=True)
    y = df["lst_median_c"].to_numpy(dtype=np.float32)
    locked: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for name, candidates in PILOT_CONFIGS.items():
        best: tuple[float, dict[str, Any]] | None = None
        for candidate_id, config in enumerate(candidates, 1):
            try:
                model, history, resource = fit_model(name, config, X[train_idx], y[train_idx], X[val_idx], y[val_idx])
                pred, inference = predict_timed(model, X[val_idx])
                met = metrics(y[val_idx], pred)
                row = {"algorithm": name, "candidate": candidate_id, "status": "PASS", "train_n": len(train_idx), "validation_n": len(val_idx), **config, **met, **asdict(resource), "inference_seconds": inference}
                rows.append(row)
                if best is None or met["rmse"] < best[0]:
                    best = (met["rmse"], config.copy())
                del model, pred
            except Exception as exc:
                rows.append({"algorithm": name, "candidate": candidate_id, "status": "FAIL", "error": repr(exc), **config})
        if best is not None:
            locked[name] = best[1]
    pd.DataFrame(rows).to_csv(out / "pilot_results.csv", index=False, encoding="utf-8-sig")
    write_json(out / "locked_algorithm_config.json", {"generated_at_utc": utc_now(), "selection_dataset": "A_CORE_NATIVE", "selection_rule": "lowest pilot validation RMSE; test never read", "configs": locked})
    del X
    return locked, rows


def split_indices(df: pd.DataFrame, mask: np.ndarray) -> dict[str, np.ndarray]:
    split = df["temporal_split"].to_numpy()
    return {name: np.flatnonzero(mask & (split == name)) for name in ["train", "validation", "test"]}


def evaluate_baselines(df: pd.DataFrame, indices: dict[str, np.ndarray], evaluation_splits: tuple[str, ...] = ("validation", "test")) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    y = df["lst_median_c"].to_numpy(np.float32)
    months = df["month"].to_numpy(np.int8)
    results = []
    preds: dict[str, np.ndarray] = {}
    mean_model = MeanBaseline().fit(np.empty((len(indices["train"]), 0)), y[indices["train"]])
    climate = ClimatologyBaseline().fit(months[indices["train"]], y[indices["train"]])
    for name, model in [("MEAN_BASELINE", mean_model), ("CLIMATOLOGY_BASELINE", climate)]:
        for split_name in evaluation_splits:
            idx = indices[split_name]
            start = time.perf_counter()
            pred = model.predict(months[idx] if name == "CLIMATOLOGY_BASELINE" else np.empty((len(idx), 0)))
            elapsed = time.perf_counter() - start
            results.append({"algorithm": name, "split": split_name, "n": len(idx), **metrics(y[idx], pred), "training_seconds": 0.0, "inference_seconds": elapsed})
            preds[f"{name}:{split_name}"] = pred
    return results, preds


def full_algorithm_screen(df: pd.DataFrame, locked: dict[str, dict[str, Any]], out: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    mask = coverage_mask(df, "A_CORE", "NATIVE")
    idx = split_indices(df, mask)
    X = df[FEATURE_GROUPS["A_CORE"]].to_numpy(np.float32, copy=True)
    y = df["lst_median_c"].to_numpy(np.float32)
    # Final test remains unopened until the algorithm is locked from validation.
    rows, _ = evaluate_baselines(df, idx, ("validation",))
    models: dict[str, Any] = {}
    histories: dict[str, dict[str, Any]] = {}
    resources: dict[str, dict[str, Any]] = {}
    for name in ["RIDGE", "RANDOM_FOREST", "LIGHTGBM", "XGBOOST", "CATBOOST"]:
        if name not in locked:
            rows.append({"algorithm": name, "split": "validation", "status": "NOT_AVAILABLE_OR_PILOT_FAILED", "n": 0})
            continue
        config = locked[name]
        try:
            model, history, resource = fit_model(name, config, X[idx["train"]], y[idx["train"]], X[idx["validation"]], y[idx["validation"]])
            models[name] = model; histories[name] = history; resources[name] = asdict(resource)
            pred, inference = predict_timed(model, X[idx["validation"]])
            rows.append({"algorithm": name, "split": "validation", "status": "PASS", "coverage": "NATIVE", "feature_group": "A_CORE", "n": len(pred), **metrics(y[idx["validation"]], pred), "training_seconds": resource.elapsed_seconds, "inference_seconds": inference, "peak_process_rss_mb": resource.peak_process_rss_mb, "peak_gpu_used_mb": resource.peak_gpu_used_mb})
        except Exception as exc:
            rows.append({"algorithm": name, "split": "validation", "status": "FAIL", "n": 0, "error": repr(exc)})
            resources[name] = {"status": "FAIL", "error": repr(exc), "traceback": traceback.format_exc()}
    table = pd.DataFrame(rows)
    candidates = table[(table["split"] == "validation") & (table.get("status", "PASS").fillna("PASS") == "PASS") & (~table["algorithm"].str.contains("BASELINE"))]
    if candidates.empty:
        raise RuntimeError("No non-baseline algorithm passed full screening")
    best_name = str(candidates.sort_values(["rmse", "mae", "algorithm"]).iloc[0]["algorithm"])
    algorithm_lock = {
        "locked_at_utc_before_test_evaluation": utc_now(),
        "selection_dataset": "A_CORE_NATIVE_VALIDATION_2024",
        "selection_rule": "lowest validation RMSE, then MAE; test unopened",
        "best_algorithm": best_name,
        "validation_candidates": candidates[["algorithm", "n", "mae", "rmse", "r2"]].to_dict(orient="records"),
    }
    write_json(out / "algorithm_selection_lock.json", algorithm_lock)
    test_baselines, _ = evaluate_baselines(df, idx, ("test",))
    rows.extend(test_baselines)
    for name, model in models.items():
        pred, inference = predict_timed(model, X[idx["test"]])
        resource = resources[name]
        rows.append({"algorithm": name, "split": "test", "status": "PASS", "coverage": "NATIVE", "feature_group": "A_CORE", "n": len(pred), **metrics(y[idx["test"]], pred), "training_seconds": resource["elapsed_seconds"], "inference_seconds": inference, "peak_process_rss_mb": resource["peak_process_rss_mb"], "peak_gpu_used_mb": resource["peak_gpu_used_mb"]})
    pd.DataFrame(rows).to_csv(out / "algorithm_screening_metrics.csv", index=False, encoding="utf-8-sig")
    write_json(out / "training_history.json", histories)
    del X
    return rows, models[best_name], {"best_algorithm": best_name, "histories": histories, "resources": resources}


def run_ablation(df: pd.DataFrame, algorithm: str, config: dict[str, Any], out: Path) -> tuple[pd.DataFrame, dict[tuple[str, str], Any], dict[str, Any]]:
    y = df["lst_median_c"].to_numpy(np.float32)
    rows: list[dict[str, Any]] = []
    models: dict[tuple[str, str], Any] = {}
    histories: dict[str, Any] = {}
    coverages: list[tuple[str, str]] = []
    for group in FEATURE_GROUPS:
        coverages.append((group, "NATIVE"))
        coverages.append((group, "COMMON_ALL"))
    coverages += [("A_WITHOUT_DW", "COMMON_DW"), ("A_WITH_DW", "COMMON_DW")]
    for group, coverage in coverages:
        mask = coverage_mask(df, group, coverage)
        idx = split_indices(df, mask)
        X = df[FEATURE_GROUPS[group]].to_numpy(np.float32, copy=True)
        # Validation-only pass; all feature-group decisions are locked before test.
        baseline_rows, _ = evaluate_baselines(df, idx, ("validation",))
        for r in baseline_rows:
            rows.append({"experiment": group, "coverage": coverage, **r})
        model, history, resource = fit_model(algorithm, config, X[idx["train"]], y[idx["train"]], X[idx["validation"]], y[idx["validation"]])
        models[(group, coverage)] = model
        histories[f"{group}:{coverage}"] = history
        pred, inference = predict_timed(model, X[idx["validation"]])
        rows.append({
            "experiment": group, "coverage": coverage, "algorithm": algorithm, "split": "validation",
            "status": "PASS", "n": len(pred), "features": len(FEATURE_GROUPS[group]),
            **metrics(y[idx["validation"]], pred), "training_seconds": resource.elapsed_seconds,
            "inference_seconds": inference, "peak_process_rss_mb": resource.peak_process_rss_mb,
            "peak_system_used_ram_mb": resource.peak_system_used_ram_mb, "peak_gpu_used_mb": resource.peak_gpu_used_mb,
        })
        del X
    table = pd.DataFrame(rows)
    common = table[(table["coverage"] == "COMMON_ALL") & (table["split"] == "validation") & (table["algorithm"] == algorithm)]
    selected = common.sort_values(["rmse", "mae", "experiment"]).iloc[0]
    decision = {
        "locked_at_utc_before_test_evaluation": utc_now(),
        "selection_rule": "lowest validation RMSE on COMMON_ALL; native metrics never compared for feature selection; test not used",
        "algorithm": algorithm,
        "feature_group": str(selected["experiment"]),
        "validation_rmse": float(selected["rmse"]),
        "validation_mae": float(selected["mae"]),
        "native_model_key": f"{selected['experiment']}:NATIVE",
    }
    write_json(out / "model_selection.json", decision)
    # The model family and feature group are now immutable; open final test once.
    for group, coverage in coverages:
        mask = coverage_mask(df, group, coverage)
        idx = split_indices(df, mask)
        baseline_rows, _ = evaluate_baselines(df, idx, ("test",))
        for r in baseline_rows:
            rows.append({"experiment": group, "coverage": coverage, **r})
        X = df[FEATURE_GROUPS[group]].to_numpy(np.float32, copy=True)
        model = models[(group, coverage)]
        pred, inference = predict_timed(model, X[idx["test"]])
        validation_resource = next(r for r in rows if r.get("experiment") == group and r.get("coverage") == coverage and r.get("algorithm") == algorithm and r.get("split") == "validation")
        rows.append({
            "experiment": group, "coverage": coverage, "algorithm": algorithm, "split": "test",
            "status": "PASS", "n": len(pred), "features": len(FEATURE_GROUPS[group]),
            **metrics(y[idx["test"]], pred), "training_seconds": validation_resource["training_seconds"],
            "inference_seconds": inference, "peak_process_rss_mb": validation_resource["peak_process_rss_mb"],
            "peak_system_used_ram_mb": validation_resource["peak_system_used_ram_mb"], "peak_gpu_used_mb": validation_resource["peak_gpu_used_mb"],
        })
        del X
    table = pd.DataFrame(rows)
    table.to_csv(out / "ablation_metrics.csv", index=False, encoding="utf-8-sig")
    write_json(out / "ablation_training_history.json", histories)
    return table, models, decision


def spatial_cv(df: pd.DataFrame, algorithm: str, config: dict[str, Any], out: Path) -> pd.DataFrame:
    # Fair feature comparison uses the all-group common intersection and training years only.
    common = coverage_mask(df, "A_EXTENDED", "COMMON_ALL")
    development = common & (df["temporal_split"].to_numpy() == "train")
    folds = df["spatial_fold"].to_numpy(np.int8)
    y = df["lst_median_c"].to_numpy(np.float32)
    rows = []
    for group, features in FEATURE_GROUPS.items():
        X = df[features].to_numpy(np.float32, copy=True)
        for fold in range(5):
            train_idx = np.flatnonzero(development & (folds != fold))
            eval_idx = np.flatnonzero(development & (folds == fold))
            if not len(train_idx) or not len(eval_idx):
                rows.append({"feature_group": group, "spatial_fold": fold, "status": "FAIL_EMPTY_FOLD", "train_n": len(train_idx), "validation_n": len(eval_idx)})
                continue
            model, _, resource = fit_model(algorithm, config, X[train_idx], y[train_idx], None, None)
            pred, inference = predict_timed(model, X[eval_idx])
            rows.append({"feature_group": group, "spatial_fold": fold, "status": "PASS", "train_n": len(train_idx), "validation_n": len(eval_idx), **metrics(y[eval_idx], pred), "training_seconds": resource.elapsed_seconds, "inference_seconds": inference})
        del X
    table = pd.DataFrame(rows)
    table.to_csv(out / "spatial_cv_metrics.csv", index=False, encoding="utf-8-sig")
    summary = table[table["status"] == "PASS"].groupby("feature_group", observed=True).agg(folds=("spatial_fold", "count"), mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"), worst_rmse=("rmse", "max"), mean_r2=("r2", "mean"), mean_bias=("mean_bias_error", "mean")).reset_index()
    summary.to_csv(out / "spatial_cv_summary.csv", index=False, encoding="utf-8-sig")
    return summary


def error_breakdowns(df: pd.DataFrame, idx: np.ndarray, y: np.ndarray, pred: np.ndarray, train_y: np.ndarray, out: Path) -> dict[str, Any]:
    frame = df.iloc[idx][["cell_id", "year", "month", "former_region"] + DW_FEATURES].copy()
    frame["actual_lst_c"] = y
    frame["predicted_lst_c"] = pred
    frame["residual_c"] = pred - y
    frame["absolute_error_c"] = np.abs(frame["residual_c"])
    frame["season"] = frame["month"].map(SEASONS)
    heat_threshold = float(np.quantile(train_y, .9))
    frame["temperature_group"] = np.where(frame["actual_lst_c"] >= heat_threshold, "HIGH_TRAIN_P90", "OTHER")
    dw = frame[DW_FEATURES].to_numpy(float)
    any_dw = np.isfinite(dw).any(axis=1)
    safe = np.where(np.isfinite(dw), dw, -np.inf)
    labels = np.array([c.replace("dw_", "").replace("_prob", "").upper() for c in DW_FEATURES])
    frame["dw_argmax_proxy"] = "DW_UNAVAILABLE"
    frame.loc[any_dw, "dw_argmax_proxy"] = labels[np.argmax(safe[any_dw], axis=1)]
    outputs = {}
    for label, col in [("month", "month"), ("season", "season"), ("region", "former_region"), ("temperature_group", "temperature_group"), ("dw_argmax_proxy", "dw_argmax_proxy")]:
        table = frame.groupby(col, observed=True).agg(n=("actual_lst_c", "size"), mae=("absolute_error_c", "mean"), rmse=("residual_c", lambda s: float(np.sqrt(np.mean(np.square(s))))), mean_bias_error=("residual_c", "mean"), median_absolute_error=("absolute_error_c", "median")).reset_index()
        table.to_csv(out / f"error_by_{label}.csv", index=False, encoding="utf-8-sig")
        outputs[label] = table.to_dict(orient="records")
    frame[["cell_id", "year", "month", "actual_lst_c", "predicted_lst_c", "residual_c", "absolute_error_c"]].to_parquet(out / "predictions.parquet", index=False)
    return {"heat_threshold_train_p90_c": heat_threshold, "breakdowns": outputs, "dw_group_warning": "Dynamic World argmax is an error stratum only, not ground truth."}


def morans_i_from_cell_residuals(predictions: pd.DataFrame, permutations: int = 199) -> dict[str, Any]:
    agg = predictions.groupby("cell_id", observed=True)["residual_c"].mean()
    coords = []
    values = []
    for cell, value in agg.items():
        try:
            body = str(cell).replace("LC-", "")
            col, row = body.split("_")
            coords.append((int(col), int(row))); values.append(float(value))
        except Exception:
            continue
    if len(values) < 30:
        return {"status": "INSUFFICIENT", "n_cells": len(values)}
    value_arr = np.asarray(values, float)
    centered = value_arr - value_arr.mean()
    lookup = {coord: i for i, coord in enumerate(coords)}
    edges = []
    for i, (x0, y0) in enumerate(coords):
        for neighbor in [(x0 + 1, y0), (x0, y0 + 1)]:
            j = lookup.get(neighbor)
            if j is not None:
                edges.append((i, j))
    if not edges:
        return {"status": "INSUFFICIENT_NO_NEIGHBORS", "n_cells": len(values)}
    a = np.array([e[0] for e in edges]); b = np.array([e[1] for e in edges])
    weight_sum = 2 * len(edges)
    denominator = np.sum(centered**2)
    observed = len(values) / weight_sum * (2 * np.sum(centered[a] * centered[b])) / denominator
    rng = np.random.default_rng(SEED)
    perm = np.empty(permutations)
    for k in range(permutations):
        z = rng.permutation(centered)
        perm[k] = len(values) / weight_sum * (2 * np.sum(z[a] * z[b])) / np.sum(z**2)
    p = (1 + int(np.sum(np.abs(perm) >= abs(observed)))) / (permutations + 1)
    return {"status": "PASS", "n_cells": len(values), "neighbor_edges": len(edges), "morans_i": float(observed), "permutations": permutations, "two_sided_permutation_p": float(p), "expected_under_randomization": float(-1 / (len(values) - 1))}


def feature_importance_artifacts(model: Any, features: list[str], X_test: np.ndarray, y_test: np.ndarray, out: Path) -> pd.DataFrame:
    sample_idx = deterministic_subset(np.arange(len(y_test)), min(20_000, len(y_test)), SEED + 77)
    perm = permutation_importance(model, X_test[sample_idx], y_test[sample_idx], scoring="neg_root_mean_squared_error", n_repeats=5, random_state=SEED, n_jobs=1)
    table = pd.DataFrame({"feature": features, "permutation_importance_mean": perm.importances_mean, "permutation_importance_std": perm.importances_std})
    estimator = model.named_steps.get("model") if hasattr(model, "named_steps") else model
    native = getattr(estimator, "feature_importances_", None)
    if native is not None and len(native) >= len(features):
        table["native_importance"] = np.asarray(native)[:len(features)]
    table = table.sort_values("permutation_importance_mean", ascending=False)
    table.to_csv(out / "feature_importance.csv", index=False, encoding="utf-8-sig")
    plt.figure(figsize=(8, max(4, .3 * len(table))))
    plot = table.sort_values("permutation_importance_mean")
    plt.barh(plot["feature"], plot["permutation_importance_mean"], xerr=plot["permutation_importance_std"], color="#2f6f9f")
    plt.xlabel("Permutation importance (increase in RMSE score loss)"); plt.title("Feature importance on held-out test sample")
    plt.tight_layout(); plt.savefig(out / "feature_importance.png", dpi=170); plt.close()
    return table


def create_plots(predictions: pd.DataFrame, ablation: pd.DataFrame, out: Path) -> None:
    sample = predictions.sample(min(40_000, len(predictions)), random_state=SEED)
    plt.figure(figsize=(6, 6)); plt.hexbin(sample["actual_lst_c"], sample["predicted_lst_c"], gridsize=70, mincnt=1, cmap="viridis")
    lo = min(sample["actual_lst_c"].min(), sample["predicted_lst_c"].min()); hi = max(sample["actual_lst_c"].max(), sample["predicted_lst_c"].max())
    plt.plot([lo, hi], [lo, hi], "r--", lw=1); plt.xlabel("Actual LST (°C)"); plt.ylabel("Predicted LST (°C)"); plt.title("Actual vs predicted — final test"); plt.colorbar(label="Count")
    plt.tight_layout(); plt.savefig(out / "actual_vs_predicted.png", dpi=170); plt.close()
    plt.figure(figsize=(7, 4)); plt.hist(predictions["residual_c"], bins=80, color="#5b8f6a", alpha=.9); plt.axvline(0, color="black", lw=1); plt.xlabel("Prediction − actual (°C)"); plt.ylabel("Rows"); plt.title("Residual distribution — final test")
    plt.tight_layout(); plt.savefig(out / "residual_distribution.png", dpi=170); plt.close()
    by_month = predictions.groupby("month", observed=True)["absolute_error_c"].mean()
    plt.figure(figsize=(7, 4)); plt.plot(by_month.index, by_month.values, marker="o"); plt.xticks(range(1, 13)); plt.xlabel("Month"); plt.ylabel("MAE (°C)"); plt.title("Error by month — final test")
    plt.tight_layout(); plt.savefig(out / "error_by_month.png", dpi=170); plt.close()
    cell = predictions.copy()
    parsed = cell["cell_id"].str.replace("LC-", "", regex=False).str.split("_", expand=True)
    cell["grid_col"] = pd.to_numeric(parsed[0], errors="coerce"); cell["grid_row"] = pd.to_numeric(parsed[1], errors="coerce")
    cell = cell.groupby(["grid_col", "grid_row"], observed=True)["absolute_error_c"].mean().reset_index()
    plt.figure(figsize=(8, 7)); sc = plt.scatter(cell["grid_col"], cell["grid_row"], c=cell["absolute_error_c"], s=8, cmap="magma"); plt.colorbar(sc, label="Mean absolute error (°C)"); plt.gca().set_aspect("equal"); plt.xlabel("Grid column"); plt.ylabel("Grid row"); plt.title("Spatial error map — final test")
    plt.tight_layout(); plt.savefig(out / "error_spatial_map.png", dpi=170); plt.close()
    subset = ablation[(ablation["coverage"] == "COMMON_ALL") & (ablation["split"] == "test") & (~ablation["algorithm"].str.contains("BASELINE"))]
    plt.figure(figsize=(8, 4)); plt.bar(subset["experiment"], subset["rmse"], color="#775da6"); plt.ylabel("RMSE (°C)"); plt.title("Feature ablation on common test coverage"); plt.xticks(rotation=20, ha="right")
    plt.tight_layout(); plt.savefig(out / "ablation_comparison.png", dpi=170); plt.close()


def predict_missing_lst(df: pd.DataFrame, feature_group: str, model: Any, out: Path) -> dict[str, Any]:
    features = FEATURE_GROUPS[feature_group]
    cols = ["cell_id", "year", "month", "lst_median_c"] + features
    missing = pq.read_table(MASTER, columns=cols).to_pandas(split_blocks=True, self_destruct=True)
    missing = missing[missing["lst_median_c"].isna()].copy()
    valid = np.isfinite(missing[features].to_numpy(float)).all(axis=1)
    eligible = missing.loc[valid].copy()
    if len(eligible):
        eligible["predicted_lst_c"] = model.predict(eligible[features].to_numpy(np.float32)).astype(np.float32)
    eligible["prediction_status"] = "UNVERIFIED_MODEL_INFERENCE_NOT_GROUND_TRUTH"
    eligible[["cell_id", "year", "month", "predicted_lst_c", "prediction_status"]].to_parquet(out / "missing_lst_predictions_unverified.parquet", index=False)
    result = {"missing_target_rows": len(missing), "eligible_for_selected_model": len(eligible), "not_eligible": int((~valid).sum()), "status": "UNVERIFIED_INFERENCE_ONLY", "warning": "These predictions are not imputed targets and are not ground truth."}
    del missing, eligible
    return result


def write_source_vintage_audit(out: Path) -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    used = set(FEATURE_GROUPS["A_EXTENDED"])
    rows = []
    for item in contract["features"]:
        if item.get("feature") in used:
            rows.append({k: item.get(k) for k in ["feature", "source", "spatial_resolution", "unit", "temporal_scope", "availability", "leakage_risk", "decision_reason"]})
    pd.DataFrame(rows).to_csv(out / "source_vintage_provenance_audit.csv", index=False, encoding="utf-8-sig")


def write_report(out: Path, result: dict[str, Any], algorithm_table: pd.DataFrame, ablation: pd.DataFrame, spatial: pd.DataFrame) -> None:
    selected = result["model_selection"]
    native_test = ablation[(ablation["experiment"] == selected["feature_group"]) & (ablation["coverage"] == "NATIVE") & (ablation["split"] == "test") & (ablation["algorithm"] == selected["algorithm"])].iloc[0]
    common = ablation[(ablation["coverage"] == "COMMON_ALL") & (ablation["split"] == "test") & (ablation["algorithm"] == selected["algorithm"])].sort_values("experiment")
    baseline = ablation[(ablation["experiment"] == selected["feature_group"]) & (ablation["coverage"] == "NATIVE") & (ablation["split"] == "test") & (ablation["algorithm"] == "CLIMATOLOGY_BASELINE")].iloc[0]
    improvement = 100 * (baseline["rmse"] - native_test["rmse"]) / baseline["rmse"]
    lines = [
        "# Phase 15 — Model A controlled training and evaluation",
        "", f"Generated: {utc_now()}", "",
        "## 1. Outcome", "",
        f"Phase 15 completed with status **{result['status']}**. The locked selection is **{selected['algorithm']} / {selected['feature_group']}**, selected only by validation RMSE on COMMON_ALL coverage. Its native final-test metrics are MAE **{native_test['mae']:.4f} °C**, RMSE **{native_test['rmse']:.4f} °C**, R² **{native_test['r2']:.4f}**, median absolute error **{native_test['median_absolute_error']:.4f} °C**, and mean bias **{native_test['mean_bias_error']:.4f} °C** over **{int(native_test['n']):,}** rows.",
        f"Relative to the train-derived climatology baseline on the same native test rows, RMSE improves by **{improvement:.2f}%**. Test data was not used for configuration or feature-group selection.",
        "", "## 2. Controls and leakage prevention", "",
        f"- Phase 14 prerequisite/checksum status: **{result['phase14_verification']['status']}**; source signature `{result['phase14_verification']['source_signature']}`.",
        "- Predictors came only from the locked Phase 14 A_CORE/A_WITHOUT_DW/A_WITH_DW/A_EXTENDED contracts. Target, target-QA and operational identifiers were excluded.",
        "- Imputation/scaling was fit on training rows only for every experiment/fold. Validation was used for pilot/tuning and early stopping. Test was evaluated after configurations were locked.",
        "- Missing LST was never imputed or used as ground truth. Any output for missing-LST rows is explicitly UNVERIFIED_MODEL_INFERENCE_NOT_GROUND_TRUTH.",
        "- Model B, GEE, QC, PostgreSQL and Vercel were not modified.",
        "", "## 3. Algorithm screening on A_CORE native coverage", "",
        dataframe_markdown(algorithm_table),
        "", "## 4. Feature ablation", "",
        "Native coverage metrics are reported within each dataset but are not used for cross-feature superiority claims. COMMON_ALL uses the A_EXTENDED intersection for a fair four-group comparison. COMMON_DW separately compares WITH/WITHOUT_DW on the much larger DW-complete intersection.",
        "", dataframe_markdown(common[["experiment", "n", "mae", "rmse", "r2", "median_absolute_error", "mean_bias_error"]]),
        "", "## 5. Independent spatial evaluation", "",
        "Five spatial folds use training years only and COMMON_ALL coverage. This avoids temporal test leakage and permits a fair feature comparison, but the low-coverage DEM/LCZ footprint limits geographic generalization of this comparison.",
        "", dataframe_markdown(spatial),
        "", "## 6. Selection bias and source vintage", "",
        f"Observed LST is missing for **{result['selection_bias']['missing']:,} / {result['selection_bias']['rows']:,}** rows ({100*result['selection_bias']['overall_missing_rate']:.2f}%). Environmental comparison found a maximum absolute standardized mean difference of **{result['selection_bias']['max_abs_environment_smd']:.3f}** for `{result['selection_bias']['largest_smd_feature']}`. This clear-sky/QA selection process means performance on observed test targets does not prove equal accuracy for missing-LST cells.",
        "Static-vintage provenance is preserved in `source_vintage_provenance_audit.csv`. DEM is Copernicus GLO-30 2024_1, LCZ is a nominal-2018 map alias, population/roads and other sources retain Phase 14 provenance. A sensitivity analysis is still required before operational deployment.",
        "", "## 7. Residuals, importance and deployment conditions", "",
        f"Residual spatial autocorrelation: `{json.dumps(result['morans_i'], ensure_ascii=False)}`.",
        "Permutation importance was computed on a deterministic held-out test sample. Dynamic World strata are diagnostic proxies, never land-cover ground truth. SHAP was not required because model-agnostic permutation importance is available.",
        "Deployment requires: monitoring for temporal/source-vintage drift, retaining input coverage flags, abstaining outside the training support, explicit unverified status for missing-LST predictions, spatial holdout review, and no promotion of predictions to ground truth.",
        "", "## 8. Artifact map", "",
        "See `artifact_manifest.json` for hashes. Core files include `best_model.joblib`, `preprocessing_pipeline.joblib`, `feature_contract.json`, `training_config.json`, `metrics.json/csv`, `predictions.parquet`, plots, spatial-fold results, selection-bias audits and the resource report.",
        "", "## 9. Readiness", "",
        f"Model A Phase 15 readiness: **{result['readiness_status']}**. This conclusion applies to controlled retrospective estimation of observed monthly LST, not verified ground truth for missing observations.",
    ]
    (out / "phase15_model_a_report.md").write_text("\n".join(lines), encoding="utf-8")


def artifact_manifest(out: Path) -> dict[str, Any]:
    files = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name not in {"artifact_manifest.json", "validation_results.json"}:
            files.append({"path": p.relative_to(out).as_posix(), "size_bytes": p.stat().st_size, "sha256": sha256_file(p)})
    manifest = {"generated_at_utc": utc_now(), "root": out.as_posix(), "files": files}
    write_json(out / "artifact_manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing staging directory: {out}")
    out.mkdir(parents=True)
    started = utc_now()
    try:
        verification = verify_phase14()
        write_json(out / "phase14_prerequisite_verification.json", verification)
        shutil.copy2(CONTRACT, out / "feature_contract.json")
        shutil.copy2(READINESS, out / "phase14_readiness_snapshot.json")
        write_source_vintage_audit(out)
        environment = {
            "generated_at_utc": utc_now(), "python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "cpu_logical": psutil.cpu_count(), "cpu_physical": psutil.cpu_count(logical=False),
            "ram_total_gib": psutil.virtual_memory().total / 2**30,
            "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, check=False).stdout.strip(),
            "libraries": {"lightgbm": package_version(lgb), "xgboost": package_version(xgb), "catboost": package_version(sys.modules.get("catboost")), "sklearn": __import__("sklearn").__version__, "pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pa.__version__},
            "compute_choice": "CPU for reproducibility and to avoid 6 GiB VRAM constraints; GPU measured but not used for model fitting",
        }
        write_json(out / "environment.json", environment)
        df = load_model_data()
        audit = finite_audit(df, out)
        selection_bias = selection_bias_audit(out)
        locked, pilot_rows = run_pilot(df, out)
        if set(locked) != set(PILOT_CONFIGS):
            raise RuntimeError(f"Not all required algorithms passed pilot: {sorted(locked)}")
        screening_rows, _, screening = full_algorithm_screen(df, locked, out)
        best_algorithm = screening["best_algorithm"]
        ablation, models, selection = run_ablation(df, best_algorithm, locked[best_algorithm], out)
        spatial_summary = spatial_cv(df, best_algorithm, locked[best_algorithm], out)
        selected_group = selection["feature_group"]
        best_model = models[(selected_group, "NATIVE")]
        mask = coverage_mask(df, selected_group, "NATIVE")
        idx = split_indices(df, mask)
        X_selected = df[FEATURE_GROUPS[selected_group]].to_numpy(np.float32, copy=True)
        y_all = df["lst_median_c"].to_numpy(np.float32)
        pred, _ = predict_timed(best_model, X_selected[idx["test"]])
        breakdown = error_breakdowns(df, idx["test"], y_all[idx["test"]], pred, y_all[idx["train"]], out)
        predictions = pd.read_parquet(out / "predictions.parquet")
        moran = morans_i_from_cell_residuals(predictions)
        write_json(out / "residual_spatial_autocorrelation.json", moran)
        feature_importance_artifacts(best_model, FEATURE_GROUPS[selected_group], X_selected[idx["test"]], y_all[idx["test"]], out)
        create_plots(predictions.merge(df[["cell_id", "year", "month"]], on=["cell_id", "year", "month"], how="left"), ablation, out)
        missing_prediction = predict_missing_lst(df, selected_group, best_model, out)
        joblib.dump(best_model, out / "best_model.joblib", compress=3)
        preprocessing = {name: step for name, step in best_model.named_steps.items() if name != "model"} if hasattr(best_model, "named_steps") else {"status": "NO_SEPARATE_PREPROCESSOR"}
        joblib.dump(preprocessing, out / "preprocessing_pipeline.joblib", compress=3)
        training_config = {
            "generated_at_utc": utc_now(), "random_seed": SEED, "target": "lst_median_c observed only",
            "temporal_split": {"train": "2022-2023", "validation": "2024", "test": "2025"},
            "feature_groups": FEATURE_GROUPS, "locked_algorithm_configs": locked, "selected": selection,
            "preprocessing_rule": "fit on train only for every experiment/fold", "test_selection_use": "PROHIBITED_AND_NOT_USED",
            "native_common_rule": "cross-feature conclusions only on common coverage",
        }
        write_json(out / "training_config.json", training_config)
        write_json(out / "random_seed.json", {"random_seed": SEED, "numpy_generator": "PCG64", "purpose": "sampling, model fitting and permutation tests"})
        metrics_table = pd.concat([pd.DataFrame(screening_rows).assign(result_family="ALGORITHM_SCREEN"), ablation.assign(result_family="ABLATION")], ignore_index=True, sort=False)
        metrics_table.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
        selected_test_metrics = metrics(y_all[idx["test"]], pred)
        readiness_gates = [
            {"gate": "final_test_r2_gt_0_30", "status": "PASS" if selected_test_metrics["r2"] > 0.30 else "FAIL", "actual": selected_test_metrics["r2"], "threshold": 0.30},
            {"gate": "absolute_mean_bias_le_1c", "status": "PASS" if abs(selected_test_metrics["mean_bias_error"]) <= 1.0 else "FAIL", "actual": abs(selected_test_metrics["mean_bias_error"]), "threshold": 1.0},
            {"gate": "no_significant_residual_spatial_autocorrelation", "status": "PASS" if moran.get("two_sided_permutation_p", 0) >= 0.05 else "FAIL", "actual_p": moran.get("two_sided_permutation_p"), "threshold": 0.05},
            {"gate": "selection_bias_abs_smd_le_0_20", "status": "PASS" if selection_bias["max_abs_environment_smd"] <= 0.20 else "FAIL", "actual": selection_bias["max_abs_environment_smd"], "threshold": 0.20},
            {"gate": "missing_lst_inference_coverage_ge_80pct", "status": "PASS" if missing_prediction["eligible_for_selected_model"] / max(missing_prediction["missing_target_rows"], 1) >= 0.80 else "FAIL", "actual": missing_prediction["eligible_for_selected_model"] / max(missing_prediction["missing_target_rows"], 1), "threshold": 0.80},
        ]
        readiness_status = "READY_FOR_CONTROLLED_INTEGRATION" if all(g["status"] == "PASS" for g in readiness_gates) else "NOT_READY_FOR_OPERATIONAL_INTEGRATION"
        result = {
            "generated_at_utc": utc_now(), "started_at_utc": started, "status": "PASS",
            "readiness_status": readiness_status,
            "phase14_verification": verification, "data_audit": audit, "selection_bias": selection_bias,
            "algorithm_selection": {"best_algorithm": best_algorithm, "rule": "lowest full A_CORE native validation RMSE"},
            "model_selection": selection, "error_breakdown": breakdown, "morans_i": moran,
            "selected_native_test_metrics": selected_test_metrics,
            "readiness_gates": readiness_gates,
            "missing_lst_inference": missing_prediction,
            "limitations": [
                "Observed-target selection bias; missing-LST predictions are unverified.",
                "A_EXTENDED has low, geographically selective DEM/LCZ coverage.",
                "Static source vintages differ from some target months.",
                "Dynamic World probabilities are predictors only, not ground truth or area fractions.",
                "Spatial CV common coverage is limited to the A_EXTENDED intersection.",
            ],
        }
        write_json(out / "metrics.json", result)
        resource_rows = []
        for row in pilot_rows:
            resource_rows.append({"stage": "pilot", **row})
        for row in screening_rows:
            resource_rows.append({"stage": "screening", **row})
        for row in ablation.to_dict(orient="records"):
            resource_rows.append({"stage": "ablation", **row})
        pd.DataFrame(resource_rows).to_csv(out / "training_resource_report.csv", index=False, encoding="utf-8-sig")
        write_json(out / "training_resource_report.json", {"environment": environment, "records": resource_rows})
        algorithm_table = pd.DataFrame(screening_rows)
        algorithm_table = algorithm_table[(algorithm_table["split"] == "test")][[c for c in ["algorithm", "status", "n", "mae", "rmse", "r2", "median_absolute_error", "mean_bias_error", "training_seconds", "inference_seconds", "peak_process_rss_mb", "peak_gpu_used_mb"] if c in algorithm_table.columns]]
        write_report(out, result, algorithm_table, ablation, spatial_summary)
        artifact_manifest(out)
        print(json.dumps({"status": "PASS", "output": str(out), "selected": selection}, indent=2))
        return 0
    except Exception as exc:
        failure = {"generated_at_utc": utc_now(), "status": "FAIL", "error": repr(exc), "traceback": traceback.format_exc()}
        write_json(out / "run_failure.json", failure)
        print(json.dumps(failure, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
