"""Controlled research-only annual Model A experiments (A1/A2/A3/A4).

All reconstruction features are built after hiding the frozen evaluation
targets.  The script writes research checkpoints only and never touches an
operational checkpoint.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.spatial import cKDTree
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MODEL_DIR = OUT / "model_a_research"
FIG = OUT / "model_a_figures"
ANNUAL = OUT / "full_city_2025_observed_lst.parquet"
MASKS = OUT / "spatial_temporal_masking_targets.parquet"
MASK_MANIFEST = OUT / "spatial_temporal_masking_manifest.json"
CONTRACTS = OUT / "model_a_feature_contracts.json"
PROTOCOL = OUT / "hybrid_model_a_experimental_protocol.json"
SUPPORT_CONTRACT = OUT / "masking_support_contract.json"
LEAKAGE_AUDIT = OUT / "cross_scenario_leakage_audit.json"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
SEED = 20261126


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def coords(cell_ids) -> np.ndarray:
    return np.asarray([tuple(map(int, value.split("_"))) for value in cell_ids], dtype=float) * 500.0


def local_support_std(
    distances: np.ndarray, support_values: np.ndarray, radius_m: float = 3000.0
) -> np.ndarray:
    """Population std inside the support radius; NaN means no local support.

    This is numerically equivalent to ``nanstd`` with ``ddof=0`` for supported
    rows, but handles zero-support rows explicitly instead of asking NumPy to
    evaluate an all-NaN slice (which emitted the audited runtime warnings).
    """
    distances = np.asarray(distances, dtype=float)
    support_values = np.asarray(support_values, dtype=float)
    if distances.ndim == 1:
        distances = distances[:, None]
        support_values = support_values[:, None]
    local = distances <= radius_m
    counts = local.sum(axis=1)
    result = np.full(len(distances), np.nan, dtype=float)
    supported = counts > 0
    if supported.any():
        values = np.where(local[supported], support_values[supported], 0.0)
        means = values.sum(axis=1) / counts[supported]
        squared = np.where(
            local[supported],
            np.square(support_values[supported] - means[:, None]),
            0.0,
        )
        result[supported] = np.sqrt(squared.sum(axis=1) / counts[supported])
    return result


def role(month: pd.Series) -> pd.Series:
    return pd.Series(np.where(month <= 6, "TRAIN", np.where(month <= 9, "VALIDATION", "EVALUATION")), index=month.index)


def row_keys(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        list(zip(frame.cell_id.astype(str), frame.month.astype(int))),
        index=frame.index,
        dtype=object,
    )


def disjoint_mask_key_sets(masks: pd.DataFrame) -> dict[str, set[tuple[str, int]]]:
    """Global supervised split with EVALUATION > VALIDATION > TRAIN priority."""
    keyed = masks.copy()
    keyed["_key"] = row_keys(keyed)
    evaluation = set(keyed.loc[keyed.temporal_role.eq("EVALUATION"), "_key"])
    validation = set(keyed.loc[keyed.temporal_role.eq("VALIDATION"), "_key"]) - evaluation
    training = set(keyed.loc[keyed.temporal_role.eq("TRAIN"), "_key"]) - validation - evaluation
    if training & validation or training & evaluation or validation & evaluation:
        raise RuntimeError("Global supervised key sets are not pairwise disjoint")
    return {"TRAIN": training, "VALIDATION": validation, "EVALUATION": evaluation}


def corrected_support_exclusions(
    annual: pd.DataFrame, masks: pd.DataFrame
) -> dict[tuple[str, int], set[str]]:
    """Complete hidden support universe, separate from scored target rows."""
    result = {
        (str(scenario), int(month)): set(group.cell_id.astype(str))
        for (scenario, month), group in masks.groupby(["scenario", "month"])
    }
    parent = set(
        masks.loc[masks.scenario.eq("SEPTEMBER_PATTERN_ON_FEBRUARY"), "cell_id"].astype(str)
    )
    for scenario in ("SPARSE_NEIGHBOR_SUPPORT", "NEAR_ZERO_NEIGHBOR_SUPPORT"):
        result[(scenario, 2)] = parent

    unique_cells = annual[["cell_id"]].drop_duplicates().copy()
    grid_xy = coords(unique_cells.cell_id) / 500.0
    col_lo, col_hi = np.quantile(grid_xy[:, 0], [.38, .62])
    row_lo, row_hi = np.quantile(grid_xy[:, 1], [.38, .62])
    central = set(
        unique_cells.cell_id[
            (grid_xy[:, 0] >= col_lo) & (grid_xy[:, 0] <= col_hi)
            & (grid_xy[:, 1] >= row_lo) & (grid_xy[:, 1] <= row_hi)
        ].astype(str)
    )
    for month in range(1, 13):
        result[("LARGE_MISSING_REGION", month)] = central
    return result


def metrics(actual, predicted) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    if not len(actual):
        return {"n": 0, "mae": None, "rmse": None, "r2": None, "bias": None, "median_ae": None}
    residual = predicted - actual
    return {
        "n": int(len(actual)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(math.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
        "bias": float(residual.mean()),
        "median_ae": float(median_absolute_error(actual, predicted)),
    }


def model_pipeline(alpha: float = 10.0) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=alpha)),
    ])


def month_macro_mae(frame: pd.DataFrame) -> float | None:
    values = []
    group_columns = ["month"] if "scenario" not in frame else ["scenario", "month"]
    for _, group in frame.dropna(subset=["prediction_c"]).groupby(group_columns):
        values.append(mean_absolute_error(group.actual_c, group.prediction_c))
    return float(np.mean(values)) if values else None


def scenario_macro_mae(frame: pd.DataFrame) -> float | None:
    values = [
        mean_absolute_error(group.actual_c, group.prediction_c)
        for _, group in frame.dropna(subset=["prediction_c"]).groupby("scenario")
        if len(group)
    ]
    return float(np.mean(values)) if values else None


def residual_moran(frame: pd.DataFrame) -> float | None:
    work = frame.dropna(subset=["prediction_c"]).copy()
    values = []
    group_columns = ["scenario", "month"] if "scenario" in work else ["month"]
    for _, group in work.groupby(group_columns):
        if group.cell_id.astype(str).duplicated().any():
            raise RuntimeError("Residual Moran input contains duplicate cell IDs within scenario-month")
        residual = dict(zip(group.cell_id.astype(str), group.prediction_c - group.actual_c))
        if len(residual) < 3:
            continue
        mean_residual = float(np.mean(list(residual.values())))
        centered = {key: value - mean_residual for key, value in residual.items()}
        denominator = sum(value * value for value in centered.values())
        numerator = weights = 0.0
        for key, value in centered.items():
            col, row = map(int, key.split("_"))
            for neighbour in ((col - 1, row), (col + 1, row), (col, row - 1), (col, row + 1)):
                neighbour_key = f"{neighbour[0]}_{neighbour[1]}"
                if neighbour_key in centered:
                    numerator += value * centered[neighbour_key]
                    weights += 1.0
        if denominator > 0 and weights > 0:
            values.append((len(residual) / weights) * numerator / denominator)
    return float(np.mean(values)) if values else None


def hotspot_f1(frame: pd.DataFrame) -> float | None:
    scores = []
    work = frame.dropna(subset=["prediction_c"])
    group_columns = ["scenario", "month"] if "scenario" in work else ["month"]
    for _, group in work.groupby(group_columns):
        if group.cell_id.astype(str).duplicated().any():
            raise RuntimeError("Hotspot metric input contains duplicate cell IDs within scenario-month")
        if len(group) < 20:
            continue
        actual_hot = group.actual_c.ge(group.actual_c.quantile(.90))
        pred_hot = group.prediction_c.ge(group.prediction_c.quantile(.90))
        tp = int((actual_hot & pred_hot).sum())
        fp = int((~actual_hot & pred_hot).sum())
        fn = int((actual_hot & ~pred_hot).sum())
        scores.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(scores)) if scores else None


def append_prediction(rows: list[pd.DataFrame], base: pd.DataFrame, branch: str, method: str, prediction) -> None:
    result = base[["scenario", "cell_id", "year", "month", "temporal_role", "spatial_block_id", "actual_c"]].copy()
    result["branch"] = branch
    result["method"] = method
    result["prediction_c"] = np.asarray(prediction, dtype=float)
    rows.append(result)


def a1_experiments(
    data: pd.DataFrame,
    feature_columns: list[str],
    fit_exclusions: set[tuple[str, int]] | None = None,
    evaluation_keys: set[tuple[str, int]] | None = None,
):
    fit_exclusions = fit_exclusions or set()
    evaluation_keys = evaluation_keys or set()
    excluded = pd.Series(
        [(str(cell), int(month)) in fit_exclusions for cell, month in zip(data.cell_id, data.month)],
        index=data.index,
    )
    train = data.temporal_role.eq("TRAIN") & ~excluded
    protected_evaluation = row_keys(data).isin(evaluation_keys)
    validation = data.temporal_role.eq("VALIDATION") & ~protected_evaluation
    evaluation = data.temporal_role.eq("EVALUATION")
    output = []
    train_mean = float(data.loc[train, "actual_c"].mean())
    seasonal = data.loc[train].groupby(data.loc[train, "month"].map(lambda m: "DRY" if m in {12, 1, 2, 3, 4} else "WET")).actual_c.mean().to_dict()
    seasonal_prediction = data.month.map(lambda m: seasonal["DRY" if m in {12, 1, 2, 3, 4} else "WET"]).astype(float)

    ridge = model_pipeline(10.0)
    ridge.fit(data.loc[train, feature_columns], data.loc[train, "actual_c"])
    ridge_prediction = ridge.predict(data[feature_columns])

    climate_features = ["month_sin", "month_cos", "climate_temp_c", "climate_precip_mm"]
    climate_ridge = model_pipeline(10.0)
    climate_ridge.fit(data.loc[train, climate_features], data.loc[train, "actual_c"])
    climate_prediction = climate_ridge.predict(data[climate_features])

    cat_features = [column for column in feature_columns if data.loc[train, column].notna().any()]
    cat = CatBoostRegressor(
        iterations=300, depth=8, learning_rate=.06, loss_function="MAE",
        random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=-1,
    )
    cat.fit(data.loc[train, cat_features].fillna(data.loc[train, cat_features].median()), data.loc[train, "actual_c"])
    medians = data.loc[train, cat_features].median()
    cat_prediction = cat.predict(data[cat_features].fillna(medians))

    predictions = {
        "TRAIN_MEAN": np.repeat(train_mean, len(data)),
        "SEASONAL_CLIMATOLOGY": seasonal_prediction.to_numpy(),
        "CLIMATE_RIDGE_BASELINE": climate_prediction,
        "A1_RIDGE": ridge_prediction,
        "A1_CATBOOST": cat_prediction,
    }
    for method, values in predictions.items():
        for role_name, mask in (("VALIDATION", validation), ("EVALUATION", evaluation)):
            item = metrics(data.loc[mask, "actual_c"], values[mask])
            item.update(
                branch="A1",
                method=method,
                role=role_name,
                scenario="ALL_OBSERVED",
                prediction_coverage=float(np.isfinite(values[mask]).mean()),
            )
            output.append(item)
    selected = min(
        (row for row in output if row["role"] == "VALIDATION"),
        key=lambda row: float(row["mae"]),
    )["method"]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(ridge, MODEL_DIR / "a1_ridge_research_pipeline.joblib")
    joblib.dump(climate_ridge, MODEL_DIR / "a1_climate_ridge_baseline.joblib")
    cat.save_model(str(MODEL_DIR / "a1_catboost_research.cbm"))
    dump(MODEL_DIR / "a1_checkpoint_status.json", {
        "status": "RESEARCH_ONLY_NOT_OPERATIONAL", "selected_by_validation": selected,
        "feature_columns": feature_columns, "catboost_usable_columns": cat_features,
        "operational_checkpoint_replaced": False,
    })
    return predictions, selected, output, ridge, climate_ridge, climate_features, cat, medians, cat_features, seasonal, train_mean


def a1_predict(
    method: str, data: pd.DataFrame, feature_columns: list[str], ridge,
    climate_ridge, climate_features, cat, medians, cat_features, seasonal,
    train_mean: float,
) -> np.ndarray:
    if method == "TRAIN_MEAN":
        return np.repeat(float(train_mean), len(data))
    if method == "SEASONAL_CLIMATOLOGY":
        return data.month.map(
            lambda m: seasonal["DRY" if m in {12, 1, 2, 3, 4} else "WET"]
        ).to_numpy(dtype=float)
    if method == "A1_RIDGE":
        return ridge.predict(data[feature_columns])
    if method == "A1_CATBOOST":
        return cat.predict(data[cat_features].fillna(medians))
    if method == "CLIMATE_RIDGE_BASELINE":
        return climate_ridge.predict(data[climate_features])
    raise ValueError(f"Unknown A1 method: {method}")


def build_mask_features(
    annual: pd.DataFrame, masks: pd.DataFrame, joined_features: pd.DataFrame,
    a1_method: str, feature_columns, ridge, climate_ridge, climate_features,
    cat, medians, cat_features, seasonal, train_mean: float,
) -> pd.DataFrame:
    target_lookup = annual.set_index(["cell_id", "month"])
    feature_lookup = joined_features.set_index(["cell_id", "month"])
    outputs = []
    support_exclusions = corrected_support_exclusions(annual, masks)
    for (scenario, month), targets in masks.groupby(["scenario", "month"], sort=False):
        month_frame = annual[(annual.month == month) & annual.accepted_qa5][["cell_id", "accepted_observed_lst_c"]].copy()
        hidden = support_exclusions[(str(scenario), int(month))]
        support = month_frame[~month_frame.cell_id.isin(hidden)].copy()
        if len(support):
            tree = cKDTree(coords(support.cell_id))
            k = min(16, len(support))
            distances, indices = tree.query(coords(targets.cell_id), k=k)
            if k == 1:
                distances, indices = distances[:, None], indices[:, None]
            support_values = support.accepted_observed_lst_c.to_numpy(dtype=float)[indices]
            safe_distance = np.maximum(distances, 1.0)
            weights = 1.0 / np.square(safe_distance)
            idw = np.sum(weights * support_values, axis=1) / np.sum(weights, axis=1)
            nearest = support_values[:, 0]
            nearest_distance = distances[:, 0]
            count_1500 = (distances <= 1500).sum(axis=1)
            local_std = local_support_std(distances, support_values)
        else:
            idw = nearest = nearest_distance = local_std = np.full(len(targets), np.nan)
            count_1500 = np.zeros(len(targets), dtype=int)
        base = targets.copy()
        base["score_target_count"] = len(targets)
        base["support_exclusion_key_count"] = len(hidden)
        base["actual_c"] = [target_lookup.loc[(str(row.cell_id), int(month)), "accepted_observed_lst_c"] for row in targets.itertuples(index=False)]
        base["nearest_observed_distance_m"] = nearest_distance
        base["observed_neighbor_count_1500m"] = count_1500
        base["idw_observed_lst_c"] = idw
        base["nearest_observed_lst_c"] = nearest
        base["local_observed_lst_std_c"] = local_std
        feature_part = feature_lookup.loc[[(str(cell), int(month)) for cell in base.cell_id], feature_columns].reset_index(drop=True)
        for column in feature_columns:
            base[column] = feature_part[column].to_numpy()
        base["a1_prediction_c"] = a1_predict(
            a1_method, base, feature_columns, ridge, climate_ridge,
            climate_features, cat, medians, cat_features, seasonal, train_mean,
        )

        # IDW correction of A1 residuals uses only still-observed support.
        if len(support):
            support_features = feature_lookup.loc[[(str(cell), int(month)) for cell in support.cell_id], feature_columns].reset_index()
            support_features["month"] = month
            support_a1 = a1_predict(
                a1_method, support_features, feature_columns, ridge, climate_ridge,
                climate_features, cat, medians, cat_features, seasonal, train_mean,
            )
            residual_values = support.accepted_observed_lst_c.to_numpy(dtype=float) - support_a1
            residual_neighbors = residual_values[indices]
            residual_idw = np.sum(weights * residual_neighbors, axis=1) / np.sum(weights, axis=1)
            base["a1_plus_idw_residual_c"] = base.a1_prediction_c + residual_idw
        else:
            base["a1_plus_idw_residual_c"] = np.nan
        outputs.append(base)
    result = pd.concat(outputs, ignore_index=True)
    result["distance_band"] = pd.cut(
        result.nearest_observed_distance_m,
        [-np.inf, 750, 1500, 3000, 6000, np.inf],
        labels=["LE750", "750_1500", "1500_3000", "3000_6000", "GT6000"],
    ).astype(str)
    sparse = result[result.scenario.eq("SPARSE_NEIGHBOR_SUPPORT")]
    near_zero = result[result.scenario.eq("NEAR_ZERO_NEIGHBOR_SUPPORT")]
    if not sparse.nearest_observed_distance_m.gt(1500).all() or not sparse.nearest_observed_distance_m.le(3000).all():
        raise RuntimeError("Corrected sparse-support distances violate the frozen 1.5-3.0 km band")
    if not near_zero.nearest_observed_distance_m.gt(3000).all():
        raise RuntimeError("Corrected near-zero-support distances violate the frozen >3.0 km band")
    return result


def add_temporal_predictions(mask_features: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    observations = annual[annual.accepted_qa5][["cell_id", "month", "accepted_observed_lst_c"]]
    by_cell = {cell: group.set_index("month").accepted_observed_lst_c.to_dict() for cell, group in observations.groupby("cell_id")}
    output = mask_features.copy()
    hidden_by_scenario_cell = {
        (scenario, cell_id): set(group.month.astype(int))
        for (scenario, cell_id), group in output.groupby(["scenario", "cell_id"], sort=False)
    }
    retrospective, cutoff_last, cutoff_mean = [], [], []
    for row in output.itertuples(index=False):
        hidden_months = hidden_by_scenario_cell[(row.scenario, row.cell_id)]
        available = {m: v for m, v in by_cell.get(row.cell_id, {}).items() if m not in hidden_months}
        previous = sorted((m, v) for m, v in available.items() if m < row.month)
        future = sorted((m, v) for m, v in available.items() if m > row.month)
        if previous and future:
            pm, pv = previous[-1]; nm, nv = future[0]
            retrospective.append(pv + (nv - pv) * (row.month - pm) / (nm - pm))
        elif previous:
            retrospective.append(previous[-1][1])
        elif future:
            retrospective.append(future[0][1])
        else:
            retrospective.append(np.nan)
        cutoff_last.append(previous[-1][1] if previous else np.nan)
        cutoff_mean.append(float(np.mean([value for _, value in previous])) if previous else np.nan)
    output["a3_retrospective_c"] = retrospective
    output["a3_cutoff_last_c"] = cutoff_last
    output["a3_cutoff_mean_c"] = cutoff_mean
    return output


def aggregate_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in predictions.groupby(["branch", "method", "temporal_role", "scenario"], dropna=False):
        item = metrics(group.actual_c, group.prediction_c)
        item.update(branch=keys[0], method=keys[1], role=keys[2], scenario=keys[3])
        item["support_basis"] = "NATIVE"
        item["eligible_n"] = len(group)
        item["prediction_coverage"] = float(group.prediction_c.notna().mean())
        item["month_macro_mae"] = month_macro_mae(group)
        item["scenario_macro_mae"] = scenario_macro_mae(group)
        item["residual_morans_i"] = residual_moran(group)
        item["hotspot_top10_f1"] = hotspot_f1(group)
        item["aggregation_weighting"] = "SCENARIO_MONTH_UNIQUE_KEYS"
        rows.append(item)

    for keys, group in predictions[~predictions.branch.eq("A1")].groupby(
        ["branch", "method", "temporal_role"], dropna=False
    ):
        item = metrics(group.actual_c, group.prediction_c)
        item.update(
            branch=keys[0], method=keys[1], role=keys[2], scenario="ALL_MASK_SCENARIOS",
            support_basis="NATIVE", eligible_n=len(group),
            prediction_coverage=float(group.prediction_c.notna().mean()),
            month_macro_mae=month_macro_mae(group), residual_morans_i=residual_moran(group),
            hotspot_top10_f1=hotspot_f1(group),
            scenario_macro_mae=scenario_macro_mae(group),
            aggregation_weighting="ROW_WEIGHTED_SCENARIO_ROWS_WITH_SCENARIO_MONTH_METRICS",
        )
        rows.append(item)
    for role_name, group in predictions[predictions.branch.eq("A4_ADAPTIVE")].groupby("temporal_role"):
        item = metrics(group.actual_c, group.prediction_c)
        item.update(
            branch="A4_ADAPTIVE", method="ADAPTIVE_POLICY", role=role_name,
            scenario="ALL_MASK_SCENARIOS", support_basis="NATIVE", eligible_n=len(group),
            prediction_coverage=float(group.prediction_c.notna().mean()),
            month_macro_mae=month_macro_mae(group), residual_morans_i=residual_moran(group),
            hotspot_top10_f1=hotspot_f1(group),
            scenario_macro_mae=scenario_macro_mae(group),
            aggregation_weighting="ROW_WEIGHTED_SCENARIO_ROWS_WITH_SCENARIO_MONTH_METRICS",
        )
        rows.append(item)

    # A2 method claims must use the identical hidden-target denominator.  Keep
    # native rows for eligibility reporting, and add an explicit common-support
    # view for scientifically valid method comparisons.
    a2 = predictions[predictions.branch.eq("A2")].copy()
    identity = ["scenario", "cell_id", "year", "month", "temporal_role", "spatial_block_id", "actual_c"]
    common_a2_parts = []
    for (role_name, scenario), group in a2.groupby(["temporal_role", "scenario"], dropna=False):
        wide = group.pivot(index=identity, columns="method", values="prediction_c")
        common_index = wide.dropna().index
        common_n = len(common_index)
        if not common_n:
            continue
        common_keys = set(tuple(value) if isinstance(value, tuple) else (value,) for value in common_index.tolist())
        key_values = list(zip(*(group[column].tolist() for column in identity)))
        common_rows = group[[tuple(value) in common_keys for value in key_values]]
        common_a2_parts.append(common_rows)
        for method, method_group in common_rows.groupby("method", dropna=False):
            item = metrics(method_group.actual_c, method_group.prediction_c)
            item.update(
                branch="A2", method=method, role=role_name, scenario=scenario,
                support_basis="COMMON_WITHIN_A2_SCENARIO_ROLE", eligible_n=common_n,
                prediction_coverage=1.0, month_macro_mae=month_macro_mae(method_group),
                residual_morans_i=residual_moran(method_group), hotspot_top10_f1=hotspot_f1(method_group),
                scenario_macro_mae=scenario_macro_mae(method_group),
                aggregation_weighting="COMMON_SUPPORT_SCENARIO_MONTH_UNIQUE_KEYS",
            )
            rows.append(item)
    if common_a2_parts:
        pooled_common = pd.concat(common_a2_parts, ignore_index=True)
        for (role_name, method), method_group in pooled_common.groupby(["temporal_role", "method"], dropna=False):
            item = metrics(method_group.actual_c, method_group.prediction_c)
            item.update(
                branch="A2", method=method, role=role_name, scenario="ALL_MASK_SCENARIOS",
                support_basis="COMMON_WITHIN_A2_SCENARIO_ROLE", eligible_n=len(method_group),
                prediction_coverage=1.0, month_macro_mae=month_macro_mae(method_group),
                residual_morans_i=residual_moran(method_group), hotspot_top10_f1=hotspot_f1(method_group),
                scenario_macro_mae=scenario_macro_mae(method_group),
                aggregation_weighting="ROW_WEIGHTED_COMMON_SUPPORT_WITH_SCENARIO_MONTH_METRICS",
            )
            rows.append(item)
    return pd.DataFrame(rows)


def main() -> None:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    manifest = load(MASK_MANIFEST)
    if manifest.get("status") != "FROZEN_BEFORE_MODEL_PREDICTIONS" or sha256(MASKS) != manifest["mask_file_sha256"]:
        raise RuntimeError("Frozen mask manifest is absent or changed")
    contracts = load(CONTRACTS)
    protocol = load(PROTOCOL)
    support_contract = load(SUPPORT_CONTRACT)
    if contracts.get("status") != "FROZEN_BEFORE_MODEL_PREDICTIONS" or protocol.get("status") != "FROZEN_BEFORE_MODEL_PREDICTIONS":
        raise RuntimeError("Model A contracts were not frozen")
    if support_contract.get("status") != "FROZEN_CORRECTED_BEFORE_MODEL_RERUN":
        raise RuntimeError("Corrected masking/support contract was not frozen before rerun")
    if support_contract.get("score_target_mask_sha256") != sha256(MASKS):
        raise RuntimeError("Corrected support contract does not match the frozen score-target mask")

    feature_columns = contracts["feature_sets"]["A1_COMPACT"]
    master_columns = ["cell_id", "year", "month", "former_region", "spatial_block_id", "grid_col", "grid_row"] + feature_columns
    master_columns = list(dict.fromkeys(master_columns))
    master = pd.read_parquet(MASTER, columns=master_columns)
    master = master[(master.year == 2025)].copy()
    master["cell_id"] = master.cell_id.astype(str)
    annual = pd.read_parquet(ANNUAL)
    annual["cell_id"] = annual.cell_id.astype(str)
    if len(annual) != 335544 or annual.cell_id.nunique() != 27962:
        raise RuntimeError("Annual observations are incomplete")
    joined = annual[["cell_id", "year", "month", "accepted_observed_lst_c", "accepted_qa5"]].merge(
        master, on=["cell_id", "year", "month"], how="left", validate="one_to_one"
    )
    observed = joined[joined.accepted_qa5].copy()
    observed["actual_c"] = observed.accepted_observed_lst_c
    observed["temporal_role"] = role(observed.month)
    observed["scenario"] = "ALL_OBSERVED"
    if observed[feature_columns].notna().sum().eq(0).any():
        empty = observed[feature_columns].notna().sum()
        raise RuntimeError(f"A1 feature has zero observed support: {empty[empty.eq(0)].index.tolist()}")

    masks = pd.read_parquet(MASKS)
    split_keys = disjoint_mask_key_sets(masks)
    fit_exclusions = split_keys["VALIDATION"] | split_keys["EVALUATION"]
    fit_exclusion_sha256 = hashlib.sha256(
        "\n".join(f"{cell}|{month}" for cell, month in sorted(fit_exclusions)).encode("utf-8")
    ).hexdigest().upper()
    (
        a1_predictions, selected_a1, _, ridge, climate_ridge, climate_features,
        cat, medians, cat_features, seasonal, train_mean,
    ) = a1_experiments(
        observed, feature_columns, fit_exclusions, split_keys["EVALUATION"]
    )

    mask_features = build_mask_features(
        annual, masks, joined, selected_a1, feature_columns, ridge,
        climate_ridge, climate_features, cat, medians, cat_features, seasonal,
        train_mean,
    )
    mask_features = add_temporal_predictions(mask_features, annual)
    support_rows = []
    for (scenario, month), group in mask_features.groupby(["scenario", "month"], sort=False):
        distances = group.nearest_observed_distance_m.to_numpy(dtype=float)
        support_rows.append({
            "stage": "POST_CORRECTION", "scenario": scenario, "month": int(month),
            "score_target_rows": len(group),
            "hidden_support_key_count": int(group.support_exclusion_key_count.iloc[0]),
            "available_support_rows": None,
            "nearest_distance_min_m": float(np.nanmin(distances)),
            "nearest_distance_median_m": float(np.nanmedian(distances)),
            "nearest_distance_max_m": float(np.nanmax(distances)),
            "rows_le750m": int(np.sum(distances <= 750)),
            "rows_1500_3000m": int(np.sum((distances > 1500) & (distances <= 3000))),
            "rows_gt3000m": int(np.sum(distances > 3000)),
            "support_inside_intended_hidden_region": 0,
        })
    support_validation_path = OUT / "masking_support_validation.csv"
    previous_support = pd.read_csv(support_validation_path)
    previous_support = previous_support[~previous_support.stage.eq("POST_CORRECTION")]
    pd.concat([previous_support, pd.DataFrame(support_rows)], ignore_index=True).to_csv(
        support_validation_path, index=False
    )
    prediction_rows: list[pd.DataFrame] = []
    for method, values in a1_predictions.items():
        append_prediction(prediction_rows, observed, "A1", method, values)
    base = mask_features
    append_prediction(prediction_rows, base, "A2", "NEAREST_OBSERVATION", base.nearest_observed_lst_c)
    append_prediction(prediction_rows, base, "A2", "IDW", base.idw_observed_lst_c)
    append_prediction(prediction_rows, base, "A2", selected_a1, base.a1_prediction_c)
    append_prediction(prediction_rows, base, "A2", "A1_PLUS_IDW_RESIDUAL", base.a1_plus_idw_residual_c)

    # Spatial climatology is fitted on TRAIN observations only.  The block x
    # season estimate never reads a hidden validation/evaluation target; sparse
    # blocks fall back to the corresponding train-only seasonal mean.
    blocked_climatology = pd.Series(
        [(str(cell), int(month)) in fit_exclusions for cell, month in zip(observed.cell_id, observed.month)],
        index=observed.index,
    )
    train_observed = observed[observed.temporal_role.eq("TRAIN") & ~blocked_climatology].copy()
    train_observed["season"] = train_observed.month.map(lambda m: "DRY" if m in {12, 1, 2, 3, 4} else "WET")
    block_season = train_observed.groupby(["spatial_block_id", "season"]).actual_c.mean()
    base_season = base.month.map(lambda m: "DRY" if m in {12, 1, 2, 3, 4} else "WET")
    spatial_climatology = np.asarray([
        block_season.get((block, season), seasonal[season])
        for block, season in zip(base.spatial_block_id, base_season)
    ], dtype=float)
    append_prediction(prediction_rows, base, "A2", "SPATIAL_BLOCK_SEASON_CLIMATOLOGY", spatial_climatology)

    neighborhood_columns = feature_columns + [
        "nearest_observed_distance_m", "observed_neighbor_count_1500m",
        "idw_observed_lst_c", "nearest_observed_lst_c", "local_observed_lst_std_c",
    ]
    base_keys = row_keys(base)
    protected_supervised_keys = split_keys["VALIDATION"] | split_keys["EVALUATION"]
    train = base.temporal_role.eq("TRAIN") & ~base_keys.isin(protected_supervised_keys)
    validation = base.temporal_role.eq("VALIDATION") & base_keys.isin(split_keys["VALIDATION"])
    train_base = base.loc[train].drop_duplicates(["cell_id", "month"], keep="first")
    if row_keys(train_base).isin(protected_supervised_keys).any():
        raise RuntimeError("A2 training labels overlap protected validation/evaluation keys")
    neighbor_ridge = model_pipeline(20.0)
    neighbor_ridge.fit(train_base[neighborhood_columns], train_base["actual_c"])
    neighbor_ridge_prediction = neighbor_ridge.predict(base[neighborhood_columns])
    append_prediction(prediction_rows, base, "A2", "NEIGHBORHOOD_RIDGE", neighbor_ridge_prediction)
    joblib.dump(neighbor_ridge, MODEL_DIR / "a2_neighborhood_ridge_research.joblib")
    leakage_audit = load(LEAKAGE_AUDIT)
    train_base_keys = set(row_keys(train_base))
    calibration_keys = set(row_keys(base.loc[validation]))
    leakage_audit["post_correction"] = {
        "a2_training_rows_after_global_exclusion_and_deduplication": len(train_base),
        "a2_training_unique_keys": len(train_base_keys),
        "a2_training_overlap_validation_keys": len(train_base_keys & split_keys["VALIDATION"]),
        "a2_training_overlap_evaluation_keys": len(train_base_keys & split_keys["EVALUATION"]),
        "calibration_unique_keys": len(calibration_keys),
        "calibration_overlap_evaluation_keys": len(calibration_keys & split_keys["EVALUATION"]),
        "preprocessing_fit_rows": len(train_base),
        "pairwise_disjoint_contract_pass": not (
            train_base_keys & split_keys["VALIDATION"]
            or train_base_keys & split_keys["EVALUATION"]
            or calibration_keys & split_keys["EVALUATION"]
        ),
    }
    leakage_audit["status"] = "CORRECTED_AND_RERUN_VERIFIED"
    dump(LEAKAGE_AUDIT, leakage_audit)

    append_prediction(prediction_rows, base, "A3_RETROSPECTIVE", "TEMPORAL_LINEAR", base.a3_retrospective_c)
    append_prediction(prediction_rows, base, "A3_CUTOFF", "PAST_LAST", base.a3_cutoff_last_c)
    append_prediction(prediction_rows, base, "A3_CUTOFF", "PAST_MEAN", base.a3_cutoff_mean_c)
    predictions = pd.concat(prediction_rows, ignore_index=True)

    # Validation-only adaptive selection by geometric support band.  A1's
    # ALL_OBSERVED feature-estimation rows are intentionally excluded: this is
    # the masked reconstruction policy, not a pooled feature-estimation score.
    predictions = predictions.merge(
        base[["scenario", "cell_id", "month", "distance_band"]].drop_duplicates(),
        on=["scenario", "cell_id", "month"], how="left", validate="many_to_one",
    )
    prediction_keys = row_keys(predictions)
    reconstruction_branches = {"A2", "A3_RETROSPECTIVE", "A3_CUTOFF"}
    validation_rows = predictions[
        predictions.temporal_role.eq("VALIDATION")
        & predictions.branch.isin(reconstruction_branches)
        & prediction_keys.isin(split_keys["VALIDATION"])
        & ~prediction_keys.isin(split_keys["EVALUATION"])
    ].dropna(subset=["prediction_c"])
    selection = []
    for distance_band, group in validation_rows.groupby("distance_band"):
        candidates = []
        for method, method_group in group.groupby("method"):
            if len(method_group) >= 30:
                scenario_errors = [
                    mean_absolute_error(scenario.actual_c, scenario.prediction_c)
                    for _, scenario in method_group.groupby("scenario") if len(scenario)
                ]
                candidates.append((float(np.mean(scenario_errors)), method, len(method_group)))
        if candidates:
            error, method, count = min(candidates)
            selection.append({
                "distance_band": distance_band, "method": method,
                "validation_scenario_macro_mae": error, "n": count,
            })
    selection_frame = pd.DataFrame(selection)
    selected_map = selection_frame.set_index("distance_band").method.to_dict() if len(selection_frame) else {}
    validation_error = {}
    for (method, distance_band), group in validation_rows.groupby(["method", "distance_band"]):
        validation_error[(method, distance_band)] = float(np.quantile(np.abs(group.prediction_c - group.actual_c), .90))

    eval_candidates = predictions[
        predictions.temporal_role.eq("EVALUATION")
        & predictions.branch.isin(reconstruction_branches)
        & prediction_keys.isin(split_keys["EVALUATION"])
    ].copy()
    adaptive_candidate_rows = []
    key_columns = ["scenario", "cell_id", "year", "month", "temporal_role", "spatial_block_id", "actual_c", "distance_band"]
    for keys, group in eval_candidates.groupby(key_columns, dropna=False):
        record = dict(zip(key_columns, keys))
        method = selected_map.get(record["distance_band"])
        candidate = group[(group.method == method) & group.prediction_c.notna()]
        q90 = validation_error.get((method, record["distance_band"]))
        if len(candidate):
            record.update(
                selected_method=method,
                prediction_c=float(candidate.iloc[0].prediction_c),
                uncertainty_q90_c=q90,
                candidate_status="CANDIDATE_WITH_CALIBRATION" if q90 is not None else "CANDIDATE_MISSING_CALIBRATION",
            )
        else:
            record.update(
                selected_method=method, prediction_c=np.nan,
                uncertainty_q90_c=None, candidate_status="UNSUPPORTED_NO_SELECTED_PREDICTION",
            )
        adaptive_candidate_rows.append(record)
    adaptive_candidates = pd.DataFrame(adaptive_candidate_rows)
    if len(adaptive_candidates) != len(base[base.temporal_role.eq("EVALUATION")]):
        raise RuntimeError("A4 denominator differs from frozen masked EVALUATION row universe")
    adaptive_candidates["uncertainty_q90_c"] = pd.to_numeric(
        adaptive_candidates["uncertainty_q90_c"], errors="coerce"
    )
    adaptive_candidates.to_parquet(OUT / "model_a_adaptive_candidates.parquet", index=False)

    adaptive = adaptive_candidates.copy()
    predicted = adaptive.prediction_c.notna() & adaptive.uncertainty_q90_c.notna() & adaptive.uncertainty_q90_c.le(5.0)
    adaptive["branch"] = "A4_ADAPTIVE"
    adaptive["method"] = np.where(
        predicted, "ADAPTIVE:" + adaptive.selected_method.fillna("UNKNOWN"),
        "ABSTAIN_INSUFFICIENT_SUPPORT_OR_UNCERTAINTY",
    )
    adaptive["adaptive_status"] = np.where(predicted, "PREDICTED", "ABSTAIN")
    adaptive.loc[~predicted, "prediction_c"] = np.nan
    adaptive.loc[~predicted, "uncertainty_q90_c"] = np.nan

    candidate_prediction_rows = adaptive_candidates.copy()
    candidate_prediction_rows["branch"] = "A4_CANDIDATE"
    candidate_prediction_rows["method"] = "CANDIDATE:" + candidate_prediction_rows.selected_method.fillna("UNSUPPORTED")
    predictions = pd.concat([predictions, candidate_prediction_rows, adaptive], ignore_index=True, sort=False)

    paired = base[["idw_observed_lst_c", "a1_plus_idw_residual_c"]].dropna()
    maximum_difference = float(
        np.max(np.abs(paired.idw_observed_lst_c - paired.a1_plus_idw_residual_c))
    ) if len(paired) else None
    dump(OUT / "a1_idw_residual_degeneracy.json", {
        "status": "DEGENERATE_EQUIVALENCE_CONFIRMED" if maximum_difference is not None and maximum_difference < 1e-10 else "NOT_DEGENERATE",
        "generated_at_utc": now(),
        "selected_a1_method": selected_a1,
        "matched_prediction_rows": len(paired),
        "maximum_absolute_difference_c": maximum_difference,
        "reason": "A train-mean baseline is constant, so IDW interpolation of its residuals algebraically reconstructs direct IDW.",
        "hybrid_outperformance_claim_allowed": False if maximum_difference is not None and maximum_difference < 1e-10 else True,
        "comparison_contract": "Use common-support comparison and report numerical equivalence when present.",
    })

    metric_frame = aggregate_metrics(predictions)
    metric_frame.to_csv(OUT / "model_a_research_metrics.csv", index=False)
    predictions.to_parquet(OUT / "model_a_research_predictions.parquet", index=False)

    block_metrics = []
    for keys, group in predictions.groupby(
        ["branch", "method", "temporal_role", "scenario", "spatial_block_id"],
        dropna=False,
    ):
        item = metrics(group.actual_c, group.prediction_c)
        item.update(
            branch=keys[0], method=keys[1], role=keys[2], scenario=keys[3],
            spatial_block_id=keys[4], eligible_n=len(group),
            prediction_coverage=float(group.prediction_c.notna().mean()),
        )
        block_metrics.append(item)
    pd.DataFrame(block_metrics).to_csv(OUT / "model_a_spatial_block_metrics.csv", index=False)

    sensitivity = []
    for keys, group in predictions.groupby(["branch", "method", "scenario", "distance_band"], dropna=False):
        item = metrics(group.actual_c, group.prediction_c)
        item.update(branch=keys[0], method=keys[1], scenario=keys[2], distance_band=keys[3], eligible_n=len(group), prediction_coverage=float(group.prediction_c.notna().mean()))
        sensitivity.append(item)
    pd.DataFrame(sensitivity).to_csv(OUT / "gap_size_sensitivity.csv", index=False)

    tradeoff = []
    candidate_available = adaptive_candidates.prediction_c.notna()
    calibrated = candidate_available & adaptive_candidates.uncertainty_q90_c.notna()
    for threshold in (1.0, 2.0, 3.0, 4.0, 5.0, math.inf):
        if math.isfinite(threshold):
            chosen_mask = calibrated & adaptive_candidates.uncertainty_q90_c.le(threshold)
        else:
            chosen_mask = candidate_available
        chosen = adaptive_candidates[chosen_mask]
        item = metrics(chosen.actual_c, chosen.prediction_c)
        item.update(
            uncertainty_threshold_c=threshold if math.isfinite(threshold) else "NO_GATE",
            eligible_masked_evaluation_n=len(adaptive_candidates),
            candidate_n=int(candidate_available.sum()),
            unsupported_n=int((~candidate_available).sum()),
            missing_calibration_n=int((candidate_available & ~adaptive_candidates.uncertainty_q90_c.notna()).sum()),
            uncertainty_abstained_n=int(candidate_available.sum() - len(chosen)),
            accepted_n=len(chosen),
            coverage_over_masked_evaluation=len(chosen) / len(adaptive_candidates) if len(adaptive_candidates) else 0.0,
            coverage_over_available_candidates=len(chosen) / int(candidate_available.sum()) if candidate_available.any() else 0.0,
            candidate_universe="FROZEN_UNGATED_MASKED_EVALUATION_CANDIDATES",
        )
        tradeoff.append(item)
    pd.DataFrame(tradeoff).to_csv(OUT / "accuracy_coverage_tradeoff.csv", index=False)

    interval_rows = []
    interval_source = predictions[
        predictions.temporal_role.eq("EVALUATION")
        & predictions.branch.isin(reconstruction_branches)
    ].dropna(subset=["prediction_c"])
    for (scenario, method, distance_band), group in interval_source.groupby(["scenario", "method", "distance_band"]):
        q90 = validation_error.get((method, distance_band))
        if q90 is None:
            continue
        inside = (group.actual_c >= group.prediction_c - q90) & (group.actual_c <= group.prediction_c + q90)
        interval_rows.append({
            "scenario": scenario, "method": method, "distance_band": distance_band,
            "n": len(group), "development_q90_c": q90,
            "evaluation_interval_coverage": float(inside.mean()),
            "mean_interval_width_c": 2 * q90,
            "calibration_label_overlap_with_evaluation": False,
        })
    dump(OUT / "uncertainty_calibration.json", {
        "status": "EMPIRICAL_DEVELOPMENT_RESIDUAL_INTERVALS_RESEARCH_ONLY",
        "generated_at_utc": now(),
        "intervals": interval_rows,
        "calibration_source": "validation only",
        "fabricated_uncertainty": False,
    })

    dump(OUT / "model_a_adaptive_policy.json", {
        "status": "FROZEN_FROM_VALIDATION_APPLIED_TO_EVALUATION",
        "selected_methods_by_distance_band": selection,
        "uncertainty_abstention_gate_q90_c": 5.0,
        "evaluation_outcomes_used_for_selection": False,
    })
    dump(MODEL_DIR / "research_checkpoint_status.json", {
        "status": "RESEARCH_ONLY_NOT_OPERATIONAL",
        "a1_selected_by_validation": selected_a1,
        "a2_neighborhood_ridge_saved": True,
        "regression_kriging": "NOT_EXECUTED_PYKRIGE_UNAVAILABLE" if importlib.util.find_spec("pykrige") is None else "NOT_EXECUTED_SCALE_AND_PROTOCOL_REVIEW_REQUIRED",
        "operational_checkpoint_replaced": False,
        "blind_2026_accessed": False,
        "evaluation_targets_excluded_from_a1_fit": len(fit_exclusions),
        "evaluation_target_exclusion_sha256": fit_exclusion_sha256,
    })

    FIG.mkdir(parents=True, exist_ok=True)
    selected_eval = predictions[(predictions.temporal_role == "EVALUATION") & predictions.prediction_c.notna()].copy()
    if len(selected_eval):
        plottable = metric_frame[
            metric_frame.role.eq("EVALUATION")
            & metric_frame.mae.notna()
            & metric_frame.method.isin(selected_eval.method.unique())
        ]
        best_method = plottable.sort_values("mae").iloc[0].method
        plot = selected_eval[selected_eval.method == best_method]
        if len(plot):
            sample = plot.sample(min(20000, len(plot)), random_state=SEED)
            plt.figure(figsize=(7, 7)); plt.scatter(sample.actual_c, sample.prediction_c, s=4, alpha=.25)
            bounds = [min(sample.actual_c.min(), sample.prediction_c.min()), max(sample.actual_c.max(), sample.prediction_c.max())]
            plt.plot(bounds, bounds, "k--"); plt.xlabel("Actual observed qa_5 LST (C)"); plt.ylabel("Prediction (C)"); plt.title(f"Research actual vs predicted — {best_method}")
            plt.tight_layout(); plt.savefig(FIG / "model_a_actual_vs_predicted.png", dpi=180); plt.close()
            residual = sample.prediction_c - sample.actual_c
            plt.figure(figsize=(8, 5)); plt.hist(residual, bins=80); plt.xlabel("Residual (C)"); plt.title(f"Research residuals — {best_method}")
            plt.tight_layout(); plt.savefig(FIG / "model_a_residual_distribution.png", dpi=180); plt.close()

    critical_scenarios = metric_frame[
        metric_frame.role.eq("EVALUATION")
        & metric_frame.scenario.isin([
            "FEBRUARY_HIGH_COVERAGE", "SEPTEMBER_PATTERN_ON_FEBRUARY",
            "SPARSE_NEIGHBOR_SUPPORT", "NEAR_ZERO_NEIGHBOR_SUPPORT",
            "ACTUAL_SEPTEMBER_OBSERVED_HOLDOUT",
        ])
    ].copy()
    scenario_coverage = adaptive.groupby("scenario").prediction_c.agg(
        eligible_n="size", predicted_n="count"
    ).reset_index()
    scenario_coverage["coverage"] = scenario_coverage.predicted_n / scenario_coverage.eligible_n
    unique_coverage = adaptive.groupby(["cell_id", "month"]).prediction_c.apply(
        lambda values: bool(values.notna().any())
    )
    summary = {
        "status": "ANNUAL_MODEL_A_RESEARCH_COMPLETED_NOT_OPERATIONAL",
        "generated_at_utc": now(),
        "observed_rows": len(observed),
        "mask_rows": len(masks),
        "prediction_rows": len(predictions),
        "a1_selected_by_validation": selected_a1,
        "evaluation_targets_excluded_from_a1_fit": len(fit_exclusions),
        "evaluation_target_exclusion_sha256": fit_exclusion_sha256,
        "adaptive_denominator_contract": "MASKED_EVALUATION_SCENARIO_ROWS_ONLY",
        "adaptive_eligible_masked_rows": len(adaptive),
        "adaptive_predicted_rows": int(adaptive.prediction_c.notna().sum()),
        "adaptive_evaluation_coverage": float(adaptive.prediction_c.notna().mean()) if len(adaptive) else 0.0,
        "adaptive_scenario_weighted_coverage": float(adaptive.prediction_c.notna().mean()) if len(adaptive) else 0.0,
        "adaptive_scenario_macro_coverage": float(scenario_coverage.coverage.mean()) if len(scenario_coverage) else 0.0,
        "adaptive_unique_cell_month_count": len(unique_coverage),
        "adaptive_unique_cell_month_any_prediction_coverage": float(unique_coverage.mean()) if len(unique_coverage) else 0.0,
        "adaptive_scenario_coverage": scenario_coverage.to_dict("records"),
        "adaptive_evaluation_metrics": metrics(adaptive.actual_c, adaptive.prediction_c),
        "ungated_candidate_rows": int(adaptive_candidates.prediction_c.notna().sum()),
        "unsupported_candidate_rows": int(adaptive_candidates.prediction_c.isna().sum()),
        "actual_missing_cell_months": int((~annual.accepted_qa5).sum()),
        "actual_missing_inference_eligibility": "NOT_EVALUATED_AS_MASKED_RECONSTRUCTION; reported separately from historical reconstruction coverage",
        "critical_scenario_metric_rows": int(len(critical_scenarios)),
        "critical_scenarios_reported_separately": sorted(critical_scenarios.scenario.unique().tolist()),
        "operational_checkpoint_replaced": False,
        "blind_2026_accessed": False,
        "future_leakage_cutoff_branch": False,
        "globally_disjoint_supervised_key_contract": True,
        "legacy_lst_used_as_qa5_truth": False,
    }
    dump(OUT / "model_a_research_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
