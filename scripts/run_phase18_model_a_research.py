"""Controlled research-only Model A1/A2 experiments on observed qa_5 targets."""
from __future__ import annotations

import json
import math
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
OUT = ROOT / "reports" / "phase18_scaleup"
MODEL_DIR = OUT / "model_a_research"
FIG = OUT / "figures"
DATA = OUT / "model_a_monthly_research_dataset.parquet"
SEED = 20261126


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def metrics(y: np.ndarray, pred: np.ndarray, months: np.ndarray) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    residual = pred - y
    by_month = []
    for month in sorted(set(int(x) for x in months)):
        mask = np.asarray(months) == month
        by_month.append(mean_absolute_error(y[mask], pred[mask]))
    return {
        "n": len(y), "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(mean_squared_error(y, pred) ** .5),
        "r2": float(r2_score(y, pred)) if len(y) > 1 else None,
        "bias": float(np.mean(residual)), "median_absolute_error": float(median_absolute_error(y, pred)),
        "month_macro_mae": float(np.mean(by_month)),
    }


def hotspot_f1(y: np.ndarray, pred: np.ndarray, months: np.ndarray) -> float:
    scores = []
    for month in sorted(set(int(x) for x in months)):
        mask = np.asarray(months) == month
        truth, estimate = np.asarray(y)[mask], np.asarray(pred)[mask]
        if len(truth) < 10:
            continue
        yt = truth >= np.quantile(truth, .90)
        yp = estimate >= np.quantile(estimate, .90)
        tp = int((yt & yp).sum())
        precision = tp / max(1, int(yp.sum()))
        recall = tp / max(1, int(yt.sum()))
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores)) if scores else math.nan


def moran_i_knn(residual: np.ndarray, coords: np.ndarray, k: int = 8) -> float | None:
    residual = np.asarray(residual, float)
    coords = np.asarray(coords, float)
    if len(residual) <= k + 1 or np.var(residual) == 0:
        return None
    tree = cKDTree(coords)
    _, idx = tree.query(coords, k=min(k + 1, len(coords)))
    centered = residual - residual.mean()
    numerator = 0.0
    weight = 0
    for row, neighbors in enumerate(idx):
        for neighbor in np.atleast_1d(neighbors)[1:]:
            numerator += centered[row] * centered[int(neighbor)]
            weight += 1
    denominator = float(np.sum(centered ** 2))
    return float(len(residual) / weight * numerator / denominator) if weight and denominator else None


def ridge_pipeline(alpha: float = 10.0) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=alpha)),
    ])


def catboost_matrix(train: pd.DataFrame, other: pd.DataFrame, features: list[str]):
    medians = train[features].median(numeric_only=True).reindex(features).fillna(0.0)
    return train[features].fillna(medians), other[features].fillna(medians), medians


def neighbor_features(query: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
    if set(query.index) & set(support.index):
        raise RuntimeError("Hidden target leakage: query rows overlap support rows")
    columns = ["nearest_observed_distance_m", "observed_neighbor_count", "idw_observed_lst_c", "local_observed_lst_std_c"]
    output = pd.DataFrame(index=query.index, columns=columns, dtype=float)
    for month in sorted(query.month.unique()):
        q = query[query.month == month]
        s = support[support.month == month]
        if s.empty:
            output.loc[q.index] = [np.inf, 0, np.nan, np.nan]
            continue
        qxy = q[["centroid_x_m", "centroid_y_m"]].to_numpy(float)
        sxy = s[["centroid_x_m", "centroid_y_m"]].to_numpy(float)
        values = s.target_lst_c.to_numpy(float)
        tree = cKDTree(sxy)
        distances, indices = tree.query(qxy, k=min(16, len(s)))
        distances = np.atleast_2d(distances)
        indices = np.atleast_2d(indices)
        if len(q) == 1:
            distances = distances.reshape(1, -1)
            indices = indices.reshape(1, -1)
        for pos, row_index in enumerate(q.index):
            dist = distances[pos]
            vals = values[indices[pos].astype(int)]
            within = dist <= 6000
            used_dist, used_vals = dist[within], vals[within]
            if not len(used_vals):
                output.loc[row_index] = [float(dist.min()), 0, np.nan, np.nan]
                continue
            weights = 1.0 / np.maximum(used_dist, 1.0) ** 2
            output.loc[row_index] = [float(dist.min()), int(len(used_vals)), float(np.sum(weights * used_vals) / np.sum(weights)), float(np.std(used_vals))]
    return output


def deterministic_mask(frame: pd.DataFrame, fraction: float, salt: str) -> pd.Index:
    key = frame.cell_id.astype(str) + "|" + frame.month.astype(str) + "|" + salt
    score = key.map(lambda x: int(__import__("hashlib").sha256(x.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
    selected = frame.index[score < fraction]
    if len(selected) == 0:
        raise RuntimeError(f"Mask {salt} selected no rows")
    return selected


def masked_dataset(frame: pd.DataFrame, role: str, fraction: float, salt: str):
    role_frame = frame[frame.chronological_role == role]
    query_idx = deterministic_mask(role_frame, fraction, salt)
    query = role_frame.loc[query_idx].copy()
    support = role_frame.drop(index=query_idx).copy()
    features = neighbor_features(query, support)
    return query.join(features), support


def fit_a1(data: pd.DataFrame, feature_sets: dict) -> tuple[dict, pd.DataFrame, object, list[str]]:
    train = data[data.chronological_role == "TRAIN_JAN_JUN"]
    valid = data[data.chronological_role == "VALIDATION_JUL_SEP"]
    evaluation = data[data.chronological_role == "EVALUATION_OCT_DEC"]
    rows, predictions, candidates = [], [], {}

    mean_value = float(train.target_lst_c.mean())
    for split_name, split in [("VALIDATION", valid), ("EVALUATION", evaluation)]:
        pred = np.full(len(split), mean_value)
        result = metrics(split.target_lst_c, pred, split.month.to_numpy())
        result.update(track="A1", method="TRAIN_MEAN", feature_set="NONE", split=split_name, hotspot_f1=hotspot_f1(split.target_lst_c, pred, split.month))
        rows.append(result)
        predictions.append(pd.DataFrame({"row_index": split.index, "track": "A1", "method": "TRAIN_MEAN", "split": split_name, "actual_c": split.target_lst_c, "predicted_c": pred}))

    season_mean = train.assign(season=np.where(train.month.isin([12, 1, 2, 3, 4]), "DRY", "WET")).groupby("season").target_lst_c.mean()
    for split_name, split in [("VALIDATION", valid), ("EVALUATION", evaluation)]:
        season = np.where(split.month.isin([12, 1, 2, 3, 4]), "DRY", "WET")
        pred = pd.Series(season).map(season_mean).fillna(mean_value).to_numpy()
        result = metrics(split.target_lst_c, pred, split.month.to_numpy())
        result.update(track="A1", method="SEASONAL_CLIMATOLOGY", feature_set="CALENDAR", split=split_name, hotspot_f1=hotspot_f1(split.target_lst_c, pred, split.month))
        rows.append(result)

    for set_name, features in feature_sets.items():
        model = ridge_pipeline(10.0)
        model.fit(train[features], train.target_lst_c)
        candidates[f"RIDGE_{set_name}"] = (model, features)
        for split_name, split in [("VALIDATION", valid), ("EVALUATION", evaluation)]:
            pred = model.predict(split[features])
            result = metrics(split.target_lst_c, pred, split.month.to_numpy())
            result.update(track="A1", method="RIDGE", feature_set=set_name, split=split_name, hotspot_f1=hotspot_f1(split.target_lst_c, pred, split.month))
            rows.append(result)
            predictions.append(pd.DataFrame({"row_index": split.index, "track": "A1", "method": f"RIDGE_{set_name}", "split": split_name, "actual_c": split.target_lst_c, "predicted_c": pred}))

    features = feature_sets["PARSIMONIOUS_COMBINED"]
    xtrain, xvalid, medians = catboost_matrix(train, valid, features)
    model = CatBoostRegressor(iterations=350, depth=6, learning_rate=.04, loss_function="MAE", random_seed=SEED, verbose=False, thread_count=-1, allow_writing_files=False)
    model.fit(xtrain, train.target_lst_c, eval_set=(xvalid, valid.target_lst_c), early_stopping_rounds=40, verbose=False)
    candidates["CATBOOST_PARSIMONIOUS_COMBINED"] = (model, features, medians)
    for split_name, split in [("VALIDATION", valid), ("EVALUATION", evaluation)]:
        pred = model.predict(split[features].fillna(medians))
        result = metrics(split.target_lst_c, pred, split.month.to_numpy())
        result.update(track="A1", method="CATBOOST", feature_set="PARSIMONIOUS_COMBINED", split=split_name, hotspot_f1=hotspot_f1(split.target_lst_c, pred, split.month))
        rows.append(result)
        predictions.append(pd.DataFrame({"row_index": split.index, "track": "A1", "method": "CATBOOST_PARSIMONIOUS_COMBINED", "split": split_name, "actual_c": split.target_lst_c, "predicted_c": pred}))

    table = pd.DataFrame(rows)
    validation = table[(table.track == "A1") & (table.split == "VALIDATION")]
    allowed = validation[validation.method.isin(["RIDGE", "CATBOOST"])]
    winner_row = allowed.sort_values("mae").iloc[0]
    winner = f"{winner_row.method}_{winner_row.feature_set}"
    winner_model = candidates[winner]
    return {"winner": winner, "validation_mae": float(winner_row.mae)}, pd.concat(predictions, ignore_index=True), winner_model, rows


def predict_model(bundle, frame: pd.DataFrame) -> np.ndarray:
    model, features, *rest = bundle
    if rest:
        return model.predict(frame[features].fillna(rest[0]))
    return model.predict(frame[features])


def fit_a2(data: pd.DataFrame, a1_bundle, a1_winner: str) -> tuple[dict, pd.DataFrame, list[dict], pd.DataFrame, dict]:
    train_q, train_support = masked_dataset(data, "TRAIN_JAN_JUN", .20, "A2_TRAIN")
    valid_q, valid_support = masked_dataset(data, "VALIDATION_JUL_SEP", .20, "A2_VALID")
    eval_q, eval_support = masked_dataset(data, "EVALUATION_OCT_DEC", .20, "A2_EVAL")
    base_features = a1_bundle[1]
    neighbor_cols = ["nearest_observed_distance_m", "observed_neighbor_count", "idw_observed_lst_c", "local_observed_lst_std_c"]
    combined_features = base_features + neighbor_cols
    rows, pred_rows = [], []

    for split_name, query, support in [("VALIDATION", valid_q, valid_support), ("EVALUATION", eval_q, eval_support)]:
        methods = {
            "IDW": query.idw_observed_lst_c.fillna(support.target_lst_c.mean()).to_numpy(),
            "SAME_PERIOD_OBSERVED_MEAN": np.full(len(query), support.target_lst_c.mean()),
            "A1_WINNER": predict_model(a1_bundle, query),
        }
        support_base = predict_model(a1_bundle, support)
        query_base = methods["A1_WINNER"]
        residual_support = support.copy()
        residual_support["target_lst_c"] = support.target_lst_c.to_numpy() - support_base
        residual_idw = neighbor_features(query, residual_support).idw_observed_lst_c.fillna(0).to_numpy()
        methods["A1_PLUS_IDW_RESIDUAL"] = query_base + residual_idw
        for method, pred in methods.items():
            result = metrics(query.target_lst_c, pred, query.month.to_numpy())
            result.update(track="A2", method=method, feature_set="NEIGHBOR_CONTEXT", split=split_name, hotspot_f1=hotspot_f1(query.target_lst_c, pred, query.month))
            rows.append(result)
            pred_rows.append(pd.DataFrame({"row_index": query.index, "track": "A2", "method": method, "split": split_name, "actual_c": query.target_lst_c, "predicted_c": pred, "nearest_observed_distance_m": query.nearest_observed_distance_m, "observed_neighbor_count": query.observed_neighbor_count}))

    ridge = ridge_pipeline(10.0)
    ridge.fit(train_q[combined_features], train_q.target_lst_c)
    for split_name, query in [("VALIDATION", valid_q), ("EVALUATION", eval_q)]:
        pred = ridge.predict(query[combined_features])
        result = metrics(query.target_lst_c, pred, query.month.to_numpy())
        result.update(track="A2", method="NEIGHBOR_RIDGE", feature_set="A1_PLUS_NEIGHBOR", split=split_name, hotspot_f1=hotspot_f1(query.target_lst_c, pred, query.month))
        rows.append(result)
        pred_rows.append(pd.DataFrame({"row_index": query.index, "track": "A2", "method": "NEIGHBOR_RIDGE", "split": split_name, "actual_c": query.target_lst_c, "predicted_c": pred, "nearest_observed_distance_m": query.nearest_observed_distance_m, "observed_neighbor_count": query.observed_neighbor_count}))

    xtrain, xvalid, medians = catboost_matrix(train_q, valid_q, combined_features)
    cat = CatBoostRegressor(iterations=350, depth=6, learning_rate=.04, loss_function="MAE", random_seed=SEED, verbose=False, thread_count=-1, allow_writing_files=False)
    cat.fit(xtrain, train_q.target_lst_c, eval_set=(xvalid, valid_q.target_lst_c), early_stopping_rounds=40, verbose=False)
    for split_name, query in [("VALIDATION", valid_q), ("EVALUATION", eval_q)]:
        pred = cat.predict(query[combined_features].fillna(medians))
        result = metrics(query.target_lst_c, pred, query.month.to_numpy())
        result.update(track="A2", method="NEIGHBOR_CATBOOST", feature_set="A1_PLUS_NEIGHBOR", split=split_name, hotspot_f1=hotspot_f1(query.target_lst_c, pred, query.month))
        rows.append(result)
        pred_rows.append(pd.DataFrame({"row_index": query.index, "track": "A2", "method": "NEIGHBOR_CATBOOST", "split": split_name, "actual_c": query.target_lst_c, "predicted_c": pred, "nearest_observed_distance_m": query.nearest_observed_distance_m, "observed_neighbor_count": query.observed_neighbor_count}))

    table = pd.DataFrame(rows)
    winner_row = table[(table.split == "VALIDATION") & table.method.isin(["NEIGHBOR_RIDGE", "NEIGHBOR_CATBOOST", "IDW", "A1_PLUS_IDW_RESIDUAL"])].sort_values("mae").iloc[0]
    winner = str(winner_row.method)
    models = {"NEIGHBOR_RIDGE": (ridge, combined_features), "NEIGHBOR_CATBOOST": (cat, combined_features, medians)}

    # Frozen sensitivity scenarios.  No query target is present in its support set.
    sensitivity = []
    eval_role = data[data.chronological_role == "EVALUATION_OCT_DEC"]
    scenarios = []
    scenarios.append(("RANDOM_20PCT", eval_q, eval_support))
    contiguous_idx = eval_role.index[eval_role.spatial_fold.eq(0)]
    scenarios.append(("CONTIGUOUS_SPATIAL_BLOCK", eval_role.loc[contiguous_idx], eval_role.drop(index=contiguous_idx)))
    for region in sorted(eval_role.former_region.unique()):
        idx = eval_role.index[eval_role.former_region.eq(region)]
        scenarios.append((f"LARGE_MISSING_REGION_{region}", eval_role.loc[idx], eval_role.drop(index=idx)))
    wet_role = data[data.chronological_role == "VALIDATION_JUL_SEP"]
    wet_query_idx = deterministic_mask(wet_role, .80, "LOW_COVERAGE_WET")
    scenarios.append(("LOW_COVERAGE_WET", wet_role.loc[wet_query_idx], wet_role.drop(index=wet_query_idx)))
    for scenario, query, support in scenarios:
        if query.empty or support.empty:
            continue
        query = query.drop(columns=neighbor_cols, errors="ignore").join(neighbor_features(query, support))
        candidates = {"IDW": query.idw_observed_lst_c.fillna(support.target_lst_c.mean()).to_numpy(), "A1_WINNER": predict_model(a1_bundle, query)}
        if winner in models:
            candidates[winner] = predict_model(models[winner], query)
        for method, pred in candidates.items():
            item = metrics(query.target_lst_c, pred, query.month.to_numpy())
            item.update(scenario=scenario, method=method, median_nearest_distance_m=float(query.nearest_observed_distance_m.median()), zero_neighbor_share=float(query.observed_neighbor_count.eq(0).mean()))
            sensitivity.append(item)

    # Entire-period holdout is feature-only by definition: no same-period observed LST context.
    for month in [10, 11, 12]:
        query = eval_role[eval_role.month.eq(month)]
        if query.empty:
            continue
        pred = predict_model(a1_bundle, query)
        item = metrics(query.target_lst_c, pred, query.month.to_numpy())
        item.update(scenario=f"ENTIRE_PERIOD_FEATURE_ONLY_{month:02d}", method="A1_WINNER", median_nearest_distance_m=np.nan, zero_neighbor_share=1.0)
        sensitivity.append(item)

    all_predictions = pd.concat(pred_rows, ignore_index=True)
    winner_eval = all_predictions[(all_predictions.split == "EVALUATION") & (all_predictions.method == winner)].copy()
    winner_valid = all_predictions[(all_predictions.split == "VALIDATION") & (all_predictions.method == winner)].copy()
    finite = winner_valid.nearest_observed_distance_m.replace([np.inf, -np.inf], np.nan).dropna()
    boundaries = np.unique(np.quantile(finite, [0, 1/3, 2/3, 1]))
    if len(boundaries) < 2:
        boundaries = np.asarray([0.0, np.inf])
    else:
        boundaries[0], boundaries[-1] = -np.inf, np.inf
    winner_valid["distance_group"] = pd.cut(winner_valid.nearest_observed_distance_m, bins=boundaries, include_lowest=True, duplicates="drop")
    winner_valid["absolute_residual"] = (winner_valid.predicted_c - winner_valid.actual_c).abs()
    grouped_q = winner_valid.groupby("distance_group", observed=True).absolute_residual.quantile(.90)
    global_q = float(winner_valid.absolute_residual.quantile(.90))
    winner_eval["distance_group"] = pd.cut(winner_eval.nearest_observed_distance_m, bins=boundaries, include_lowest=True, duplicates="drop")
    half_width = winner_eval.distance_group.map(grouped_q).astype(float).fillna(global_q)
    covered = (winner_eval.actual_c >= winner_eval.predicted_c - half_width) & (winner_eval.actual_c <= winner_eval.predicted_c + half_width)
    uncertainty = {
        "method": "distance-grouped validation absolute-residual symmetric 90% interval",
        "distance_bin_edges_m": [None if not np.isfinite(x) else float(x) for x in boundaries],
        "validation_half_width_by_group_c": {str(k): float(v) for k, v in grouped_q.items()},
        "fallback_half_width_c": global_q,
        "evaluation_coverage": float(covered.mean()), "evaluation_mean_width_c": float((2 * half_width).mean()),
        "independence_warning": "grouped development evaluation, not iid or project-blind",
    }

    # Frozen near-zero-support stratum from the random evaluation mask.
    distance_cut = float(winner_eval.nearest_observed_distance_m.quantile(.90))
    far = winner_eval[winner_eval.nearest_observed_distance_m.ge(distance_cut)]
    if len(far):
        item = metrics(far.actual_c, far.predicted_c, np.ones(len(far), dtype=int))
        item.update(scenario="NEAR_ZERO_NEIGHBOR_SUPPORT", method=winner, median_nearest_distance_m=float(far.nearest_observed_distance_m.median()), zero_neighbor_share=float(far.observed_neighbor_count.eq(0).mean()))
        sensitivity.append(item)
    return {"winner": winner, "validation_mae": float(winner_row.mae), "a1_parent": a1_winner}, all_predictions, rows, pd.DataFrame(sensitivity), uncertainty


def spatial_temporal_folds(data: pd.DataFrame, a1_bundle, winner_name: str) -> pd.DataFrame:
    rows = []
    for fold in range(5):
        train = data[(data.month <= 9) & data.spatial_fold.ne(fold)]
        test = data[(data.month >= 10) & data.spatial_fold.eq(fold)]
        if test.empty:
            continue
        features = a1_bundle[1]
        if winner_name.startswith("CATBOOST"):
            xtrain, xtest, medians = catboost_matrix(train, test, features)
            model = CatBoostRegressor(iterations=250, depth=6, learning_rate=.04, loss_function="MAE", random_seed=SEED + fold, verbose=False, thread_count=-1, allow_writing_files=False)
            model.fit(xtrain, train.target_lst_c, verbose=False)
            pred = model.predict(xtest)
        else:
            model = ridge_pipeline(10.0)
            model.fit(train[features], train.target_lst_c)
            pred = model.predict(test[features])
        item = metrics(test.target_lst_c, pred, test.month.to_numpy())
        item.update(track="A1", method=winner_name, split="SPATIAL_TEMPORAL_FOLD", spatial_fold=fold, residual_morans_i=moran_i_knn(pred - test.target_lst_c.to_numpy(), test[["centroid_x_m", "centroid_y_m"]].to_numpy()))
        rows.append(item)
    return pd.DataFrame(rows)


def figures(data: pd.DataFrame, predictions: pd.DataFrame, a1_winner: str, a2_winner: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    selected = predictions[(predictions.split == "EVALUATION") & predictions.method.isin([a1_winner, a2_winner])].copy()
    if selected.empty:
        return
    for method, part in selected.groupby("method"):
        plt.figure(figsize=(5, 5))
        plt.scatter(part.actual_c, part.predicted_c, s=7, alpha=.35)
        lo, hi = float(min(part.actual_c.min(), part.predicted_c.min())), float(max(part.actual_c.max(), part.predicted_c.max()))
        plt.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        plt.xlabel("Actual qa_5 LST (C)"); plt.ylabel("Predicted (C)"); plt.title(method)
        plt.tight_layout(); plt.savefig(FIG / f"{method.lower()}_actual_vs_predicted.png", dpi=160); plt.close()
        residual = part.predicted_c - part.actual_c
        plt.figure(figsize=(6, 4)); plt.hist(residual, bins=40); plt.xlabel("Residual (C)"); plt.title(method)
        plt.tight_layout(); plt.savefig(FIG / f"{method.lower()}_residual_distribution.png", dpi=160); plt.close()
        plt.figure(figsize=(6, 5))
        points = plt.scatter(part.centroid_x_m, part.centroid_y_m, c=np.abs(residual), s=8, cmap="magma")
        plt.colorbar(points, label="Absolute error (C)"); plt.axis("equal"); plt.title(f"Spatial error — {method}")
        plt.tight_layout(); plt.savefig(FIG / f"{method.lower()}_spatial_error.png", dpi=160); plt.close()
        threshold_truth = part.groupby("month").actual_c.transform(lambda x: x.quantile(.90))
        threshold_pred = part.groupby("month").predicted_c.transform(lambda x: x.quantile(.90))
        category = (part.actual_c.ge(threshold_truth).astype(int) * 2 + part.predicted_c.ge(threshold_pred).astype(int))
        plt.figure(figsize=(6, 5))
        points = plt.scatter(part.centroid_x_m, part.centroid_y_m, c=category, s=8, cmap="viridis", vmin=0, vmax=3)
        plt.colorbar(points, ticks=[0, 1, 2, 3], label="0 neither, 1 estimated, 2 observed, 3 both")
        plt.axis("equal"); plt.title(f"Top-10% hotspot agreement — {method}")
        plt.tight_layout(); plt.savefig(FIG / f"{method.lower()}_hotspot_agreement.png", dpi=160); plt.close()


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(DATA)
    data = data[data.target_available].copy()
    contract = load_json(OUT / "model_a1_feature_contract.json")
    if contract["status"] != "FROZEN_BEFORE_RESEARCH_METRICS":
        raise RuntimeError("Model A1 contract is not frozen")
    a1_summary, a1_predictions, a1_bundle, a1_rows = fit_a1(data, contract["feature_sets"])
    a2_summary, a2_predictions, a2_rows, sensitivity, uncertainty = fit_a2(data, a1_bundle, a1_summary["winner"])
    metrics_table = pd.DataFrame(a1_rows + a2_rows)
    folds = spatial_temporal_folds(data, a1_bundle, a1_summary["winner"])
    if len(folds):
        metrics_table = pd.concat([metrics_table, folds], ignore_index=True, sort=False)
    metrics_table.to_csv(OUT / "model_a_research_metrics.csv", index=False)
    predictions = pd.concat([a1_predictions, a2_predictions], ignore_index=True)
    metadata = data[["cell_id", "year", "month", "former_region", "spatial_block_id", "spatial_fold", "centroid_x_m", "centroid_y_m"]]
    predictions = predictions.merge(metadata, left_on="row_index", right_index=True, how="left", validate="many_to_one")
    predictions["research_status"] = "RESEARCH_ONLY_NOT_OPERATIONAL"
    predictions.to_parquet(OUT / "model_a_research_predictions.parquet", index=False)
    sensitivity.to_csv(OUT / "missingness_sensitivity_metrics.csv", index=False)
    dump(OUT / "uncertainty_calibration.json", uncertainty)

    a1_model = a1_bundle[0]
    if isinstance(a1_model, CatBoostRegressor):
        a1_model.save_model(MODEL_DIR / "model_a1_research_catboost.cbm")
        joblib.dump({"features": a1_bundle[1], "medians": a1_bundle[2], "status": "RESEARCH_ONLY"}, MODEL_DIR / "model_a1_preprocessing.joblib")
    else:
        joblib.dump({"pipeline": a1_model, "features": a1_bundle[1], "status": "RESEARCH_ONLY"}, MODEL_DIR / "model_a1_research_pipeline.joblib")
    dump(MODEL_DIR / "research_checkpoint_status.json", {"operational": False, "a1_winner": a1_summary, "a2_winner": a2_summary, "blind_2026_used": False})
    figures(data, predictions, a1_summary["winner"], a2_summary["winner"])
    dump(OUT / "model_a_research_summary.json", {
        "status": "RESEARCH_COMPLETED_NOT_OPERATIONAL",
        "rows": len(data), "a1": a1_summary, "a2": a2_summary,
        "uncertainty": uncertainty, "spatial_temporal_folds": len(folds),
        "regression_kriging": "NOT_EXECUTED: pykrige/libpysal unavailable and no justified variogram contract",
        "blind_2026": "UNTOUCHED", "operational_checkpoint_replaced": False,
    })
    print(json.dumps({"status": "RESEARCH_COMPLETED_NOT_OPERATIONAL", "a1": a1_summary, "a2": a2_summary, "uncertainty": uncertainty, "metric_rows": len(metrics_table), "prediction_rows": len(predictions)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
