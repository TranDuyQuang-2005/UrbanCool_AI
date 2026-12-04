"""Retrospective, explicitly non-strict-as-of Model B benchmarks."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_scaleup"
DATA = OUT / "model_a_monthly_research_dataset.parquet"
MODEL_DIR = OUT / "model_b_research"
SEED = 20261126


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def metrics(y, pred, months) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    residual = pred - y
    month_mae = []
    for month in sorted(set(int(x) for x in months)):
        mask = np.asarray(months) == month
        month_mae.append(mean_absolute_error(y[mask], pred[mask]))
    return {
        "n": len(y), "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(mean_squared_error(y, pred) ** .5),
        "r2": float(r2_score(y, pred)) if len(y) > 1 else None,
        "bias": float(residual.mean()), "median_absolute_error": float(median_absolute_error(y, pred)),
        "month_macro_mae": float(np.mean(month_mae)),
    }


def pairs(data: pd.DataFrame, lag: int) -> pd.DataFrame:
    target = data[["cell_id", "year", "month", "target_lst_c", "target_available", "month_sin", "month_cos", "former_region", "spatial_block_id"]].copy()
    target = target[target.target_available & target.month.gt(lag)].rename(columns={"target_lst_c": "target_t_plus_1_c", "month": "target_month"})
    lagged = data[["cell_id", "year", "month", "target_lst_c", "target_available", "climate_temp_c", "climate_precip_mm", "era5land_temp_c", "era5land_precip_mm"]].copy()
    lagged["target_month"] = lagged.month + lag
    lagged = lagged[lagged.target_available].rename(columns={
        "month": "lag_observation_month", "target_lst_c": "lagged_lst_c",
        "climate_temp_c": "lagged_climate_temp_c", "climate_precip_mm": "lagged_climate_precip_mm",
        "era5land_temp_c": "lagged_era5land_temp_c", "era5land_precip_mm": "lagged_era5land_precip_mm",
    })
    joined = target.merge(lagged.drop(columns=["target_available"]), on=["cell_id", "year", "target_month"], how="inner", validate="one_to_one")
    joined["assumed_observation_lag_months"] = lag
    joined["issue_month"] = joined.target_month - 1
    joined["role"] = np.select(
        [joined.target_month <= 6, joined.target_month <= 9],
        ["TRAIN", "VALIDATION"], default="EVALUATION",
    )
    if not (joined.lag_observation_month == joined.target_month - lag).all():
        raise RuntimeError("Lag construction failed")
    return joined


def pipeline(alpha=10.0):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()), ("model", Ridge(alpha=alpha)),
    ])


def main() -> None:
    contract = load_json(OUT / "model_b_retrospective_contract.json")
    assumptions = load_json(OUT / "model_b_assumed_availability_scenarios.json")
    if contract["status"] != "RETROSPECTIVE_RESEARCH_NOT_STRICT_ASOF_VERIFIED" or assumptions["strict_asof_pairs_promoted"] != 0:
        raise RuntimeError("Model B retrospective/availability lock failed")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(DATA)
    metric_rows, prediction_rows, summaries = [], [], {}
    for lag in [1, 2]:
        frame = pairs(data, lag)
        train, valid, evaluation = (frame[frame.role == x] for x in ["TRAIN", "VALIDATION", "EVALUATION"])
        if min(len(train), len(valid), len(evaluation)) == 0:
            raise RuntimeError(f"Insufficient chronological support for lag {lag}")
        features = [
            "month_sin", "month_cos", "lagged_lst_c", "lagged_climate_temp_c",
            "lagged_climate_precip_mm", "lagged_era5land_temp_c", "lagged_era5land_precip_mm",
        ]
        candidates = {}
        train_mean = float(train.target_t_plus_1_c.mean())
        dry = train.target_month.isin([12, 1, 2, 3, 4])
        seasonal = train.assign(season=np.where(dry, "DRY", "WET")).groupby("season").target_t_plus_1_c.mean()
        for split_name, split in [("VALIDATION", valid), ("EVALUATION", evaluation)]:
            methods = {
                "CALENDAR_MEAN": np.full(len(split), train_mean),
                "SEASONAL_CLIMATOLOGY": pd.Series(np.where(split.target_month.isin([12, 1, 2, 3, 4]), "DRY", "WET")).map(seasonal).fillna(train_mean).to_numpy(),
                "PERSISTENCE": split.lagged_lst_c.to_numpy(),
            }
            for method, pred in methods.items():
                result = metrics(split.target_t_plus_1_c, pred, split.target_month)
                result.update(scenario=f"ASSUMED_LAG_{lag}_MONTHS", method=method, split=split_name, strict_asof_verified=False)
                metric_rows.append(result)
                prediction_rows.append(pd.DataFrame({"cell_id": split.cell_id, "target_month": split.target_month, "scenario": f"ASSUMED_LAG_{lag}_MONTHS", "method": method, "split": split_name, "actual_c": split.target_t_plus_1_c, "predicted_c": pred, "strict_asof_verified": False}))

        ridge = pipeline(10.0)
        ridge.fit(train[features], train.target_t_plus_1_c)
        candidates["RIDGE"] = (ridge, features)
        medians = train[features].median().fillna(0)
        cat = CatBoostRegressor(iterations=300, depth=6, learning_rate=.04, loss_function="MAE", random_seed=SEED + lag, verbose=False, thread_count=-1, allow_writing_files=False)
        cat.fit(train[features].fillna(medians), train.target_t_plus_1_c, eval_set=(valid[features].fillna(medians), valid.target_t_plus_1_c), early_stopping_rounds=40, verbose=False)
        candidates["CATBOOST"] = (cat, features, medians)
        for method, bundle in candidates.items():
            for split_name, split in [("VALIDATION", valid), ("EVALUATION", evaluation)]:
                pred = bundle[0].predict(split[features].fillna(bundle[2]) if len(bundle) == 3 else split[features])
                result = metrics(split.target_t_plus_1_c, pred, split.target_month)
                result.update(scenario=f"ASSUMED_LAG_{lag}_MONTHS", method=method, split=split_name, strict_asof_verified=False)
                metric_rows.append(result)
                prediction_rows.append(pd.DataFrame({"cell_id": split.cell_id, "target_month": split.target_month, "scenario": f"ASSUMED_LAG_{lag}_MONTHS", "method": method, "split": split_name, "actual_c": split.target_t_plus_1_c, "predicted_c": pred, "strict_asof_verified": False}))
        table = pd.DataFrame(metric_rows)
        selection = table[(table.scenario == f"ASSUMED_LAG_{lag}_MONTHS") & (table.split == "VALIDATION")].sort_values("mae").iloc[0]
        winner = str(selection.method)
        summaries[f"lag_{lag}"] = {"pairs": len(frame), "train": len(train), "validation": len(valid), "evaluation": len(evaluation), "winner": winner, "validation_mae": float(selection.mae)}
        if winner in candidates:
            bundle = candidates[winner]
            if winner == "CATBOOST":
                bundle[0].save_model(MODEL_DIR / f"model_b_lag{lag}_research_catboost.cbm")
                joblib.dump({"features": features, "medians": bundle[2], "status": "RETROSPECTIVE_RESEARCH_NOT_STRICT_ASOF_VERIFIED"}, MODEL_DIR / f"model_b_lag{lag}_preprocessing.joblib")
            else:
                joblib.dump({"pipeline": bundle[0], "features": features, "status": "RETROSPECTIVE_RESEARCH_NOT_STRICT_ASOF_VERIFIED"}, MODEL_DIR / f"model_b_lag{lag}_research_pipeline.joblib")

    pd.DataFrame(metric_rows).to_csv(OUT / "model_b_retrospective_metrics.csv", index=False)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    predictions["research_label"] = "RETROSPECTIVE_RESEARCH_NOT_STRICT_ASOF_VERIFIED"
    predictions.to_parquet(OUT / "model_b_retrospective_predictions.parquet", index=False)
    quality = {
        "status": "PASS_WITH_LIMITATIONS_FOR_2025_QA5_RETROSPECTIVE_RESEARCH",
        "target_contract": "qa_5 monthly target only; legacy target not mixed",
        "target_range_c": [float(data.target_lst_c.min()), float(data.target_lst_c.max())],
        "accepted_rows": int(data.target_available.sum()), "missing_rows": int((~data.target_available).sum()),
        "limitations": ["single year", "observed availability is selective", "publication times unverified", "previously inspected development evidence", "no interannual evaluation"],
    }
    dump(OUT / "model_b_historical_lst_quality_audit.json", quality)
    dump(OUT / "model_b_retrospective_summary.json", {
        "status": "RETROSPECTIVE_RESEARCH_NOT_STRICT_ASOF_VERIFIED",
        "scenarios": summaries, "prediction_rows": len(predictions),
        "verified_strict_asof_pairs": 0, "blind_2026": "UNTOUCHED",
        "operational_checkpoint_replaced": False,
    })
    print(json.dumps({"status": "RETROSPECTIVE_RESEARCH_NOT_STRICT_ASOF_VERIFIED", "scenarios": summaries, "prediction_rows": len(predictions)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
