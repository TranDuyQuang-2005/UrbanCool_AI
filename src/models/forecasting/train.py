"""Pilot t+1 forecasting pipeline with temporal baselines and uncertainty."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features.forecasting import FORECAST_FEATURES, assert_no_future_leakage


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
        "bias": float(np.mean(predicted - actual)),
    }


def train_forecast(dataset: pd.DataFrame, output_dir: Path, seed: int = 42) -> dict:
    assert_no_future_leakage(dataset)
    train = dataset[dataset["year"].isin([2022, 2023])]
    valid = dataset[dataset["year"].eq(2024)]
    test = dataset[dataset["year"].eq(2025)]
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("Temporal train/validation/test split is empty")

    model = RandomForestRegressor(
        n_estimators=400, min_samples_leaf=4, max_features=0.8,
        random_state=seed, n_jobs=-1,
    ).fit(train[FORECAST_FEATURES], train["lst_next_month_c"])
    valid_prediction = model.predict(valid[FORECAST_FEATURES])
    calibration_radius = float(np.quantile(np.abs(valid["lst_next_month_c"] - valid_prediction), 0.9))

    train_valid = pd.concat([train, valid], ignore_index=True)
    final_model = RandomForestRegressor(
        n_estimators=400, min_samples_leaf=4, max_features=0.8,
        random_state=seed, n_jobs=-1,
    ).fit(train_valid[FORECAST_FEATURES], train_valid["lst_next_month_c"])
    prediction = final_model.predict(test[FORECAST_FEATURES])
    persistence = test["lst_lag1_c"].to_numpy()

    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_table = test[["cell_id", "year", "issue_month", "target_month", "lst_next_month_c"]].copy()
    prediction_table["forecast_lst_c"] = prediction
    prediction_table["forecast_lower_c"] = prediction - calibration_radius
    prediction_table["forecast_upper_c"] = prediction + calibration_radius
    prediction_table["persistence_lst_c"] = persistence
    prediction_table.to_csv(output_dir / "forecast_test_predictions.csv", index=False)
    joblib.dump(final_model, output_dir / "forecast_model.joblib")

    coverage = np.mean(
        (prediction_table["lst_next_month_c"] >= prediction_table["forecast_lower_c"])
        & (prediction_table["lst_next_month_c"] <= prediction_table["forecast_upper_c"])
    )
    manifest = {
        "status": "FORECASTING_IMPLEMENTED / NOT_YET_VALIDATED",
        "scope": "Jan-Apr 5-km pilot only; exact adjacent-month pairs",
        "random_seed": seed,
        "features": FORECAST_FEATURES,
        "target": "lst_next_month_c",
        "train_n": len(train),
        "validation_n": len(valid),
        "test_n": len(test),
        "validation": _metrics(valid["lst_next_month_c"].to_numpy(), valid_prediction),
        "test": _metrics(test["lst_next_month_c"].to_numpy(), prediction),
        "persistence_baseline_test": _metrics(test["lst_next_month_c"].to_numpy(), persistence),
        "interval": {"method": "validation absolute-residual split conformal", "nominal_coverage": 0.9,
                     "radius_c": calibration_radius, "test_coverage": float(coverage)},
        "limitation": "Bundled data omit May-Dec, so this is not a validated continuous monthly forecasting system."
    }
    (output_dir / "forecast_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest

