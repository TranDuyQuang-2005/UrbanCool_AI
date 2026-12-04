"""Historical-threshold hotspot probabilities for regression forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.forecasting import FORECAST_FEATURES


def add_hotspot_probabilities(model, history: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Use only pre-test targets to define Q75 and tree-vote probabilities."""
    thresholds = history.groupby("target_month")["lst_next_month_c"].quantile(0.75)
    threshold = test["target_month"].map(thresholds).to_numpy()
    if np.isnan(threshold).any():
        raise ValueError("No historical Q75 is available for a target month")
    feature_matrix = test[FORECAST_FEATURES].to_numpy()
    tree_predictions = np.vstack(
        [tree.predict(feature_matrix) for tree in model.estimators_]
    )
    output = test[["cell_id", "year", "issue_month", "target_month", "lst_next_month_c"]].copy()
    output["historical_q75_c"] = threshold
    output["observed_hotspot"] = (output["lst_next_month_c"].to_numpy() >= threshold).astype(int)
    output["forecast_hotspot_probability"] = np.mean(tree_predictions >= threshold, axis=0)
    output["forecast_hotspot"] = (output["forecast_hotspot_probability"] >= 0.5).astype(int)
    return output
