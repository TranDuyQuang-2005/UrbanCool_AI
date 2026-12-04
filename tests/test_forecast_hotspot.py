from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.features.forecasting import FORECAST_FEATURES
from src.models.forecasting.hotspot import add_hotspot_probabilities


def test_hotspot_threshold_uses_history_and_probability_is_bounded():
    history = pd.DataFrame({
        "target_month": [2, 2, 2, 2],
        "lst_next_month_c": [30.0, 31.0, 32.0, 40.0],
    })
    test = pd.DataFrame({
        "cell_id": ["a", "b"], "year": [2025, 2025],
        "issue_month": [1, 1], "target_month": [2, 2],
        "lst_next_month_c": [33.0, 39.0],
        **{name: [0.1, 0.9] for name in FORECAST_FEATURES},
    })
    train_x = np.array([[0.0] * len(FORECAST_FEATURES), [1.0] * len(FORECAST_FEATURES)])
    model = RandomForestRegressor(n_estimators=5, random_state=42).fit(train_x, [30.0, 40.0])
    output = add_hotspot_probabilities(model, history, test)
    assert output["historical_q75_c"].eq(34.0).all()
    assert output["forecast_hotspot_probability"].between(0, 1).all()
