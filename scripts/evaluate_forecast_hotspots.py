"""Create leakage-safe forecast hotspot probabilities and metrics."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)

from src.models.forecasting.hotspot import add_hotspot_probabilities


def main() -> int:
    dataset = pd.read_csv("data/modeling/forecasting/pilot_t_plus_1.csv")
    history = dataset[dataset["year"].le(2024)]
    test = dataset[dataset["year"].eq(2025)]
    model = joblib.load("results/forecasting/forecast_model.joblib")
    output = add_hotspot_probabilities(model, history, test)
    probability = output["forecast_hotspot_probability"]
    observed = output["observed_hotspot"]
    predicted = output["forecast_hotspot"]
    metrics = {
        "definition": "target-month Q75 learned from 2022-2024 only",
        "test_n": len(output),
        "f1": float(f1_score(observed, predicted, zero_division=0)),
        "precision": float(precision_score(observed, predicted, zero_division=0)),
        "recall": float(recall_score(observed, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(observed, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(observed, predicted)),
        "brier_score": float(brier_score_loss(observed, probability)),
    }
    result_dir = Path("results/forecasting")
    output.to_csv(result_dir / "forecast_hotspot_predictions.csv", index=False)
    (result_dir / "forecast_hotspot_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

