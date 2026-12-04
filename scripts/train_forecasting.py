"""Build and train the leakage-safe pilot t+1 pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.features.forecasting import build_t_plus_one_dataset
from src.models.forecasting.train import train_forecast


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/UrbanCool_2022_2025_Integrated_Audited.csv"))
    parser.add_argument("--dataset-output", type=Path, default=Path("data/modeling/forecasting/pilot_t_plus_1.csv"))
    parser.add_argument("--result-dir", type=Path, default=Path("results/forecasting"))
    args = parser.parse_args()
    dataset = build_t_plus_one_dataset(pd.read_csv(args.input))
    args.dataset_output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.dataset_output, index=False)
    manifest = train_forecast(dataset, args.result_dir)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

