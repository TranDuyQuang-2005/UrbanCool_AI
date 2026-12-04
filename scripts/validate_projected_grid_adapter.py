"""Validate exact projected geometry against the previously verified 12-cell pilot."""
from __future__ import annotations

import json

import ee
import pandas as pd

from scripts.ee_fixed_grid import projected_ee_grid
from src.data.ee_batch_features import build_monthly_features


def main() -> int:
    ee.Initialize(project="urbancool-ai-huit-2026")
    prior = pd.read_csv("data/outputs/sample_batch/ee_sample_2024_01.csv").sort_values("cell_id").head(12)
    ids = set(prior.cell_id.astype(str))
    features = build_monthly_features(projected_ee_grid(cell_ids=ids), 2024, 1).getInfo()["features"]
    current = pd.DataFrame([x["properties"] for x in features])
    shared = current.merge(prior, on=["cell_id", "year", "month"], suffixes=("_new", "_prior"))
    mapping = {
        "lst_c": "lst_c", "dw_trees_prob": "tree_prob",
        "dw_built_prob": "built_prob", "population": "population",
    }
    differences = {}
    for new, old in mapping.items():
        delta = (pd.to_numeric(shared[f"{new}_new"]) - pd.to_numeric(shared[f"{old}_prior"])).abs()
        differences[new] = float(delta.max())
    result = {
        "status": "PASSED" if len(shared) == 12 and max(differences.values()) < 1e-8 else "FAILED",
        "matched_rows": len(shared), "maximum_absolute_differences": differences,
    }
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
