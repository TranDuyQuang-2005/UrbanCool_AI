"""Validate exact projected geometry against the verified 12-cell pilot."""
from __future__ import annotations

import json

import ee
import pandas as pd

from scripts.ee_fixed_grid import projected_ee_grid
from src.data.ee_batch_features import build_monthly_features


def main() -> int:
    ee.Initialize(project="urbancool-ai-huit-2026")
    prior = pd.read_csv("data/outputs/sample_batch/ee_sample_2024_01.csv").sort_values("cell_id").head(12)
    current = pd.DataFrame([
        x["properties"] for x in build_monthly_features(
            projected_ee_grid(cell_ids=set(prior.cell_id.astype(str))), 2024, 1
        ).getInfo()["features"]
    ])
    old_columns = ["cell_id", "year", "month", "lst_c", "tree_prob", "built_prob", "population"]
    old = prior[old_columns].rename(columns={x: f"prior_{x}" for x in old_columns[3:]})
    shared = current.merge(old, on=["cell_id", "year", "month"])
    mapping = {
        "lst_c": "prior_lst_c", "dw_trees_prob": "prior_tree_prob",
        "dw_built_prob": "prior_built_prob", "population": "prior_population",
    }
    differences = {
        new: float((pd.to_numeric(shared[new]) - pd.to_numeric(shared[old_name])).abs().max())
        for new, old_name in mapping.items()
    }
    result = {
        "status": "PASSED" if len(shared) == 12 and max(differences.values()) < 1e-8 else "FAILED",
        "matched_rows": len(shared), "maximum_absolute_differences": differences,
    }
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
