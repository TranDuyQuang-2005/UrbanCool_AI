"""Check projected-grid adapter on 12 full-footprint Stage 05 cells."""
from __future__ import annotations

import json

import ee
import pandas as pd

from scripts.ee_fixed_grid import projected_ee_grid
from src.data.ee_batch_features import build_monthly_features


def main() -> int:
    ee.Initialize(project="urbancool-ai-huit-2026")
    pilot = pd.read_csv("data/UrbanCool_2022_2025_Integrated_Audited.csv")
    prior = pilot[(pilot.year == 2024) & (pilot.month == 1) & (pilot.area_m2 >= 250900)].head(12)
    current = pd.DataFrame([x["properties"] for x in build_monthly_features(
        projected_ee_grid(cell_ids=set(prior.cell_id.astype(str))), 2024, 1
    ).getInfo()["features"]])
    old = prior[["cell_id", "year", "month", "lst_c", "tree_prob", "built_prob", "population"]].rename(
        columns={"lst_c": "old_lst", "tree_prob": "old_tree", "built_prob": "old_built", "population": "old_pop"}
    )
    shared = current.merge(old, on=["cell_id", "year", "month"])
    pairs = {"lst_c": "old_lst", "dw_trees_prob": "old_tree", "dw_built_prob": "old_built", "population": "old_pop"}
    differences = {new: float((shared[new] - shared[old_name]).abs().max()) for new, old_name in pairs.items()}
    passed = len(shared) == 12 and differences["population"] < 1e-8 and max(
        differences[k] for k in ["lst_c", "dw_trees_prob", "dw_built_prob"]
    ) < 0.01
    result = {"status": "PASSED" if passed else "FAILED", "matched_rows": len(shared),
              "maximum_absolute_differences": differences}
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
