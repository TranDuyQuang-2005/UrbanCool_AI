"""Execute remote sample QC with deterministic tile and pilot adapters."""
from pathlib import Path

import geopandas as gpd
import pandas as pd

from scripts import qc_remote_sample_exports as qc


def pilot_comparison(frame: pd.DataFrame) -> dict:
    pilot = pd.read_csv(qc.PILOT)
    ref = pilot[(pilot.year == int(frame.year.iloc[0])) & (pilot.month == int(frame.month.iloc[0]))]
    mapping = {
        "lst_c": "lst_c",
        "dw_trees_prob": "tree_prob",
        "dw_built_prob": "built_prob",
        "population": "population",
    }
    right_columns = ["cell_id", "year", "month", *mapping.values()]
    right = ref[right_columns].rename(columns={old: f"stage05_{old}" for old in mapping.values()})
    shared = frame.merge(right, on=["cell_id", "year", "month"])
    differences = {}
    for remote, old in mapping.items():
        left = pd.to_numeric(shared[remote], errors="coerce")
        prior = pd.to_numeric(shared[f"stage05_{old}"], errors="coerce")
        delta = (left - prior).abs()
        differences[remote] = {
            "paired_non_null": int((left.notna() & prior.notna()).sum()),
            "mean_absolute_difference": None if delta.dropna().empty else float(delta.mean()),
            "max_absolute_difference": None if delta.dropna().empty else float(delta.max()),
        }
    return {"matched_rows": len(shared), "absolute_differences": differences}


def main() -> int:
    grid = gpd.read_parquet(qc.GRID)
    grid["export_tile_id"] = (
        "T" + (grid.grid_col // 40).astype(str) + "_" + (grid.grid_row // 40).astype(str)
    )
    lookup = qc.ROOT / "data/outputs/remote_sample_qc/grid_tile_lookup.parquet"
    lookup.parent.mkdir(parents=True, exist_ok=True)
    grid[["cell_id", "export_tile_id"]].to_parquet(lookup, index=False)
    qc.GRID = Path(lookup)
    qc.gpd.read_parquet = pd.read_parquet
    qc._pilot_comparison = pilot_comparison
    return qc.main()


if __name__ == "__main__":
    raise SystemExit(main())
