"""Run sample QC with a compact deterministic cell-to-tile lookup."""
from pathlib import Path

import geopandas as gpd
import pandas as pd

from scripts import qc_remote_sample_exports as qc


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
    return qc.main()


if __name__ == "__main__":
    raise SystemExit(main())
