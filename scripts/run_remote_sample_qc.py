"""Materialize the deterministic tile key, then run remote sample QC."""
from pathlib import Path

import geopandas as gpd

from scripts import qc_remote_sample_exports as qc


def main() -> int:
    grid = gpd.read_parquet(qc.GRID)
    grid["export_tile_id"] = (
        "T" + (grid.grid_col // 40).astype(str) + "_" + (grid.grid_row // 40).astype(str)
    )
    lookup = qc.ROOT / "data/outputs/remote_sample_qc/grid_tile_lookup.parquet"
    lookup.parent.mkdir(parents=True, exist_ok=True)
    grid[["cell_id", "export_tile_id", "geometry"]].to_parquet(lookup, index=False)
    qc.GRID = Path(lookup)
    return qc.main()


if __name__ == "__main__":
    raise SystemExit(main())
