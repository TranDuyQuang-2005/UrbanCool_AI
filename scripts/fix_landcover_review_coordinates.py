"""Replace review coordinates with centroids computed in the projected grid CRS."""
from pathlib import Path

import geopandas as gpd
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data/validation/landcover_validation.parquet"


def main() -> int:
    review = pd.read_parquet(PATH)
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    selected = grid[grid.cell_id.isin(review.cell_id)][["cell_id", "geometry"]].copy()
    centroids = gpd.GeoDataFrame(selected[["cell_id"]], geometry=selected.geometry.centroid, crs=grid.crs).to_crs(4326)
    coordinates = pd.DataFrame({"cell_id": centroids.cell_id,
                                "sample_longitude": centroids.geometry.x,
                                "sample_latitude": centroids.geometry.y})
    review = review.drop(columns=["sample_longitude", "sample_latitude"]).merge(coordinates, on="cell_id", how="left")
    review.to_parquet(PATH, index=False)
    print(f"updated projected centroids for {len(review)} review records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
