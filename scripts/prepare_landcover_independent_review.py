"""Prepare review-ready records without manufacturing independent labels."""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data/validation/landcover_validation.parquet"
CLASSES = {
    10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland",
    50: "Built-up", 60: "Bare/sparse vegetation", 70: "Snow and ice",
    80: "Permanent water bodies", 90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen",
}


def main() -> int:
    candidates = pd.read_parquet(PATH)
    grid = gpd.read_parquet(ROOT / "data/spatial/hcm_2025_grid_500m.parquet")
    points = grid[grid.cell_id.isin(candidates.cell_id)].copy().to_crs(4326)
    points["sample_longitude"] = points.geometry.centroid.x
    points["sample_latitude"] = points.geometry.centroid.y
    review = candidates.merge(points[["cell_id", "sample_longitude", "sample_latitude"]], on="cell_id", how="left")
    review["reference_image_date"] = "2021-01-01/2021-12-31"
    review["reference_cover_type"] = review.worldcover_2021_mode.map(CLASSES)
    review["reference_image_source"] = "ESA WorldCover 2021 v200; stratification only"
    review["verification_label"] = pd.NA
    review["review_status"] = "PENDING_INDEPENDENT_REVIEW"
    review["review_confidence"] = pd.NA
    review["reviewer_id"] = pd.NA
    review["reviewed_at"] = pd.NaT
    review["review_notes"] = pd.NA
    review["is_independent_ground_truth"] = False
    review["validation_status"] = "VALIDATION_DATA_PENDING"
    review.to_parquet(PATH, index=False)
    schema = {"status": "VALIDATION_DATA_PENDING", "rows": int(len(review)),
              "independently_reviewed": int(review.verification_label.notna().sum()),
              "metrics_allowed": False, "columns": review.columns.tolist()}
    (ROOT / "reports/landcover_review_summary.json").write_text(
        json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(schema, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
