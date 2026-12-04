"""Create a 400-cell stratified independent land-cover review queue."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OBS = ROOT / "data/processed/grid_month_observations.parquet"
GRID = ROOT / "data/spatial/hcm_2025_grid_500m.parquet"
OUTPUT = ROOT / "data/validation/landcover_validation.parquet"
CSV_OUTPUT = ROOT / "data/validation/landcover_review_queue.csv"
REPORT = ROOT / "reports/landcover_review_summary.json"
TARGET = 400
DW = {
    "dw_water_prob": "WATER", "dw_trees_prob": "TREES", "dw_grass_prob": "GRASS",
    "dw_flooded_vegetation_prob": "FLOODED_VEGETATION", "dw_crops_prob": "CROPS",
    "dw_shrub_and_scrub_prob": "SHRUB_SCRUB", "dw_built_prob": "BUILT",
    "dw_bare_prob": "BARE", "dw_snow_and_ice_prob": "SNOW_ICE",
}


def stable_rank(value: str) -> str:
    return hashlib.sha256(f"phase13-landcover-review|{value}".encode()).hexdigest()


def choose_stratified(candidates: pd.DataFrame, target: int) -> pd.DataFrame:
    candidates = candidates.copy()
    candidates["rank"] = candidates.cell_id.astype(str).map(stable_rank)
    candidates.sort_values("rank", inplace=True)
    groups = [group for _, group in candidates.groupby(["stratification_class", "former_region"], dropna=False)]
    selected_indexes: list[int] = []
    cursor = 0
    while len(selected_indexes) < target and groups:
        remaining = []
        for group in groups:
            if cursor < len(group) and len(selected_indexes) < target:
                selected_indexes.append(group.index[cursor])
            if cursor + 1 < len(group):
                remaining.append(group)
        groups = remaining
        cursor += 1
    return candidates.loc[selected_indexes].drop(columns="rank")


def main() -> int:
    obs = pd.read_parquet(OBS)
    available = [column for column in DW if column in obs.columns]
    means = obs.groupby("cell_id", as_index=False)[available].mean(numeric_only=True)
    means["stratification_source"] = "Dynamic World monthly probability mean; sampling only, not reference truth"
    valid_probability = means[available].notna().any(axis=1)
    means["stratification_class"] = "NO_VALID_DW_STRATUM"
    means.loc[valid_probability, "stratification_class"] = means.loc[valid_probability, available].idxmax(axis=1).map(DW)
    means["stratification_confidence"] = means[available].max(axis=1)
    grid = gpd.read_parquet(GRID)
    grid["cell_id"] = grid.cell_id.astype(str)
    centroids = gpd.GeoSeries(grid.geometry.centroid, crs=grid.crs).to_crs(4326)
    grid["sample_longitude"] = centroids.x
    grid["sample_latitude"] = centroids.y
    candidates = means.merge(
        grid[["cell_id", "former_region", "spatial_block_id", "sample_longitude", "sample_latitude"]],
        on="cell_id", how="inner", validate="one_to_one",
    )
    review = choose_stratified(candidates, TARGET).copy()
    if len(review) != TARGET or review.cell_id.duplicated().any():
        raise ValueError("Unable to create exactly 400 unique review cells")
    old = pd.read_parquet(OUTPUT) if OUTPUT.exists() else pd.DataFrame()
    preserved = {}
    if not old.empty and "cell_id" in old:
        fields = [column for column in ["verification_label", "review_confidence", "reviewer_id", "reviewed_at", "review_notes", "reference_image_date", "reference_image_source"] if column in old]
        preserved = old.drop_duplicates("cell_id").set_index(old.cell_id.astype(str))[fields].to_dict("index")
    review["reference_image_date"] = pd.NA
    review["reference_image_source"] = pd.NA
    review["verification_label"] = pd.NA
    review["review_confidence"] = pd.NA
    review["reviewer_id"] = pd.NA
    review["reviewed_at"] = pd.NaT
    review["review_notes"] = pd.NA
    for index, row in review.iterrows():
        for field, value in preserved.get(str(row.cell_id), {}).items():
            review.at[index, field] = value
    review["review_status"] = review.verification_label.notna().map({True: "REVIEWED", False: "PENDING_INDEPENDENT_REVIEW"})
    review["is_independent_ground_truth"] = review.verification_label.notna() & review.reviewer_id.notna() & review.reference_image_date.notna()
    review["validation_status"] = review.is_independent_ground_truth.map({True: "INDEPENDENT_LABEL_AVAILABLE", False: "VALIDATION_DATA_PENDING"})
    stratum_counts = review.stratification_class.value_counts()
    review["sampling_weight"] = review.stratification_class.map(lambda value: len(review) / (len(stratum_counts) * stratum_counts[value]))
    review["google_satellite_url"] = review.apply(lambda row: f"https://www.google.com/maps?q={row.sample_latitude},{row.sample_longitude}&z=18&t=k", axis=1)
    review["bing_aerial_url"] = review.apply(lambda row: f"https://www.bing.com/maps?cp={row.sample_latitude}~{row.sample_longitude}&lvl=18&style=h", axis=1)
    review.sort_values(["stratification_class", "former_region", "cell_id"], inplace=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    review.to_parquet(OUTPUT, index=False)
    review.to_csv(CSV_OUTPUT, index=False, encoding="utf-8-sig")
    independent = int(review.is_independent_ground_truth.sum())
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "REVIEW_QUEUE_READY" if independent == 0 else "INDEPENDENT_REVIEW_IN_PROGRESS",
        "rows": len(review), "target_rows": TARGET,
        "sampling": "deterministic round-robin by Dynamic World dominant class and former region",
        "strata_counts": review.stratification_class.value_counts().to_dict(),
        "independently_reviewed": independent, "metrics_allowed": independent >= 300,
        "guard": "Dynamic World class is sampling metadata only and is never copied into verification_label",
        "review_app_command": ".\\.venv\\Scripts\\streamlit.exe run scripts\\landcover_review_app.py",
    }
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
