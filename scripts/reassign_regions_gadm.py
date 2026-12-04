"""Replace the 2008 auxiliary overlay with GADM 4.1 (2022) research lineage."""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
SPATIAL = ROOT / "data/spatial"


def main() -> int:
    grid = gpd.read_parquet(SPATIAL / "hcm_2025_grid_500m.parquet")
    old = gpd.read_file(ROOT / "data/raw/boundary/gadm41/gadm41_VNM_1.json").to_crs(grid.crs)
    mapping = {"VNM.25_1": "HCM_old", "VNM.9_1": "Binh_Duong_old", "VNM.7_1": "Ba_Ria_Vung_Tau_old"}
    old = old[old.GID_1.isin(mapping)].copy()
    old["candidate_region"] = old.GID_1.map(mapping)
    old = old[["candidate_region", "geometry"]]
    centroids = grid[["cell_id", "geometry"]].copy()
    centroids.geometry = centroids.geometry.centroid
    within = gpd.sjoin(centroids, old, how="left", predicate="within").drop_duplicates("cell_id").set_index("cell_id")
    grid["former_region_candidate"] = grid.cell_id.map(within.candidate_region)
    grid["region_assignment_method"] = "gadm41_2022_within"
    grid["region_assignment_distance_m"] = 0.0
    grid["region_assignment_confidence"] = "MEDIUM_RESEARCH_SOURCE"
    missing = grid.former_region_candidate.isna()
    nearest = gpd.sjoin_nearest(
        centroids[centroids.cell_id.isin(grid.loc[missing, "cell_id"])], old,
        how="left", distance_col="distance_m",
    ).drop_duplicates("cell_id").set_index("cell_id")
    grid.loc[missing, "former_region_candidate"] = grid.loc[missing, "cell_id"].map(nearest.candidate_region)
    grid.loc[missing, "region_assignment_distance_m"] = grid.loc[missing, "cell_id"].map(nearest.distance_m)
    grid.loc[missing, "region_assignment_method"] = "nearest_gadm41_2022"
    grid.loc[missing, "region_assignment_confidence"] = "UNVERIFIED"
    grid["former_region"] = grid.former_region_candidate
    grid.loc[grid.region_assignment_confidence.eq("UNVERIFIED"), "former_region"] = "UNVERIFIED"
    if grid.former_region_candidate.isna().any():
        raise RuntimeError("Candidate region assignment incomplete")

    centroids_wgs = centroids.to_crs(4326).set_index("cell_id").geometry
    audit = grid[grid.region_assignment_confidence.eq("UNVERIFIED")][[
        "cell_id", "former_region", "former_region_candidate", "region_assignment_method",
        "region_assignment_distance_m", "is_boundary_cell", "geometry",
    ]].copy()
    audit["centroid_lon"] = audit.cell_id.map(centroids_wgs.x)
    audit["centroid_lat"] = audit.cell_id.map(centroids_wgs.y)
    audit["location_class"] = "source_mismatch_or_offshore"
    audit.loc[audit.centroid_lat.lt(9.5), "location_class"] = "con_dao_or_southern_islands"
    audit.loc[audit.is_boundary_cell & audit.centroid_lat.ge(9.5), "location_class"] = "mainland_boundary_or_coastal"
    audit.drop(columns="geometry").to_csv(SPATIAL / "region_assignment_unverified.csv", index=False, encoding="utf-8-sig")

    grid.to_file(SPATIAL / "hcm_2025_grid_500m.gpkg", layer="grid_500m", driver="GPKG")
    grid.to_file(SPATIAL / "hcm_2025_grid_500m.geojson", driver="GeoJSON")
    grid.to_parquet(SPATIAL / "hcm_2025_grid_500m.parquet", index=False)
    distances = audit.region_assignment_distance_m
    summary = {
        "status": "COMPLETED_WITH_UNVERIFIED_AUXILIARY_LABELS",
        "lineage_source": {
            "dataset": "GADM 4.1 ADM1 Viet Nam",
            "release": "4.1 (2022)",
            "purpose": "academic/non-commercial research lineage only",
            "url": "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_VNM_1.json.zip",
            "sha256": "1b82c4005ed5b4a0fead3c39c09720aa4664a394ed3b4c3e8056bca27a2fd989",
        },
        "within_count": int((~missing).sum()),
        "unverified_nearest_count": int(missing.sum()),
        "unverified_fraction": float(missing.mean()),
        "candidate_counts": grid.former_region_candidate.value_counts().to_dict(),
        "published_region_counts": grid.former_region.value_counts().to_dict(),
        "distance_m_quantiles": {str(q): float(distances.quantile(q)) for q in [0, .25, .5, .75, .9, .95, .99, 1]},
        "location_class_counts": audit.location_class.value_counts().to_dict(),
        "usage_guard": "UNVERIFIED cells must not be used for former-region model conclusions",
    }
    (SPATIAL / "region_assignment_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "reports/region_assignment_audit.md").write_text(
        "# Former-region assignment audit\n\n"
        f"- Source: GADM 4.1 (2022), research lineage only.\n"
        f"- Within-polygon assignments: {summary['within_count']:,}.\n"
        f"- Nearest candidates published as UNVERIFIED: {summary['unverified_nearest_count']:,} ({summary['unverified_fraction']:.2%}).\n"
        f"- Distance quantiles (m): `{json.dumps(summary['distance_m_quantiles'])}`.\n"
        f"- Location classes: `{json.dumps(summary['location_class_counts'])}`.\n\n"
        "Nearest candidates are retained for audit only. `former_region` is set to `UNVERIFIED`, so these cells cannot silently enter former-region evaluation.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

