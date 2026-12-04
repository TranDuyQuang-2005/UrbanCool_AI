"""Freeze local Model A1/A2 and retrospective Model B research contracts."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import geopandas as gpd
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_scaleup"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
OBSERVED = ROOT / "reports" / "phase18_continuation" / "observed_tranche_monthly.parquet"
GRID = ROOT / "data" / "spatial" / "hcm_2025_grid_500m.parquet"
EXPECTED = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"

A1_FEATURE_SETS = {
    "CALENDAR_STATIC": [
        "month_sin", "month_cos", "elevation_m_mean", "slope_deg_mean",
        "population_density_per_km2", "road_density_km_per_km2", "distance_to_major_road_m",
    ],
    "CLIMATE": [
        "month_sin", "month_cos", "climate_temp_c", "climate_precip_mm",
        "era5land_temp_c", "era5land_precip_mm",
    ],
    "OPTICAL_LANDCOVER": [
        "month_sin", "month_cos", "ndvi", "ndbi", "mndwi",
        "dw_water_prob", "dw_trees_prob", "dw_grass_prob", "dw_flooded_vegetation_prob",
        "dw_crops_prob", "dw_shrub_and_scrub_prob", "dw_built_prob", "dw_bare_prob",
    ],
    "PARSIMONIOUS_COMBINED": [
        "month_sin", "month_cos", "climate_temp_c", "climate_precip_mm",
        "ndvi", "ndbi", "mndwi", "dw_water_prob", "dw_trees_prob", "dw_crops_prob",
        "dw_built_prob", "dw_bare_prob", "population_density_per_km2",
        "road_density_km_per_km2", "distance_to_major_road_m", "elevation_m_mean", "slope_deg_mean",
    ],
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if sha256(MASTER) != EXPECTED:
        raise RuntimeError("Master checksum changed")
    observed = pd.read_parquet(OBSERVED)
    observed["cell_id"] = observed.cell_id.astype(str)
    master_columns = sorted(set(["cell_id", "year", "month", "former_region", "spatial_block_id"] + sum(A1_FEATURE_SETS.values(), [])))
    master = pd.read_parquet(MASTER, columns=master_columns)
    master["cell_id"] = master.cell_id.astype(str)
    joined = observed.merge(master, on=["cell_id", "year", "month"], how="left", validate="one_to_one", suffixes=("", "_master"), indicator="_research_master_join")
    if len(joined) != 24000 or not joined._research_master_join.eq("both").all():
        raise RuntimeError("Monthly research join failed")

    grid = gpd.read_parquet(GRID).to_crs(32648)
    grid["cell_id"] = grid.cell_id.astype(str)
    grid["centroid_x_m"] = grid.geometry.centroid.x
    grid["centroid_y_m"] = grid.geometry.centroid.y
    coords = grid[["cell_id", "centroid_x_m", "centroid_y_m"]]
    joined = joined.merge(coords, on="cell_id", validate="many_to_one")
    joined["target_lst_c"] = pd.to_numeric(joined.observed_lst_qa5_c, errors="coerce")
    joined["target_available"] = joined.target_lst_c.notna()
    joined["chronological_role"] = pd.cut(
        joined.month, bins=[0, 6, 9, 12], labels=["TRAIN_JAN_JUN", "VALIDATION_JUL_SEP", "EVALUATION_OCT_DEC"]
    ).astype(str)
    joined["spatial_fold"] = joined.spatial_block_id.astype(str).map(
        lambda value: int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16) % 5
    )
    keep = [
        "cell_id", "year", "month", "former_region", "spatial_block_id", "spatial_fold",
        "chronological_role", "centroid_x_m", "centroid_y_m", "target_lst_c", "target_available",
        "analysis_geometry_area_m2", "valid_pixel_area_m2", "valid_fraction_analysis_geometry",
        "scene_count_l2sp", "valid_observation_count_area_mean", "is_boundary_cell",
    ] + sorted(set(sum(A1_FEATURE_SETS.values(), [])))
    research = joined[keep].copy()
    research.to_parquet(OUT / "model_a_monthly_research_dataset.parquet", index=False)

    regions = sorted(joined.former_region.dropna().astype(str).unique().tolist())
    rows = []
    for month, region in product(range(1, 13), regions):
        part = joined[(joined.month == month) & joined.former_region.astype(str).eq(region)]
        rows.append({
            "period": f"2025-{month:02d}", "former_region": region,
            "expected_slots": len(part), "source_rows": len(part),
            "accepted_targets": int(part.target_available.sum()),
            "source_present_target_rejected_or_missing": int((~part.target_available & part.scene_count_l2sp.gt(0)).sum()),
            "no_source_footprint": int((~part.target_available & part.scene_count_l2sp.fillna(0).eq(0)).sum()),
            "target_present_predictor_missing_parsimonious": int((part.target_available & part[A1_FEATURE_SETS["PARSIMONIOUS_COMBINED"]].isna().any(axis=1)).sum()),
        })
    support = pd.DataFrame(rows)
    support.to_csv(OUT / "period_region_target_support_audit.csv", index=False)

    feature_coverage = {}
    for set_name, features in A1_FEATURE_SETS.items():
        feature_coverage[set_name] = {
            feature: float(joined[feature].notna().mean()) for feature in features
        }
    target = joined.target_lst_c
    historical = json.loads((ROOT / "reports" / "phase18_continuation" / "historical_scene_reuse_audit.json").read_text(encoding="utf-8"))
    reconciliation = {
        "status": "PASS_FOR_CONTROLLED_RESEARCH_NOT_OPERATIONAL_READINESS",
        "generated_at_utc": now(), "master_sha256": EXPECTED,
        "monthly_rows": len(joined), "unique_keys": not joined.duplicated(["cell_id", "year", "month"]).any(),
        "cells": int(joined.cell_id.nunique()), "periods": int(joined.month.nunique()),
        "accepted_targets": int(target.notna().sum()), "missing_targets": int(target.isna().sum()),
        "target_min_c": float(target.min()), "target_max_c": float(target.max()),
        "target_definition": "qa_5 spatial mean of pixel-level temporal median over boundary-clipped analysis geometry",
        "geometry_positive_all": bool(pd.to_numeric(joined.analysis_geometry_area_m2).gt(0).all()),
        "feature_coverage": feature_coverage,
        "sar_status": "NO_COMPATIBLE_MONTHLY_SAR_JOIN_FOR_24000_KEYS; excluded rather than fabricated",
        "coverage_gate_denominator_warning": "99.68% ERA5 completeness among valid scene targets is conditional and is not full-city target or predictor coverage.",
        "historical_scene_reuse": historical,
        "excluded_predictor_roles": ["target values", "target QA", "observation availability", "valid area", "scene counts", "operational IDs"],
    }
    dump(OUT / "model_a_dataset_reconciliation.json", reconciliation)

    dump(OUT / "model_a1_feature_contract.json", {
        "status": "FROZEN_BEFORE_RESEARCH_METRICS",
        "target": "target_lst_c", "feature_sets": A1_FEATURE_SETS,
        "categorical_context_not_used": ["cell_id", "spatial_block_id", "former_region"],
        "forbidden_predictors": ["target_lst_c", "target_available", "observed_lst_qa5_c", "valid_pixel_area_m2", "valid_fraction_analysis_geometry", "scene_count_l2sp", "valid_observation_count_area_mean"],
        "preprocessing": "median imputation and scaling fit on train fold only",
        "algorithms": ["mean baseline", "seasonal/calendar Ridge", "Ridge", "CatBoost"],
        "selection": "validation MAE on Jul-Sep; evaluation Oct-Dec inspected once after selection",
        "status_label": "RESEARCH_ONLY_NOT_OPERATIONAL",
        "ndbi_ndmi_policy": "NDBI retained; NDMI absent, so no redundant pair is included",
    })
    dump(OUT / "model_a2_neighborhood_contract.json", {
        "status": "FROZEN_BEFORE_RESEARCH_METRICS",
        "target": "target_lst_c", "coordinate_crs": "EPSG:32648",
        "features": ["nearest_observed_distance_m", "observed_neighbor_count", "idw_observed_lst_c", "local_observed_lst_std_c"],
        "distance_scales_m": [750, 1500, 3000, 6000], "idw_power": 2,
        "self_target_excluded": True,
        "fold_rule": "validation/evaluation target values never enter support; train features use leave-one-out train support",
        "same_period_support": "allowed only for cells explicitly left observed under each reconstruction scenario",
        "candidate_methods": ["IDW", "spatial/seasonal climatology", "A1 Ridge", "A1 Ridge plus IDW residual", "neighborhood Ridge", "neighborhood CatBoost"],
        "regression_kriging": "conditional on scientifically appropriate dependency availability; otherwise NOT_EXECUTED",
    })
    masking = {
        "status": "FROZEN_BEFORE_RESEARCH_METRICS", "random_seed": 20261126,
        "scenarios": {
            "RANDOM_20PCT": "deterministic 20% masks within each evaluation month",
            "CONTIGUOUS_SPATIAL_BLOCK": "hold out one deterministic fifth of spatial blocks",
            "LARGE_MISSING_REGION": "hold out each former region in turn",
            "LOW_COVERAGE_WET": "evaluate Jul-Sep observed targets with other held-out targets excluded from support",
            "NEAR_ZERO_NEIGHBOR_SUPPORT": "evaluate targets whose nearest retained support exceeds frozen distance stratum",
            "ENTIRE_PERIOD_FEATURE_ONLY": "hold out all targets in a month and evaluate A1 without same-period observed-temperature context",
        },
        "truth": "only actually observed valid qa_5 targets",
        "real_missing_targets": "never evaluation truth",
        "buffer_policy": "contiguous folds exclude held-out block targets from all neighbor and residual support",
    }
    dump(OUT / "spatial_temporal_masking_protocol.json", masking)
    dump(OUT / "frozen_reconstruction_evaluation_protocol.json", {
        "status": "FROZEN_BEFORE_RESEARCH_METRICS", "random_seed": 20261126,
        "chronological_roles": {"train": "Jan-Jun 2025", "validation": "Jul-Sep 2025", "evaluation": "Oct-Dec 2025"},
        "spatial_folds": 5, "spatial_fold_assignment": "SHA256(spatial_block_id) modulo 5",
        "metrics": ["MAE", "RMSE", "R2", "bias", "median absolute error", "month macro MAE", "distance-stratified MAE", "missingness-stratified MAE", "residual Moran's I", "hotspot top-10% F1", "interval coverage", "interval width"],
        "model_selection": "validation only", "evaluation_reuse_warning": "2025 is development evidence, not untouched project-blind evaluation",
        "blind_2026": "untouched", "operational_checkpoint": "never replaced",
    })

    dump(OUT / "model_b_retrospective_contract.json", {
        "status": "RETROSPECTIVE_RESEARCH_NOT_STRICT_ASOF_VERIFIED",
        "issue_cutoff": "23:59:59 UTC final day of month t", "target": "qa_5 observed LST in month t+1",
        "target_contract_separation": "qa_5 research target is not mixed with the legacy monthly target",
        "candidate_methods": ["calendar mean", "seasonal climatology", "persistence", "lagged Ridge", "lagged CatBoost"],
        "forbidden": ["target-month reanalysis", "future dynamic observations", "2026"],
        "roles_by_target_month": {"train": "Feb-Jun", "validation": "Jul-Sep", "evaluation": "Oct-Dec"},
        "operational_promotion": False,
    })
    dump(OUT / "model_b_assumed_availability_scenarios.json", {
        "status": "ASSUMPTIONS_NOT_VERIFIED_PUBLICATION_EVIDENCE",
        "scenarios": [
            {"name": "ONE_MONTH_OBSERVATION_LAG", "lag_months": 1, "verified": False},
            {"name": "TWO_MONTH_OBSERVATION_LAG", "lag_months": 2, "verified": False},
        ],
        "strict_asof_pairs_promoted": 0,
    })
    dump(OUT / "prospective_availability_registry_contract.json", {
        "status": "DESIGN_ONLY_PROSPECTIVE_COLLECTION_REQUIRED",
        "append_only": True,
        "fields": ["source_name", "asset_id", "asset_version", "observation_start", "observation_end", "processing_timestamp", "publication_timestamp", "publication_evidence", "first_seen_ingestion_timestamp", "availability_status", "forecast_issue_cutoff"],
        "availability_status_values": ["VERIFIED_AVAILABLE", "VERIFIED_INELIGIBLE", "CONSERVATIVE_ASSUMPTION", "UNKNOWN"],
        "historical_timestamp_fabrication_forbidden": True,
    })
    print(json.dumps({
        "status": reconciliation["status"], "rows": len(joined), "targets": int(target.notna().sum()),
        "regions": regions, "feature_sets": {k: len(v) for k, v in A1_FEATURE_SETS.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
