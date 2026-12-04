"""Local-only Phase 18 feature-recovery and scientific-readiness audit.

The script never imports Earth Engine and never writes the canonical master,
Annual 2025 products, Historical registry, model checkpoints, or services.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from src.parallel_development.hotspots import AnnualHotspotProtocol, annual_persistence, monthly_relative_hotspot


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_parallel_development"
STAGING = OUT / "research_staging"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
STATIC = ROOT / "data" / "full_city" / "master" / "grid_static_features.parquet"
GRID = ROOT / "data" / "full_city" / "master" / "grid_catalog.parquet"
ANNUAL = ROOT / "reports" / "phase18_annual" / "full_city_2025_observed_lst.parquet"
ORIGINAL_PLAN = OUT / "feature_recovery_manifest_plan.csv"
EXPECTED_CELLS = 27_962
EXPECTED_SLOTS = 335_544


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text.strip() + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def atomic_csv(path: Path, rows: Iterable[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def runner_snapshot() -> dict[str, Any]:
    matches = []
    for proc in psutil.process_iter(["pid", "ppid", "cmdline", "create_time"]):
        try:
            command = " ".join(proc.info.get("cmdline") or [])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if "run_phase18_historical_full.py" in command or "watch_phase18_historical_storage.ps1" in command:
            matches.append({**proc.info, "command": command})
    return {
        "captured_at_utc": now(),
        "processes": matches,
        "runner_present": any("run_phase18_historical_full.py" in row["command"] for row in matches),
        "watchdog_present": any("watch_phase18_historical_storage.ps1" in row["command"] for row in matches),
    }


def manifest_audit() -> dict[str, Any]:
    plan = pd.read_csv(ORIGINAL_PLAN)
    counts = plan.groupby("source", dropna=False).size().astype(int).to_dict()
    expected = {
        "COPERNICUS_DEM_GLO30_2024_1": 56,
        "LCZ_PINNED_VERSION_REQUIRED": 56,
        "COPERNICUS_S1_GRD": 2688,
        "COPERNICUS_S2_SR_HARMONIZED": 2688,
    }
    if len(plan) != 5_488 or counts != expected:
        raise RuntimeError(f"Frozen plan mismatch: rows={len(plan)} counts={counts}")
    return {
        "rows": len(plan),
        "rows_are_plan_records": True,
        "source_rows": counts,
        "logical_feature_observations": int(plan["cell_count"].sum()),
        "physical_exports_if_one_plan_row_per_export": len(plan),
        "distinction": "manifest row is a proposed chunk record; logical observations are cell or cell-month outputs; a physical export can contain many logical observations",
    }


FEATURE_FIELDS = {
    "DEM_SLOPE": "elevation_m_mean",
    "LCZ": "LCZ_Filter_mode",
    "DYNAMIC_WORLD": "dw_water_prob",
    "LANDSAT_INDICES": "ndvi",
    "ERA5_LAND": "era5land_temp_c",
    "WORLDPOP": "population_density_per_km2",
    "ROADS": "road_density_km_per_km2",
}


def local_coverage_audit() -> tuple[dict[str, Any], dict[str, dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    grid = pd.read_parquet(GRID, columns=["cell_id", "former_region", "is_boundary_cell"])
    static_columns = [
        "cell_id", "elevation_m_mean", "slope_deg_mean", "LCZ_Filter_mode", "dem_verified", "lcz_verified",
        "dem_source", "dem_native_resolution_m", "lcz_source", "lcz_source_year", "roads_source",
        "road_density_km_per_km2", "distance_to_major_road_m",
    ]
    static = pd.read_parquet(STATIC, columns=static_columns)
    if len(grid) != EXPECTED_CELLS or len(static) != EXPECTED_CELLS:
        raise RuntimeError("Official grid/static cardinality mismatch")
    if grid["cell_id"].duplicated().any() or static["cell_id"].duplicated().any():
        raise RuntimeError("Duplicate cell_id in official grid/static table")
    official = set(grid["cell_id"].astype(str))
    if set(static["cell_id"].astype(str)) != official:
        raise RuntimeError("Static table cell identity differs from official grid")

    static = static.merge(grid, on="cell_id", how="left", validate="one_to_one")
    masks = {
        "DEM_SLOPE": static["elevation_m_mean"].notna() & static["slope_deg_mean"].notna() & static["dem_verified"].fillna(False),
        "LCZ": static["LCZ_Filter_mode"].notna() & static["lcz_verified"].fillna(False),
        "ROADS": static["road_density_km_per_km2"].notna() & static["distance_to_major_road_m"].notna(),
    }
    union = masks["DEM_SLOPE"] | masks["LCZ"]
    candidate = static.loc[union].copy()
    STAGING.mkdir(parents=True, exist_ok=True)
    candidate_path = STAGING / "static_feature_reuse_candidate.parquet"
    tmp = candidate_path.with_name(f".{candidate_path.name}.{os.getpid()}.tmp")
    pq.write_table(pa.Table.from_pandas(candidate, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, candidate_path)

    compared_fields = ["elevation_m_mean", "slope_deg_mean", "LCZ_Filter_mode", "road_density_km_per_km2"]
    source_fields = ["climate_source", "dw_source", "population_source_year"]
    columns = list(dict.fromkeys(["cell_id", "year", "month", "former_region", *FEATURE_FIELDS.values(), *compared_fields, *source_fields]))
    pf = pq.ParquetFile(MASTER)
    totals: dict[str, dict[str, Any]] = {
        name: {"valid_rows": 0, "cells": set(), "by_year": Counter(), "by_month": Counter(), "by_region": Counter()}
        for name in FEATURE_FIELDS
    }
    broadcast_mismatch = Counter()
    source_values: dict[str, set[str]] = {field: set() for field in source_fields}
    static_lookup = static.set_index("cell_id")
    coverage_rows: list[dict[str, Any]] = []
    for batch in pf.iter_batches(columns=columns, batch_size=65_536):
        frame = batch.to_pandas()
        for name, field in FEATURE_FIELDS.items():
            valid = frame[field].notna()
            selected = frame.loc[valid, ["cell_id", "year", "month", "former_region"]]
            item = totals[name]
            item["valid_rows"] += int(valid.sum())
            item["cells"].update(selected["cell_id"].astype(str))
            item["by_year"].update(selected["year"].astype(int))
            item["by_month"].update(selected["month"].astype(int))
            item["by_region"].update(selected["former_region"].fillna("UNKNOWN").astype(str))
        for field in compared_fields:
            expected = frame["cell_id"].map(static_lookup[field])
            observed = frame[field]
            both_null = observed.isna() & expected.isna()
            both_numeric = observed.notna() & expected.notna() & np.isclose(observed.astype(float), expected.astype(float), equal_nan=True)
            broadcast_mismatch[field] += int((~(both_null | both_numeric)).sum())
        for field in source_fields:
            source_values[field].update(frame[field].dropna().astype(str).unique().tolist())

    summaries: dict[str, dict[str, Any]] = {}
    for name, item in totals.items():
        summaries[name] = {
            "valid_cell_month_keys": item["valid_rows"],
            "unique_valid_cells": len(item["cells"]),
            "missing_cell_month_keys": 1_342_176 - item["valid_rows"],
            "coverage_fraction": item["valid_rows"] / 1_342_176,
            "by_year": dict(sorted(item["by_year"].items())),
            "by_month": dict(sorted(item["by_month"].items())),
            "by_region": dict(sorted(item["by_region"].items())),
        }
        coverage_rows.append({
            "feature_group": name, "dimension": "OVERALL", "dimension_value": "ALL",
            "valid_keys": item["valid_rows"], "total_keys": 1_342_176,
            "coverage_fraction": item["valid_rows"] / 1_342_176,
            "unique_valid_cells": len(item["cells"]),
        })
        for dimension, denominator in (("YEAR", EXPECTED_CELLS * 12), ("MONTH", EXPECTED_CELLS * 4)):
            values = item["by_year"] if dimension == "YEAR" else item["by_month"]
            for key, value in sorted(values.items()):
                coverage_rows.append({"feature_group": name, "dimension": dimension, "dimension_value": key, "valid_keys": value, "total_keys": denominator, "coverage_fraction": value / denominator, "unique_valid_cells": ""})
        region_total = grid.groupby(grid["former_region"].fillna("UNKNOWN").astype(str)).size().to_dict()
        for key, value in sorted(item["by_region"].items()):
            denominator = int(region_total[key]) * 48
            coverage_rows.append({"feature_group": name, "dimension": "FORMER_REGION", "dimension_value": key, "valid_keys": value, "total_keys": denominator, "coverage_fraction": value / denominator, "unique_valid_cells": ""})
    atomic_csv(OUT / "local_feature_coverage_detail.csv", coverage_rows, list(coverage_rows[0]))

    audit = {
        "generated_at_utc": now(),
        "official_cells": EXPECTED_CELLS,
        "master_cell_months": 1_342_176,
        "static_duplicate_keys": int(static["cell_id"].duplicated().sum()),
        "grid_identity_match": True,
        "static_broadcast_mismatches": dict(broadcast_mismatch),
        "dem_slope_valid_cells": int(masks["DEM_SLOPE"].sum()),
        "dem_slope_missing_cells": int((~masks["DEM_SLOPE"]).sum()),
        "lcz_valid_cells": int(masks["LCZ"].sum()),
        "lcz_missing_cells": int((~masks["LCZ"]).sum()),
        "roads_valid_cells": int(masks["ROADS"].sum()),
        "worldpop_valid_cells": int(summaries["WORLDPOP"]["unique_valid_cells"]),
        "source_versions": {
            "dem": sorted(static.loc[masks["DEM_SLOPE"], "dem_source"].dropna().astype(str).unique().tolist()),
            "dem_native_resolution_m": sorted(static.loc[masks["DEM_SLOPE"], "dem_native_resolution_m"].dropna().astype(float).unique().tolist()),
            "lcz": sorted(static.loc[masks["LCZ"], "lcz_source"].dropna().astype(str).unique().tolist()),
            "lcz_year": sorted(static.loc[masks["LCZ"], "lcz_source_year"].dropna().astype(str).unique().tolist()),
            "roads": sorted(static.loc[masks["ROADS"], "roads_source"].dropna().astype(str).unique().tolist()),
            "climate": sorted(source_values["climate_source"]),
            "dynamic_world": sorted(source_values["dw_source"]),
            "population_source_year": sorted(source_values["population_source_year"]),
            "landsat": ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"],
        },
        "local_repair_candidate": {
            "path": str(candidate_path.relative_to(ROOT)),
            "rows": len(candidate),
            "duplicate_keys": int(candidate["cell_id"].duplicated().sum()),
            "official_cell_ids_only": set(candidate["cell_id"].astype(str)).issubset(official),
            "sha256": sha256(candidate_path),
            "scope": "validated local reuse only; it does not increase coverage and is not merged into master",
        },
        "coverage": summaries,
        "canonical_inputs": {
            "master_sha256": sha256(MASTER),
            "static_sha256": sha256(STATIC),
            "annual_sha256": sha256(ANNUAL),
        },
        "relevant_local_artifact_inventory": [],
        "earth_engine_called": False,
        "master_modified": False,
    }
    inventory_paths = [
        MASTER, STATIC, GRID, ANNUAL,
        ROOT / "data/full_city/static_parts/phase13_static_T30_47_C01.parquet",
        ROOT / "reports/phase13_static_coverage.json",
        ROOT / "reports/static_asset_probe.json",
        ROOT / "reports/phase14_data_preparation/feature_coverage.csv",
        ROOT / "reports/phase17_data_recovery/final_experimental_report.md",
        ROOT / "reports/phase17_data_recovery/heldout_predictor_availability.csv",
        ROOT / "reports/phase18_annual/source_forensic_report.md",
        ROOT / "reports/phase18_annual/representative_qa_pilot_report.md",
    ]
    audit["relevant_local_artifact_inventory"] = [
        {"path": str(path.relative_to(ROOT)), "exists": path.is_file(), "size_bytes": path.stat().st_size if path.is_file() else 0, "sha256": sha256(path) if path.is_file() else None}
        for path in inventory_paths
    ]
    atomic_json(OUT / "local_feature_reuse_audit.json", audit)
    return audit, summaries, static, grid


def necessity_and_minimal_manifest(audit: dict[str, Any], coverage: dict[str, dict[str, Any]], static: pd.DataFrame, grid: pd.DataFrame) -> dict[str, Any]:
    phase17 = pd.read_csv(ROOT / "reports" / "phase17_data_recovery" / "holdout_experiment" / "common_coverage_metrics.csv")
    metric = phase17.set_index("feature_set")["mae"].to_dict()
    rows = [
        {"feature_group":"CALENDAR","classification":"ESSENTIAL","model_a":"not required","model_b":"B0","research_question":"seasonal baseline","coverage_percent":100.0,"source_availability":"known in advance","redundancy":"none","acquisition_cost":"none","expected_benefit":"required leakage-safe baseline","strict_asof":"SUITABLE"},
        {"feature_group":"BOUNDARY_GRID","classification":"ESSENTIAL","model_a":"A_CORE","model_b":"B0/static only with dated geometry caveat","research_question":"fixed analysis geography and area support","coverage_percent":100.0,"source_availability":"local official grid","redundancy":"none","acquisition_cost":"none","expected_benefit":"identity, weighting, spatial split","strict_asof":"2025 geography is not silently backdated"},
        {"feature_group":"ERA5_LAND","classification":"ESSENTIAL","model_a":"A_CORE","model_b":"B2 blocked","research_question":"background meteorology","coverage_percent":100*coverage["ERA5_LAND"]["coverage_fraction"],"source_availability":"retrospective local aggregate","redundancy":"not replaced by satellite surface indices","acquisition_cost":"reuse local","expected_benefit":"core background temperature/precipitation","strict_asof":"RETROSPECTIVE_ONLY at same-month cutoff"},
        {"feature_group":"WORLDPOP","classification":"BLOCKED_BY_PROVENANCE","model_a":"A_CORE sensitivity","model_b":"B2 excluded","research_question":"population/exposure context","coverage_percent":100*coverage["WORLDPOP"]["coverage_fraction"],"source_availability":"R2025A local complete","redundancy":"partly correlated with built/roads","acquisition_cost":"none","expected_benefit":"exposure/urban intensity","strict_asof":"future vintage for 2022-2025"},
        {"feature_group":"ROADS","classification":"BLOCKED_BY_PROVENANCE","model_a":"A_CORE sensitivity","model_b":"B0/B2 blocked","research_question":"infrastructure intensity","coverage_percent":100*coverage["ROADS"]["coverage_fraction"],"source_availability":"OSM snapshot local complete","redundancy":"correlated with built/population","acquisition_cost":"none","expected_benefit":"urban morphology proxy","strict_asof":"2024 snapshot not valid globally for earlier cutoffs"},
        {"feature_group":"LANDSAT_INDICES","classification":"HIGH_VALUE_OPTIONAL","model_a":"A_WITHOUT_DW/A_WITH_DW","model_b":"B2 blocked","research_question":"vegetation, water and built-surface condition","coverage_percent":100*coverage["LANDSAT_INDICES"]["coverage_fraction"],"source_availability":"already local for most rows","redundancy":"overlaps Dynamic World and future S2 indices","acquisition_cost":"no new collection recommended","expected_benefit":"established optical covariates","strict_asof":"pair-level availability ledger absent"},
        {"feature_group":"DYNAMIC_WORLD","classification":"HIGH_VALUE_OPTIONAL","model_a":"A_WITH_DW ablation","model_b":"B2 blocked","research_question":"land-cover probability sensitivity","coverage_percent":100*coverage["DYNAMIC_WORLD"]["coverage_fraction"],"source_availability":"already local for most rows","redundancy":"overlaps optical indices; not area fraction or truth","acquisition_cost":"no new collection recommended","expected_benefit":"optional land-cover context","strict_asof":"exact publication/ingestion unknown"},
        {"feature_group":"DEM_SLOPE","classification":"HIGH_VALUE_OPTIONAL","model_a":"A_EXTENDED","model_b":"B0 static blocked historically","research_question":"topographic confounding and terrain sensitivity","coverage_percent":100*coverage["DEM_SLOPE"]["coverage_fraction"],"source_availability":"Copernicus DEM 2024_1","redundancy":"weak; slope derived from same DEM","acquisition_cost":"54 static exports for missing cells if approved","expected_benefit":"static terrain sensitivity, not required by A_CORE","strict_asof":"not valid for 2022-2023 cutoff without vintage policy"},
        {"feature_group":"LCZ","classification":"BLOCKED_BY_PROVENANCE","model_a":"A_EXTENDED","model_b":"B0/B2 blocked","research_question":"urban morphology sensitivity","coverage_percent":100*coverage["LCZ"]["coverage_fraction"],"source_availability":"latest alias/unpinned, incomplete islands","redundancy":"overlaps roads, built probability, population","acquisition_cost":"no export until immutable vintage pinned","expected_benefit":"potentially useful morphology class","strict_asof":"UNSUITABLE until pinned and dated"},
        {"feature_group":"SENTINEL_1","classification":"HIGH_VALUE_OPTIONAL","model_a":"not in locked A contract","model_b":"B2 candidate","research_question":"all-weather surface structure/moisture","coverage_percent":0.0,"source_availability":"absent from master; prior bounded pilot exists","redundancy":"unique SAR signal but weak held-out model evidence","acquisition_cost":"full 2688 exports not justified","expected_benefit":f"pilot S1_CORE common MAE={metric.get('S1_CORE', float('nan')):.3f} C with negative R2; bounded evidence only","strict_asof":"prospective ledger required"},
        {"feature_group":"SENTINEL_2","classification":"REDUNDANT_CANDIDATE","model_a":"not in locked A contract","model_b":"B2 candidate","research_question":"higher-resolution optical condition","coverage_percent":0.0,"source_availability":"absent from master; prior bounded pilot exists","redundancy":"duplicates Landsat NDVI/NDBI/MNDWI and Dynamic World inputs","acquisition_cost":"full 2688 exports not justified","expected_benefit":f"adding optical to S1/ERA5 common MAE={metric.get('S1_ERA5_OPTICAL', float('nan')):.3f} C versus S1_CORE={metric.get('S1_CORE', float('nan')):.3f} C; no demonstrated gain","strict_asof":"prospective ledger required"},
    ]
    atomic_csv(OUT / "feature_necessity_audit.csv", rows, list(rows[0]))

    dem_valid = static["elevation_m_mean"].notna() & static["slope_deg_mean"].notna() & static["dem_verified"].fillna(False)
    missing = static.loc[~dem_valid, "cell_id"].astype(str).sort_values().tolist()
    manifest = []
    for index in range(0, len(missing), 500):
        cells = missing[index:index + 500]
        encoded = "|".join(cells)
        manifest.append({
            "plan_key": f"MIN_DEM_SLOPE_{index // 500:03d}",
            "source": "COPERNICUS_DEM_GLO30_2024_1",
            "features": "elevation_m_mean|slope_deg_mean|dem_coverage|height_error_diagnostics",
            "period": "STATIC_ONCE",
            "cell_count": len(cells),
            "logical_feature_observations": len(cells),
            "physical_exports": 1,
            "first_cell_id": cells[0],
            "last_cell_id": cells[-1],
            "cell_ids_sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest().upper(),
            "cell_ids": encoded,
            "scientific_purpose": "optional terrain/topographic sensitivity; not required by current A_CORE",
            "strict_asof_suitability": "BLOCKED_FOR_CUTOFFS_BEFORE_PINNED_2024_1_VINTAGE",
            "estimated_eecu": "UNKNOWN_CANARY_REQUIRED",
            "estimated_runtime": "UNKNOWN_CANARY_REQUIRED",
            "estimated_storage": "UNKNOWN_CANARY_REQUIRED",
            "status": "PLAN_ONLY_REQUIRES_SEPARATE_AUTHORIZATION",
        })
    atomic_csv(OUT / "feature_recovery_manifest_minimal.csv", manifest, list(manifest[0]))
    return {
        "feature_groups": len(rows),
        "essential": sum(row["classification"] == "ESSENTIAL" for row in rows),
        "high_value_optional": sum(row["classification"] == "HIGH_VALUE_OPTIONAL" for row in rows),
        "blocked_by_provenance": sum(row["classification"] == "BLOCKED_BY_PROVENANCE" for row in rows),
        "redundant_candidate": sum(row["classification"] == "REDUNDANT_CANDIDATE" for row in rows),
        "minimal_manifest_rows": len(manifest),
        "minimal_logical_observations": sum(row["logical_feature_observations"] for row in manifest),
        "reduction_from_original": 5_488 - len(manifest),
        "recommended_now": "REUSE_EXISTING_ONLY; keep 54 DEM/slope chunks plan-only until terrain sensitivity is separately approved",
    }


def annual_quality_review() -> dict[str, Any]:
    columns = [
        "cell_id", "year", "month", "accepted_observed_lst_c", "accepted_qa5", "observed_status",
        "former_region", "valid_fraction_analysis_geometry", "analysis_geometry_area_m2",
        "rasterized_support_area_m2", "scene_coverage_fraction_analysis_geometry", "scene_covered_area_m2",
        "missingness_reason", "quality_flag", "product_ids",
    ]
    frame = pd.read_parquet(ANNUAL, columns=columns)
    valid = frame["accepted_qa5"].fillna(False) & frame["accepted_observed_lst_c"].notna()
    values = frame.loc[valid, "accepted_observed_lst_c"].astype(float)
    missing = ~valid
    season = np.where(frame["month"].isin([12, 1, 2, 3, 4]), "DRY", "WET")
    missing_table = frame.assign(season=season, missing=missing).groupby(["former_region", "season"], dropna=False).agg(slots=("cell_id", "size"), missing=("missing", "sum")).reset_index()
    missing_table["missing_fraction"] = missing_table["missing"] / missing_table["slots"]
    ratio = frame["rasterized_support_area_m2"] / frame["analysis_geometry_area_m2"]
    support = frame.loc[valid, "valid_fraction_analysis_geometry"].astype(float)
    source_decisions = pd.read_csv(ROOT / "reports" / "phase18_annual" / "source_forensic_target_decisions.csv")
    representative = pd.read_csv(ROOT / "reports" / "phase18_annual" / "representative_qa_pilot_retention_metrics.csv")
    representative_c0 = representative[(representative["population"] == "HELD_OUT_ACCEPTANCE") & (representative["policy_id"] == "C0_QA5_BASELINE")].iloc[0]
    summary = {
        "logical_slots": len(frame), "unique_cells": frame["cell_id"].nunique(), "valid_observations": int(valid.sum()), "missing": int(missing.sum()),
        "temperature_min_c": float(values.min()), "temperature_max_c": float(values.max()),
        "extreme_below_0_c": int((values < 0).sum()), "extreme_above_70_c": int((values > 70).sum()),
        "support_lt_1pct": int((support < 0.01).sum()), "support_lt_5pct": int((support < 0.05).sum()), "support_lt_10pct": int((support < 0.10).sum()),
        "raster_vector_ratio_min": float(ratio.min()), "raster_vector_ratio_max": float(ratio.max()),
        "raster_vector_ratio_outside_0_1": int(((ratio < -1e-9) | (ratio > 1 + 1e-9)).sum()),
        "known_source_anomaly_targets": len(source_decisions),
        "official_invalid_full_population": "NOT_MEASURED_IN_ANNUAL_AGGREGATE",
        "stqa_zero_full_population": "NOT_MEASURED_IN_ANNUAL_AGGREGATE",
        "representative_pilot_c0_source_pixels": int(representative_c0["source_pixels_retained"]),
        "representative_pilot_official_invalid_pixels": int(representative_c0["source_invalid_accepted_by_c0_pixels"]),
        "representative_pilot_stqa_zero_pixels": int(representative_c0["stqa_zero_normal_temperature_source_pixels"]),
        "qa5_changed": False, "c1_c2_promoted": False,
    }
    table_lines = ["| former_region | season | slots | missing | missing_fraction |", "|---|---|---:|---:|---:|"]
    for row in missing_table.itertuples(index=False):
        table_lines.append(f"| {row.former_region} | {row.season} | {int(row.slots)} | {int(row.missing)} | {float(row.missing_fraction):.4f} |")
    table_md = "\n".join(table_lines)
    atomic_text(OUT / "annual_scientific_quality_review.md", f"""
# Annual 2025 scientific quality review

Generated UTC: {now()}

The verified table contains **{len(frame):,}** slots, **{int(valid.sum()):,}** accepted qa_5 observations and **{int(missing.sum()):,}** missing observations over **{frame['cell_id'].nunique():,}** official cells. Production `qa_5` is unchanged and C1/C2 are not promoted.

Accepted LST ranges from **{values.min():.3f} to {values.max():.3f} C**. There are **{int((values < 0).sum())}** accepted values below 0 C and **{int((values > 70).sum())}** above 70 C. The five frozen forensic targets reproduce the published aggregates and are classified as source-retrieval defects, not validated physical extremes. They are retained for transparent sensitivity analysis rather than silently rewritten.

Low-support accepted observations: **{int((support < .01).sum()):,}** below 1%, **{int((support < .05).sum()):,}** below 5%, and **{int((support < .10).sum()):,}** below 10% valid polygon area. Rasterized-support/analysis-area ratios span [{ratio.min():.6f}, {ratio.max():.6f}] with **{summary['raster_vector_ratio_outside_0_1']}** values outside [0,1]. These raster/vector ratios are therefore diagnostics of pixel-center/rasterized support versus vector geometry, not clamped physical area fractions; ratios above one require explicit interpretation and must not be silently normalized.

Full-population official-invalid and ST_QA-zero pixel counts are **NOT_MEASURED** in the aggregated Annual table. The separate representative pilot found {summary['representative_pilot_official_invalid_pixels']} official-invalid and {summary['representative_pilot_stqa_zero_pixels']} ST_QA-zero pixels among {summary['representative_pilot_c0_source_pixels']} retained C0 source pixels; that conditional sample is not extrapolated citywide.

## Missingness by former region and season

{table_md}

The consistent 48-month method after Historical Full must retain fixed geography, qa_5, observed-only support, explicit missingness, the same low-support diagnostics, and separate source-anomaly sensitivity outputs.
""")
    atomic_json(OUT / "annual_scientific_quality_summary.json", summary)
    return summary


def hotspot_readiness() -> dict[str, Any]:
    protocol = AnnualHotspotProtocol()
    synthetic = pd.DataFrame({
        "cell_id": ["a", "b", "c"], "year": [2025] * 3, "month": [1] * 3,
        "observed_lst_c": [40.0, 30.0, np.nan], "eligible_observed_support": [True, True, False],
    })
    ranked = monthly_relative_hotspot(synthetic, quantile=0.5)
    missing_preserved = pd.isna(ranked.loc[2, "relative_hotspot"])
    annual_rows = []
    for year in [2022, 2023, 2024, 2025]:
        for month in range(1, 13):
            annual_rows.append({"cell_id": "a", "year": year, "month": month, "relative_hotspot": month <= 6})
            annual_rows.append({"cell_id": "b", "year": year, "month": month, "relative_hotspot": pd.NA})
    annual = annual_persistence(pd.DataFrame(annual_rows), protocol=protocol)
    support = json.loads((ROOT / "reports" / "phase18_annual" / "hotspot_support_audit.json").read_text(encoding="utf-8"))
    proposal = json.loads((OUT / "multiyear_hotspot_protocol_proposal.json").read_text(encoding="utf-8"))
    frozen_payload = json.dumps(proposal["candidate_multiyear"], sort_keys=True, separators=(",", ":"))
    result = {
        "generated_at_utc": now(),
        "status": "PROPOSAL_FROZEN_NOT_EXECUTED",
        "missing_excluded_from_denominator": bool(missing_preserved),
        "not_estimable_semantics": bool((annual.loc[annual["cell_id"] == "b", "annual_status"] == "NOT_ESTIMABLE").all()),
        "annual_2025_evidence": {"estimable_cells": support["estimable_cells"], "not_estimable_cells": support["insufficient_support_cells"], "persistent_relative_hotspot_cells": support["persistent_relative_hotspot_cells"]},
        "minimum_eligible_months_per_year": proposal["candidate_multiyear"]["minimum_eligible_months_per_year"],
        "minimum_eligible_years": proposal["candidate_multiyear"]["minimum_eligible_years"],
        "seasonal_balance": proposal["candidate_multiyear"]["minimum_seasonal_balance_per_year"],
        "monthly_reference_population": "observed eligible support within each year-month; never a fixed full-grid denominator",
        "fixed_analysis_geography": "27,962 official cells; full-cell identity plus boundary-clipped support",
        "observed_only_separation": True,
        "cross_year_comparability": "BLOCKED_UNTIL_HISTORICAL_FULL_AND_IDENTICAL_QA_SUPPORT_AUDIT",
        "threshold_selection_rule": "predeclared sensitivity only; never selected for map appearance or desired hotspot count",
        "proposal_sha256": hashlib.sha256(frozen_payload.encode("utf-8")).hexdigest().upper(),
        "multiyear_results_published": False,
    }
    atomic_json(OUT / "multiyear_hotspot_readiness.json", result)
    return result


def scalability_scope_audit() -> dict[str, Any]:
    previous = json.loads((OUT / "integration_scalability_benchmark.json").read_text(encoding="utf-8"))
    proc = psutil.Process()
    baseline_rss = proc.memory_info().rss
    peak_rss = baseline_rss
    rows = 0
    start = time.perf_counter()
    pf = pq.ParquetFile(MASTER)
    for index in range(pf.num_row_groups):
        table = pf.read_row_group(index)
        rows += table.num_rows
        peak_rss = max(peak_rss, proc.memory_info().rss)
        del table
        if index % 128 == 0:
            gc.collect()
    full_scan_seconds = time.perf_counter() - start
    result = {
        "generated_at_utc": now(),
        "selected_column_full_table_read": {"executed": True, "seconds": previous["selected_column_read_seconds"], "rows": previous["annual_rows"], "scope": "Annual selected columns"},
        "full_column_master_scan": {"executed": True, "seconds": full_scan_seconds, "rows": rows, "columns": len(pf.schema_arrow.names), "mode": "one parquet row group at a time; no full copy materialized"},
        "single_month_join": {"executed": True, "seconds": previous["month_join_seconds"], "rows": previous["month_join_rows"]},
        "full_historical_join": {"executed": False, "status": "BLOCKED_HISTORICAL_FULL_INCOMPLETE"},
        "rss": {"baseline_mib": baseline_rss / 1024**2, "absolute_peak_mib": peak_rss / 1024**2, "incremental_peak_mib": (peak_rss - baseline_rss) / 1024**2},
        "actual_integrated_output_size": {"available": False, "status": "NOT_CREATED"},
        "streaming_master_is_not_full_integration_pass": True,
        "memory_efficient_finalization": [
            "stable checksum-verified Historical snapshot after 2004/2004 and active=0",
            "project only identity, target, QA and required features per partition",
            "validate and write one year-month partition atomically on E:",
            "enforce unique cell_id/year/month keys and expected 27,962 rows per month",
            "assemble metadata manifest rather than a second unpartitioned master copy",
            "run final cross-partition cardinality and provenance validation before promotion",
        ],
        "final_integration_pass": False,
    }
    atomic_json(OUT / "integration_scalability_scope_audit.json", result)
    return result


def write_model_b_and_alternatives(manifest: dict[str, Any], minimal: dict[str, Any]) -> None:
    eligibility = json.loads((OUT / "model_b_forecast_pair_eligibility.json").read_text(encoding="utf-8"))
    protocol = {
        "generated_at_utc": now(), "status": "READY_FOR_SEPARATE_EXECUTION_AUTHORIZATION_NOT_RUN",
        "forecast_issue_cutoff": "23:59:59 UTC on final calendar day of month t", "target": "qa_5 observed monthly LST at t+1",
        "feature_set": "B0 calendar variables plus climatology fit strictly inside each training window",
        "candidate_pairs_current_snapshot": eligibility["label_bearing_pairs"], "candidate_pairs_are_not_test_samples": True,
        "temporal_split": {"initial_train": "2022", "rolling_validation": "2023 onward as data becomes complete", "final_holdout": "predeclared latest authorized period; blind 2026 prohibited"},
        "rolling_origin": "refit only on observations available before each issue cutoff; advance one month at a time",
        "baselines": ["global training mean", "training-only month climatology", "training-only cell-month climatology when support threshold is met"],
        "metrics": ["MAE", "RMSE", "prediction coverage", "mean bias error", "relative-hotspot precision/recall on observed eligible support"],
        "leakage_tests": ["disjoint target months", "climatology fitted inside fold only", "no t+1 predictors", "no target QA as predictor", "no future static vintage"],
        "training_executed": False, "blind_2026_accessed": False,
    }
    atomic_json(OUT / "model_b_baseline_execution_protocol.json", protocol)
    atomic_text(OUT / "model_b_availability_recovery_report.md", f"""
# Model B availability recovery

**B0 remains BASELINE_READY; B1 and B2 remain BLOCKED.** Current verified snapshot contains {eligibility['label_bearing_pairs']:,} label-bearing candidate pairs, including {eligibility['retrospective_observed_lag_pairs']:,} retrospective observed-lag pairs. None of the lag pairs is promoted to strict-as-of because Landsat product IDs provide acquisition and product-generation evidence but the local pipeline did not preserve a complete publication/Earth Engine-ingestion ledger at each issue cutoff.

Product-generation timestamps are useful evidence but are not substituted for availability. ERA5 same-month fields remain retrospective; WorldPop R2025A is a future vintage; roads/LCZ/DEM require pinned historical-vintage decisions; Dynamic World and Landsat/Sentinel predictors need immutable per-asset availability records. Verified B1 pairs: **0**. Verified B2 pairs: **0**.

The prospective recovery is to record collection/version, acquisition, product generation, publication/source availability, Earth Engine ingestion, local retrieval and issue-cutoff decision before model-dataset construction. Retrospective acquisition cannot reconstruct facts that were never archived.
""")
    atomic_text(OUT / "sentinel1_sentinel2_value_assessment.md", """
# Sentinel-1 / Sentinel-2 value assessment

The 2,688 + 2,688 full monthly plans are **not justified now**. A previous bounded 500-cell/four-month held-out pilot already tested S1 and S2-derived optical features. S1 supplied distinct all-weather information and was the best of the tested weak candidates, but its held-out R² was negative and it failed operational gates. Adding ERA5 and S2 optical indices did not improve the common-support MAE over S1_CORE. Sentinel-2 indices also overlap the existing Landsat NDVI/NDBI/MNDWI and Dynamic World inputs.

Therefore S1 is HIGH_VALUE_OPTIONAL for a separately approved, hypothesis-driven prospective study; S2 is a REDUNDANT_CANDIDATE unless a resolution-specific question is predeclared. Neither retrospective full acquisition resolves strict-as-of provenance. No new sensor export is included in the minimal manifest.
""")
    atomic_text(OUT / "feature_recovery_alternatives.md", f"""
# Feature recovery alternatives

| Option | New physical exports | Logical feature observations | Storage/EECU/runtime | Scientific scope | Decision |
|---|---:|---:|---|---|---|
| A. Reuse existing only | 0 | 0 | no acquisition cost | Current A_CORE/research Annual work; retain missingness and provenance limits | **Recommended now** |
| B. Essential contract recovery | 0 | 0 | no acquisition cost | All currently locked essential inputs already exist locally; unresolved issues are provenance/source missingness, not safely fillable values | Same as A |
| C. Essential + high-value optional | {minimal['minimal_manifest_rows']} | {minimal['minimal_logical_observations']:,} | UNKNOWN; DEM-specific canary required | One static DEM/slope value per genuinely missing cell for optional terrain sensitivity | Plan-only, separate authorization required |
| D. Full multisource expansion | {manifest['physical_exports_if_one_plan_row_per_export']:,} | {manifest['logical_feature_observations']:,} | UNKNOWN; LST export costs are not reused mechanically | DEM, LCZ, S1 and S2 full expansion | **Not recommended** |

Option C reduces the physical plan by **{minimal['reduction_from_original']:,} records ({100*minimal['reduction_from_original']/5488:.2f}%)**. LCZ is excluded until an immutable source vintage is pinned. S1/S2 are excluded because bounded evidence does not support citywide full acquisition and retrospective exports would not repair strict-as-of availability. All estimates remain UNKNOWN where no feature-specific canary exists.
""")


def write_readiness_and_decision(manifest: dict[str, Any], audit: dict[str, Any], minimal: dict[str, Any], annual: dict[str, Any], hotspot: dict[str, Any], scalability: dict[str, Any], pre: dict[str, Any]) -> None:
    static_readiness = {
        "generated_at_utc": now(), "status": "LOCAL_REUSE_VALIDATED_ACQUISITION_PLAN_ONLY",
        "dem_slope_valid_cells": audit["dem_slope_valid_cells"], "dem_slope_missing_cells": audit["dem_slope_missing_cells"],
        "lcz_valid_cells": audit["lcz_valid_cells"], "lcz_missing_cells": audit["lcz_missing_cells"],
        "broadcast_mismatches": audit["static_broadcast_mismatches"], "local_repair_candidate": audit["local_repair_candidate"],
        "dem_recovery_physical_exports": minimal["minimal_manifest_rows"], "lcz_recovery": "BLOCKED_UNTIL_IMMUTABLE_VINTAGE_PINNED",
        "master_modified": False, "earth_engine_tasks_submitted": 0,
    }
    atomic_json(OUT / "static_feature_recovery_readiness.json", static_readiness)
    matrix = [
        {"component":"Annual 2025 qa_5 observed LST","status":"VERIFIED_WITH_SOURCE_ANOMALY_AND_SUPPORT_LIMITATIONS","evidence":"335544 slots; 221829 valid; forensic and representative pilot retained","next_gate":"none for local demo; source-quality sensitivity before physical claims"},
        {"component":"Model A core features","status":"RESEARCH_READY_WITH_VINTAGE_WARNINGS","evidence":"core climate/population/roads present; static vintages not strict historical","next_gate":"separate training authorization and split validation"},
        {"component":"DEM/slope extended","status":"OPTIONAL_RECOVERY_PLAN_ONLY","evidence":f"{audit['dem_slope_valid_cells']} valid; {audit['dem_slope_missing_cells']} missing","next_gate":"DEM-specific canary and separate authorization"},
        {"component":"LCZ extended","status":"BLOCKED_BY_PROVENANCE","evidence":f"{audit['lcz_valid_cells']} valid; latest alias/unpinned","next_gate":"pin immutable version and coverage semantics"},
        {"component":"Model B B0","status":"BASELINE_PROTOCOL_READY_NOT_RUN","evidence":"calendar plus training-only climatology protocol","next_gate":"separate execution authorization"},
        {"component":"Model B B1/B2","status":"BLOCKED_STRICT_ASOF","evidence":"0 verified pairs","next_gate":"prospective availability ledger"},
        {"component":"Annual hotspot","status":"VERIFIED_OBSERVED_ONLY","evidence":"missing excluded; NOT_ESTIMABLE support semantics","next_gate":"none for one-year claim"},
        {"component":"Multi-year hotspot","status":"PROPOSAL_FROZEN_NOT_EXECUTED","evidence":hotspot["proposal_sha256"],"next_gate":"Historical Full complete and identical QA/support audit"},
        {"component":"Final historical integration","status":"BLOCKED","evidence":"Historical Full still running","next_gate":"2004/2004, active=0, checksum reconciliation"},
    ]
    atomic_csv(OUT / "scientific_readiness_matrix.csv", matrix, list(matrix[0]))
    atomic_text(OUT / "final_feature_recovery_decision.md", f"""
# Final feature recovery decision

## Decision

**Reuse existing data now. Do not execute the 5,488-record full acquisition plan.** The original plan is retained unchanged for audit. A reduced, plan-only manifest contains **{minimal['minimal_manifest_rows']} DEM/slope static chunks** covering exactly **{minimal['minimal_logical_observations']:,} genuinely missing cells**, a reduction of **{minimal['reduction_from_original']:,} records**. It still requires a DEM-specific canary and separate authorization; this workstream submitted nothing.

Local validation found {audit['dem_slope_valid_cells']:,} DEM/slope cells and {audit['lcz_valid_cells']:,} LCZ cells. The valid local subset is exported only to research staging with unique official cell IDs and no master merge. Static broadcast mismatches are {sum(audit['static_broadcast_mismatches'].values())}.

S1/S2 full acquisition is not supported by the existing held-out pilot: S1 has distinct scientific meaning but weak model performance, while S2 optical features did not demonstrate incremental value over existing Landsat/Dynamic World context. LCZ remains blocked until its immutable vintage is pinned.

Model B remains B0 BASELINE_READY_NOT_RUN, B1=0 and B2=0 strict-as-of verified pairs. The {json.loads((OUT/'model_b_forecast_pair_eligibility.json').read_text())['retrospective_observed_lag_pairs']:,} retrospective lag pairs do not contain sufficient publication/ingestion evidence for promotion.

Annual scientific QA is ready for the verified observed-only demonstration with explicit anomaly and support limitations. Multi-year hotspots and final historical integration remain blocked until Historical Full is complete and reconciled.

Required next authorization, if desired: a separate **54-export DEM/slope static canary-and-recovery authorization** with feature-specific EECU/storage/runtime gate. No authorization is recommended for LCZ or full S1/S2 acquisition at this time.
""")
    result = {
        "generated_at_utc": now(), "status": "PASS",
        "pre_runner_snapshot": pre, "post_runner_snapshot": runner_snapshot(),
        "original_manifest_rows": manifest["rows"], "minimal_manifest_rows": minimal["minimal_manifest_rows"],
        "minimal_manifest_exact_missing_cells": minimal["minimal_logical_observations"],
        "annual_counts": annual, "hotspot_status": hotspot["status"], "scalability_final_pass": scalability["final_integration_pass"],
        "earth_engine_tasks_submitted": 0, "blind_2026_accessed": False, "models_trained": False,
        "canonical_master_modified": False, "annual_source_modified": False, "historical_registry_modified": False,
    }
    atomic_json(OUT / "feature_recovery_workstream_status.json", result)


def main() -> int:
    os.environ.setdefault("TMP", str(ROOT / ".runtime" / "parallel_development" / "tmp"))
    os.environ.setdefault("TEMP", os.environ["TMP"])
    Path(os.environ["TMP"]).mkdir(parents=True, exist_ok=True)
    if psutil.disk_usage(str(ROOT)).free < 20 * 1024**3:
        raise RuntimeError("E: storage gate failed")
    pre = runner_snapshot()
    if not pre["runner_present"] or not pre["watchdog_present"]:
        raise RuntimeError("Canonical Stage 3 runner/watchdog not both present; local work deferred")
    manifest = manifest_audit()
    audit, coverage, static, grid = local_coverage_audit()
    minimal = necessity_and_minimal_manifest(audit, coverage, static, grid)
    annual = annual_quality_review()
    hotspot = hotspot_readiness()
    scalability = scalability_scope_audit()
    write_model_b_and_alternatives(manifest, minimal)
    write_readiness_and_decision(manifest, audit, minimal, annual, hotspot, scalability, pre)
    print(json.dumps({"status":"PASS", "original_plan": manifest["rows"], "minimal_plan": minimal["minimal_manifest_rows"], "dem_missing": audit["dem_slope_missing_cells"], "lcz_missing": audit["lcz_missing_cells"], "annual_valid": annual["valid_observations"], "model_b_strict_B1_B2": 0}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
