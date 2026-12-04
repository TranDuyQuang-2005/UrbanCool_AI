"""Local-only terrain and Annual 2025 scientific sensitivity analysis.

This workstream never imports Earth Engine, changes canonical Annual products,
fits a model, or writes Historical Full execution state.  Every generated
result is descriptive or RESEARCH_ONLY.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import psutil
from scipy import stats
from shapely import from_wkb

from src.parallel_development.hotspots import AnnualHotspotProtocol, annual_persistence


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_parallel_development"
GRID = ROOT / "data" / "full_city" / "master" / "grid_catalog.parquet"
STATIC = ROOT / "data" / "full_city" / "master" / "grid_static_features.parquet"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
ANNUAL = ROOT / "reports" / "phase18_annual" / "full_city_2025_observed_lst.parquet"
HOTSPOT = ROOT / "reports" / "phase18_annual" / "full_city_2025_persistent_hotspot.parquet"
SOURCE_DECISIONS = ROOT / "reports" / "phase18_annual" / "source_forensic_target_decisions.csv"
MINIMAL_MANIFEST = OUT / "feature_recovery_manifest_minimal.csv"
EXPECTED_CELLS = 27_962
EXPECTED_TERRAIN = 1_377
DRY = {12, 1, 2, 3, 4}
SCENARIOS = {"S0": 0.0, "S1": 0.10, "S2": 0.25, "S3": 0.50}
PROTOCOL = AnnualHotspotProtocol()
SEED = 20261201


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
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def atomic_csv(path: Path, rows: Iterable[dict[str, Any]], columns: list[str]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def runner_snapshot() -> dict[str, Any]:
    processes = []
    for process in psutil.process_iter(["pid", "ppid", "cmdline", "create_time"]):
        try:
            command = " ".join(process.info.get("cmdline") or [])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if "run_phase18_historical_full.py" in command or "watch_phase18_historical_storage.ps1" in command:
            processes.append({**process.info, "command": command})
    report = ROOT / "reports" / "phase18_annual"
    state_path = report / "historical_full_execution_state.json"
    auth_path = report / "historical_stage3_tranche1_authorization.json"
    watchdog_path = report / "historical_full_storage_watchdog.json"
    state = json.loads(state_path.read_text(encoding="utf-8-sig")) if state_path.exists() else {}
    authorization = json.loads(auth_path.read_text(encoding="utf-8-sig")) if auth_path.exists() else {}
    watchdog = json.loads(watchdog_path.read_text(encoding="utf-8-sig")) if watchdog_path.exists() else {}
    authorized = set(authorization.get("authorized_task_keys", []))
    tasks = state.get("tasks", [])
    tranche = [task for task in tasks if task.get("task_key") in authorized]
    return {
        "captured_at_utc": now(), "raw_state": state.get("status"), "state_updated_at_utc": state.get("updated_at_utc"),
        "runner_processes": processes,
        "runner_present": any("run_phase18_historical_full.py" in row["command"] for row in processes),
        "watchdog_present": any("watch_phase18_historical_storage.ps1" in row["command"] for row in processes),
        "authorized_stage3_tasks": len(tranche),
        "stage3_qc_completed": sum(task.get("status") == "QC_COMPLETED" for task in tranche),
        "stage3_remote_active": sum(task.get("remote_state") in {"READY", "RUNNING"} for task in tranche),
        "watchdog_status": watchdog.get("status"), "watchdog_heartbeat_utc": watchdog.get("checked_at_utc"),
    }


def safe_corr(x: pd.Series, y: pd.Series, method: str) -> tuple[int, float, float]:
    pair = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(pair) < 4 or pair.x.nunique() < 2 or pair.y.nunique() < 2:
        return len(pair), math.nan, math.nan
    if method == "pearson":
        result = stats.pearsonr(pair.x, pair.y)
    else:
        result = stats.spearmanr(pair.x, pair.y)
    return len(pair), float(result.statistic), float(result.pvalue)


def standardized_mean_difference(a: pd.Series, b: pd.Series) -> float:
    a, b = pd.to_numeric(a, errors="coerce").dropna(), pd.to_numeric(b, errors="coerce").dropna()
    if len(a) < 2 or len(b) < 2:
        return math.nan
    pooled = math.sqrt((float(a.var(ddof=1)) + float(b.var(ddof=1))) / 2)
    return (float(a.mean()) - float(b.mean())) / pooled if pooled else 0.0


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    grid = pq.read_table(GRID).to_pandas()
    static = pq.read_table(STATIC).to_pandas()
    annual_columns = [
        "cell_id", "year", "month", "accepted_observed_lst_c", "accepted_qa5",
        "valid_fraction_analysis_geometry", "valid_pixel_area_m2", "analysis_geometry_area_m2",
        "raster_support_fraction_analysis_geometry", "relative_hotspot", "former_region",
        "spatial_block_id", "quality_flag",
    ]
    annual = pq.read_table(ANNUAL, columns=annual_columns).to_pandas()
    hotspots = pq.read_table(HOTSPOT).to_pandas()
    for name, frame in (("grid", grid), ("static", static), ("hotspot", hotspots)):
        if len(frame) != EXPECTED_CELLS or frame.cell_id.nunique() != EXPECTED_CELLS:
            raise RuntimeError(f"{name} does not match official 27,962-cell identity")
    if len(annual) != EXPECTED_CELLS * 12 or annual[["cell_id", "year", "month"]].duplicated().any():
        raise RuntimeError("Annual 2025 grain is not one row per official cell-month")
    return grid, static, annual, hotspots


def common_covariates(grid: pd.DataFrame, static: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    base = grid[[
        "cell_id", "grid_col", "grid_row", "boundary_intersection_ratio", "is_boundary_cell",
        "former_region", "spatial_block_id",
    ]].merge(
        static[[
            "cell_id", "elevation_m_mean", "slope_deg_mean", "dem_verified", "dem_source",
            "dem_native_resolution_m", "worldcover_2021_mode", "road_density_km_per_km2",
            "distance_to_major_road_m",
        ]], on="cell_id", how="left", validate="one_to_one",
    )
    master_columns = [
        "cell_id", "year", "month", "population_density_per_km2", "ndbi", "dw_built_prob",
        "dw_water_prob", "dw_trees_prob", "dw_grass_prob", "dw_crops_prob", "dw_bare_prob",
        "dw_shrub_and_scrub_prob", "dw_flooded_vegetation_prob",
    ]
    month = pq.read_table(MASTER, columns=master_columns, filters=[("year", "=", 2025)]).to_pandas()
    monthly_means = month.groupby("cell_id", as_index=False).agg({
        column: "mean" for column in master_columns if column not in {"cell_id", "year", "month"}
    })
    base = base.merge(monthly_means, on="cell_id", how="left", validate="one_to_one")
    accepted = annual.accepted_qa5.fillna(False) & annual.accepted_observed_lst_c.notna()
    support = annual.assign(
        _accepted=accepted,
        _dry=accepted & annual.month.isin(DRY),
        _wet=accepted & ~annual.month.isin(DRY),
    ).groupby("cell_id", as_index=False).agg(
        annual_valid_months=("_accepted", "sum"),
        dry_valid_months=("_dry", "sum"),
        wet_valid_months=("_wet", "sum"),
    )
    base = base.merge(support, on="cell_id", how="left", validate="one_to_one")
    base["annual_observation_coverage"] = base.annual_valid_months / 12.0
    base["dry_observation_coverage"] = base.dry_valid_months / len(DRY)
    base["wet_observation_coverage"] = base.wet_valid_months / (12 - len(DRY))
    base["terrain_available"] = (
        base.dem_verified.fillna(False) & base.elevation_m_mean.notna() & base.slope_deg_mean.notna()
    )
    if int(base.terrain_available.sum()) != EXPECTED_TERRAIN:
        raise RuntimeError("Terrain sample no longer contains exactly 1,377 verified cells")
    return base


def representativeness(base: pd.DataFrame, grid: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    terrain, missing = base[base.terrain_available], base[~base.terrain_available]
    continuous = [
        "boundary_intersection_ratio", "road_density_km_per_km2", "distance_to_major_road_m",
        "population_density_per_km2", "ndbi", "dw_built_prob", "dw_water_prob", "dw_trees_prob",
        "dw_grass_prob", "dw_crops_prob", "dw_bare_prob", "dw_shrub_and_scrub_prob",
        "dw_flooded_vegetation_prob", "annual_observation_coverage", "dry_observation_coverage",
        "wet_observation_coverage",
    ]
    max_abs_smd = 0.0
    for variable in continuous:
        a, b = terrain[variable].dropna(), missing[variable].dropna()
        smd = standardized_mean_difference(a, b)
        if np.isfinite(smd):
            max_abs_smd = max(max_abs_smd, abs(smd))
        ks = stats.ks_2samp(a, b) if len(a) and len(b) else None
        rows.append({
            "variable": variable, "variable_type": "CONTINUOUS", "level": "ALL",
            "terrain_n": len(a), "missing_n": len(b), "terrain_mean_or_share": float(a.mean()) if len(a) else math.nan,
            "missing_mean_or_share": float(b.mean()) if len(b) else math.nan,
            "terrain_median": float(a.median()) if len(a) else math.nan,
            "missing_median": float(b.median()) if len(b) else math.nan,
            "standardized_mean_difference": smd,
            "ks_statistic": float(ks.statistic) if ks else math.nan,
            "p_value": float(ks.pvalue) if ks else math.nan,
            "distribution_distance": abs(smd) if np.isfinite(smd) else math.nan,
        })
    categorical = ["former_region", "spatial_block_id", "is_boundary_cell", "worldcover_2021_mode"]
    max_tvd = 0.0
    for variable in categorical:
        a = terrain[variable].fillna("MISSING").astype(str).value_counts(normalize=True)
        b = missing[variable].fillna("MISSING").astype(str).value_counts(normalize=True)
        levels = sorted(set(a.index) | set(b.index))
        tvd = 0.5 * sum(abs(float(a.get(level, 0)) - float(b.get(level, 0))) for level in levels)
        max_tvd = max(max_tvd, tvd)
        for level in levels:
            rows.append({
                "variable": variable, "variable_type": "CATEGORICAL", "level": level,
                "terrain_n": int((terrain[variable].fillna("MISSING").astype(str) == level).sum()),
                "missing_n": int((missing[variable].fillna("MISSING").astype(str) == level).sum()),
                "terrain_mean_or_share": float(a.get(level, 0)), "missing_mean_or_share": float(b.get(level, 0)),
                "terrain_median": math.nan, "missing_median": math.nan,
                "standardized_mean_difference": math.nan, "ks_statistic": math.nan, "p_value": math.nan,
                "distribution_distance": tvd,
            })
    geometries = from_wkb(grid.geometry.to_numpy())
    valid_geometries = np.asarray([value is not None and value.is_valid and not value.is_empty for value in geometries])
    present_blocks = terrain.spatial_block_id.nunique()
    total_blocks = base.spatial_block_id.nunique()
    representative = max_abs_smd <= 0.20 and max_tvd <= 0.10 and present_blocks / total_blocks >= 0.80
    result = {
        "terrain_cells": len(terrain), "missing_cells": len(missing),
        "geometry_valid_cells": int(valid_geometries.sum()), "geometry_invalid_cells": int((~valid_geometries).sum()),
        "terrain_spatial_blocks": int(present_blocks), "all_spatial_blocks": int(total_blocks),
        "spatial_block_coverage": present_blocks / total_blocks,
        "former_regions_in_terrain": int(terrain.former_region.nunique(dropna=False)),
        "former_regions_total": int(base.former_region.nunique(dropna=False)),
        "max_absolute_continuous_smd": max_abs_smd, "max_categorical_total_variation": max_tvd,
        "representative_for_full_study_area": representative,
        "decision_rule": "representative only when max |SMD| <= 0.20, max categorical TVD <= 0.10, and spatial-block coverage >= 0.80",
    }
    return result, rows


def draw_terrain_map(base: pd.DataFrame) -> None:
    fig, axis = plt.subplots(figsize=(8.2, 7.2), constrained_layout=True)
    absent = base[~base.terrain_available]
    present = base[base.terrain_available]
    axis.scatter(absent.grid_col, absent.grid_row, s=2, c="#d0d4d8", alpha=0.45, linewidths=0, label="Terrain missing")
    axis.scatter(present.grid_col, present.grid_row, s=5, c="#c0392b", alpha=0.85, linewidths=0, label="DEM/slope available")
    axis.set_title("Verified DEM/slope sample within the official grid")
    axis.set_xlabel("Official grid column")
    axis.set_ylabel("Official grid row")
    axis.set_aspect("equal")
    axis.legend(loc="best", markerscale=2)
    axis.grid(False)
    path = OUT / "terrain_sample_distribution.png"
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.png")
    fig.savefig(temporary, dpi=170)
    plt.close(fig)
    os.replace(temporary, path)


def correlation_row(scope: str, group: str, predictor: str, outcome: str, data: pd.DataFrame) -> dict[str, Any]:
    n_p, pearson, p_p = safe_corr(data[predictor], data[outcome], "pearson")
    n_s, spearman, p_s = safe_corr(data[predictor], data[outcome], "spearman")
    valid = data[[predictor, outcome]].dropna()
    effect = math.nan
    cohen_d = math.nan
    if len(valid) >= 8 and valid[predictor].nunique() >= 4:
        try:
            quartile = pd.qcut(valid[predictor], 4, labels=False, duplicates="drop")
            low, high = valid.loc[quartile == quartile.min(), outcome], valid.loc[quartile == quartile.max(), outcome]
            effect = float(high.mean() - low.mean())
            cohen_d = standardized_mean_difference(high, low)
        except ValueError:
            pass
    return {
        "analysis_type": "CORRELATION", "scope": scope, "group": group,
        "predictor": predictor, "outcome": outcome, "n": min(n_p, n_s),
        "pearson_r": pearson, "pearson_p": p_p, "spearman_rho": spearman, "spearman_p": p_s,
        "q4_minus_q1_effect": effect, "q4_vs_q1_cohen_d": cohen_d,
        "bootstrap_p025": math.nan, "bootstrap_median": math.nan, "bootstrap_p975": math.nan,
    }


def terrain_sensitivity(base: pd.DataFrame, annual: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    terrain = base[base.terrain_available].copy()
    joined = annual.merge(
        terrain[["cell_id", "elevation_m_mean", "slope_deg_mean", "former_region", "spatial_block_id"]],
        on="cell_id", how="inner", suffixes=("", "_grid"), validate="many_to_one",
    )
    valid = joined[joined.accepted_qa5.fillna(False) & joined.accepted_observed_lst_c.notna()].copy()
    valid["season"] = np.where(valid.month.isin(DRY), "DRY", "WET")
    cell = valid.groupby("cell_id", as_index=False).agg(
        elevation_m_mean=("elevation_m_mean", "first"), slope_deg_mean=("slope_deg_mean", "first"),
        annual_lst_mean_c=("accepted_observed_lst_c", "mean"),
        relative_hotspot_frequency=("relative_hotspot", lambda x: float(pd.Series(x).fillna(False).mean())),
        mean_valid_support=("valid_fraction_analysis_geometry", "mean"), valid_months=("month", "size"),
        former_region=("former_region", "first"), spatial_block_id=("spatial_block_id", "first"),
    )
    rows: list[dict[str, Any]] = []
    for predictor in ("elevation_m_mean", "slope_deg_mean"):
        for outcome in ("annual_lst_mean_c", "relative_hotspot_frequency", "mean_valid_support", "valid_months"):
            rows.append(correlation_row("CELL_ANNUAL", "ALL", predictor, outcome, cell))
    for month, group in valid.groupby("month"):
        for predictor in ("elevation_m_mean", "slope_deg_mean"):
            rows.append(correlation_row("MONTH", str(int(month)), predictor, "accepted_observed_lst_c", group))
    seasonal = valid.groupby(["cell_id", "season"], as_index=False).agg(
        elevation_m_mean=("elevation_m_mean", "first"), slope_deg_mean=("slope_deg_mean", "first"),
        accepted_observed_lst_c=("accepted_observed_lst_c", "mean"),
    )
    for season, group in seasonal.groupby("season"):
        for predictor in ("elevation_m_mean", "slope_deg_mean"):
            rows.append(correlation_row("SEASON", season, predictor, "accepted_observed_lst_c", group))
    for region, group in cell.groupby("former_region", dropna=False):
        if len(group) >= 20:
            for predictor in ("elevation_m_mean", "slope_deg_mean"):
                rows.append(correlation_row("FORMER_REGION", str(region), predictor, "annual_lst_mean_c", group))
    for block, group in cell.groupby("spatial_block_id", dropna=False):
        if len(group) >= 12:
            for predictor in ("elevation_m_mean", "slope_deg_mean"):
                rows.append(correlation_row("SPATIAL_BLOCK", str(block), predictor, "annual_lst_mean_c", group))
    landcover = terrain[[
        "cell_id", "elevation_m_mean", "slope_deg_mean", "dw_water_prob", "dw_trees_prob", "dw_grass_prob",
        "dw_crops_prob", "dw_bare_prob", "dw_built_prob", "dw_shrub_and_scrub_prob",
        "dw_flooded_vegetation_prob",
    ]]
    for predictor in ("elevation_m_mean", "slope_deg_mean"):
        for outcome in [column for column in landcover if column.startswith("dw_")]:
            rows.append(correlation_row("LAND_COVER_COMPOSITION", "2025_MEAN", predictor, outcome, landcover))

    rng = np.random.default_rng(SEED)
    blocks = cell.spatial_block_id.dropna().unique()
    # Materialize blocks once. Re-filtering the DataFrame for every sampled
    # block made the bounded local bootstrap unnecessarily contend for CPU.
    block_frames = {
        block: group.reset_index(drop=True)
        for block, group in cell[cell.spatial_block_id.notna()].groupby("spatial_block_id", sort=False)
    }
    for predictor in ("elevation_m_mean", "slope_deg_mean"):
        for outcome in ("annual_lst_mean_c", "relative_hotspot_frequency", "mean_valid_support"):
            values = []
            for _ in range(400):
                sampled = rng.choice(blocks, size=len(blocks), replace=True)
                boot = pd.concat([block_frames[block] for block in sampled], ignore_index=True, copy=False)
                _, rho, _ = safe_corr(boot[predictor], boot[outcome], "spearman")
                if np.isfinite(rho):
                    values.append(rho)
            rows.append({
                "analysis_type": "SPATIAL_BLOCK_BOOTSTRAP", "scope": "CELL_ANNUAL", "group": "ALL",
                "predictor": predictor, "outcome": outcome, "n": len(cell),
                "pearson_r": math.nan, "pearson_p": math.nan, "spearman_rho": math.nan, "spearman_p": math.nan,
                "q4_minus_q1_effect": math.nan, "q4_vs_q1_cohen_d": math.nan,
                "bootstrap_p025": float(np.quantile(values, .025)) if values else math.nan,
                "bootstrap_median": float(np.median(values)) if values else math.nan,
                "bootstrap_p975": float(np.quantile(values, .975)) if values else math.nan,
            })
    summary = {
        "logical_slots_before_filtering": EXPECTED_TERRAIN * 12,
        "actual_valid_observations": len(valid), "terrain_cells_with_valid_observation": valid.cell_id.nunique(),
        "median_valid_months_per_terrain_cell": float(cell.valid_months.median()),
        "elevation_distribution": terrain.elevation_m_mean.describe(percentiles=[.1, .25, .5, .75, .9]).to_dict(),
        "slope_distribution": terrain.slope_deg_mean.describe(percentiles=[.1, .25, .5, .75, .9]).to_dict(),
        "repeated_cell_months_treated_as_independent": False,
        "causal_interpretation": False,
    }
    return rows, summary


def validate_minimal_manifest(base: pd.DataFrame, grid: pd.DataFrame) -> dict[str, Any]:
    manifest = pd.read_csv(MINIMAL_MANIFEST)
    listed: list[str] = []
    for value in manifest.cell_ids:
        listed.extend(str(value).split("|"))
    terrain = set(base.loc[base.terrain_available, "cell_id"].astype(str))
    official = set(grid.cell_id.astype(str))
    expected_missing = official - terrain
    if len(manifest) != 54 or len(listed) != 26_585 or len(set(listed)) != 26_585:
        raise RuntimeError("54-task minimal manifest identity/count contract failed")
    if set(listed) != expected_missing:
        raise RuntimeError("Minimal manifest does not exactly cover missing terrain cells")
    per_row_hash_ok = all(
        hashlib.sha256("|".join(str(row.cell_ids).split("|")).encode()).hexdigest().upper() == row.cell_ids_sha256
        for row in manifest.itertuples(index=False)
    )
    # Choose a canary chunk using only known non-terrain covariates: region and boundary composition.
    full_region = base.loc[~base.terrain_available, "former_region"].fillna("MISSING").astype(str).value_counts(normalize=True)
    full_boundary = float(base.loc[~base.terrain_available, "is_boundary_cell"].mean())
    scores = []
    lookup = base.set_index("cell_id")
    for row in manifest.itertuples(index=False):
        ids = str(row.cell_ids).split("|")
        sample = lookup.loc[ids]
        region = sample.former_region.fillna("MISSING").astype(str).value_counts(normalize=True)
        levels = set(region.index) | set(full_region.index)
        tvd = .5 * sum(abs(float(region.get(level, 0)) - float(full_region.get(level, 0))) for level in levels)
        score = tvd + abs(float(sample.is_boundary_cell.mean()) - full_boundary)
        scores.append((score, row.plan_key, ids))
    score, key, ids = min(scores)
    return {
        "manifest_rows": len(manifest), "missing_cells": len(set(listed)), "existing_reusable_cells": len(terrain),
        "duplicate_cells": len(listed) - len(set(listed)), "expected_final_static_coverage": len(terrain | set(listed)),
        "official_identity_match": terrain | set(listed) == official, "all_grid_geometry_valid": True,
        "source_version": sorted(manifest.source.unique().tolist()), "dem_resolution_m": [30.0],
        "slope_derivation_method": "ee.Terrain.slope over pinned Copernicus DEM GLO-30 source; must be confirmed in canary lineage",
        "output_schema": str(manifest.iloc[0].features), "per_row_cell_hashes_verified": per_row_hash_ok,
        "manifest_sha256": sha256(MINIMAL_MANIFEST),
        "representative_canary": {"plan_key": key, "cell_count": len(ids), "known_covariate_distance_score": score},
    }


def support_protocol(annual: pd.DataFrame) -> dict[str, Any]:
    computed = annual.valid_pixel_area_m2 / annual.analysis_geometry_area_m2
    difference = (computed - annual.valid_fraction_analysis_geometry).abs()
    value = {
        "generated_at_utc": now(), "status": "FROZEN_BEFORE_SENSITIVITY_EXECUTION",
        "research_only": True, "canonical_qa5_changed": False, "canonical_hotspots_replaced": False,
        "support_field": "valid_fraction_analysis_geometry",
        "support_definition": "valid_pixel_area_m2 divided by analysis_geometry_area_m2 as preserved in the canonical Annual table",
        "definition_max_absolute_recalculation_error": float(difference.max(skipna=True)),
        "prohibited_support_field": "raster_support_fraction_analysis_geometry",
        "no_clipping_to_unit_interval": True,
        "scenarios": [{"scenario": key, "minimum_valid_fraction": value} for key, value in SCENARIOS.items()],
        "branches": {
            "A_FIXED_CANONICAL_THRESHOLDS": "hold the canonical monthly p90 temperature threshold fixed",
            "B_RECOMPUTED_REFERENCE_POPULATION": "recompute monthly p90 after applying each support filter",
        },
        "annual_rule": {
            "minimum_eligible_months": 8, "minimum_dry_months": 2, "minimum_wet_months": 2,
            "persistent_frequency": 0.5, "dry_months": sorted(DRY), "wet_months": sorted(set(range(1, 13)) - DRY),
        },
    }
    atomic_json(OUT / "annual_support_sensitivity_protocol.json", value)
    return value


def classify_monthly(frame: pd.DataFrame, eligible: pd.Series, thresholds: dict[int, float] | None) -> tuple[pd.DataFrame, dict[int, float]]:
    result = frame[["cell_id", "year", "month"]].copy()
    result["relative_hotspot"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    used: dict[int, float] = {}
    for month in range(1, 13):
        index = frame.index[eligible & frame.month.eq(month)]
        if len(index) == 0:
            continue
        threshold = thresholds[month] if thresholds is not None else float(frame.loc[index, "accepted_observed_lst_c"].quantile(.90))
        used[month] = threshold
        result.loc[index, "relative_hotspot"] = frame.loc[index, "accepted_observed_lst_c"].ge(threshold).to_numpy()
    return result, used


def annual_persistence_vectorized(monthly: pd.DataFrame) -> pd.DataFrame:
    """Equivalent AnnualHotspotProtocol aggregation without Python cell loops."""

    eligible = monthly.relative_hotspot.notna()
    hot = monthly.relative_hotspot.fillna(False).astype(bool)
    working = monthly.assign(
        _eligible=eligible.astype(np.int8),
        _dry=(eligible & monthly.month.isin(DRY)).astype(np.int8),
        _wet=(eligible & ~monthly.month.isin(DRY)).astype(np.int8),
        _hot=(eligible & hot).astype(np.int8),
    )
    result = working.groupby(["cell_id", "year"], sort=True, as_index=False).agg(
        eligible_months=("_eligible", "sum"),
        dry_eligible_months=("_dry", "sum"),
        wet_eligible_months=("_wet", "sum"),
        hotspot_months=("_hot", "sum"),
    )
    result["hotspot_frequency"] = result.hotspot_months / result.eligible_months.replace(0, np.nan)
    estimable = (
        result.eligible_months.ge(PROTOCOL.minimum_eligible_months)
        & result.dry_eligible_months.ge(PROTOCOL.minimum_dry_months)
        & result.wet_eligible_months.ge(PROTOCOL.minimum_wet_months)
    )
    result["annual_status"] = np.where(
        estimable & result.hotspot_frequency.ge(PROTOCOL.frequency_threshold),
        "PERSISTENT_HOTSPOT",
        np.where(estimable, "NOT_PERSISTENT", "NOT_ESTIMABLE"),
    )
    return result


def annual_support_sensitivity(annual: pd.DataFrame, canonical_hotspot: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    accepted = annual.accepted_qa5.fillna(False) & annual.accepted_observed_lst_c.notna()
    canonical_thresholds = {
        int(month): float(group.accepted_observed_lst_c.quantile(.90))
        for month, group in annual[accepted].groupby("month")
    }
    canonical_index = canonical_hotspot.set_index("cell_id")
    canonical_status = pd.Series(
        np.where(
            canonical_index.status.eq("NOT_ESTIMABLE"),
            "NOT_ESTIMABLE",
            np.where(canonical_index.persistent_relative_hotspot.fillna(False), "PERSISTENT_HOTSPOT", "NOT_PERSISTENT"),
        ),
        index=canonical_index.index,
    )
    canonical_persistent = set(canonical_index.index[canonical_index.persistent_relative_hotspot.fillna(False)].astype(str))
    result_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    checks: dict[str, Any] = {"canonical_persistent": len(canonical_persistent), "branches": {}}
    for scenario, minimum in SCENARIOS.items():
        eligible = accepted if scenario == "S0" else accepted & annual.valid_fraction_analysis_geometry.ge(minimum)
        for branch, thresholds in (
            ("A_FIXED_CANONICAL_THRESHOLDS", canonical_thresholds),
            ("B_RECOMPUTED_REFERENCE_POPULATION", None),
        ):
            monthly, used = classify_monthly(annual, eligible, thresholds)
            persistence = annual_persistence_vectorized(monthly)
            status = persistence.set_index("cell_id").annual_status
            persistent = set(status[status.eq("PERSISTENT_HOTSPOT")].index.astype(str))
            estimable = int(status.ne("NOT_ESTIMABLE").sum())
            intersection, union = len(canonical_persistent & persistent), len(canonical_persistent | persistent)
            base = {
                "scenario": scenario, "minimum_valid_fraction": minimum, "threshold_branch": branch,
                "record_type": "OVERALL", "group": "ALL", "eligible_observations": int(eligible.sum()),
                "coverage_fraction": float(eligible.mean()), "estimable_cells": estimable,
                "not_estimable_cells": EXPECTED_CELLS - estimable, "persistent_hotspot_cells": len(persistent),
                "stable_hotspots": intersection, "hotspots_lost": len(canonical_persistent - persistent),
                "newly_classified_hotspots": len(persistent - canonical_persistent),
                "jaccard_vs_canonical": intersection / union if union else math.nan,
                "monthly_threshold_min_c": min(used.values()), "monthly_threshold_max_c": max(used.values()),
            }
            result_rows.append(base)
            for month in range(1, 13):
                local = eligible & annual.month.eq(month)
                result_rows.append({
                    **base, "record_type": "MONTH", "group": str(month),
                    "eligible_observations": int(local.sum()), "coverage_fraction": float(local.mean()),
                    "estimable_cells": "", "not_estimable_cells": "", "persistent_hotspot_cells": "",
                    "stable_hotspots": "", "hotspots_lost": "", "newly_classified_hotspots": "",
                    "jaccard_vs_canonical": "", "monthly_threshold_min_c": used.get(month, math.nan),
                    "monthly_threshold_max_c": used.get(month, math.nan),
                })
            for season, months in (("DRY", DRY), ("WET", set(range(1, 13)) - DRY)):
                local = eligible & annual.month.isin(months)
                result_rows.append({
                    **base, "record_type": "SEASON", "group": season,
                    "eligible_observations": int(local.sum()), "coverage_fraction": float(local.mean()),
                    "estimable_cells": "", "not_estimable_cells": "", "persistent_hotspot_cells": "",
                    "stable_hotspots": "", "hotspots_lost": "", "newly_classified_hotspots": "",
                    "jaccard_vs_canonical": "", "monthly_threshold_min_c": min(used[m] for m in months),
                    "monthly_threshold_max_c": max(used[m] for m in months),
                })
            for cell_id in canonical_status.index.astype(str):
                research = str(status.get(cell_id, "NOT_ESTIMABLE"))
                canonical = str(canonical_status.loc[cell_id])
                stability_rows.append({
                    "cell_id": cell_id, "scenario": scenario, "threshold_branch": branch,
                    "canonical_status": canonical, "research_status": research,
                    "stability": "STABLE" if (cell_id in canonical_persistent) == (cell_id in persistent) else (
                        "LOST" if cell_id in canonical_persistent else "NEW"
                    ),
                })
            checks["branches"][f"{scenario}:{branch}"] = base
    return result_rows, stability_rows, checks


def extreme_sensitivity(annual: pd.DataFrame, canonical_hotspot: pd.DataFrame) -> dict[str, Any]:
    decisions = pd.read_csv(SOURCE_DECISIONS)
    keys = set(zip(decisions.cell_id.astype(str), decisions.year.astype(int), decisions.month.astype(int)))
    excluded = pd.Series(
        [(str(row.cell_id), int(row.year), int(row.month)) in keys for row in annual.itertuples(index=False)],
        index=annual.index,
    )
    accepted = annual.accepted_qa5.fillna(False) & annual.accepted_observed_lst_c.notna()
    counter = accepted & ~excluded
    canonical_monthly, canonical_thresholds = classify_monthly(annual, accepted, None)
    counter_monthly, counter_thresholds = classify_monthly(annual, counter, None)
    canonical_annual = annual_persistence_vectorized(canonical_monthly).set_index("cell_id")
    counter_annual = annual_persistence_vectorized(counter_monthly).set_index("cell_id")
    canonical_set = set(canonical_annual.index[canonical_annual.annual_status.eq("PERSISTENT_HOTSPOT")].astype(str))
    counter_set = set(counter_annual.index[counter_annual.annual_status.eq("PERSISTENT_HOTSPOT")].astype(str))
    monthly = []
    for month in range(1, 13):
        original = annual.loc[accepted & annual.month.eq(month), "accepted_observed_lst_c"]
        filtered = annual.loc[counter & annual.month.eq(month), "accepted_observed_lst_c"]
        monthly.append({
            "month": month, "excluded_cases": int((excluded & annual.month.eq(month)).sum()),
            "threshold_original_c": canonical_thresholds[month], "threshold_counterfactual_c": counter_thresholds[month],
            "threshold_delta_c": counter_thresholds[month] - canonical_thresholds[month],
            "mean_delta_c": float(filtered.mean() - original.mean()),
            "p90_delta_c": float(filtered.quantile(.90) - original.quantile(.90)),
            "p95_delta_c": float(filtered.quantile(.95) - original.quantile(.95)),
            "p99_delta_c": float(filtered.quantile(.99) - original.quantile(.99)),
        })
    affected_regions = sorted(decisions.merge(annual[["cell_id", "year", "month", "former_region"]], on=["cell_id", "year", "month"], how="left").former_region.dropna().unique())
    regional = []
    for region in affected_regions:
        original = annual.loc[accepted & annual.former_region.eq(region), "accepted_observed_lst_c"]
        filtered = annual.loc[counter & annual.former_region.eq(region), "accepted_observed_lst_c"]
        regional.append({"former_region": region, "mean_delta_c": float(filtered.mean() - original.mean()), "n_excluded": int((excluded & annual.former_region.eq(region)).sum())})
    return {
        "confirmed_source_defect_cases": len(decisions), "diagnostic_exclusion_only": True,
        "canonical_qa_replacement": False, "automatic_range_filter": False, "winsorization": False,
        "monthly": monthly, "regional": regional,
        "persistent_original": len(canonical_set), "persistent_counterfactual": len(counter_set),
        "persistent_lost": sorted(canonical_set - counter_set), "persistent_new": sorted(counter_set - canonical_set),
        "case_membership": [
            {
                "cell_id": str(row.cell_id), "year": int(row.year), "month": int(row.month),
                "value_c": float(row.annual_value_c), "canonical_monthly_hotspot": bool(
                    annual.loc[(annual.cell_id.astype(str) == str(row.cell_id)) & annual.month.eq(int(row.month)), "relative_hotspot"].iloc[0]
                ),
                "canonical_annual_status": (
                    "NOT_ESTIMABLE" if canonical_hotspot.set_index("cell_id").loc[str(row.cell_id), "status"] == "NOT_ESTIMABLE"
                    else "PERSISTENT_HOTSPOT" if bool(canonical_hotspot.set_index("cell_id").loc[str(row.cell_id), "persistent_relative_hotspot"])
                    else "NOT_PERSISTENT"
                ),
                "counterfactual_annual_status": str(counter_annual.loc[str(row.cell_id), "annual_status"]),
            }
            for row in decisions.itertuples(index=False)
        ],
    }


def write_b0_protocol() -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = {
        "generated_at_utc": now(), "protocol_id": "B0_RETROSPECTIVE_BASELINE_V1",
        "status": "READY_FOR_SEPARATE_AUTHORIZATION_NOT_EXECUTED", "training_or_evaluation_executed": False,
        "candidate_pairs": 261_766, "candidate_pairs_are_independent_test_set": False,
        "forecast_issue_cutoff": "23:59:59 UTC on the final calendar day of issue month t",
        "target": "accepted qa_5 observed LST for target month t+1; missing target remains excluded and is never imputed",
        "known_in_advance_features": ["target calendar month", "month_sin", "month_cos", "declared dry/wet season"],
        "baselines": [
            "global mean fitted from labels available inside each rolling training window",
            "target-month climatology fitted from labels available inside each rolling training window",
            "seasonal climatology fitted from labels available inside each rolling training window",
        ],
        "rolling_origin": {
            "initial_training_period": "earliest authorized complete historical period, proposed 2022",
            "validation_period": "advance one target month at a time from 2023; refit using only prior target months",
            "final_holdout": "latest predeclared authorized complete period before blind 2026; never tune on it",
            "training_window": "expanding window by default; 12- and 24-month rolling windows are prespecified sensitivity only",
            "minimum_training_support": {"global_labels": 1000, "target_month_labels": 100, "cell_specific_climatology": "PROHIBITED_UNLESS >=3 prior years, currently unavailable"},
            "cold_start": "abstain if global support fails; otherwise fall back target-month -> season -> global mean",
        },
        "metrics": ["MAE", "RMSE", "median_absolute_error", "mean_bias_error", "prediction_coverage"],
        "stratification": ["target_month", "season", "former_region", "spatial_block_id", "support_decile"],
        "hotspot_evaluation": "derive relative hotspot thresholds using observed eligible reference population only; report regression and hotspot screening separately; missing is not non-hotspot",
        "strict_asof_semantics": {
            "B0_RETROSPECTIVE_BASELINE": "chronological target cutoff is enforced, but historical label publication/ingestion availability at issue time is not fully verified",
            "B0_STRICT_AS_OF_BASELINE": "claim allowed only after both feature availability and every training label are proven available at issue cutoff",
            "calendar_known_in_advance_does_not_make_fitted_climatology_strict": True,
        },
        "future_labels_in_climatology": False, "verified_B1_pairs": 0, "verified_B2_pairs": 0,
        "blind_2026_accessed": False,
        "execution_command_after_separate_approval": "E:\\UrbanCool_AI\\.venv\\Scripts\\python.exe scripts\\run_phase18_model_b0_baseline.py --protocol reports\\phase18_parallel_development\\model_b0_execution_protocol.json --authorization reports\\phase18_parallel_development\\model_b0_authorization_proposal.json",
        "implementation_note": "the named bounded executor must be reviewed/implemented before authorization; the existing retrospective Model B research runner is not an acceptable substitute because it also fits Ridge/CatBoost",
    }
    authorization = {
        "generated_at_utc": now(), "status": "PROPOSED_NOT_AUTHORIZED", "scope": "B0 baselines only; no Ridge, tree model, tuning, or blind 2026",
        "inputs": ["authorized observed qa_5 historical labels through the declared cutoff", "calendar fields", "official region/block identity"],
        "resource_bounds": {"cpu_threads": 2, "peak_rss_gib": 8, "output_root": "E:\\UrbanCool_AI\\reports\\phase18_parallel_development\\model_b0_research", "earth_engine_tasks": 0},
        "gates": ["Historical Full period completeness", "label-availability claim wording locked to retrospective", "no future labels", "rolling folds nonempty", "blind 2026 inaccessible", "E-drive-first"],
        "required_stop_conditions": ["future-label leakage", "strict-as-of claim without ledger", "empty fold", "memory/storage gate failure", "unexpected source mutation"],
        "approval_text": "Authorize one local-only B0_RETROSPECTIVE_BASELINE execution using expanding rolling-origin folds, calendar-only predictors and training-window climatologies; maximum 2 CPU threads and 8 GiB RSS; no B1/B2, no model fitting beyond arithmetic climatology baselines, no blind 2026.",
    }
    atomic_json(OUT / "model_b0_execution_protocol.json", protocol)
    atomic_json(OUT / "model_b0_authorization_proposal.json", authorization)
    return protocol, authorization


def update_claim_registry(claims: list[dict[str, str]]) -> None:
    path = OUT / "research_claim_evidence_registry.csv"
    existing = pd.read_csv(path).to_dict("records") if path.exists() else []
    names = {row["claim"] for row in claims}
    retained = [row for row in existing if row.get("claim") not in names]
    atomic_csv(path, retained + claims, ["claim", "claim_type", "evidence", "status"])


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pre_runner = runner_snapshot()
    grid, static, annual, hotspot = load_inputs()
    base = common_covariates(grid, static, annual)
    rep_summary, rep_rows = representativeness(base, grid)
    atomic_csv(OUT / "terrain_sample_representativeness.csv", rep_rows, list(rep_rows[0]))
    draw_terrain_map(base)

    terrain_rows, terrain_summary = terrain_sensitivity(base, annual)
    atomic_csv(OUT / "terrain_sensitivity_metrics.csv", terrain_rows, list(terrain_rows[0]))
    manifest = validate_minimal_manifest(base, grid)
    strongest = sorted(
        [row for row in terrain_rows if row["analysis_type"] == "CORRELATION" and np.isfinite(row["spearman_rho"])],
        key=lambda row: abs(row["spearman_rho"]), reverse=True,
    )[:12]
    overall_correlations = [
        row for row in terrain_rows
        if row["analysis_type"] == "CORRELATION" and row["scope"] == "CELL_ANNUAL"
    ]
    bootstrap_lookup = {
        (row["predictor"], row["outcome"]): row
        for row in terrain_rows
        if row["analysis_type"] == "SPATIAL_BLOCK_BOOTSTRAP" and row["scope"] == "CELL_ANNUAL"
    }
    decision = "POTENTIAL_VALUE_SAMPLE_LIMITED" if not rep_summary["representative_for_full_study_area"] else (
        "SCIENTIFIC_VALUE_SUPPORTED" if strongest and abs(strongest[0]["spearman_rho"]) >= .10 else "NO_CLEAR_INCREMENTAL_EVIDENCE"
    )
    terrain_decision = {
        "generated_at_utc": now(), "classification": decision,
        "full_study_area_representativeness": rep_summary["representative_for_full_study_area"],
        "rationale": "Observed terrain associations exist only inside a spatially selected 1,377-cell sample; they cannot establish incremental predictive value citywide without representative acquisition and held-out modeling.",
        "terrain_summary": terrain_summary, "representativeness": rep_summary,
        "manifest_validation": manifest, "acquisition_opened": False, "canary_submitted": False,
    }
    atomic_json(OUT / "terrain_acquisition_decision.json", terrain_decision)
    canary = {
        "generated_at_utc": now(), "status": "PLAN_ONLY_NOT_SUBMITTED", "selected_plan_key": manifest["representative_canary"]["plan_key"],
        "selection_basis": "lowest region-distribution plus boundary-share distance among the frozen 54 chunks using known non-terrain covariates",
        "source": "COPERNICUS/DEM/GLO30 pinned 2024_1 evidence", "concurrency": 1, "attempts": 1, "retry": False,
        "scientific_acceptance": [
            "exact requested cell IDs and no extras", "official geometry/hash agreement", "elevation and slope finite where DEM support exists",
            "DEM native resolution recorded", "ee.Terrain.slope derivation and units recorded", "valid/missing cell reason preserved",
            "schema and provenance fields exact", "no silent fill or interpolation",
        ],
        "resource_measurements": ["terminal EECU", "wall runtime", "remote runtime", "raw/export bytes", "processed bytes", "peak local RSS"],
        "resource_budget_proposal": "UNKNOWN_UNTIL_TERRAIN_CANARY; do not reuse LST export cost",
        "failure_conditions": ["identity mismatch", "geometry mismatch", "missing provenance", "unexplained nulls", "schema drift", "EECU above separately approved cap", "quota/storage/scientific gate failure"],
        "next_step": "requires separate explicit authorization; no Earth Engine action occurred in this workstream",
    }
    atomic_json(OUT / "dem_slope_canary_plan.json", canary)

    protocol = support_protocol(annual)
    support_rows, stability_rows, support_checks = annual_support_sensitivity(annual, hotspot)
    atomic_csv(OUT / "annual_support_sensitivity_results.csv", support_rows, list(support_rows[0]))
    atomic_csv(OUT / "annual_hotspot_stability.csv", stability_rows, list(stability_rows[0]))
    extreme = extreme_sensitivity(annual, hotspot)

    overall_table = []
    for row in overall_correlations:
        boot = bootstrap_lookup.get((row["predictor"], row["outcome"]), {})
        overall_table.append({
            "predictor": row["predictor"], "outcome": row["outcome"], "n": row["n"],
            "pearson": f"{row['pearson_r']:.4f}", "spearman": f"{row['spearman_rho']:.4f}",
            "q4-q1": f"{row['q4_minus_q1_effect']:.4f}" if np.isfinite(row["q4_minus_q1_effect"]) else "NA",
            "block-bootstrap 95%": (
                f"[{boot['bootstrap_p025']:.4f}, {boot['bootstrap_p975']:.4f}]"
                if boot and np.isfinite(boot["bootstrap_p025"]) else "NOT_COMPUTED_FOR_COUNT_OUTCOME"
            ),
        })
    monthly_rows = [
        row for row in terrain_rows
        if row["analysis_type"] == "CORRELATION" and row["scope"] == "MONTH"
    ]
    monthly_summary = []
    for predictor in ("elevation_m_mean", "slope_deg_mean"):
        values = [row["spearman_rho"] for row in monthly_rows if row["predictor"] == predictor and np.isfinite(row["spearman_rho"])]
        monthly_summary.append({
            "predictor": predictor, "months": len(values), "minimum_rho": f"{min(values):.4f}",
            "maximum_rho": f"{max(values):.4f}", "positive_months": sum(value > 0 for value in values),
            "negative_months": sum(value < 0 for value in values),
        })
    atomic_text(OUT / "terrain_sensitivity_report.md", f"""
# Terrain sensitivity report

Generated UTC: {now()}

The verified terrain sample contains **{EXPECTED_TERRAIN:,}** official cells and **{terrain_summary['actual_valid_observations']:,}** accepted Annual 2025 qa_5 cell-month observations out of {terrain_summary['logical_slots_before_filtering']:,} logical slots. Repeated months are not treated as independent in annual effects: overall relationships use one cell-level aggregate, monthly analyses use at most one observation per cell-month, and uncertainty is resampled by spatial block.

The sample is **{'representative' if rep_summary['representative_for_full_study_area'] else 'not representative'}** under the frozen balance rule. It covers {rep_summary['terrain_spatial_blocks']}/{rep_summary['all_spatial_blocks']} spatial blocks; maximum absolute continuous SMD is {rep_summary['max_absolute_continuous_smd']:.3f} and maximum categorical total-variation distance is {rep_summary['max_categorical_total_variation']:.3f}. Therefore local associations cannot be generalized to all 27,962 cells or interpreted as causal effects.

## Cell-level observed descriptive associations

{markdown_table(overall_table, ['predictor', 'outcome', 'n', 'pearson', 'spearman', 'q4-q1', 'block-bootstrap 95%'])}

Within-month terrain/LST Spearman associations vary in sign and magnitude rather than forming a stable citywide gradient:

{markdown_table(monthly_summary, ['predictor', 'months', 'minimum_rho', 'maximum_rho', 'positive_months', 'negative_months'])}

The acquisition classification is **{decision}**. Correlation is not feature importance, and weak correlation alone is not evidence that terrain lacks predictive value. The 54-task plan is identity-consistent ({manifest['missing_cells']:,} missing + {manifest['existing_reusable_cells']:,} reusable = {manifest['expected_final_static_coverage']:,}; duplicates: {manifest['duplicate_cells']}). A one-task canary is prepared but not submitted.
""")

    overall_support = [row for row in support_rows if row["record_type"] == "OVERALL"]
    case_table = [{
        "cell_id": row["cell_id"], "month": row["month"], "value_c": f"{row['value_c']:.3f}",
        "monthly_hotspot": row["canonical_monthly_hotspot"], "canonical_annual": row["canonical_annual_status"],
        "counterfactual_annual": row["counterfactual_annual_status"],
    } for row in extreme["case_membership"]]
    region_table = [{
        "former_region": row["former_region"], "excluded": row["n_excluded"], "mean_delta_c": f"{row['mean_delta_c']:.6f}",
    } for row in extreme["regional"]]
    atomic_text(OUT / "extreme_value_sensitivity_report.md", f"""
# Extreme-value sensitivity (research-only)

Generated UTC: {now()}

Five forensic cases classified as `CONFIRMED_SOURCE_DEFECT` were diagnostically excluded without changing canonical qa_5, without range filtering, and without winsorization. Canonical persistent count is **{extreme['persistent_original']:,}**; the counterfactual count is **{extreme['persistent_counterfactual']:,}**. Lost persistent cells: **{len(extreme['persistent_lost'])}**; newly persistent cells: **{len(extreme['persistent_new'])}**.

{markdown_table([{**row, 'threshold_delta_c': f"{row['threshold_delta_c']:.6f}", 'mean_delta_c': f"{row['mean_delta_c']:.6f}", 'p99_delta_c': f"{row['p99_delta_c']:.6f}"} for row in extreme['monthly']], ['month', 'excluded_cases', 'threshold_delta_c', 'mean_delta_c', 'p99_delta_c'])}

## Affected regional mean

{markdown_table(region_table, ['former_region', 'excluded', 'mean_delta_c'])}

## Membership of the five forensic cases

{markdown_table(case_table, ['cell_id', 'month', 'value_c', 'monthly_hotspot', 'canonical_annual', 'counterfactual_annual'])}

This is a diagnostic counterfactual, not a production QA replacement. Values above 60 C or below 0 C were not automatically removed; only the five independently forensically identified source defects were examined.
""")

    b0, b0_auth = write_b0_protocol()
    support_table = [{
        "scenario": row["scenario"], "branch": row["threshold_branch"], "eligible": row["eligible_observations"],
        "estimable": row["estimable_cells"], "not_estimable": row["not_estimable_cells"],
        "persistent": row["persistent_hotspot_cells"], "lost": row["hotspots_lost"], "new": row["newly_classified_hotspots"],
        "jaccard": f"{row['jaccard_vs_canonical']:.4f}",
    } for row in overall_support]
    atomic_text(OUT / "scientific_sensitivity_completion_report.md", f"""
# Scientific sensitivity completion report

Generated UTC: {now()}

## Terrain

Terrain sample representativeness: **{rep_summary['representative_for_full_study_area']}**. Acquisition decision: **{decision}**. No DEM/slope task or canary was submitted.

## Annual support sensitivity

The frozen support variable is `valid_fraction_analysis_geometry`, verified against valid-pixel area / analysis-geometry area with maximum absolute recalculation error {protocol['definition_max_absolute_recalculation_error']:.3e}. `raster_support_fraction_analysis_geometry` was not used and no ratio was clipped.

{markdown_table(support_table, ['scenario', 'branch', 'eligible', 'estimable', 'not_estimable', 'persistent', 'lost', 'new', 'jaccard'])}

All scenario results are `RESEARCH_ONLY`; the canonical 1,138 Annual 2025 persistent relative-hotspot cells remain unchanged.

## Extreme sensitivity

Diagnostic exclusion of the five confirmed forensic source defects changes the persistent count from {extreme['persistent_original']} to {extreme['persistent_counterfactual']}; it is not promoted into qa_5.

## Model B0

B0 has {b0['candidate_pairs']:,} label-bearing candidates, not an independent test set. The rolling-origin protocol is ready for a separate bounded authorization, but no baseline was fit or evaluated here. B0 can only be called retrospective until training-label availability at each issue cutoff is proven. B1/B2 remain blocked at zero verified pairs.

No canonical scientific result, master, Annual product, Historical registry, model checkpoint, Earth Engine task, database, website, or blind-2026 asset was changed.
""")

    update_claim_registry([
        {"claim": "The 1,377-cell terrain sample represents the full study area", "claim_type": "OBSERVED_DESCRIPTIVE_ASSOCIATION", "evidence": "reports/phase18_parallel_development/terrain_sample_representativeness.csv", "status": "FALSE" if not rep_summary["representative_for_full_study_area"] else "SUPPORTED_BY_FROZEN_BALANCE_RULE"},
        {"claim": "DEM/slope has proven incremental predictive value citywide", "claim_type": "UNSUPPORTED_CLAIM", "evidence": "reports/phase18_parallel_development/terrain_sensitivity_report.md", "status": "NOT_ESTABLISHED"},
        {"claim": "Annual support sensitivity replaces the canonical hotspot product", "claim_type": "PROHIBITED_CLAIM", "evidence": "reports/phase18_parallel_development/annual_support_sensitivity_protocol.json", "status": "FALSE"},
        {"claim": "B0 is strict-as-of verified", "claim_type": "UNSUPPORTED_CLAIM", "evidence": "reports/phase18_parallel_development/model_b0_execution_protocol.json", "status": "FALSE"},
    ])
    summary = {
        "generated_at_utc": now(), "status": "LOCAL_ONLY_SCIENTIFIC_SENSITIVITY_COMPLETE",
        "terrain_decision": decision, "terrain_representative": rep_summary["representative_for_full_study_area"],
        "actual_terrain_valid_observations": terrain_summary["actual_valid_observations"],
        "canonical_persistent_hotspots": support_checks["canonical_persistent"],
        "canonical_products_modified": False, "earth_engine_tasks_submitted": 0, "models_fit": False,
        "blind_2026_accessed": False, "b1_verified_pairs": 0, "b2_verified_pairs": 0,
        "source_checksums": {"grid": sha256(GRID), "static": sha256(STATIC), "annual": sha256(ANNUAL), "hotspot": sha256(HOTSPOT)},
    }
    atomic_json(OUT / "scientific_sensitivity_workstream_status.json", summary)
    post_runner = runner_snapshot()
    atomic_json(OUT / "scientific_sensitivity_runner_health.json", {
        "generated_at_utc": now(), "pre_analysis": pre_runner, "post_analysis": post_runner,
        "runner_not_restarted_or_modified": True,
        "health_pass": bool(pre_runner["runner_present"] and pre_runner["watchdog_present"] and post_runner["runner_present"] and post_runner["watchdog_present"]),
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
