"""Prepare the local-only Phase-17 targeted QA recovery artifacts.

This command performs no Earth Engine request, submits no task, trains no
model, and never writes to the Phase-14 master or the locked 72-task pilot.
It stops at the supplemental Earth Engine approval gate.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyproj import Transformer

from src.data.phase17_qa_recovery import (
    LOGICAL_KEY,
    logical_key_audit,
    logical_key_series,
    select_unique_controls,
    weighted_area_fractions,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/phase17_data_recovery"
PILOT = ROOT / "data/pilot/phase17_data_recovery"
MASTER = ROOT / "data/full_city/master/grid_month_features.parquet"
MASTER_MANIFEST = ROOT / "data/full_city/master/phase14_master_manifest.json"
GRID = ROOT / "data/spatial/hcm_2025_grid_500m.parquet"
BOUNDARY = ROOT / "data/spatial/hcm_2025_boundary.geojson"
SEED = 20261125
EXPECTED_MASTER_SHA = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
NINE_CASES = [
    "1338_2357", "1335_2364", "1336_2363", "1334_2365", "1334_2366",
    "1338_2363", "1376_2345", "1378_2346", "1376_2346",
]
SIX_SCENES = [
    "LC08_125052_20220924", "LC09_125053_20221002", "LC09_125052_20221018",
    "LC09_125053_20221018", "LC09_125053_20230717", "LC08_125052_20250511",
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    temporary.replace(path)


def verify_master() -> str:
    actual = sha(MASTER)
    if actual != EXPECTED_MASTER_SHA:
        raise RuntimeError(f"Master checksum changed: {actual}")
    return actual


def source_line(path: Path, needle: str) -> int | None:
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if needle in line:
            return number
    return None


def build_controls() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    old = pd.read_csv(OUT / "target_control_cohort.csv", dtype={"cell_id": str})
    old_audit = logical_key_audit(old)
    duplicate = (
        old.groupby(LOGICAL_KEY, dropna=False).size().rename("multiplicity").reset_index()
        .sort_values(["multiplicity", "year", "month", "cell_id"], ascending=[False, True, True, True])
    )
    duplicate["is_duplicate_key"] = duplicate.multiplicity.gt(1)
    duplicate["legacy_control_rows"] = len(old)
    duplicate["legacy_unique_keys"] = old_audit["unique_key_count"]
    duplicate.to_csv(OUT / "control_duplicate_audit.csv", index=False, encoding="utf-8-sig")

    columns = [
        "cell_id", "year", "month", "former_region", "grid_col", "grid_row", "spatial_block_id",
        "lst_median_c", "lst_missing", "landsat_lst_scenes", "lst_obs_count", "lst_valid_pixel",
        "boundary_intersection_ratio", "export_tile_id", "remote_task_id",
    ]
    source = pq.read_table(MASTER, columns=columns).to_pandas(split_blocks=True, self_destruct=True)
    source["cell_id"] = source.cell_id.astype(str)
    outlier_keys = pd.read_csv(OUT / "target_forensic_audit.csv", usecols=LOGICAL_KEY, dtype={"cell_id": str})
    outliers = source.merge(outlier_keys, on=LOGICAL_KEY, how="inner", validate="one_to_one")
    corrected, sampling = select_unique_controls(source, outliers, seed=SEED)
    corrected["cohort"] = "CORRECTED_NORMAL_CONTROL_224_UNADJUDICATED"
    corrected["period"] = corrected.year.astype(str) + "-" + corrected.month.astype(str).str.zfill(2)
    corrected["temperature_quintile"] = corrected.pop("_temp_bin").astype(int) + 1
    corrected["valid_area_quartile"] = corrected.pop("_valid_bin").astype(int) + 1
    corrected["observation_quartile"] = corrected.pop("_obs_bin").astype(int) + 1
    corrected["boundary_intersection_band"] = corrected.pop("_boundary_bin").map({0: "LE_0_50", 1: "GT_0_50_LE_0_95", 2: "GT_0_95"})
    corrected["valid_area_proxy_fraction_of_full_cell"] = corrected.pop("_valid_area_proxy")
    corrected = corrected.drop(columns=["_temp_pct", "_key"], errors="ignore")
    corrected["control_ground_truth_status"] = "NOT_GROUND_TRUTH_NOT_ADJUDICATED"
    corrected["sampling_seed"] = SEED
    corrected["sampling_method"] = "DETERMINISTIC_STRATIFIED_WITHOUT_REPLACEMENT"
    corrected.to_csv(OUT / "corrected_target_control_cohort.csv", index=False, encoding="utf-8-sig")
    sampling.update({
        "generated_at_utc": now(),
        "legacy_control_audit": old_audit,
        "legacy_artifact_preserved": True,
        "legacy_artifact_sha256": sha(OUT / "target_control_cohort.csv"),
        "corrected_artifact_sha256": sha(OUT / "corrected_target_control_cohort.csv"),
        "period_counts": corrected.groupby(["year", "month"]).size().rename("count").reset_index().to_dict("records"),
        "region_counts": corrected.former_region.value_counts(dropna=False).rename_axis("former_region").reset_index(name="count").to_dict("records"),
        "valid_area_quartile_counts": corrected.valid_area_quartile.value_counts().sort_index().to_dict(),
        "observation_quartile_counts": corrected.observation_quartile.value_counts().sort_index().to_dict(),
        "temperature_quintile_counts": corrected.temperature_quintile.value_counts().sort_index().to_dict(),
        "manifest_change_reason": "External diagnostic proved the legacy 224-row control cohort contains only six unique logical keys. The supplemental cohort corrects sampling without altering the locked original manifest or evidence.",
    })
    dump(OUT / "corrected_control_sampling_report.json", sampling)
    return old, corrected, sampling


def external_findings(old: pd.DataFrame, corrected: pd.DataFrame) -> None:
    findings = [
        ("F01", "CONFIRMED", "Legacy controls contain 224 rows but only six unique cell-month keys."),
        ("F02", "CONFIRMED_FIXED", "Legacy validator checked row count only; corrected validator checks uniqueness, overlap, cardinality and strata."),
        ("F03", "CONFIRMED", "Q2/Q3 have zero valid monthly outputs before minimum-observation adjudication."),
        ("F04", "CONFIRMED", "Current ERA5 feature is an all-hour monthly mean, not scene-aligned."),
        ("F05", "CONFIRMED_BLOCKER", "Existing artifacts contain no native pixel arrays/masks/stacks."),
        ("F06", "CONFIRMED", "All nine unresolved July-2023 cases are boundary cells."),
        ("F07", "RESOLVED_CONTRACT_MISMATCH", "Master used boundary-clipped geometry; Phase-17 forensic runner used full grid WKB."),
        ("F08", "CONFIRMED_RISK", "unmask(0) does not by itself establish an explicit full-analysis-geometry denominator."),
        ("F09", "CONFIRMED", "Six anomalous source scenes are traceable; physical cause remains unresolved without pixels."),
        ("F10", "CONFIRMED", "No ST_B10 scale/offset bug identified."),
    ]
    dump(OUT / "external_diagnostic_findings.json", {
        "generated_at_utc": now(),
        "diagnostic_package_sha256": "1D4235305EF15A21292A9BC545D7829463E4DD8ACD9FED3931E48D793EF03E0C",
        "findings": [{"id": key, "status": status, "finding": finding} for key, status, finding in findings],
        "legacy_control": logical_key_audit(old),
        "corrected_control": logical_key_audit(corrected),
        "source_data_changed": False,
        "master_changed": False,
    })


def geometry_audit() -> pd.DataFrame:
    grid = gpd.read_parquet(GRID)
    boundary = gpd.read_file(BOUNDARY).to_crs(grid.crs).geometry.iloc[0]
    rows = grid[grid.cell_id.astype(str).isin(NINE_CASES)].copy()
    rows["cell_id"] = rows.cell_id.astype(str)
    rows["full_geometry_area_m2_measured"] = rows.geometry.area
    rows["clipped_geometry"] = rows.geometry.intersection(boundary)
    rows["clipped_geometry_area_m2_measured"] = rows.clipped_geometry.area
    rows["full_geometry_wkb_sha256"] = rows.geometry.map(lambda geometry: hashlib.sha256(geometry.wkb).hexdigest().upper())
    rows["clipped_geometry_wkb_sha256"] = rows.clipped_geometry.map(lambda geometry: hashlib.sha256(geometry.wkb).hexdigest().upper())
    transformer = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    rows["centroid_lon_wgs84"], rows["centroid_lat_wgs84"] = transformer.transform(rows.geometry.centroid.x, rows.geometry.centroid.y)

    forensic = pd.read_csv(OUT / "target_forensic_audit.csv", dtype={"cell_id": str})
    forensic = forensic[(forensic.year == 2023) & (forensic.month == 7) & forensic.cell_id.isin(NINE_CASES)]
    columns = ["cell_id", "year", "month", "lst_median_c", "lst_q0_c", "q0_reproduction_absolute_error_c", "retrieved_extreme_scene_ids"]
    comparison = rows.merge(forensic[columns], on="cell_id", how="left", validate="one_to_one")
    comparison["factor_A_original_master_geometry_mask_c"] = comparison.lst_median_c
    comparison["factor_B_full_cell_original_mask_c"] = np.nan
    comparison["factor_C_boundary_clipped_original_mask_c"] = np.nan
    comparison["factor_D_phase17_q0_full_cell_c"] = comparison.lst_q0_c
    comparison["factor_B_status"] = "NOT_EXECUTED_REQUIRES_PIXEL_EVIDENCE"
    comparison["factor_C_status"] = "NOT_EXECUTED_REQUIRES_PIXEL_EVIDENCE"
    comparison["geometry_hypothesis_status"] = "NOT_CONFIRMED_REQUIRES_CONTROLLED_GEE_FACTORIAL"
    comparison = comparison.drop(columns=["geometry", "clipped_geometry"])
    comparison.to_csv(OUT / "july_2023_geometry_comparison.csv", index=False, encoding="utf-8-sig")

    phase13_grid = ROOT / "scripts/ee_fixed_grid.py"
    phase13_features = ROOT / "src/data/phase10_components.py"
    phase17_runner = ROOT / "scripts/resume_phase17_gee_pilot.py"
    contract = {
        "generated_at_utc": now(),
        "status": "ACTUAL_PHASE13_GEOMETRY_CONTRACT_VERIFIED_LOCAL_SOURCE_AND_ARTIFACTS",
        "phase13_actual_pipeline": {
            "scheduler": "scripts/manage_phase13_full_city.py",
            "export_graph": "src/data/phase11_export_safe.py -> src/data/phase11_features.py -> src/data/phase10_components.py",
            "geometry_adapter": str(phase13_grid.relative_to(ROOT)),
            "full_cell_geometry_source": "data/spatial/hcm_2025_grid_500m.parquet",
            "analysis_geometry": "full fixed-origin 500 m square intersected with hcm_2025_boundary in EPSG:32648",
            "geometry_code_line": source_line(phase13_grid, "geometry = row.geometry.intersection(boundary)"),
            "crs": "EPSG:32648",
            "crs_transform": "No explicit crsTransform retained; reduceRegions used EPSG:32648 and scale=30.",
            "scene_selection": "Merged Landsat 8/9 Collection 2 Tier 1 L2; month/filterBounds; PROCESSING_LEVEL=L2SP for LST.",
            "mask": "QA_PIXEL bits 0..5 clear and QA_RADSAT==0; no explicit ST_B10>0 in master graph.",
            "temporal_aggregation": "per-pixel calendar-month median",
            "spatial_aggregation": "arithmetic mean over unmasked raster samples intersecting the boundary-clipped polygon",
            "target_code_line": source_line(phase13_features, "lst.median()"),
            "reducer_code_line": source_line(ROOT / "src/data/phase11_features.py", "reduceRegions(grid, ee.Reducer.mean(), 30"),
            "monthly_area_property": "boundary_intersection_m2 copied to area_m2",
        },
        "phase17_forensic_geometry": {
            "status": "MISMATCH_CONFIRMED",
            "geometry": "full grid_catalog WKB transformed to EPSG:4326; no boundary intersection",
            "code_line": source_line(phase17_runner, "grid = gpd.read_parquet(GRID_PATH)"),
            "effect": "Potentially material only for boundary cells; actual causal contribution is not quantified without controlled pixel rerun.",
        },
        "nine_case_summary": {
            "rows": int(len(comparison)),
            "all_boundary_ratio_lt_1": bool(comparison.boundary_intersection_ratio.lt(1).all()),
            "min_boundary_ratio": float(comparison.boundary_intersection_ratio.min()),
            "max_boundary_ratio": float(comparison.boundary_intersection_ratio.max()),
            "original_vs_phase17_q0_mae_c": float(comparison.q0_reproduction_absolute_error_c.mean()),
            "original_vs_phase17_q0_max_abs_error_c": float(comparison.q0_reproduction_absolute_error_c.max()),
            "geometry_hashes_recorded": True,
        },
        "factorial_design": {
            "A": "exact original boundary-clipped master geometry + original QA mask",
            "B": "full-cell geometry + original QA mask",
            "C": "boundary-clipped geometry + original QA mask (independent reproduction of A)",
            "D": "Phase-17 Q0 full-cell geometry + Q0 mask including ST_B10>0",
            "fixed_components": ["scene IDs", "source product version", "projection", "scale", "temporal aggregation", "spatial reducer"],
            "status": "FROZEN_NOT_EXECUTED_PENDING_SUPPLEMENTAL_GEE_APPROVAL",
        },
        "causal_conclusion": "Geometry mismatch is a verified contract difference, but it is not confirmed as the cause of nine residuals until A/B/C/D is executed on source pixels.",
    }
    dump(OUT / "geometry_contract_audit.json", contract)
    return comparison


def denominator_audit() -> None:
    cases = {
        "full_scene_coverage": weighted_area_fractions([25, 25, 25, 25], [1, 1, 1, 1], [1, 1, 1, 1], analysis_geometry_area_m2=100),
        "partial_scene_coverage": weighted_area_fractions([25, 25, 25, 25], [1, 1, 0, 0], [1, 0, 0, 0], analysis_geometry_area_m2=100),
        "empty_coverage": weighted_area_fractions([25, 25, 25, 25], [0, 0, 0, 0], [0, 0, 0, 0], analysis_geometry_area_m2=100),
        "boundary_clipped_geometry": weighted_area_fractions([25, 20, 5], [1, 1, 1], [1, 0, 1], analysis_geometry_area_m2=50),
        "masked_pixels": weighted_area_fractions([40, 30, 30], [1, 1, 1], [1, 0, 0], analysis_geometry_area_m2=100),
        "zero_valid_pixels": weighted_area_fractions([50, 50], [1, 1], [0, 0], analysis_geometry_area_m2=100),
    }
    assertions = {
        "full_scene_fraction_is_one": cases["full_scene_coverage"]["valid_fraction_of_analysis_geometry"] == 1,
        "partial_geometry_fraction": cases["partial_scene_coverage"]["valid_fraction_of_analysis_geometry"] == 0.25,
        "partial_covered_fraction": cases["partial_scene_coverage"]["valid_fraction_of_scene_covered_area"] == 0.5,
        "empty_covered_denominator_is_null": cases["empty_coverage"]["valid_fraction_of_scene_covered_area"] is None,
        "boundary_weighting_exact": cases["boundary_clipped_geometry"]["valid_fraction_of_analysis_geometry"] == 0.6,
        "zero_valid_is_zero": cases["zero_valid_pixels"]["valid_fraction_of_analysis_geometry"] == 0,
    }
    dump(OUT / "valid_area_denominator_audit.json", {
        "generated_at_utc": now(),
        "status": "CURRENT_DENOMINATOR_AMBIGUOUS_CORRECTED_CONTRACT_AND_SYNTHETIC_TESTS_PASS",
        "current_code": "obs.gte(minimum).unmask(0) and mask.unmask(0), then reduceRegions(mean)",
        "finding": "Earth Engine unmask(value) defaults to sameFootprint=true. It replaces masked pixels inside the input footprint but does not prove expansion to all of the analysis geometry. A reducer mean therefore does not provide an auditable full-geometry area denominator by itself.",
        "official_semantics_references": [
            "https://developers.google.com/earth-engine/apidocs/ee-image-unmask",
            "https://developers.google.com/earth-engine/guides/reducers_reduce_region",
            "https://developers.google.com/earth-engine/guides/reducers_weighting",
        ],
        "required_definitions": {
            "full_cell_area_m2": "area of nominal fixed-origin 500 m square",
            "clipped_cell_area_m2": "area of full cell intersected with study boundary",
            "analysis_geometry_area_m2": "explicit geometry selected by the target contract",
            "scene_covered_area_m2": "sum pixelArea overlap where the scene source footprint covers the analysis geometry",
            "valid_observation_area_m2": "sum pixelArea overlap where source footprint and QA-valid mask are both true",
            "valid_fraction_of_analysis_geometry": "valid_observation_area_m2 / analysis_geometry_area_m2",
            "valid_fraction_of_scene_covered_area": "valid_observation_area_m2 / scene_covered_area_m2; null when scene coverage is zero",
        },
        "proposed_earth_engine_pattern": [
            "Build explicit analysis geometry (full or boundary-clipped by contract).",
            "Use ee.Image.pixelArea().updateMask(scene_footprint_mask) and reduceRegion(sum) for scene_covered_area_m2.",
            "Use ee.Image.pixelArea().updateMask(scene_footprint_mask.And(valid_mask)) and reduceRegion(sum) for valid_observation_area_m2.",
            "Use geometry.area(maxError, projection) for analysis_geometry_area_m2 and retain numerator/denominators separately.",
            "Use a fixed projection/crsTransform and retain native pixel coordinates for forensic exports.",
        ],
        "partial_pixel_policy": "Earth Engine weighted reducers include pixels with approximately >=1/256 regional overlap and quantize intersection weights to 8-bit fractions; mask and regional overlap jointly affect weights. pixelArea sums must use a fixed projection and the same explicit geometry. For the nine forensic cases, export native pixel coordinates/masks and independently intersect pixel polygons with the analysis geometry when exact vector overlap evidence is required.",
        "synthetic_test_scope": "Local arithmetic reference using supplied exact overlap areas; it validates denominator logic but does not claim to reproduce Earth Engine's 8-bit regional-weight quantization.",
        "synthetic_cases": cases,
        "synthetic_assertions": assertions,
        "synthetic_test_status": "PASS" if all(assertions.values()) else "FAIL",
        "difference_from_current_q0_q3": "NOT_MEASURED_NO_PIXEL_FOOTPRINT_EVIDENCE; source columns were not overwritten.",
    })


def qa_contract() -> None:
    dump(OUT / "qa_factorial_experiment_contract.json", {
        "generated_at_utc": now(),
        "status": "NOT_EXECUTED_PENDING_SUPPLEMENTAL_GEE_APPROVAL",
        "preserve_original_profiles": ["Q0", "Q1", "Q2", "Q3"],
        "development_data": "Representative 2022-2024 pilot scenes and corrected unique controls; threshold development only.",
        "held_out_data": "Independent pre-2025 scenes frozen before threshold evaluation; no scene overlap with development.",
        "forensic_only": "Two 2025-05 cases are adjudication-only and prohibited from threshold selection.",
        "stage_1_one_factor_at_a_time": {
            "fixed_minimum_observations": 1,
            "experiments": {
                "base": ["Q0 base mask"],
                "st_qa_max_k": [1, 2, 3, 4, 5, 6, 8, 10],
                "st_cdist_min_km": [0, 0.1, 0.25, 0.5, 1, 2],
                "st_emsd_max": [0.01, 0.02, 0.03, 0.05, 0.08],
                "st_emis_and_missing_quality_bands": "evaluated separately as hard-invalidity versus soft-confidence evidence",
            },
        },
        "stage_2_combinations": "Only combinations supported by dominant-rejection analysis; no large Cartesian grid.",
        "stage_3_minimum_observations": [1, 2, 3],
        "required_outputs": [
            "pixel counts", "pixel-area retention", "cell-scene retention", "cell-month retention",
            "rejection overlap", "corrected control retention", "anomalous pixel retention",
            "target stability", "seasonal representativeness", "geographic representativeness",
        ],
        "selection_rules": [
            "Do not select solely for high coverage.",
            "Do not select solely because outliers disappear.",
            "Controls are not ground truth.",
            "Held-out scenes cannot participate in threshold selection.",
        ],
        "priority_scene": "LC09_125053_20221002",
        "six_scene_investigation": SIX_SCENES,
        "claim": "No QA threshold selected and no accuracy claim made.",
    })


def supplemental_manifest(corrected: pd.DataFrame) -> None:
    corrected_path = OUT / "corrected_target_control_cohort.csv"
    outlier_path = OUT / "target_forensic_audit.csv"
    task_rows: list[dict[str, Any]] = []
    for year, month in [(2022, 9), (2022, 10), (2023, 7), (2025, 5)]:
        task_rows.append({
            "task_key": f"P17SUP_AGG_{year}_{month:02d}",
            "role": "FORENSIC_AGGREGATE" if year == 2025 else "DEVELOPMENT_AND_FORENSIC_AGGREGATE",
            "year": year, "month": month,
            "cohorts": ["OUTLIER_224", "CORRECTED_UNIQUE_CONTROL_224"],
            "output": "per-filter pixel counts, pixelArea sums, histograms, cell-scene and cell-month aggregates",
            "pixel_export": False,
            "status": "PLANNED_NOT_SUBMITTED_APPROVAL_REQUIRED",
        })
    for scene in SIX_SCENES:
        year = int(scene[-8:-4])
        role = "FORENSIC_2025_ADJUDICATION_ONLY" if year == 2025 else "FORENSIC_PIXEL_TRACE"
        task_rows.append({
            "task_key": f"P17SUP_PIXEL_{scene}", "role": role, "scene_id": scene,
            "regions": "Only affected outlier/control polygons; July scene includes the nine geometry cases.",
            "output": "native pixel rows with source masks, coordinates, projection and requested thermal/QA bands",
            "pixel_export": True,
            "status": "PLANNED_NOT_SUBMITTED_APPROVAL_REQUIRED",
        })
    task_rows.extend([
        {
            "task_key": "P17SUP_QA_DEVELOPMENT_2022_2024", "role": "QA_THRESHOLD_DEVELOPMENT",
            "scene_selection": "Representative pilot scenes from 2022-2024, frozen by season/region/coverage before inspecting factorial results.",
            "output": "server-side OFAT histograms and retention summaries; minimal canary pixel samples only",
            "pixel_export": "CANARY_ONLY", "status": "PLANNED_NOT_SUBMITTED_APPROVAL_REQUIRED",
        },
        {
            "task_key": "P17SUP_QA_HELDOUT_PRE2025", "role": "INDEPENDENT_QA_EVALUATION",
            "scene_selection": "Independent pre-2025 scenes with zero scene-id overlap with development; list frozen after approval and before evaluation.",
            "output": "locked-profile retention/stability summaries; no threshold tuning",
            "pixel_export": False, "status": "PLANNED_NOT_SUBMITTED_APPROVAL_REQUIRED",
        },
    ])
    manifest = {
        "manifest_version": "phase17-targeted-qa-supplemental-1",
        "generated_at_utc": now(),
        "status": "APPROVAL_REQUIRED_NOT_SUBMITTED",
        "project": "urbancool-ai-huit-2026",
        "original_locked_manifest_preserved": True,
        "original_72_tasks_rerun": False,
        "supplemental_logical_task_count": len(task_rows),
        "input_artifacts": {
            "corrected_controls": {"path": str(corrected_path.relative_to(ROOT)), "rows": len(corrected), "unique_keys": corrected[LOGICAL_KEY].drop_duplicates().shape[0], "sha256": sha(corrected_path)},
            "outliers": {"path": str(outlier_path.relative_to(ROOT)), "rows": 224, "unique_keys": 224, "sha256": sha(outlier_path)},
            "geometry_cases": NINE_CASES,
        },
        "requested_bands": [
            "ST_B10", "QA_PIXEL", "QA_RADSAT", "ST_QA", "ST_CDIST", "ST_EMIS", "ST_EMSD",
            "ST_ATRAN", "ST_TRAD", "ST_URAD", "ST_DRAD", "source band masks",
        ],
        "required_metadata": [
            "system:id", "system:time_start", "PROCESSING_LEVEL", "SPACECRAFT_ID",
            "native projection", "native pixel coordinates", "source product version",
        ],
        "server_side_first": "Export histograms/filter counts/monthly composites for cohorts; export native pixels only for six forensic scenes and small canaries.",
        "forbidden": ["full-scene raster export", "full-city task", "2026 blind target access", "model training", "master mutation"],
        "tasks": task_rows,
        "submission_authorized": False,
    }
    dump(OUT / "supplemental_gee_manifest.json", manifest)

    prior = json.loads((OUT / "resource_usage_report.json").read_text(encoding="utf-8"))
    per_task = prior["batch_eecu_usage_seconds_successful"] / prior["logical_tasks_completed"]
    dump(OUT / "supplemental_resource_estimate.json", {
        "generated_at_utc": now(),
        "status": "ESTIMATE_ONLY_NO_TASK_SUBMITTED",
        "logical_tasks": len(task_rows),
        "expected_remote_attempts": {"minimum": len(task_rows), "bounded_maximum": len(task_rows) * 3},
        "historical_phase17_successful_eecu_seconds_per_task": per_task,
        "estimated_eecu_seconds": {"low": round(per_task * len(task_rows) * 0.5, 1), "central": round(per_task * len(task_rows), 1), "high": round(per_task * len(task_rows) * 2.5, 1)},
        "estimated_download_storage_mb": {"low": 25, "central": 90, "high": 250},
        "estimated_asset_storage_mb": {"low": 10, "central": 60, "high": 180},
        "local_peak_ram_gb": {"low": 1, "high": 4},
        "basis": "Scaled from measured 72-task Phase-17 EECU usage; supplemental aggregate tasks are smaller, while six native-pixel forensic exports add uncertainty.",
        "quota_check_required_at_approval": True,
        "estimate_not_measurement": True,
    })


def era5_contract() -> None:
    dump(OUT / "era5_scene_alignment_contract.json", {
        "generated_at_utc": now(),
        "status": "SCHEMA_AND_PILOT_PLAN_ONLY_NO_RETRIEVAL",
        "current_monthly_baseline": "Retain current ERA5-Land hourly all-month state mean and accumulation sums; label explicitly as monthly baseline, not scene-aligned.",
        "use_cases": {
            "scene_level_clear_sky_lst": {
                "join_key": "Landsat acquisition_datetime_utc",
                "alignment": "nearest ERA5 valid hour in UTC, with optional linear interpolation between bracketing state fields; store time difference",
                "operational_constraint": "Only use acquisition time if it is available in the intended inference workflow.",
            },
            "monthly_clear_sky_composite": {
                "alignment": "Aggregate ERA5 at Landsat clear-sky acquisition hours and retain the all-hour monthly baseline separately.",
                "target_contract": "Must remain pixel temporal median then clipped-polygon spatial mean; do not silently substitute scene-mean median.",
            },
        },
        "scene_schema": [
            "cell_id", "landsat_scene_id", "landsat_acquisition_datetime_utc", "era5_valid_time_utc",
            "era5_alignment_method", "era5_time_difference_minutes", "local_datetime_asia_bangkok",
            "skin_temperature_c", "air_temperature_2m_c", "dewpoint_temperature_2m_c",
            "wind10m_ms", "surface_solar_radiation_interval_j_m2", "soil_water_layer1",
            "precipitation_interval_m", "era5_native_pixel_x", "era5_native_pixel_y",
        ],
        "accumulation_semantics": "Use hourly interval accumulation fields for the selected interval/window; never average cumulative totals as state variables. Store units, interval start/end and sum rule.",
        "supplemental_task_dependency": "Included in aggregate/development tasks only after manifest approval.",
        "accuracy_claim": "NONE",
    })


def readiness(master_sha: str, sampling: dict) -> None:
    readiness = {
        "generated_at_utc": now(),
        "phase": 17,
        "status": "LOCAL_RECOVERY_COMPLETE_SUPPLEMENTAL_GEE_APPROVAL_REQUIRED",
        "gates": {
            "A_control_sampling_and_validator": "PASS",
            "B_geometry_contract_and_supplemental_design": "PASS_WITH_CAUSAL_HYPOTHESIS_UNTESTED",
            "C_pixel_evidence_and_qa_selection": "BLOCKED_PENDING_USER_APPROVAL_AND_GEE_EXECUTION",
            "D_target_quality_and_modeling_protocol": "BLOCKED_ON_GATE_C",
        },
        "controls": {"rows": sampling["row_count"], "unique_keys": sampling["unique_key_count"], "ground_truth": False},
        "master_sha256": master_sha,
        "master_unchanged": True,
        "qa_blocker": "No profile is selected. Current Q2/Q3 collapse and historical QA metrics used a duplicated control denominator.",
        "nine_geometry_cases": "Geometry contract difference confirmed; causal contribution not measured.",
        "supplemental_tasks_proposed": 12,
        "supplemental_tasks_submitted": 0,
        "next_action": "User approval of supplemental_gee_manifest.json; do not execute before approval.",
        "phase18_started": False,
        "models_trained": 0,
    }
    dump(OUT / "qa_recovery_readiness.json", readiness)

    project_path = OUT / "project_readiness_update.json"
    project = json.loads(project_path.read_text(encoding="utf-8"))
    project.update({
        "status": "PILOT_COMPLETED_TARGETED_QA_RECOVERY_AT_APPROVAL_GATE",
        "full_city_expansion": "NOT_APPROVED",
        "blocking_issue": readiness["qa_blocker"],
        "targeted_qa_recovery": readiness,
        "updated_at_utc": now(),
    })
    dump(project_path, project)

    modeling_path = OUT / "modeling_readiness.json"
    modeling = json.loads(modeling_path.read_text(encoding="utf-8"))
    modeling.update({
        "status": "BLOCKED_PENDING_TARGET_QA_RECOVERY",
        "qa_contract_ready": False,
        "independent_evaluation_ready": False,
        "targeted_qa_recovery_gate": "SUPPLEMENTAL_GEE_APPROVAL_REQUIRED",
        "model_trained": False,
        "updated_at_utc": now(),
    })
    dump(modeling_path, modeling)


def update_main_report(master_sha: str) -> None:
    path = OUT / "phase17_data_recovery_report.md"
    text = path.read_text(encoding="utf-8")
    marker = "## Targeted QA recovery after external diagnostic audit"
    if marker in text:
        text = text.split(marker, 1)[0].rstrip() + "\n\n"
    addition = f"""{marker}

Status: **LOCAL RECOVERY COMPLETE; SUPPLEMENTAL EARTH ENGINE APPROVAL REQUIRED.**

- The legacy control artifact remains unchanged: 224 rows represent only 6 unique cell-month controls. Historical Q1-Q3 control rejection therefore describes 224 records, not 224 independent controls.
- `corrected_target_control_cohort.csv` contains 224 unique controls selected without replacement, with no outlier overlap. These controls are not ground truth.
- The actual Phase-13 target used the 500 m cell intersected with the study boundary. The Phase-17 forensic runner used full-cell WKB. This contract mismatch is confirmed, but it is not yet proven to cause the nine July-2023 residuals.
- The current `unmask(0)`-based valid fraction has no explicit analysis-geometry area denominator. A pixelArea-based numerator/denominator contract and synthetic tests are now frozen; real deltas remain unmeasured.
- A 12-task supplemental manifest is prepared but no task has been submitted. Gate C requires native-pixel evidence and user approval.
- Q0-Q3 remain unchanged; no replacement QA threshold was selected. No model was trained and Phase 18 was not started.
- Master SHA-256 remains `{master_sha}`.
"""
    path.write_text(text + addition, encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    before = verify_master()
    old, corrected, sampling = build_controls()
    external_findings(old, corrected)
    geometry_audit()
    denominator_audit()
    qa_contract()
    supplemental_manifest(corrected)
    era5_contract()
    readiness(before, sampling)
    update_main_report(before)
    after = verify_master()
    result = {
        "status": "PASS_LOCAL_RECOVERY_SUPPLEMENTAL_APPROVAL_REQUIRED",
        "master_sha256_before": before,
        "master_sha256_after": after,
        "master_unchanged": before == after,
        "legacy_control": logical_key_audit(old),
        "corrected_control": logical_key_audit(corrected),
        "supplemental_tasks_proposed": 12,
        "supplemental_tasks_submitted": 0,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
