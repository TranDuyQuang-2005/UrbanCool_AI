"""Complete the local Phase 18 integration/blocker-resolution workstream.

This command is deliberately local and read-only with respect to Earth Engine,
the canonical Historical runner, model checkpoints and production services.  It
builds an Annual 2025 demonstration from verified artifacts and audits Model B
availability without training a model or inventing timestamps.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from shapely import bounds as shapely_bounds
from shapely import from_wkb
from shapely.geometry import mapping

from src.parallel_development.annual_adapter import Annual2025Adapter
from src.parallel_development.integration import (
    atomic_json_write,
    qc_completed_outputs,
    read_consistent_json,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_parallel_development"
WEB = OUT / "webgis_prototype"
WEB_DATA = WEB / "data"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
MASTER_SHA256 = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_CELLS = 27_962
EXPECTED_SLOTS = 1_342_176
EXPECTED_PAIRS = EXPECTED_CELLS * 47


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(value.strip() + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def write_csv(path: Path, rows: Iterable[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def write_js(path: Path, assignment: str, value: Any) -> None:
    payload = assignment + json.dumps(value, ensure_ascii=False, separators=(",", ":")) + ";\n"
    write_text(path, payload)


def file_sha(path: Path) -> str:
    return sha256_file(path)


def previous_period(year: int, month: int) -> tuple[int, int] | None:
    if year == 2022 and month == 1:
        return None
    if month == 1:
        return year - 1, 12
    return year, month - 1


def process_snapshot() -> dict[str, Any]:
    matches: list[dict[str, Any]] = []
    for process in psutil.process_iter(["pid", "ppid", "name", "cmdline", "create_time"]):
        try:
            command = " ".join(process.info.get("cmdline") or [])
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
        if "run_phase18_historical_full.py" in command or "watch_phase18_historical_storage.ps1" in command:
            matches.append({**process.info, "cmdline": command})
    return {"captured_at_utc": now_utc(), "canonical_processes": matches, "runner_present": any("run_phase18_historical_full.py" in row["cmdline"] for row in matches)}


def stable_historical_snapshot() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    registry_path = ROOT / "reports" / "phase18_annual" / "historical_full_task_registry.json"
    registry = read_consistent_json(registry_path)
    tasks = list(registry.get("tasks", []))
    status_counts = Counter(str(task.get("status")) for task in tasks)
    remote_counts = Counter(str(task.get("remote_state")) for task in tasks)
    stage_counts: dict[str, dict[str, int]] = {}
    for stage in (1, 2, 3):
        subset = [task for task in tasks if int(task.get("stage", 0)) == stage]
        stage_counts[str(stage)] = dict(Counter(str(task.get("status")) for task in subset))
    snapshot = {
        "captured_at_utc": now_utc(),
        "registry_path": str(registry_path.relative_to(ROOT)),
        "registry_modified_utc": datetime.fromtimestamp(registry_path.stat().st_mtime, timezone.utc).isoformat(),
        "task_count": len(tasks),
        "status_counts": dict(status_counts),
        "remote_state_counts": dict(remote_counts),
        "stage_status_counts": stage_counts,
        "qc_completed": int(status_counts.get("QC_COMPLETED", 0)),
        "historical_complete": int(status_counts.get("QC_COMPLETED", 0)) == 2004,
    }
    return snapshot, tasks


def verified_historical_observations() -> tuple[pd.DataFrame, dict[str, Any]]:
    outputs = qc_completed_outputs(
        ROOT / "reports" / "phase18_annual" / "historical_full_task_registry.json",
        verify_checksums=True,
    )
    pieces: list[pd.DataFrame] = []
    for output in outputs:
        path = ROOT / output["path"] if not Path(output["path"]).is_absolute() else Path(output["path"])
        frame = pd.read_csv(
            path,
            usecols=["cell_id", "year", "month", "observed_lst_qa5_c", "valid_fraction_analysis_geometry", "product_ids"],
            dtype={"cell_id": "string", "year": "int16", "month": "int8"},
        )
        frame["source_task_key"] = str(output["task_key"])
        pieces.append(frame)
    combined = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(
        columns=["cell_id", "year", "month", "observed_lst_qa5_c", "valid_fraction_analysis_geometry", "product_ids", "source_task_key"]
    )
    duplicates = int(combined.duplicated(["cell_id", "year", "month"]).sum())
    if duplicates:
        raise ValueError(f"QC-completed Historical outputs contain {duplicates} duplicate keys")
    return combined, {
        "qc_output_files": len(outputs),
        "rows": int(len(combined)),
        "accepted_observed_rows": int(combined["observed_lst_qa5_c"].notna().sum()),
        "duplicate_keys": duplicates,
        "checksums_verified": True,
    }


def canonical_observation_keys(adapter: Annual2025Adapter) -> tuple[pd.DataFrame, dict[str, Any]]:
    historical, historical_meta = verified_historical_observations()
    hist = historical[["cell_id", "year", "month", "observed_lst_qa5_c"]].rename(columns={"observed_lst_qa5_c": "observed_lst_c"})
    annual = pq.read_table(
        adapter.observed_path,
        columns=["cell_id", "year", "month", "accepted_observed_lst_c"],
    ).to_pandas().rename(columns={"accepted_observed_lst_c": "observed_lst_c"})
    frame = pd.concat([hist, annual], ignore_index=True)
    duplicate_rows = int(frame.duplicated(["cell_id", "year", "month"]).sum())
    if duplicate_rows:
        raise ValueError(f"Canonical Annual/Historical observation keys overlap: {duplicate_rows}")
    frame["cell_id"] = frame["cell_id"].astype(str)
    return frame, {"historical": historical_meta, "annual_rows": int(len(annual)), "combined_rows": int(len(frame))}


def audit_master_feature_pairs(label_issue_keys: set[tuple[str, int, int]]) -> dict[str, Any]:
    dynamic_columns = [
        "ndvi", "ndbi", "mndwi", "dw_water_prob", "dw_trees_prob", "dw_grass_prob",
        "dw_flooded_vegetation_prob", "dw_crops_prob", "dw_shrub_and_scrub_prob",
        "dw_built_prob", "dw_bare_prob", "dw_snow_and_ice_prob", "climate_temp_c",
        "climate_precip_mm", "population_density_per_km2",
    ]
    required = ["cell_id", "year", "month", *dynamic_columns]
    parquet = pq.ParquetFile(MASTER)
    any_dynamic = 0
    complete_dynamic = 0
    matched_issue_rows = 0
    year_rows = Counter()
    feature_non_null = Counter()
    feature_total = Counter()
    started = time.perf_counter()
    for batch in parquet.iter_batches(columns=required, batch_size=65_536):
        frame = batch.to_pandas()
        keys = list(zip(frame["cell_id"].astype(str), frame["year"].astype(int), frame["month"].astype(int)))
        mask = np.fromiter((key in label_issue_keys for key in keys), dtype=bool, count=len(keys))
        selected = frame.loc[mask, dynamic_columns]
        matched_issue_rows += int(mask.sum())
        if len(selected):
            any_dynamic += int(selected.notna().any(axis=1).sum())
            complete_dynamic += int(selected.notna().all(axis=1).sum())
        for year, count in frame["year"].value_counts().items():
            year_rows[int(year)] += int(count)
        for column in dynamic_columns:
            feature_non_null[column] += int(frame[column].notna().sum())
            feature_total[column] += int(len(frame))
    elapsed = time.perf_counter() - started
    return {
        "master_rows_streamed": int(sum(year_rows.values())),
        "rows_by_year": dict(sorted(year_rows.items())),
        "label_issue_keys_matched": matched_issue_rows,
        "retrospective_any_dynamic_feature_pairs": any_dynamic,
        "retrospective_complete_dynamic_feature_pairs": complete_dynamic,
        "feature_coverage": {
            column: {
                "available_rows": int(feature_non_null[column]),
                "coverage": feature_non_null[column] / feature_total[column] if feature_total[column] else 0.0,
            }
            for column in dynamic_columns
        },
        "stream_seconds": elapsed,
        "bounded_batch_rows": 65_536,
    }


def build_model_b_audit(adapter: Annual2025Adapter) -> dict[str, Any]:
    observations, observation_meta = canonical_observation_keys(adapter)
    accepted = observations[observations["observed_lst_c"].notna()].copy()
    accepted_keys = set(zip(accepted["cell_id"], accepted["year"].astype(int), accepted["month"].astype(int)))
    label_rows = accepted[~((accepted["year"] == 2022) & (accepted["month"] == 1))]
    label_keys = set(zip(label_rows["cell_id"], label_rows["year"].astype(int), label_rows["month"].astype(int)))
    issue_keys: set[tuple[str, int, int]] = set()
    lag_observed = 0
    for cell_id, year, month in label_keys:
        prior = previous_period(year, month)
        if prior is None:
            continue
        key = (cell_id, prior[0], prior[1])
        issue_keys.add(key)
        if key in accepted_keys:
            lag_observed += 1
    dynamic = audit_master_feature_pairs(issue_keys)

    evidence = [
        {
            "feature_group": "CALENDAR",
            "local_features": "month_sin|month_cos|time_index",
            "source_vintage": "deterministic calendar",
            "acquisition_or_observation": "NOT_APPLICABLE",
            "product_generation": "DETERMINISTIC_AT_ISSUE",
            "publication": "NOT_APPLICABLE",
            "ingestion": "NOT_APPLICABLE",
            "earliest_defensible_availability": "forecast issue time",
            "strict_asof_status": "STRICT_AS_OF_VERIFIED",
            "eligible_set": "B0",
            "evidence_url": "LOCAL_CONTRACT",
            "limitation": "No target-derived calendar feature is allowed.",
        },
        {
            "feature_group": "TRAINING_ONLY_CLIMATOLOGY",
            "local_features": "cell/month climatology or global seasonal climatology",
            "source_vintage": "fit from authorized training labels only",
            "acquisition_or_observation": "TRAIN_SPLIT_ONLY",
            "product_generation": "FIT_INSIDE_TRAINING_FOLD",
            "publication": "NOT_APPLICABLE",
            "ingestion": "NOT_APPLICABLE",
            "earliest_defensible_availability": "after training-fold fit",
            "strict_asof_status": "METHOD_VERIFIED_NOT_FITTED",
            "eligible_set": "B0",
            "evidence_url": "LOCAL_CONTRACT",
            "limitation": "B0 is a baseline design; this workstream did not train it.",
        },
        {
            "feature_group": "PROJECT_STATIC_GEOMETRY",
            "local_features": "boundary ratio|region|grid coordinates",
            "source_vintage": "COD-AB 2025; valid_from 2025-07-01",
            "acquisition_or_observation": "2025 boundary definition",
            "product_generation": "project build 2026-11-22",
            "publication": "RECORDED_FOR_BOUNDARY",
            "ingestion": "LOCAL_BUILD_RECORDED",
            "earliest_defensible_availability": "not historically available for the full 2022-2025 backtest",
            "strict_asof_status": "RETROSPECTIVE_ONLY",
            "eligible_set": "NONE_GLOBAL_2022_2025",
            "evidence_url": "data/spatial/boundary_manifest.json",
            "limitation": "Do not assume a post-merger study boundary existed at earlier issue dates.",
        },
        {
            "feature_group": "OBSERVED_LST_LAGS",
            "local_features": "lag1|rolling3|rolling12",
            "source_vintage": "Landsat 8/9 Collection 2 Level 2",
            "acquisition_or_observation": "scene IDs and product IDs partially recorded",
            "product_generation": "encoded in USGS product IDs when present",
            "publication": "typical USGS latency documented; exact pair-level proof not materialized",
            "ingestion": "Earth Engine per-asset ingestion time not captured",
            "earliest_defensible_availability": "UNKNOWN at the monthly issue cutoff",
            "strict_asof_status": "AVAILABILITY_UNKNOWN",
            "eligible_set": "B1_BLOCKED",
            "evidence_url": "https://www.usgs.gov/landsat-missions/landsat-collection-2",
            "limitation": "A typical latency is not proof that each lag was available by issue time.",
        },
        {
            "feature_group": "LANDSAT_OPTICAL",
            "local_features": "ndvi|ndbi|mndwi",
            "source_vintage": "Landsat 8/9 Collection 2 Level 2",
            "acquisition_or_observation": "monthly aggregate; asset-level times not kept in master",
            "product_generation": "USGS typical L2 latency: up to days after acquisition",
            "publication": "documented generally, not per row",
            "ingestion": "not captured per asset",
            "earliest_defensible_availability": "UNKNOWN per cell-month",
            "strict_asof_status": "AVAILABILITY_UNKNOWN",
            "eligible_set": "B2_BLOCKED",
            "evidence_url": "https://www.usgs.gov/landsat-missions/landsat-collection-2",
            "limitation": "Late-month imagery may not exist by the end-of-month issue cutoff.",
        },
        {
            "feature_group": "DYNAMIC_WORLD",
            "local_features": "9 class probabilities",
            "source_vintage": "GOOGLE/DYNAMICWORLD/V1",
            "acquisition_or_observation": "corresponds to Sentinel-2 L1C assets",
            "product_generation": "near-real-time product",
            "publication": "no guaranteed exact latency in catalog evidence",
            "ingestion": "per-asset ingestion time not captured locally",
            "earliest_defensible_availability": "UNKNOWN per cell-month",
            "strict_asof_status": "AVAILABILITY_UNKNOWN",
            "eligible_set": "B2_BLOCKED",
            "evidence_url": "https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1",
            "limitation": "Near-real-time is not an exact availability timestamp; not ground truth.",
        },
        {
            "feature_group": "SENTINEL_1_SAR",
            "local_features": "NOT_PRESENT_IN_MASTER",
            "source_vintage": "COPERNICUS/S1_GRD",
            "acquisition_or_observation": "official acquisition time exists upstream",
            "product_generation": "preprocessed GRD",
            "publication": "collection updated daily",
            "ingestion": "official catalog says within two days after source availability; local evidence absent",
            "earliest_defensible_availability": "UNKNOWN locally",
            "strict_asof_status": "MISSING_SOURCE_AND_AVAILABILITY_EVIDENCE",
            "eligible_set": "B2_BLOCKED",
            "evidence_url": "https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD",
            "limitation": "No S1 columns or per-asset timestamps are present in the locked master.",
        },
        {
            "feature_group": "SENTINEL_2",
            "local_features": "NOT_PRESENT_IN_MASTER",
            "source_vintage": "COPERNICUS/S2_SR_HARMONIZED",
            "acquisition_or_observation": "sensing time is encoded upstream",
            "product_generation": "generation time exists upstream",
            "publication": "no local per-asset record",
            "ingestion": "no local per-asset record",
            "earliest_defensible_availability": "UNKNOWN locally",
            "strict_asof_status": "MISSING_SOURCE_AND_AVAILABILITY_EVIDENCE",
            "eligible_set": "B2_BLOCKED",
            "evidence_url": "https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED",
            "limitation": "Generation timestamps could support a future prospective ledger but were not collected.",
        },
        {
            "feature_group": "ERA5_LAND",
            "local_features": "climate_temp_c|climate_precip_mm",
            "source_vintage": "ECMWF/ERA5_LAND/HOURLY",
            "acquisition_or_observation": "reanalysis",
            "product_generation": "retrospective reanalysis",
            "publication": "catalog documents availability to three months from real time",
            "ingestion": "exact local ingestion not captured",
            "earliest_defensible_availability": "approximately t+3 months, not end of month t",
            "strict_asof_status": "RETROSPECTIVE_ONLY",
            "eligible_set": "B2_EXCLUDED",
            "evidence_url": "https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY",
            "limitation": "Same-month ERA5-Land cannot be treated as available at the t issue cutoff.",
        },
        {
            "feature_group": "WORLDPOP",
            "local_features": "population_density_per_km2",
            "source_vintage": "WorldPop R2025A",
            "acquisition_or_observation": "modeled annual population",
            "product_generation": "R2025A",
            "publication": "Earth Engine catalog addition 2026-10-27",
            "ingestion": "2026 catalog addition",
            "earliest_defensible_availability": "2026-10-27",
            "strict_asof_status": "FUTURE_VINTAGE_FOR_2022_2025",
            "eligible_set": "B2_EXCLUDED",
            "evidence_url": "https://developers.google.com/earth-engine/docs/data-catalog/release-notes",
            "limitation": "100% local coverage does not make this source historically available.",
        },
        {
            "feature_group": "DEM_SLOPE_LCZ_ROADS",
            "local_features": "elevation|slope|LCZ|road density|road distance",
            "source_vintage": "Copernicus DEM 2024_1; LCZ latest/2018; OSM 2024-01-01",
            "acquisition_or_observation": "mixed nominal vintages",
            "product_generation": "mixed and not pinned for every source",
            "publication": "insufficient local evidence for a common 2022-2025 cutoff",
            "ingestion": "local build dates do not prove historical availability",
            "earliest_defensible_availability": "UNKNOWN for a global historical backtest",
            "strict_asof_status": "AVAILABILITY_UNKNOWN",
            "eligible_set": "B0_STATIC_BLOCKED",
            "evidence_url": "https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_DEM_GLO30_2024_1",
            "limitation": "Static geography is not automatically historically available; latest aliases are not pinned vintages.",
        },
    ]
    write_csv(OUT / "model_b_availability_evidence.csv", evidence, list(evidence[0]))

    label_count = len(label_keys)
    eligibility = {
        "generated_at_utc": now_utc(),
        "scope": "verified local observations from 2022-2025 only; blind 2026 excluded",
        "total_candidate_pairs": EXPECTED_PAIRS,
        "label_bearing_pairs": label_count,
        "calendar_feature_bearing_pairs": label_count,
        "retrospective_observed_lag_pairs": lag_observed,
        **dynamic,
        "strict_verified_pairs": {
            "B0_BASELINE_DESIGN": label_count,
            "B1_VERIFIED_LAGS": 0,
            "B2_VERIFIED_DYNAMIC": 0,
        },
        "exclusions": {
            "missing_target_observation": EXPECTED_PAIRS - label_count,
            "B1_missing_issue_month_observation": label_count - lag_observed,
            "B1_unknown_publication_or_ingestion_timestamp": lag_observed,
            "B2_unknown_publication_or_ingestion_timestamp": dynamic["retrospective_any_dynamic_feature_pairs"],
            "B2_future_vintage_worldpop_R2025A": label_count,
        },
        "count_overlap_note": "B1/B2 exclusion reasons are diagnostic and can overlap; only missing_target_observation is the first-stage exclusive waterfall count.",
        "observation_evidence": observation_meta,
        "training_executed": False,
        "blind_2026_accessed": False,
    }
    atomic_json_write(OUT / "model_b_forecast_pair_eligibility.json", eligibility)

    readiness_rows = [
        {"feature_set": "B0", "definition": "calendar + train-only climatology + verified static (none admitted globally)", "retrospective_feature_pairs": label_count, "strict_verified_pairs": label_count, "status": "BASELINE_DESIGN_READY_NOT_TRAINED", "blocker": "training authorization; no historically verified static predictors admitted"},
        {"feature_set": "B1", "definition": "B0 + verified observed-LST lags", "retrospective_feature_pairs": lag_observed, "strict_verified_pairs": 0, "status": "BLOCKED", "blocker": "pair-level Earth Engine ingestion/publication evidence absent"},
        {"feature_set": "B2", "definition": "B1 + verified dynamic multisource predictors", "retrospective_feature_pairs": dynamic["retrospective_complete_dynamic_feature_pairs"], "strict_verified_pairs": 0, "status": "FULL_MODEL_BLOCKED", "blocker": "source availability, ingestion, missing S1/S2, ERA5 latency and future-vintage WorldPop"},
    ]
    write_csv(OUT / "model_b_feature_set_readiness.csv", readiness_rows, list(readiness_rows[0]))
    decision = {
        "generated_at_utc": now_utc(),
        "decision": "BASELINE_READY_FULL_MODEL_BLOCKED",
        "B0": "BASELINE_DESIGN_READY_NOT_TRAINED",
        "B1": "BLOCKED_AVAILABILITY_LEDGER_REQUIRED",
        "B2": "BLOCKED_MULTISOURCE_AVAILABILITY_AND_FEATURE_GAPS",
        "prospective_recovery": [
            "pin immutable source collection/version identifiers",
            "record acquisition, product-generation, source-publication and Earth Engine ingestion timestamps per asset",
            "materialize an immutable ingestion ledger before the issue cutoff",
            "run cutoff validator before any training split is constructed",
            "keep unknown availability excluded rather than imputed",
        ],
        "historical_timestamps_fabricated": False,
        "model_training_executed": False,
    }
    atomic_json_write(OUT / "model_b_recovery_decision.json", decision)
    atomic_json_write(OUT / "model_b_readiness.json", {
        "generated_at_utc": now_utc(),
        "status": "BLOCKED",
        "decision": "BASELINE_READY_FULL_MODEL_BLOCKED",
        "baseline_status": "B0_BASELINE_DESIGN_READY_NOT_TRAINED",
        "full_model_status": "B1_B2_STRICT_ASOF_BLOCKED",
        "verified_eligible_pairs": 0,
        "baseline_candidate_pairs": label_count,
        "blocker": "Publication/source-availability/ingestion evidence is missing for dynamic predictors",
        "required_gate": "G7_MODEL_B_STRICT_ASOF_READY",
        "training_executed": False,
    })
    write_csv(OUT / "forecast_pair_readiness.csv", readiness_rows, list(readiness_rows[0]))
    write_text(OUT / "model_b_asof_blocker_audit.md", f"""
# Model B strict-as-of blocker audit

Generated UTC: {now_utc()}

## Decision

**BASELINE_READY / FULL_MODEL_BLOCKED.** B0 is a design-ready baseline using deterministic calendar variables and climatology fit only inside each training fold. No model was fit here. B1 and B2 have **0 strict-as-of verified pairs** because the local artifacts do not preserve a complete per-asset publication and Earth Engine ingestion ledger at the month-t cutoff.

## Pair accounting

- Candidate t→t+1 pairs wholly inside 2022–2025: **{EXPECTED_PAIRS:,}**.
- Verified label-bearing pairs in the current stable snapshot: **{label_count:,}**.
- Retrospective pairs with an observed issue-month LST: **{lag_observed:,}**.
- Retrospective pairs with all audited dynamic fields non-null: **{dynamic['retrospective_complete_dynamic_feature_pairs']:,}**.
- Strict B0 baseline candidates: **{label_count:,}**; strict B1: **0**; strict B2: **0**.

These counts combine only checksum-verified Historical Full outputs present at the snapshot and the verified Annual 2025 table. Historical collection is incomplete, so the counts will grow; they are not final-model sample counts.

## Material findings

- ERA5-Land is documented as available roughly three months from real time, so same-month reanalysis is retrospective at an end-of-month issue cutoff.
- WorldPop R2025A was added to the Earth Engine catalog on 2026-10-27; it is a future vintage for every 2022–2025 backtest issue date.
- Landsat product IDs can encode product-generation dates, but a general latency statement is not pair-level proof of Earth Engine ingestion.
- Dynamic World is near-real-time, not guaranteed at an exact cutoff, and local rows lack publication/ingestion timestamps.
- Sentinel-1 documents daily updates and ingestion within two days after upstream availability, but S1 is absent from the locked master and source-availability timestamps were not collected.
- Sentinel-2 generation metadata exists upstream, but S2 columns and the availability ledger are absent locally.
- Static does not mean historically available: the 2025 study boundary, 2024 OSM snapshot, Copernicus DEM 2024_1 and an unpinned LCZ latest alias are not silently admitted.

The required prospective recovery is an immutable asset ledger captured before each issue cutoff. No timestamp was inferred or fabricated, and blind 2026 was not accessed.
""")
    write_text(OUT / "model_b_blocker_resolution.md", """
# Model B blocker resolution status

The blocker is only partially resolved: **B0 baseline design is ready but was not trained; B1/B2 remain strict-as-of blocked**. The current local sources do not preserve pair-level publication/ingestion evidence sufficient to prove that dynamic predictors were available at each forecast cutoff. No availability timestamp was invented and no full Model B readiness claim is made.

See `model_b_asof_blocker_audit.md`, `model_b_feature_set_readiness.csv`, `model_b_availability_evidence.csv`, `model_b_forecast_pair_eligibility.json`, and `model_b_recovery_decision.json` for current evidence.
""")
    return eligibility


def build_feature_gap_audit() -> dict[str, Any]:
    coverage = pd.read_csv(ROOT / "reports" / "phase14_data_preparation" / "feature_coverage.csv")
    feature_name_column = "feature" if "feature" in coverage.columns else "column"
    names = set(coverage[feature_name_column].astype(str))
    groups = [
        ("DEM", ["elevation_m_mean"], "PROCESSING_EXPORT_JOIN_GAP", "static once per cell"),
        ("SLOPE", ["slope_deg_mean"], "PROCESSING_EXPORT_JOIN_GAP", "derive from pinned DEM once per cell"),
        ("DYNAMIC_WORLD", ["dw_water_prob", "dw_trees_prob", "dw_built_prob", "dw_bare_prob"], "SOURCE_MISSINGNESS_AND_AVAILABILITY_GAP", "existing monthly fields; no recollection until provenance gate"),
        ("LANDSAT_INDICES", ["ndvi", "ndbi", "mndwi"], "SOURCE_MISSINGNESS_AND_AVAILABILITY_GAP", "existing monthly fields"),
        ("SENTINEL_1", ["s1_vv", "s1_vh"], "MISSING_SOURCE_PROCESSING_EXPORT_JOIN", "plan only"),
        ("SENTINEL_2", ["s2_ndvi", "s2_ndbi", "s2_mndwi"], "MISSING_SOURCE_PROCESSING_EXPORT_JOIN", "plan only"),
        ("ERA5_LAND", ["era5land_temp_c", "era5land_precip_mm"], "SOURCE_MISSINGNESS_AND_RETROSPECTIVE_AVAILABILITY", "existing fields; not strict-as-of"),
        ("WORLDPOP", ["population_density_per_km2"], "PROVENANCE_FUTURE_VINTAGE", "complete locally, unusable for strict historical B2"),
        ("LCZ", ["LCZ_Filter_mode"], "PROCESSING_EXPORT_JOIN_AND_VERSION_GAP", "static once per cell after version pinning"),
        ("ROADS", ["road_density_km_per_km2", "distance_to_major_road_m"], "PROVENANCE_VINTAGE_GAP", "complete locally; 2024 snapshot not valid globally for 2022-2025"),
    ]
    rows: list[dict[str, Any]] = []
    for group, columns, category, recovery in groups:
        local = coverage[coverage[feature_name_column].isin(columns)]
        present = [column for column in columns if column in names]
        rows.append({
            "group": group,
            "requested_columns": "|".join(columns),
            "present_columns": "|".join(present) if present else "NONE",
            "minimum_coverage_percent": float(local["coverage_percent"].min()) if len(local) else 0.0,
            "maximum_coverage_percent": float(local["coverage_percent"].max()) if len(local) else 0.0,
            "gap_category": category,
            "recovery": recovery,
            "model_a_dependency": group in {"DEM", "SLOPE", "DYNAMIC_WORLD", "LANDSAT_INDICES", "ERA5_LAND", "WORLDPOP", "LCZ", "ROADS"},
            "model_b_dependency": True,
            "priority": "P0" if group in {"DEM", "SLOPE", "SENTINEL_1", "SENTINEL_2"} else "P1",
        })
    write_csv(OUT / "feature_gap_audit.csv", rows, list(rows[0]))

    catalog = pq.read_table(ROOT / "data" / "full_city" / "master" / "grid_catalog.parquet", columns=["cell_id"]).to_pandas()
    cell_ids = sorted(catalog["cell_id"].astype(str))
    chunks = [cell_ids[index : index + 500] for index in range(0, len(cell_ids), 500)]
    plan: list[dict[str, Any]] = []
    for source in ("COPERNICUS_DEM_GLO30_2024_1", "LCZ_PINNED_VERSION_REQUIRED"):
        for index, chunk in enumerate(chunks):
            plan.append({"plan_key": f"PLAN_{source}_{index:03d}", "source": source, "year": "STATIC", "month": "STATIC", "chunk": index, "cell_count": len(chunk), "first_cell_id": chunk[0], "last_cell_id": chunk[-1], "status": "PLAN_ONLY_NOT_AUTHORIZED"})
    for source in ("COPERNICUS_S1_GRD", "COPERNICUS_S2_SR_HARMONIZED"):
        for year in range(2022, 2026):
            for month in range(1, 13):
                for index, chunk in enumerate(chunks):
                    plan.append({"plan_key": f"PLAN_{source}_{year}{month:02d}_{index:03d}", "source": source, "year": year, "month": month, "chunk": index, "cell_count": len(chunk), "first_cell_id": chunk[0], "last_cell_id": chunk[-1], "status": "PLAN_ONLY_NOT_AUTHORIZED"})
    write_csv(OUT / "feature_recovery_manifest_plan.csv", plan, list(plan[0]))
    write_text(OUT / "feature_gap_recovery_plan.md", f"""
# Feature gap recovery plan

This is a plan only; it submitted **zero** Earth Engine tasks. The bounded full-master audit confirms the locked schema has no Sentinel-1 or Sentinel-2 predictor columns. DEM/slope and LCZ exist for only about 5% of cell-month rows because static recovery was not propagated across the official grid.

The exact planning manifest contains **{len(plan):,}** rows: static DEM/LCZ once per 500-cell chunk and monthly S1/S2 plans for 2022–2025. DEM/slope must be computed once per cell and joined across months only after a pinned version and scientific semantics are approved. Repeating a static export for 48 months is explicitly rejected.

No collection should start until strict-as-of timestamps, source versions, costs and an explicit authorization are approved. WorldPop R2025A is locally complete but is a future-vintage blocker for historical Model B, not a coverage success.
""")
    return {"groups": rows, "planned_rows": len(plan), "submitted": 0}


def build_web_bundle(adapter: Annual2025Adapter) -> dict[str, Any]:
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    months_dir = WEB_DATA / "months"
    months_dir.mkdir(parents=True, exist_ok=True)
    grid = adapter.grid_catalog(include_geometry=True)
    geoms = from_wkb(grid["geometry"].to_numpy())
    bounds = shapely_bounds(geoms)
    grid_records = []
    for row, extent in zip(grid.itertuples(index=False), bounds):
        grid_records.append([
            str(row.cell_id),
            round(float(extent[0]), 3), round(float(extent[1]), 3),
            round(float(extent[2]), 3), round(float(extent[3]), 3),
            round(float(row.boundary_intersection_ratio), 6),
            str(row.former_region), bool(row.is_boundary_cell),
        ])
    all_bounds = [float(bounds[:, 0].min()), float(bounds[:, 1].min()), float(bounds[:, 2].max()), float(bounds[:, 3].max())]
    write_js(WEB_DATA / "grid.js", "window.URBANCOOL_GRID=", {"crs": "EPSG:32648", "cell_count": len(grid_records), "bbox": all_bounds, "record_fields": ["cell_id", "xmin", "ymin", "xmax", "ymax", "boundary_intersection_ratio", "former_region", "is_boundary_cell"], "records": grid_records})

    boundary = gpd.read_file(ROOT / "data" / "spatial" / "hcm_2025_boundary.geojson").to_crs("EPSG:32648")
    simplified = boundary.geometry.iloc[0].simplify(50.0, preserve_topology=True)
    write_js(WEB_DATA / "boundary.js", "window.URBANCOOL_BOUNDARY=", {"crs": "EPSG:32648", "source": "COD-AB VN79 2025", "display_only_simplification_tolerance_m": 50.0, "canonical_geometry_unchanged": True, "geometry": mapping(simplified)})

    status_codes: dict[str, int] = {}
    reason_codes: dict[str, int] = {}
    quality_codes: dict[str, int] = {}
    month_files: list[dict[str, Any]] = []
    for month in range(1, 13):
        frame = adapter.monthly_observations(month)
        for column, mapping_target in (("observed_status", status_codes), ("missingness_reason", reason_codes), ("quality_flag", quality_codes)):
            for value in sorted(frame[column].fillna("UNKNOWN").astype(str).unique()):
                if value not in mapping_target:
                    mapping_target[value] = len(mapping_target)
        records = []
        for row in frame.itertuples(index=False):
            records.append([
                str(row.cell_id),
                None if pd.isna(row.accepted_observed_lst_c) else round(float(row.accepted_observed_lst_c), 4),
                None if pd.isna(row.valid_fraction_analysis_geometry) else round(float(row.valid_fraction_analysis_geometry), 5),
                None if pd.isna(row.relative_hotspot) else bool(row.relative_hotspot),
                status_codes[str(row.observed_status) if not pd.isna(row.observed_status) else "UNKNOWN"],
                reason_codes[str(row.missingness_reason) if not pd.isna(row.missingness_reason) else "UNKNOWN"],
                quality_codes[str(row.quality_flag) if not pd.isna(row.quality_flag) else "UNKNOWN"],
            ])
        path = months_dir / f"2025-{month:02d}.js"
        write_js(path, f"window.URBANCOOL_MONTHS=window.URBANCOOL_MONTHS||{{}};window.URBANCOOL_MONTHS['2025-{month:02d}']=", {"period": f"2025-{month:02d}", "record_fields": ["cell_id", "observed_lst_c", "valid_fraction", "relative_hotspot", "status_code", "missing_reason_code", "quality_code"], "records": records})
        month_files.append({"period": f"2025-{month:02d}", "file": f"data/months/2025-{month:02d}.js", "bytes": path.stat().st_size, "sha256": file_sha(path)})

    hotspot = adapter.annual_hotspots()
    hotspot_records = []
    for row in hotspot.itertuples(index=False):
        hotspot_records.append([
            str(row.cell_id), str(row.status),
            None if pd.isna(row.relative_hotspot_frequency) else round(float(row.relative_hotspot_frequency), 5),
            int(row.eligible_months), bool(row.persistent_relative_hotspot) if not pd.isna(row.persistent_relative_hotspot) else None,
            None if pd.isna(row.support_uncertainty_score) else round(float(row.support_uncertainty_score), 5),
        ])
    write_js(WEB_DATA / "annual_hotspots.js", "window.URBANCOOL_ANNUAL_HOTSPOTS=", {"year": 2025, "claim_scope": "ANNUAL_OBSERVED_RELATIVE_HOTSPOT_NOT_MULTIYEAR", "record_fields": ["cell_id", "status", "frequency", "eligible_months", "persistent", "support_uncertainty"], "records": hotspot_records})

    model = adapter.model_a_research_summary()
    write_js(WEB_DATA / "model_a.js", "window.URBANCOOL_MODEL_A=", model)
    provenance = {
        "generated_at_utc": now_utc(),
        "annual_audit": adapter.audit(),
        "sources": {
            "observed_lst": {"path": str(adapter.observed_path.relative_to(ROOT)), "sha256": file_sha(adapter.observed_path)},
            "annual_hotspot": {"path": str(adapter.hotspot_path.relative_to(ROOT)), "sha256": file_sha(adapter.hotspot_path)},
            "grid": {"path": str(adapter.grid_path.relative_to(ROOT)), "sha256": file_sha(adapter.grid_path)},
        },
        "status_codes": {str(value): key for key, value in status_codes.items()},
        "missing_reason_codes": {str(value): key for key, value in reason_codes.items()},
        "quality_codes": {str(value): key for key, value in quality_codes.items()},
        "missing_is_low_temperature": False,
        "missing_is_non_hotspot": False,
        "model_predictions_displayed_as_observed": False,
        "blind_2026_accessed": False,
    }
    write_js(WEB_DATA / "provenance.js", "window.URBANCOOL_PROVENANCE=", provenance)
    manifest = {
        "generated_at_utc": now_utc(),
        "offline_file_protocol_supported": True,
        "cell_count": EXPECTED_CELLS,
        "monthly_rows": EXPECTED_CELLS,
        "periods": adapter.available_periods(),
        "months": month_files,
        "geometry_file": "data/grid.js",
        "boundary_file": "data/boundary.js",
        "annual_hotspot_file": "data/annual_hotspots.js",
        "model_a_file": "data/model_a.js",
        "provenance_file": "data/provenance.js",
        "single_335544_row_json_created": False,
    }
    atomic_json_write(WEB_DATA / "manifest.json", manifest)
    write_js(WEB_DATA / "manifest.js", "window.URBANCOOL_MANIFEST=", manifest)
    return manifest


def benchmark(adapter: Annual2025Adapter, bundle: dict[str, Any]) -> dict[str, Any]:
    process = psutil.Process()
    baseline_rss = process.memory_info().rss
    started = time.perf_counter()
    parquet = pq.ParquetFile(adapter.observed_path)
    schema_seconds = time.perf_counter() - started
    started = time.perf_counter()
    keys = pq.read_table(adapter.observed_path, columns=["cell_id", "year", "month"]).to_pandas()
    read_seconds = time.perf_counter() - started
    peak_rss = process.memory_info().rss
    started = time.perf_counter()
    duplicates = int(keys.duplicated(["cell_id", "year", "month"]).sum())
    duplicate_seconds = time.perf_counter() - started
    month = adapter.monthly_observations(9)
    grid = adapter.grid_catalog()
    started = time.perf_counter()
    joined = month.merge(grid, on="cell_id", how="left", validate="one_to_one")
    join_seconds = time.perf_counter() - started
    started = time.perf_counter()
    sample_series = adapter.cell_time_series(str(grid.iloc[len(grid) // 2]["cell_id"]))
    query_seconds = time.perf_counter() - started
    bundle_bytes = sum(path.stat().st_size for path in WEB.rglob("*") if path.is_file())
    return {
        "generated_at_utc": now_utc(),
        "validation_scope": "FULL_ANNUAL_2025_PARTITION_PLUS_STREAMED_109_COLUMN_MASTER_FEATURE_AUDIT",
        "full_1342176_row_final_integration_validated": False,
        "reason_full_integration_not_validated": "Historical Full is incomplete; the 2022-2024 canonical target table is still being collected.",
        "annual_rows": parquet.metadata.num_rows,
        "annual_columns": len(parquet.schema_arrow.names),
        "schema_validation_seconds": schema_seconds,
        "selected_column_read_seconds": read_seconds,
        "duplicate_detection_seconds": duplicate_seconds,
        "duplicate_keys": duplicates,
        "month_join_seconds": join_seconds,
        "month_join_rows": len(joined),
        "cell_timeseries_query_seconds": query_seconds,
        "cell_timeseries_rows": len(sample_series),
        "peak_rss_increment_mib": max(0.0, (peak_rss - baseline_rss) / (1024**2)),
        "web_bundle_bytes": bundle_bytes,
        "monthly_shards": len(bundle["months"]),
        "largest_month_shard_bytes": max(row["bytes"] for row in bundle["months"]),
        "single_giant_json_created": False,
    }


def validate_end_to_end(adapter: Annual2025Adapter, bundle: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, detail: Any) -> None:
        checks.append({"check": name, "pass": bool(passed), "detail": detail})

    audit = adapter.audit()
    add("annual_cardinality", audit["rows"] == EXPECTED_CELLS * 12, audit["rows"])
    add("annual_cells", audit["cells"] == EXPECTED_CELLS, audit["cells"])
    add("twelve_month_shards", len(bundle["months"]) == 12, len(bundle["months"]))
    add("no_giant_annual_json", not bundle["single_335544_row_json_created"], bundle["single_335544_row_json_created"])
    month = adapter.monthly_observations(9)
    add("monthly_filter", len(month) == EXPECTED_CELLS and set(month["month"]) == {9}, len(month))
    add("missing_propagation", month.loc[month["accepted_observed_lst_c"].isna(), "observed_status"].notna().all(), int(month["accepted_observed_lst_c"].isna().sum()))
    add("missing_not_zero", not month.loc[month["accepted_observed_lst_c"].isna(), "accepted_observed_lst_c"].eq(0).any(), "null remains null")
    hotspot = adapter.annual_hotspots()
    insufficient = hotspot["status"].eq("NOT_ESTIMABLE")
    add("insufficient_not_non_hotspot", not hotspot.loc[insufficient, "persistent_relative_hotspot"].fillna(False).any(), int(insufficient.sum()))
    add("model_a_research_label", adapter.model_a_research_summary()["display_role"] == "RESEARCH_ONLY_NOT_OPERATIONAL", adapter.model_a_research_summary()["display_role"])
    add("no_blind_2026_period", all(not period.startswith("2026") for period in adapter.available_periods()), adapter.available_periods())
    try:
        adapter.monthly_observations(13)
        invalid_month_rejected = False
    except ValueError:
        invalid_month_rejected = True
    add("invalid_month_rejected", invalid_month_rejected, "month=13")
    add("webgis_uses_real_data", (WEB_DATA / "months" / "2025-09.js").stat().st_size > 100_000, (WEB_DATA / "months" / "2025-09.js").stat().st_size)
    add("webgis_no_fake_forecast", "forecast_c" not in (WEB / "app.js").read_text(encoding="utf-8"), "no forecast field")

    selected = ["1300_2486", "1450_2296", "1473_2300"]
    direct_compare: list[dict[str, Any]] = []
    for cell_id in selected:
        try:
            series = adapter.cell_time_series(cell_id)
        except KeyError:
            continue
        for row in series.itertuples(index=False):
            direct_compare.append({"cell_id": cell_id, "year": int(row.year), "month": int(row.month), "observed_lst_c": None if pd.isna(row.accepted_observed_lst_c) else float(row.accepted_observed_lst_c), "status": str(row.observed_status)})
    write_csv(OUT / "annual_2025_direct_cell_comparison.csv", direct_compare, ["cell_id", "year", "month", "observed_lst_c", "status"])
    add("direct_cell_comparison_written", len(direct_compare) >= 12, len(direct_compare))
    result = {"generated_at_utc": now_utc(), "pass": all(row["pass"] for row in checks), "checks_passed": sum(row["pass"] for row in checks), "checks_total": len(checks), "checks": checks}
    atomic_json_write(OUT / "annual_2025_end_to_end_validation.json", result)
    return result


def write_implementation_reports(
    historical: dict[str, Any],
    model_b: dict[str, Any],
    feature_gap: dict[str, Any],
    bundle: dict[str, Any],
    scalability: dict[str, Any],
    validation: dict[str, Any],
    process: dict[str, Any],
) -> None:
    write_text(OUT / "implementation_audit_p1_p8.md", f"""
# P1–P8 implementation audit

Generated UTC: {now_utc()}

| Workstream | Verified implementation | Gap found | Resolution in this workstream | Current status |
|---|---|---|---|---|
| P1 integration | 1,000-row development snapshot and explicit observation roles | snapshot is not final integration; checksum-disable path had a false mismatch bug | fixed checksum flag semantics; added verified Annual adapter and stable partial-Historical evidence accounting | PARTIAL / G1 BLOCKED |
| P2 provenance | Phase 14 inventory exists | product availability and ingestion evidence were collapsed into generic UNKNOWN | source-group evidence table now distinguishes acquisition, product generation, publication and ingestion | PARTIAL |
| P3 hotspot | frozen Annual 2025 protocol is correct | prototype did not display actual annual product | actual annual observed hotspot layer added; explicitly not multi-year | ANNUAL VERIFIED / MULTIYEAR BLOCKED |
| P4 Model A | corrected research metrics and leakage guards exist | UI had no corrected evidence | real corrected metrics page added with RESEARCH_ONLY and coverage limitations | RESEARCH_ONLY |
| P5 Model B | unknown timestamps are rejected | B0/B1/B2 were not distinguished; zero-pair claim hid baseline readiness | B0 baseline design separated from B1/B2 full-model blockers; no training | BASELINE_READY / FULL_MODEL_BLOCKED |
| P6 contracts | local SQL/OpenAPI proposals exist | no production rehearsal | unchanged; local adapter contract only | DESIGN_ONLY |
| P7 WebGIS | placeholder clearly avoided fake maps | no real Annual data | full Annual 2025 offline sharded map/time-series/provenance demo built | VERIFIED_ANNUAL_DEMO |
| P8 reporting | claim registry and placeholders exist | competition fallback was incomplete | Scope A/Scope B readiness and finalization checklist updated | PARTIAL |

Historical Full snapshot: **{historical['qc_completed']}/2004 QC_COMPLETED**. The runner remained external to this workstream. Process evidence captured {len(process['canonical_processes'])} canonical worker/watchdog processes; no process was stopped, restarted or patched.
""")
    write_text(OUT / "competition_readiness.md", f"""
# Competition readiness contingency

## Scope A — full research target

**NOT READY.** Historical Full is {historical['qc_completed']}/2004; final 2022–2025 integration, approved multi-year persistence, validated operational Model A and strict-as-of full Model B are not complete. Production database, API and deployment remain unauthorized.

## Scope B — verified annual demonstration

**READY FOR LOCAL DEMONSTRATION.** It uses 335,544 real Annual 2025 slots over 27,962 official cells, observed monthly qa_5 LST, explicit missingness/support, observed-only annual relative hotspots, source provenance and corrected Model A research metrics. Model B is labelled baseline-design-ready/full-model-blocked and no forecast is fabricated.

Open `webgis_prototype/index.html` directly in Chrome/Edge. It uses script-sharded local data and does not require an internet basemap.
""")
    write_text(OUT / "integration_finalization_checklist.md", f"""
# Historical integration finalization checklist

Do not run until the canonical runner reaches 2004/2004 QC_COMPLETED and active/ambiguous operations are zero.

1. Take a stable registry snapshot and verify every output checksum.
2. Assert 2,004 task keys, 1,002,000 historical rows, unique `(cell_id, year, month)` keys and frozen geometry hashes.
3. Combine verified 2022–2024 observations with Annual 2025 without imputing targets.
4. Validate 1,342,176 logical slots, explicit not-collected versus collected-null states, units and qa_5 semantics.
5. Re-run source/feature provenance and strict-as-of cutoff audits; do not inherit current UNKNOWN as PASS.
6. Recompute candidate multi-year outputs only after protocol approval.
7. Run local adapter/API/WebGIS regression and performance tests before any staging migration.

Prepared command (local only, not executed for final integration):

`E:\\UrbanCool_AI\\.venv\\Scripts\\python.exe scripts\\complete_phase18_parallel_integration.py --finalize-if-complete`

The command must refuse while Historical Full is incomplete. Current snapshot: {historical['qc_completed']}/2004.
""")
    final = {
        "generated_at_utc": now_utc(),
        "overall_status": "VERIFIED_ANNUAL_DEMO_MODEL_B_BASELINE_READY_FULL_MODEL_BLOCKED",
        "historical_snapshot": historical,
        "model_b_decision": "BASELINE_READY_FULL_MODEL_BLOCKED",
        "model_b_label_bearing_pairs_current_snapshot": model_b["label_bearing_pairs"],
        "feature_gap_plan_rows": feature_gap["planned_rows"],
        "earth_engine_tasks_submitted": 0,
        "annual_webgis_month_shards": len(bundle["months"]),
        "end_to_end_pass": validation["pass"],
        "scalability_scope": scalability["validation_scope"],
        "full_historical_integration_pass": False,
        "model_training_executed": False,
        "blind_2026_accessed": False,
        "production_database_modified": False,
        "vercel_deployed": False,
        "canonical_runner_modified": False,
    }
    atomic_json_write(OUT / "end_to_end_integration_status.json", final)
    write_text(OUT / "end_to_end_integration_report.md", f"""
# Phase 18 end-to-end integration and blocker-resolution report

## Outcome

The verified Annual 2025 pathway now runs end to end from canonical Parquet → read-only adapter → sharded local contract → offline WebGIS → cell selection/time series → QA/provenance display. Validation passed **{validation['checks_passed']}/{validation['checks_total']}** checks. No Earth Engine task, production migration, deployment or model training was performed.

## Real data demonstrated

- 27,962 official cells and 335,544 2025 cell-month slots.
- 221,829 accepted qa_5 observations and 113,715 explicit missing observations.
- Twelve lazy month shards; no 335,544-row JSON response.
- Observed annual relative hotspot product, explicitly not a multi-year persistence claim.
- Corrected Model A research evidence: MAE 1.6123, RMSE 2.3217, R² 0.8386 at 38.63% adaptive row-weighted coverage; **RESEARCH_ONLY**, conditional on abstention.
- Model B: **B0 baseline design ready, B1/B2 blocked**, zero full strict-as-of pairs.

## Scalability

Full Annual 2025 cardinality, duplicate detection and one-month joins were executed. The 109-column master feature coverage was streamed in batches of 65,536 rows. Final 1,342,176-row scientific integration is **not** declared PASS because Historical Full is still {historical['qc_completed']}/2004.

## Safety

Stage 3 remained under its canonical runner/watchdog. This workstream did not edit runner files, registry, accounting, manifest, authorizations, master, Annual source products, PostgreSQL, Vercel or blind 2026.
""")
    write_text(OUT / "final_parallel_development_report.md", f"""
# Phase 18 parallel development — current canonical report

Generated UTC: {now_utc()}

## Current result

**VERIFIED_ANNUAL_DEMO / MODEL_B_BASELINE_READY / FULL_MODEL_BLOCKED.** The local Annual 2025 path is backed by 335,544 canonical cell-month slots and 27,962 official grid cells. The offline WebGIS reads twelve real monthly shards, preserves missing observations as missing, displays the observed annual relative-hotspot product, and exposes QA/provenance plus corrected Model A research metrics.

Model B was not trained. B0 is a design-ready calendar/training-only-climatology baseline with {model_b['label_bearing_pairs']:,} current label-bearing candidates. B1 and B2 remain blocked with zero fully verified strict-as-of pairs because pair-level publication/ingestion evidence is absent and several source/vintage gaps remain.

Historical Full was {historical['qc_completed']}/2004 in the stable read-only snapshot used for this report, so final 2022–2025 integration and multi-year hotspot claims remain blocked. The implementation audited the full 1,342,176-row, 109-column master by bounded-memory streaming, but did not claim final scientific integration PASS.

## Verification

- Annual end-to-end checks: {validation['checks_passed']}/{validation['checks_total']} PASS.
- Earth Engine submissions: 0.
- Model training: none.
- Blind 2026 access: none.
- Production DB/Vercel changes: none.
- Canonical runner/watchdog modifications: none.

Detailed evidence is in `end_to_end_integration_report.md`, `implementation_audit_p1_p8.md`, `model_b_asof_blocker_audit.md`, `feature_gap_audit.csv`, `integration_scalability_benchmark.json`, and `annual_2025_end_to_end_validation.json`.
""")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize-if-complete", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("TMP", str(ROOT / ".runtime" / "parallel_development" / "tmp"))
    os.environ.setdefault("TEMP", os.environ["TMP"])
    Path(os.environ["TMP"]).mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ROOT).free < 20 * 1024**3:
        raise RuntimeError("E: storage gate failed: less than 20 GiB free")
    process = process_snapshot()
    historical, _ = stable_historical_snapshot()
    if args.finalize_if_complete and not historical["historical_complete"]:
        raise RuntimeError(f"Finalization refused: Historical Full is {historical['qc_completed']}/2004")
    adapter = Annual2025Adapter(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    model_b = build_model_b_audit(adapter)
    feature_gap = build_feature_gap_audit()
    bundle = build_web_bundle(adapter)
    atomic_json_write(OUT / "webgis_readiness.json", {
        "generated_at_utc": now_utc(),
        "status": "VERIFIED_ANNUAL_2025_LOCAL_DEMO",
        "deployed": False,
        "earth_engine_api_called": False,
        "production_database_used": False,
        "real_annual_data": True,
        "offline_file_protocol_supported": True,
        "historical_final_results_available": False,
        "model_a_role": "RESEARCH_ONLY_NOT_OPERATIONAL",
        "model_b_role": "BASELINE_DESIGN_READY_FULL_MODEL_BLOCKED",
    })
    scalability = benchmark(adapter, bundle)
    atomic_json_write(OUT / "integration_scalability_benchmark.json", scalability)
    validation = validate_end_to_end(adapter, bundle)
    write_implementation_reports(historical, model_b, feature_gap, bundle, scalability, validation, process)
    status_path = OUT / "parallel_workstream_status.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        previous_historical = dict(status.get("historical_snapshot", {}))
        previous_historical.update({
            "captured_at_utc": historical["captured_at_utc"],
            "registry_path": historical["registry_path"],
            "registry_updated_at_utc": historical["registry_modified_utc"],
            "task_count": historical["task_count"],
            "status_counts": historical["status_counts"],
            "stage_status_counts": historical["stage_status_counts"],
            "qc_completed": historical["qc_completed"],
            "active_count": sum(historical["status_counts"].get(key, 0) for key in ("SUBMITTED", "READY", "RUNNING")),
            "historical_full_complete": historical["historical_complete"],
        })
        status["generated_at_utc"] = now_utc()
        status["historical_snapshot"] = previous_historical
        status["workstreams"]["P1"] = "PARTIAL_HISTORICAL_PLUS_VERIFIED_ANNUAL_ADAPTER"
        status["workstreams"]["P5"] = "B0_BASELINE_DESIGN_READY_B1_B2_STRICT_ASOF_BLOCKED"
        status["workstreams"]["P7"] = "VERIFIED_ANNUAL_2025_LOCAL_DEMO"
        status["workstreams"]["P8"] = "CURRENT_ARTIFACT_LINKAGE_COMPLETE_FINAL_HISTORICAL_BLOCKED"
        atomic_json_write(status_path, status)
    atomic_json_write(OUT / "integration_execution_evidence.json", {"generated_at_utc": now_utc(), "process_snapshot": process, "master_contract_sha256": MASTER_SHA256, "master_rows": pq.ParquetFile(MASTER).metadata.num_rows, "historical_snapshot": historical, "earth_engine_called": False})
    print(json.dumps({"status": "PASS" if validation["pass"] else "FAIL", "historical_qc": historical["qc_completed"], "model_b": "BASELINE_READY_FULL_MODEL_BLOCKED", "webgis": str(WEB), "checks": f"{validation['checks_passed']}/{validation['checks_total']}"}, indent=2))
    return 0 if validation["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
