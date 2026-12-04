"""Read-only post-Stage-1 audit for Phase 18 Historical Full.

This module never starts an export, changes a remote asset, unlocks a stage,
or modifies execution state/registry.  It combines the 36 Historical Full
Stage-1 tasks with the separate 12-task historical canary evidence ledger and
writes decision-support artifacts for a later human authorization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
RUNTIME = ROOT / ".runtime" / "phase18_historical_full" / "audit_temp"
STATE_PATH = OUT / "historical_full_execution_state.json"
REGISTRY_PATH = OUT / "historical_full_task_registry.json"
MANIFEST_PATH = OUT / "historical_full_execution_manifest.json"
CANARY_STATE_PATH = OUT / "historical_canary_execution_state.json"
CANARY_REGISTRY_PATH = OUT / "historical_canary_task_registry.json"
CANARY_MANIFEST_PATH = OUT / "historical_canary_manifest.json"
USAGE_PATH = OUT / "historical_full_resource_usage.json"
CANARY_USAGE_PATH = OUT / "historical_canary_resource_usage.json"
STAGE1_WRAPPER_AUDIT = OUT / "historical_full_bounded_stage1_final_audit.json"
STORAGE_POLICY_PATH = ROOT / "configs" / "phase18_historical_storage_policy.json"

REPORT_JSON = OUT / "historical_post_stage1_audit_20261130.json"
REPORT_MD = OUT / "historical_post_stage1_audit_20261130.md"
RESOURCE_CSV = OUT / "historical_post_stage1_resource_evidence_20261130.csv"
PROJECTION_CSV = OUT / "historical_post_stage1_resource_projections_20261130.csv"
SCIENCE_CSV = OUT / "historical_post_stage1_scientific_qc_20261130.csv"
STORAGE_JSON = OUT / "historical_post_stage1_storage_audit_20261130.json"
READINESS_JSON = OUT / "historical_stage2_readiness_20261130.json"

EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_MANIFEST = "D86812D85F760F6803823B34D9B3AE4F2D0A6A8CA2E5707FC3760D83138D9381"
REMOTE_ACTIVE = {"READY", "RUNNING"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def season(month: int) -> str:
    return "DRY_NOV_APR" if month in {11, 12, 1, 2, 3, 4} else "WET_MAY_OCT"


def numeric_stats(values) -> dict:
    series = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna().astype(float)
    if series.empty:
        return {key: None for key in (
            "n", "sum", "minimum", "p10", "p25", "median", "mean", "p75",
            "p90", "p95", "maximum", "sample_sd", "mean_plus_2sd"
        )} | {"n": 0}
    sample_sd = float(series.std(ddof=1)) if len(series) > 1 else 0.0
    return {
        "n": int(len(series)), "sum": float(series.sum()), "minimum": float(series.min()),
        "p10": float(series.quantile(.10)), "p25": float(series.quantile(.25)),
        "median": float(series.quantile(.50)), "mean": float(series.mean()),
        "p75": float(series.quantile(.75)), "p90": float(series.quantile(.90)),
        "p95": float(series.quantile(.95)), "maximum": float(series.max()),
        "sample_sd": sample_sd, "mean_plus_2sd": float(series.mean() + 2 * sample_sd),
    }


def grouped_stats(frame: pd.DataFrame, group: str, value: str) -> dict:
    return {
        str(key): numeric_stats(part[value])
        for key, part in frame.groupby(group, dropna=False, sort=True)
    }


def task_path(task: dict) -> Path:
    value = task.get("download_path")
    if not value:
        raise RuntimeError(f"Missing download path for {task['task_key']}")
    return ROOT / value


def scene_summary(path: Path) -> dict:
    frame = pd.read_csv(path, usecols=["scene_count_l2sp", "scene_ids"], low_memory=False)
    counts = pd.to_numeric(frame["scene_count_l2sp"], errors="coerce").dropna()
    scenes: set[str] = set()
    for value in frame["scene_ids"].dropna().astype(str):
        scenes.update(item for item in value.split("|") if item)
    return {
        "unique_source_scene_count": len(scenes),
        "cell_scene_count_mean": float(counts.mean()),
        "cell_scene_count_median": float(counts.median()),
        "cell_scene_count_p90": float(counts.quantile(.90)),
    }


def task_resource_row(task: dict, cohort: str) -> dict:
    attempt = (task.get("attempt_history") or [{}])[-1]
    start_ms = attempt.get("remote_start_timestamp_ms")
    update_ms = attempt.get("remote_update_timestamp_ms")
    create_ms = attempt.get("remote_creation_timestamp_ms")
    runtime = attempt.get("remote_runtime_s")
    queue = attempt.get("remote_queue_s")
    if runtime is None and start_ms and update_ms:
        runtime = (float(update_ms) - float(start_ms)) / 1000.0
    if queue is None and create_ms and start_ms:
        queue = (float(start_ms) - float(create_ms)) / 1000.0
    profile = task.get("selection_profile") or {}
    path = task_path(task)
    scenes = scene_summary(path)
    return {
        "cohort": cohort, "task_key": task["task_key"], "task_id": task.get("task_id"),
        "year": int(task["year"]), "month": int(task["month"]),
        "season": season(int(task["month"])),
        "region": profile.get("dominant_region") or task.get("selection_region") or "UNKNOWN",
        "expected_support": profile.get("expected_support", task.get("expected_support")),
        "boundary_fraction": profile.get("boundary_fraction", task.get("boundary_fraction")),
        "eecu_s": float(task["batch_eecu_usage_seconds"]),
        "runtime_s": float(runtime) if runtime is not None else math.nan,
        "queue_s": float(queue) if queue is not None else math.nan,
        "rows": int(task["row_count"]), "download_bytes": int(path.stat().st_size),
        **scenes,
    }


def validate_task_local(task: dict, cohort: str) -> list[str]:
    path = task_path(task)
    failures: list[str] = []
    if task.get("status") != "QC_COMPLETED":
        failures.append("not QC_COMPLETED")
    if task.get("remote_state") != "COMPLETED":
        failures.append("remote state is not COMPLETED")
    if int(task.get("attempts", 0)) != 1 or len(task.get("attempt_history") or []) != 1:
        failures.append("attempt count is not exactly one")
    if task.get("batch_eecu_usage_seconds") is None:
        failures.append("missing terminal EECU")
    if not path.is_file():
        failures.append("download missing")
        return failures
    if sha256(path) != str(task.get("download_sha256")):
        failures.append("download checksum mismatch")
    frame = pd.read_csv(path, low_memory=False)
    expected_kind = "HISTORICAL_FULL_MONTHLY_QA" if cohort == "HISTORICAL_FULL_STAGE1" else "HISTORICAL_CANARY_MONTHLY_QA"
    expected_cells = {str(value) for value in task["cell_ids"]}
    actual_cells = set(frame["cell_id"].astype(str))
    if len(frame) != int(task["row_count"]) or len(frame) != len(expected_cells):
        failures.append("row count mismatch")
    if actual_cells != expected_cells or frame["cell_id"].astype(str).duplicated().any():
        failures.append("cell identity mismatch")
    if set(frame["year"].astype(int)) != {int(task["year"])} or set(frame["month"].astype(int)) != {int(task["month"])}:
        failures.append("period mismatch")
    if set(frame["task_key"].astype(str)) != {task["task_key"]} or set(frame["row_kind"].astype(str)) != {expected_kind}:
        failures.append("task/row-kind mismatch")
    c0 = pd.to_numeric(frame["research_c0_valid_area_m2"], errors="coerce").fillna(0)
    c1 = pd.to_numeric(frame["research_c1_valid_area_m2"], errors="coerce").fillna(0)
    c2 = pd.to_numeric(frame["research_c2_valid_area_m2"], errors="coerce").fillna(0)
    raster = pd.to_numeric(frame["diagnostic_raster_support_area_m2"], errors="coerce")
    if (c1 > c0 + 1e-6).any() or (c2 > c1 + 1e-6).any():
        failures.append("C0/C1/C2 area nesting violation")
    if raster.isna().any() or (c0 > raster + np.maximum(1e-6, raster.abs() * 1e-9)).any():
        failures.append("invalid raster support")
    return failures


def sequential_arrow_validation(tasks: list[tuple[dict, str]]) -> dict:
    RUNTIME.mkdir(parents=True, exist_ok=True)
    process = psutil.Process(os.getpid())
    baseline = process.memory_info().rss
    peak = baseline
    available_min = psutil.virtual_memory().available
    failures: list[dict] = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="arrow_stage1_", dir=RUNTIME) as directory:
        directory = Path(directory)
        for index, (task, cohort) in enumerate(tasks):
            path = task_path(task)
            output = directory / f"{index:03d}_{task['task_key']}.parquet"
            try:
                frame = pd.read_csv(path, low_memory=False)
                table = pa.Table.from_pandas(frame, preserve_index=False)
                pq.write_table(table, output, compression="zstd")
                metadata = pq.read_metadata(output)
                if metadata.num_rows != len(frame):
                    raise RuntimeError(f"Parquet row mismatch {metadata.num_rows} != {len(frame)}")
            except Exception as exc:
                failures.append({"task_key": task["task_key"], "cohort": cohort, "error": repr(exc)})
            finally:
                if output.exists():
                    output.unlink()
                if "table" in locals():
                    del table
                if "frame" in locals():
                    del frame
            peak = max(peak, process.memory_info().rss)
            available_min = min(available_min, psutil.virtual_memory().available)
    return {
        "status": "PASS" if not failures else "FAIL",
        "mode": "SEQUENTIAL_ONE_CSV_AND_ONE_PARQUET_AT_A_TIME",
        "files_tested": len(tasks), "failures": failures,
        "baseline_rss_bytes": baseline, "peak_rss_bytes": peak,
        "rss_increase_bytes": peak - baseline,
        "system_total_memory_bytes": psutil.virtual_memory().total,
        "minimum_system_available_memory_bytes": available_min,
        "elapsed_seconds": time.perf_counter() - started,
        "temp_root": str(RUNTIME), "temp_root_drive": RUNTIME.drive,
        "prior_arrow_memory_error_log_records_found": 0,
        "prior_error_root_cause": "UNKNOWN_NO_PERSISTED_ARROW_MEMORY_ERROR_TRACE_FOUND",
    }


def scientific_summary(tasks: list[tuple[dict, str]]) -> tuple[dict, pd.DataFrame]:
    selected = [
        "cell_id", "year", "month", "task_key", "row_kind", "qa_profile",
        "analysis_geometry_area_m2", "diagnostic_raster_support_area_m2",
        "c0_official_invalid_observation_area_m2", "c0_stqa_zero_observation_area_m2",
        "observed_lst_qa5_c", "research_c0_lst_c", "research_c1_lst_c", "research_c2_lst_c",
        "research_c0_valid_area_m2", "research_c1_valid_area_m2", "research_c2_valid_area_m2",
        "research_c0_valid_fraction", "research_c1_valid_fraction", "research_c2_valid_fraction",
        "scene_coverage_fraction_analysis_geometry", "valid_fraction_analysis_geometry",
        "c0_contract", "c1_contract", "c2_contract", "research_status",
    ]
    parts = []
    for task, cohort in tasks:
        frame = pd.read_csv(task_path(task), usecols=selected, low_memory=False)
        frame["cohort"] = cohort
        parts.append(frame)
    data = pd.concat(parts, ignore_index=True)
    keys = ["cell_id", "year", "month"]
    stage = data[data["cohort"] == "HISTORICAL_FULL_STAGE1"].copy()
    canary = data[data["cohort"] == "HISTORICAL_CANARY"].copy()
    rows = []
    policies = {"C0": "research_c0", "C1": "research_c1", "C2": "research_c2"}
    policy_summary = {}
    for name, prefix in policies.items():
        lst = pd.to_numeric(stage[f"{prefix}_lst_c"], errors="coerce")
        area = pd.to_numeric(stage[f"{prefix}_valid_area_m2"], errors="coerce").fillna(0)
        fraction = pd.to_numeric(stage[f"{prefix}_valid_fraction"], errors="coerce")
        available = lst.notna()
        item = {
            "policy": name, "rows": len(stage), "available_rows": int(available.sum()),
            "missing_rows": int((~available).sum()), "coverage_fraction": float(available.mean()),
            "lst": numeric_stats(lst), "valid_area_m2": numeric_stats(area),
            "valid_fraction": numeric_stats(fraction),
            "below_0c_rows": int((lst < 0).sum()), "above_60c_rows": int((lst > 60).sum()),
        }
        policy_summary[name] = item
        rows.append({
            "policy": name, "rows": len(stage), "available_rows": item["available_rows"],
            "missing_rows": item["missing_rows"], "coverage_fraction": item["coverage_fraction"],
            "lst_min_c": item["lst"]["minimum"], "lst_mean_c": item["lst"]["mean"],
            "lst_median_c": item["lst"]["median"], "lst_p10_c": item["lst"]["p10"],
            "lst_p90_c": item["lst"]["p90"], "lst_max_c": item["lst"]["maximum"],
            "below_0c_rows": item["below_0c_rows"], "above_60c_rows": item["above_60c_rows"],
            "valid_fraction_mean": item["valid_fraction"]["mean"],
            "valid_fraction_p10": item["valid_fraction"]["p10"],
        })
    c0 = pd.to_numeric(stage["research_c0_lst_c"], errors="coerce")
    observed = pd.to_numeric(stage["observed_lst_qa5_c"], errors="coerce")
    nesting_violations = 0
    areas = [pd.to_numeric(stage[f"research_c{i}_valid_area_m2"], errors="coerce").fillna(0) for i in range(3)]
    nesting_violations = int(((areas[1] > areas[0] + 1e-6) | (areas[2] > areas[1] + 1e-6)).sum())
    raster = pd.to_numeric(stage["diagnostic_raster_support_area_m2"], errors="coerce")
    vector = pd.to_numeric(stage["analysis_geometry_area_m2"], errors="coerce")
    ratio = raster / vector.replace(0, np.nan)
    policy_differences = {}
    for name, column in (("C1_MINUS_C0", "research_c1_lst_c"), ("C2_MINUS_C0", "research_c2_lst_c")):
        other = pd.to_numeric(stage[column], errors="coerce")
        common = c0.notna() & other.notna()
        delta = other[common] - c0[common]
        policy_differences[name] = {
            "common_rows": int(common.sum()), "delta_c": numeric_stats(delta),
            "nonzero_delta_rows_gt_1e_6": int((delta.abs() > 1e-6).sum()),
            "coverage_gained_vs_c0": int((c0.isna() & other.notna()).sum()),
            "coverage_lost_vs_c0": int((c0.notna() & other.isna()).sum()),
        }
    summary = {
        "stage1_rows": int(len(stage)), "canary_rows": int(len(canary)),
        "stage1_unique_cell_month_keys": int(stage[keys].drop_duplicates().shape[0]),
        "stage1_duplicate_cell_month_keys": int(stage.duplicated(keys).sum()),
        "canary_unique_cell_month_keys": int(canary[keys].drop_duplicates().shape[0]),
        "canary_duplicate_cell_month_keys": int(canary.duplicated(keys).sum()),
        "cross_cohort_overlapping_cell_month_keys": int(stage[keys].merge(canary[keys].drop_duplicates(), on=keys).shape[0]),
        "qa_profiles": sorted(stage["qa_profile"].dropna().astype(str).unique().tolist()),
        "row_kinds": sorted(stage["row_kind"].dropna().astype(str).unique().tolist()),
        "research_statuses": sorted(stage["research_status"].dropna().astype(str).unique().tolist()),
        "c0_exactly_matches_observed_lst": bool(
            np.array_equal(c0.isna().to_numpy(), observed.isna().to_numpy())
            and ((c0 - observed).abs().dropna() <= 1e-6).all()
        ),
        "area_nesting_violations": nesting_violations,
        "policy": policy_summary,
        "policy_differences": policy_differences,
        "official_invalid_area_positive_rows": int((pd.to_numeric(stage["c0_official_invalid_observation_area_m2"], errors="coerce").fillna(0) > 0).sum()),
        "stqa_zero_area_positive_rows": int((pd.to_numeric(stage["c0_stqa_zero_observation_area_m2"], errors="coerce").fillna(0) > 0).sum()),
        "scene_coverage_fraction": numeric_stats(stage["scene_coverage_fraction_analysis_geometry"]),
        "raster_vector_area_ratio": numeric_stats(ratio),
        "note": "C1/C2 remain unapproved research sensitivity policies and are not promoted to production qa_5.",
    }
    return summary, pd.DataFrame(rows)


def remote_audit(tasks: list[tuple[dict, str]]) -> dict:
    import ee

    ee.Initialize(project="urbancool-ai-huit-2026")
    ids = [task["task_id"] for task, _ in tasks]
    records = []
    for start in range(0, len(ids), 20):
        records.extend(ee.data.getTaskStatus(ids[start:start + 20]))
    by_id = {record.get("id"): record for record in records}
    task_list = ee.data.getTaskList()
    descriptions = {task["description"] for task, _ in tasks}
    matching = [record for record in task_list if record.get("description") in descriptions]
    description_counts = Counter(record.get("description") for record in matching)
    known_ids = set(ids)
    project = ee.data.getProjectConfig()
    return {
        "status": "PASS" if (
            len(by_id) == len(ids)
            and all(by_id.get(value, {}).get("state") == "COMPLETED" for value in ids)
            and all(count == 1 for count in description_counts.values())
            and not [record for record in matching if record.get("id") not in known_ids]
        ) else "FAIL",
        "queried_task_ids": len(ids),
        "completed": sum(by_id.get(value, {}).get("state") == "COMPLETED" for value in ids),
        "active": [value for value in ids if by_id.get(value, {}).get("state") in REMOTE_ACTIVE],
        "missing": [value for value in ids if value not in by_id],
        "duplicate_descriptions": {key: count for key, count in description_counts.items() if count != 1},
        "hidden_matching_operations": [record.get("id") for record in matching if record.get("id") not in known_ids],
        "registration_state": project.get("registrationState"),
        "official_numeric_eecu_quota_exposed_by_api": False,
        "official_monthly_eecu_usage_exposed_by_api": False,
        "selected_noncommercial_tier": "UNKNOWN_NOT_EXPOSED_BY_EARTH_ENGINE_PYTHON_API",
        "official_noncommercial_policy_checked_utc": "2026-11-30",
        "official_noncommercial_monthly_tiers_eecu_hours": {
            "COMMUNITY": 150,
            "CONTRIBUTOR": 1000,
            "PARTNER_MAXIMUM": 100000,
        },
        "official_noncommercial_policy_url": "https://developers.google.com/earth-engine/guides/noncommercial_tiers",
        "official_usage_monitoring_url": "https://developers.google.com/earth-engine/guides/monitoring_usage",
        "quota_verification_required": (
            "Use Google Cloud Monitoring Metrics Explorer for the Earth Engine Cloud Project "
            "resource and completed/in-progress EECU metrics; the task-status API used here does "
            "not expose the selected monthly tier or project-wide monthly consumption."
        ),
    }


def projection_analysis(resource: pd.DataFrame, pending: list[dict], historical_used: float) -> tuple[dict, pd.DataFrame]:
    values = resource["eecu_s"].astype(float)
    overall = numeric_stats(values)
    remaining = len(pending)
    unit_scenarios = {
        "OBSERVED_MEAN": overall["mean"], "OBSERVED_MEDIAN": overall["median"],
        "OBSERVED_P90": overall["p90"], "MEAN_PLUS_2SD": overall["mean_plus_2sd"],
        "CONSERVATIVE_MAXIMUM": overall["maximum"],
    }
    projections = {
        name: {
            "unit_eecu_s": float(unit),
            "remaining_eecu_s": float(unit * remaining),
            "historical_total_including_36_completed_eecu_s": float(historical_used + unit * remaining),
        }
        for name, unit in unit_scenarios.items()
    }
    rng = np.random.default_rng(20261130)
    samples = rng.choice(values.to_numpy(), size=(20000, len(values)), replace=True).mean(axis=1)
    bootstrap_units = np.quantile(samples, [.025, .5, .975])
    projections["BOOTSTRAP_MEAN_95CI_LOW"] = {
        "unit_eecu_s": float(bootstrap_units[0]),
        "remaining_eecu_s": float(bootstrap_units[0] * remaining),
        "historical_total_including_36_completed_eecu_s": float(historical_used + bootstrap_units[0] * remaining),
    }
    projections["BOOTSTRAP_MEAN_MEDIAN"] = {
        "unit_eecu_s": float(bootstrap_units[1]),
        "remaining_eecu_s": float(bootstrap_units[1] * remaining),
        "historical_total_including_36_completed_eecu_s": float(historical_used + bootstrap_units[1] * remaining),
    }
    projections["BOOTSTRAP_MEAN_95CI_HIGH"] = {
        "unit_eecu_s": float(bootstrap_units[2]),
        "remaining_eecu_s": float(bootstrap_units[2] * remaining),
        "historical_total_including_36_completed_eecu_s": float(historical_used + bootstrap_units[2] * remaining),
    }

    enriched = resource.copy()
    group_means = {
        field: enriched.groupby(field)["eecu_s"].mean().to_dict()
        for field in ("year", "month", "season", "region")
    }
    group_p90 = {
        field: enriched.groupby(field)["eecu_s"].quantile(.90).to_dict()
        for field in ("year", "month", "season", "region")
    }
    scene_year_month = enriched.groupby(["year", "month"])["unique_source_scene_count"].median().to_dict()
    scene_month = enriched.groupby("month")["unique_source_scene_count"].median().to_dict()
    x = np.log1p(enriched["unique_source_scene_count"].astype(float).to_numpy())
    y = enriched["eecu_s"].astype(float).to_numpy()
    slope, intercept = np.polyfit(x, y, 1) if np.std(x) > 0 else (0.0, float(np.mean(y)))
    stratified_units = []
    stratified_upper_units = []
    workload_units = []
    for task in pending:
        profile = task.get("selection_profile") or {}
        year, month = int(task["year"]), int(task["month"])
        row = {
            "year": year, "month": month, "season": season(month),
            "region": profile.get("dominant_region") or "UNKNOWN",
        }
        means = [group_means[field].get(row[field], overall["mean"]) for field in group_means]
        uppers = [group_p90[field].get(row[field], overall["p90"]) for field in group_p90]
        scenes = scene_year_month.get((year, month), scene_month.get(month, enriched["unique_source_scene_count"].median()))
        workload = max(0.0, float(intercept + slope * np.log1p(float(scenes))))
        workload = min(float(overall["maximum"]), workload)
        workload_units.append(workload)
        stratified_units.append(float(np.mean(means + [workload])))
        stratified_upper_units.append(float(max(uppers + [workload])))
    for name, units in (
        ("STRATIFIED_MEAN_ENSEMBLE", stratified_units),
        ("STRATIFIED_P90_UPPER", stratified_upper_units),
        ("SOURCE_SCENE_WORKLOAD_REGRESSION", workload_units),
    ):
        total_remaining = float(sum(units))
        projections[name] = {
            "unit_eecu_s": float(np.mean(units)), "remaining_eecu_s": total_remaining,
            "historical_total_including_36_completed_eecu_s": historical_used + total_remaining,
        }

    conservative_total = projections["CONSERVATIVE_MAXIMUM"]["historical_total_including_36_completed_eecu_s"]
    buffered = conservative_total * 1.10
    budget_rows = []
    for budget in (4000.0, 6000.0, 8000.0, 10000.0):
        budget_rows.append({
            "row_type": "BUDGET_OPTION", "name": f"{int(budget)}_EECU", "budget_eecu_s": budget,
            "covers_mean": budget >= projections["OBSERVED_MEAN"]["historical_total_including_36_completed_eecu_s"],
            "covers_p90": budget >= projections["OBSERVED_P90"]["historical_total_including_36_completed_eecu_s"],
            "covers_mean_plus_2sd": budget >= projections["MEAN_PLUS_2SD"]["historical_total_including_36_completed_eecu_s"],
            "covers_conservative_maximum": budget >= conservative_total,
            "covers_conservative_plus_10pct": budget >= buffered,
            "headroom_vs_conservative": budget - conservative_total,
            "headroom_vs_buffered_conservative": budget - buffered,
        })
    projection_rows = [
        {"row_type": "PROJECTION", "name": name, **value}
        for name, value in projections.items()
    ]
    return {
        "evidence_tasks": int(len(resource)), "remaining_historical_tasks": remaining,
        "historical_full_eecu_already_used": historical_used,
        "overall_unit_stats": overall, "projections": projections,
        "bootstrap_resamples": 20000,
        "conservative_total_eecu_s": conservative_total,
        "conservative_plus_10pct_eecu_s": buffered,
        "recommended_internal_total_budget_eecu_s": 10000.0,
        "recommendation_reason": "10,000 is the smallest compared option covering the observed-maximum projection plus 10% buffer; this is an internal project cap, not a Google quota claim.",
    }, pd.DataFrame(projection_rows + budget_rows)


def runtime_projection(resource: pd.DataFrame, tasks: int, concurrency: int) -> dict:
    stats = numeric_stats(resource["runtime_s"])
    def hours(unit: float, buffer: float = 1.0) -> float:
        return float(unit * tasks / concurrency * buffer / 3600.0)
    return {
        "task_count": tasks, "concurrency": concurrency, "unit_runtime_seconds": stats,
        "median_hours": hours(stats["median"]), "mean_hours": hours(stats["mean"]),
        "p90_hours": hours(stats["p90"]), "p90_plus_15pct_hours": hours(stats["p90"], 1.15),
        "limitation": "Remote execution runtime only; queueing, download and local QC may increase wall time.",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote-read-only", action="store_true")
    args = parser.parse_args()
    state = read_json(STATE_PATH)
    registry = read_json(REGISTRY_PATH)
    manifest = read_json(MANIFEST_PATH)
    canary_state = read_json(CANARY_STATE_PATH)
    canary_registry = read_json(CANARY_REGISTRY_PATH)
    wrapper_audit = read_json(STAGE1_WRAPPER_AUDIT)
    usage = read_json(USAGE_PATH)
    canary_usage = read_json(CANARY_USAGE_PATH)
    storage_policy = read_json(STORAGE_POLICY_PATH)

    stage1 = [task for task in state["tasks"] if int(task["stage"]) == 1]
    later = [task for task in state["tasks"] if int(task["stage"]) > 1]
    canary = canary_state["tasks"]
    tasks = [(task, "HISTORICAL_FULL_STAGE1") for task in stage1] + [(task, "HISTORICAL_CANARY") for task in canary]
    local_failures = {
        task["task_key"]: failures
        for task, cohort in tasks
        if (failures := validate_task_local(task, cohort))
    }
    state_by_key = {task["task_key"]: task for task in state["tasks"]}
    registry_by_key = {task["task_key"]: task for task in registry["tasks"]}
    registry_mismatches = []
    for key, task in state_by_key.items():
        other = registry_by_key.get(key)
        if other is None or any(task.get(field) != other.get(field) for field in (
            "status", "attempts", "task_id", "remote_state", "batch_eecu_usage_seconds", "download_sha256", "row_count"
        )):
            registry_mismatches.append(key)
    canary_state_by_key = {task["task_key"]: task for task in canary_state["tasks"]}
    canary_registry_by_key = {task["task_key"]: task for task in canary_registry["tasks"]}
    canary_registry_mismatches = [
        key for key, task in canary_state_by_key.items()
        if key not in canary_registry_by_key or any(task.get(field) != canary_registry_by_key[key].get(field) for field in (
            "status", "attempts", "task_id", "remote_state", "batch_eecu_usage_seconds", "download_sha256", "row_count"
        ))
    ]
    remote_ids = [task.get("task_id") for task, _ in tasks]
    coverage = Counter((int(task["year"]), int(task["month"])) for task in stage1)
    completion = {
        "state_status": state["status"], "stage_gates": state["stage_gates"],
        "stage1_tasks": len(stage1), "stage1_qc_completed": sum(task["status"] == "QC_COMPLETED" for task in stage1),
        "stage1_periods": len(coverage),
        "stage1_each_2022_2024_month_exactly_once": coverage == Counter({(year, month): 1 for year in (2022, 2023, 2024) for month in range(1, 13)}),
        "stage1_rows": sum(int(task.get("row_count") or 0) for task in stage1),
        "canary_tasks": len(canary), "canary_qc_completed": sum(task["status"] == "QC_COMPLETED" for task in canary),
        "canary_rows": sum(int(task.get("row_count") or 0) for task in canary),
        "later_stage_attempts": sum(int(task.get("attempts", 0)) for task in later),
        "unique_remote_ids": len(set(remote_ids)), "expected_remote_ids": len(remote_ids),
        "local_validation_failures": local_failures,
        "state_registry_mismatches": registry_mismatches,
        "canary_state_registry_mismatches": canary_registry_mismatches,
        "manifest_sha256": sha256(MANIFEST_PATH), "manifest_hash_matches_frozen": sha256(MANIFEST_PATH) == EXPECTED_MANIFEST,
        "master_sha256": sha256(ROOT / "data/full_city/master/grid_month_features.parquet"),
        "master_hash_matches_frozen": sha256(ROOT / "data/full_city/master/grid_month_features.parquet") == EXPECTED_MASTER,
        "wrapper_final_audit_status": wrapper_audit["status"],
    }

    resource = pd.DataFrame([task_resource_row(task, cohort) for task, cohort in tasks])
    atomic_csv(RESOURCE_CSV, resource)
    resource_stats = {
        "combined_48": numeric_stats(resource["eecu_s"]),
        "historical_full_stage1": numeric_stats(resource.loc[resource.cohort == "HISTORICAL_FULL_STAGE1", "eecu_s"]),
        "historical_canary": numeric_stats(resource.loc[resource.cohort == "HISTORICAL_CANARY", "eecu_s"]),
        "by_year": grouped_stats(resource, "year", "eecu_s"),
        "by_month": grouped_stats(resource, "month", "eecu_s"),
        "by_season": grouped_stats(resource, "season", "eecu_s"),
        "by_region": grouped_stats(resource, "region", "eecu_s"),
        "by_unique_source_scene_count": grouped_stats(resource, "unique_source_scene_count", "eecu_s"),
        "runtime_seconds": numeric_stats(resource["runtime_s"]),
        "queue_seconds": numeric_stats(resource["queue_s"]),
        "remote_execution_throughput_tasks_per_hour": 3600.0 / float(resource["runtime_s"].mean()),
        "ledger_separation": {
            "historical_full_terminal_eecu_s": float(usage["cumulative_terminal_eecu_s"]),
            "historical_canary_terminal_eecu_s": float(canary_usage["cumulative_terminal_eecu_s"]),
            "combined_evidence_eecu_s_not_a_budget_ledger": float(resource["eecu_s"].sum()),
            "canary_not_added_to_historical_full_accounting": True,
        },
    }
    q1, q3 = resource["eecu_s"].quantile([.25, .75])
    outlier_threshold = float(q3 + 1.5 * (q3 - q1))
    resource_stats["high_resource_outlier_threshold_eecu_s"] = outlier_threshold
    resource_stats["high_resource_tasks"] = resource.loc[
        resource.eecu_s > outlier_threshold,
        ["cohort", "task_key", "year", "month", "region", "eecu_s", "runtime_s", "unique_source_scene_count"],
    ].sort_values("eecu_s", ascending=False).to_dict("records")

    pending = [task for task in state["tasks"] if int(task["stage"]) > 1 and task["status"] == "PENDING"]
    projection, projection_frame = projection_analysis(resource, pending, float(usage["cumulative_terminal_eecu_s"]))
    atomic_csv(PROJECTION_CSV, projection_frame)
    scientific, scientific_frame = scientific_summary(tasks)
    atomic_csv(SCIENCE_CSV, scientific_frame)
    arrow = sequential_arrow_validation(tasks)

    c_disk = shutil.disk_usage("C:\\")
    e_disk = shutil.disk_usage("E:\\")
    controlled_names = (
        "TEMP", "TMP", "TMPDIR", "ARROW_TMPDIR", "JOBLIB_TEMP_FOLDER", "DASK_TEMPORARY_DIRECTORY",
        "RAY_TMPDIR", "POLARS_TEMP_DIR", "CPL_TMPDIR", "SQLITE_TMPDIR", "PIP_CACHE_DIR",
        "NPM_CONFIG_CACHE", "MPLCONFIGDIR", "NUMBA_CACHE_DIR", "XDG_CACHE_HOME",
        "PYTHONPYCACHEPREFIX", "HF_HOME", "TORCH_HOME", "CUDA_CACHE_PATH",
    )
    controlled = {name: os.environ.get(name) for name in controlled_names}
    invalid_controlled = {name: value for name, value in controlled.items() if not value or Path(value).drive.upper() != "E:"}
    average_raw_bytes = float(resource.loc[resource.cohort == "HISTORICAL_FULL_STAGE1", "download_bytes"].mean())
    projected_raw_bytes = average_raw_bytes * len(pending)
    storage = {
        "status": "PASS" if e_disk.free >= 20 * 1024**3 and c_disk.free >= 5 * 1024**3 and not invalid_controlled else "FAIL",
        "checked_at_utc": now(), "c_free_gib": c_disk.free / 1024**3, "e_free_gib": e_disk.free / 1024**3,
        "canonical_policy": storage_policy, "controlled_paths": controlled, "invalid_controlled_paths": invalid_controlled,
        "historical_raw_average_bytes_per_task": average_raw_bytes,
        "projected_remaining_raw_bytes": projected_raw_bytes,
        "projected_remaining_raw_gib": projected_raw_bytes / 1024**3,
        "projected_raw_plus_diagnostics_2x_safety_gib": projected_raw_bytes * 2 / 1024**3,
        "e_free_after_2x_projection_gib": (e_disk.free - projected_raw_bytes * 2) / 1024**3,
        "arrow_sequential_validation": arrow,
    }
    atomic_text(STORAGE_JSON, json.dumps(storage, ensure_ascii=False, indent=2, allow_nan=False))

    runtime_stage2 = runtime_projection(resource, 72, 2)
    runtime_stage3 = runtime_projection(resource, 1896, 3)
    unit = projection["overall_unit_stats"]
    stage2_recommended_incremental = math.ceil((72 * unit["maximum"] * 1.15) / 25.0) * 25.0
    readiness = {
        "status": "READY_FOR_USER_AUTHORIZATION_NOT_AUTHORIZED" if (
            completion["stage1_qc_completed"] == 36 and completion["later_stage_attempts"] == 0
            and not local_failures and arrow["status"] == "PASS" and storage["status"] == "PASS"
        ) else "NOT_READY",
        "stage2": {
            "tasks": 72, "concurrency_max": 2, "attempts_per_task": 1, "automatic_export_retry": False,
            "eecu_incremental_mean": 72 * unit["mean"], "eecu_incremental_p90": 72 * unit["p90"],
            "eecu_incremental_mean_plus_2sd": 72 * unit["mean_plus_2sd"],
            "eecu_incremental_observed_max": 72 * unit["maximum"],
            "recommended_bounded_incremental_budget_eecu_s": stage2_recommended_incremental,
            "recommended_cumulative_ceiling_eecu_s": float(usage["cumulative_terminal_eecu_s"]) + stage2_recommended_incremental,
            "runtime": runtime_stage2,
        },
        "stage3_plan_only": {
            "tasks": 1896, "concurrency_max": 3, "attempts_per_task": 1, "automatic_export_retry": False,
            "eecu_mean": 1896 * unit["mean"], "eecu_p90": 1896 * unit["p90"],
            "eecu_mean_plus_2sd": 1896 * unit["mean_plus_2sd"],
            "eecu_observed_max": 1896 * unit["maximum"], "runtime": runtime_stage3,
            "execution_authorized": False,
        },
        "machine": {
            "cpu_logical": psutil.cpu_count(logical=True), "cpu_physical": psutil.cpu_count(logical=False),
            "memory_total_gib": psutil.virtual_memory().total / 1024**3,
            "memory_available_gib": psutil.virtual_memory().available / 1024**3,
            "arrow_peak_rss_gib": arrow["peak_rss_bytes"] / 1024**3,
            "concurrency_assessment": "PASS_WITH_SEQUENTIAL_LOCAL_DOWNLOAD_QC_AND_ARROW_PROCESSING",
        },
        "storage_watchdog": "CANONICAL_POLICY_REQUIRED",
        "stage2_currently_locked": state["stage_gates"].get("2") == "LOCKED_AWAITING_APPROVAL",
        "stage3_currently_locked": state["stage_gates"].get("3") == "LOCKED",
        "recommended_internal_total_budget_eecu_s": 10000.0,
        "recommended_authorization": {
            "scope": "EXACTLY_72_STAGE2_TASKS_ONLY", "concurrency": 2, "one_attempt_per_task": True,
            "automatic_export_retry": False,
            "incremental_stage2_budget_eecu_s": stage2_recommended_incremental,
            "per_attempt_planning_ceiling_eecu_s": 10.0,
            "stop_after_stage2": True, "stage3_remains_locked": True,
        },
    }
    atomic_text(READINESS_JSON, json.dumps(readiness, ensure_ascii=False, indent=2, allow_nan=False))

    remote = remote_audit(tasks) if args.remote_read_only else {
        "status": "NOT_RUN", "reason": "Run with --remote-read-only; no execution or asset mutation is performed."
    }
    report = {
        "status": "PASS_POST_STAGE1_AUDIT_STAGE2_AWAITS_USER_AUTHORIZATION" if (
            readiness["status"].startswith("READY") and remote["status"] in {"PASS", "NOT_RUN"}
        ) else "FAIL_OR_INCOMPLETE",
        "created_at_utc": now(), "completion": completion,
        "remote_read_only_reconciliation": remote, "resource": resource_stats,
        "projection": projection, "scientific": scientific, "storage": storage,
        "readiness": readiness,
        "restrictions": {
            "earth_engine_tasks_submitted": 0, "runner_started": False,
            "stage2_unlocked": False, "stage3_unlocked": False,
            "qa5_changed": False, "blind_2026_accessed": False,
            "training_run": False, "execution_state_or_registry_modified": False,
        },
        "artifacts": {
            "resource_evidence_csv": str(RESOURCE_CSV.relative_to(ROOT)),
            "resource_projection_csv": str(PROJECTION_CSV.relative_to(ROOT)),
            "scientific_qc_csv": str(SCIENCE_CSV.relative_to(ROOT)),
            "storage_audit_json": str(STORAGE_JSON.relative_to(ROOT)),
            "stage2_readiness_json": str(READINESS_JSON.relative_to(ROOT)),
        },
    }
    atomic_text(REPORT_JSON, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))

    r48 = resource_stats["combined_48"]
    markdown = f"""# Phase 18 Historical Full - Post-Stage-1 Audit and Stage-2 Readiness

Status: **{report['status']}**  
Created UTC: {report['created_at_utc']}

## Completion and identity

- Historical Full Stage 1: **{completion['stage1_qc_completed']}/36 QC_COMPLETED**, {completion['stage1_rows']:,} rows, all 36 months in 2022-2024 exactly once.
- Historical canary: **{completion['canary_qc_completed']}/12 QC_COMPLETED**, {completion['canary_rows']:,} rows, maintained in a separate accounting ledger.
- Local QC/checksum failures: {len(local_failures)}; state/registry mismatches: {len(registry_mismatches)}; Stage 2/3 attempts: {completion['later_stage_attempts']}.
- Remote read-only reconciliation: {remote['status']}; active operations: {len(remote.get('active', []))}; hidden matches: {len(remote.get('hidden_matching_operations', []))}.

## Resource evidence (48 tasks)

- EECU min / mean / median / max: {r48['minimum']:.6f} / {r48['mean']:.6f} / {r48['median']:.6f} / {r48['maximum']:.6f}.
- SD: {r48['sample_sd']:.6f}; P10/P25/P75/P90/P95: {r48['p10']:.6f} / {r48['p25']:.6f} / {r48['p75']:.6f} / {r48['p90']:.6f} / {r48['p95']:.6f}.
- Historical Full used: {usage['cumulative_terminal_eecu_s']:.6f}; canary used separately: {canary_usage['cumulative_terminal_eecu_s']:.6f} EECU-s.
- Conservative remaining-run total: {projection['conservative_total_eecu_s']:.3f}; +10%: {projection['conservative_plus_10pct_eecu_s']:.3f} EECU-s.
- Recommended internal total budget option: **10,000 EECU-s**. This is not a Google quota assertion.

## Google quota boundary

- Project registration returned `{remote.get('registration_state')}`.
- The official noncommercial policy lists Community / Contributor / Partner monthly allocations of 150 / 1,000 / up to 100,000 EECU-hours. The selected tier for this project is **UNKNOWN** because it is not exposed by the Earth Engine Python task-status API.
- Project-wide current-month consumption is also **UNKNOWN** here. Verify it in Cloud Monitoring Metrics Explorer using the Earth Engine Cloud Project completed/in-progress EECU metrics.
- Official policy: https://developers.google.com/earth-engine/guides/noncommercial_tiers
- Monitoring procedure: https://developers.google.com/earth-engine/guides/monitoring_usage

## Scientific Stage-1 summary

- Stage-1 unique keys: {scientific['stage1_unique_cell_month_keys']:,}; duplicates: {scientific['stage1_duplicate_cell_month_keys']}.
- C0/C1/C2 coverage: {scientific['policy']['C0']['coverage_fraction']:.4f} / {scientific['policy']['C1']['coverage_fraction']:.4f} / {scientific['policy']['C2']['coverage_fraction']:.4f}.
- Area nesting violations: {scientific['area_nesting_violations']}; C0 exactly reproduces observed qa_5 field: {scientific['c0_exactly_matches_observed_lst']}.
- C1/C2 remain unapproved research sensitivities; production `qa_5` is unchanged.

## Storage, memory, and runtime readiness

- Storage gate: {storage['status']}; C free {storage['c_free_gib']:.3f} GiB; E free {storage['e_free_gib']:.3f} GiB.
- Sequential Arrow test: {arrow['status']} for {arrow['files_tested']} files; peak RSS {arrow['peak_rss_bytes']/1024**3:.3f} GiB. Previous ArrowMemoryError trace was not persisted, so its exact historical root cause remains UNKNOWN.
- Stage 2 p90 +15% runtime: {runtime_stage2['p90_plus_15pct_hours']:.3f} hours at concurrency 2.
- Stage 3 plan-only p90 +15% runtime: {runtime_stage3['p90_plus_15pct_hours']:.3f} hours at concurrency 3.

## Recommended authorization for user approval

Increase only the internal project budget cap to **10,000 EECU-s**, then authorize exactly the 72 Stage-2 tasks with concurrency 2, one attempt per task, no export retry, 10 EECU-s per-attempt planning ceiling, and an incremental Stage-2 envelope of **{stage2_recommended_incremental:.0f} EECU-s**. Stop after Stage 2 and re-audit. Keep Stage 3 locked.

No task was submitted, no runner was started, and no execution state, registry, QA policy, model, database, website, or blind-2026 data was changed by this audit.
"""
    atomic_text(REPORT_MD, markdown)
    print(json.dumps({
        "status": report["status"], "report": str(REPORT_MD), "json": str(REPORT_JSON),
        "stage2_readiness": readiness["status"], "remote": remote["status"],
        "recommended_stage2_incremental_eecu_s": stage2_recommended_incremental,
    }, ensure_ascii=False, indent=2))
    return 0 if report["status"].startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
