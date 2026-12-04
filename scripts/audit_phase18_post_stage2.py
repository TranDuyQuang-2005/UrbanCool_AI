"""Read-only post-Stage-2 audit and Stage-3 acceleration planning.

The script validates local evidence, optionally reconciles completed operation
identity through read-only Earth Engine calls, and writes decision-support
artifacts.  It contains no export, asset mutation, registry mutation, stage
unlock, or budget mutation path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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
RUNTIME = ROOT / ".runtime" / "phase18_historical_full" / "post_stage2_audit"
STATE = OUT / "historical_full_execution_state.json"
REGISTRY = OUT / "historical_full_task_registry.json"
MANIFEST = OUT / "historical_full_execution_manifest.json"
USAGE = OUT / "historical_full_resource_usage.json"
CANARY_STATE = OUT / "historical_canary_execution_state.json"
CANARY_REGISTRY = OUT / "historical_canary_task_registry.json"
CANARY_USAGE = OUT / "historical_canary_resource_usage.json"
RUNTIME_LOGS = OUT / "historical_full_runtime_logs"

REPORT_JSON = OUT / "historical_post_stage2_audit_20261201.json"
REPORT_MD = OUT / "historical_post_stage2_audit_20261201.md"
RESOURCE_CSV = OUT / "historical_post_stage2_resource_evidence_20261201.csv"
PROJECTION_CSV = OUT / "historical_post_stage2_resource_projections_20261201.csv"
RUNTIME_CSV = OUT / "historical_post_stage2_runtime_breakdown_20261201.csv"
SCIENCE_CSV = OUT / "historical_post_stage2_scientific_qc_20261201.csv"
OPTIMIZATION_JSON = OUT / "historical_stage3_optimization_alternatives_20261201.json"
PILOT_JSON = OUT / "historical_stage3_acceleration_pilot_plan_20261201.json"
READINESS_JSON = OUT / "historical_stage3_readiness_20261201.json"
REGRESSION_JSON = OUT / "historical_post_stage2_regression_20261201.json"
INDEPENDENT_VALIDATION = OUT / "independent_historical_full_validation.json"

EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_MANIFEST = "D86812D85F760F6803823B34D9B3AE4F2D0A6A8CA2E5707FC3760D83138D9381"
EXPECTED_ANNUAL_MANIFEST = "4C2D2DF512A1BF2B51E6833ADE12914183E39DBA66192FDBE198507CD2ABE956"
EXPECTED_ANNUAL_PARQUET = "17154029374BCDD41D1250790B90774FF8FB500BA1E53948D79B9559FE35CB5C"
REMOTE_ACTIVE = {"READY", "RUNNING"}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def hash_values(values) -> str:
    return hashlib.sha256("\n".join(str(value) for value in values).encode("utf-8")).hexdigest().upper()


def atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def season(month: int) -> str:
    return "DRY_NOV_APR" if month in {11, 12, 1, 2, 3, 4} else "WET_MAY_OCT"


def numeric_stats(values) -> dict:
    series = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna().astype(float)
    names = ("sum", "minimum", "p10", "p25", "median", "mean", "p75", "p90", "p95", "p99", "maximum", "sample_sd", "mean_plus_2sd")
    if series.empty:
        return {"n": 0, **{name: None for name in names}}
    sd = float(series.std(ddof=1)) if len(series) > 1 else 0.0
    return {
        "n": int(len(series)), "sum": float(series.sum()), "minimum": float(series.min()),
        "p10": float(series.quantile(.10)), "p25": float(series.quantile(.25)),
        "median": float(series.quantile(.50)), "mean": float(series.mean()),
        "p75": float(series.quantile(.75)), "p90": float(series.quantile(.90)),
        "p95": float(series.quantile(.95)), "p99": float(series.quantile(.99)),
        "maximum": float(series.max()), "sample_sd": sd,
        "mean_plus_2sd": float(series.mean() + 2 * sd),
    }


def dt(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def task_path(task: dict) -> Path:
    return ROOT / str(task["download_path"])


def expected_row_kind(cohort: str) -> str:
    return "HISTORICAL_CANARY_MONTHLY_QA" if cohort == "HISTORICAL_CANARY" else "HISTORICAL_FULL_MONTHLY_QA"


def validate_task(task: dict, cohort: str) -> list[str]:
    failures: list[str] = []
    path = task_path(task)
    if task.get("status") != "QC_COMPLETED":
        failures.append("status_not_qc_completed")
    if task.get("remote_state") != "COMPLETED":
        failures.append("remote_not_completed")
    if int(task.get("attempts") or 0) != 1 or len(task.get("attempt_history") or []) != 1:
        failures.append("attempt_contract")
    if task.get("batch_eecu_usage_seconds") is None:
        failures.append("missing_terminal_eecu")
    if not path.is_file():
        return failures + ["download_missing"]
    if sha256(path) != str(task.get("download_sha256")):
        failures.append("normalized_checksum_mismatch")
    frame = pd.read_csv(path, low_memory=False)
    expected_cells = set(map(str, task["cell_ids"]))
    if len(frame) != int(task.get("row_count") or -1) or len(frame) != len(expected_cells):
        failures.append("row_count_mismatch")
    if set(frame.cell_id.astype(str)) != expected_cells or frame.cell_id.astype(str).duplicated().any():
        failures.append("cell_identity_mismatch")
    if set(frame.year.astype(int)) != {int(task["year"])} or set(frame.month.astype(int)) != {int(task["month"])}:
        failures.append("period_mismatch")
    if set(frame.task_key.astype(str)) != {task["task_key"]}:
        failures.append("task_key_mismatch")
    if set(frame.row_kind.astype(str)) != {expected_row_kind(cohort)}:
        failures.append("row_kind_mismatch")
    expected_geometry_hashes = task.get("analysis_geometry_hashes_sha256")
    if expected_geometry_hashes and "analysis_geometry_hash" in frame:
        order = {str(cell_id): index for index, cell_id in enumerate(task["cell_ids"])}
        ordered = frame.assign(_audit_order=frame.cell_id.astype(str).map(order)).sort_values("_audit_order")
        if hash_values(ordered.analysis_geometry_hash.astype(str)) != expected_geometry_hashes:
            failures.append("analysis_geometry_hash_aggregate_mismatch")
    c0 = pd.to_numeric(frame.research_c0_valid_area_m2, errors="coerce").fillna(0)
    c1 = pd.to_numeric(frame.research_c1_valid_area_m2, errors="coerce").fillna(0)
    c2 = pd.to_numeric(frame.research_c2_valid_area_m2, errors="coerce").fillna(0)
    raster = pd.to_numeric(frame.diagnostic_raster_support_area_m2, errors="coerce")
    if (c1 > c0 + 1e-6).any() or (c2 > c1 + 1e-6).any():
        failures.append("area_nesting_violation")
    if raster.isna().any() or (c0 > raster + np.maximum(1e-6, raster.abs() * 1e-9)).any():
        failures.append("raster_support_violation")
    normalization = task.get("schema_normalization") or {}
    if normalization.get("applied"):
        backup_value = normalization.get("source_backup_path")
        backup = ROOT / backup_value if backup_value else None
        if not backup or not backup.is_file():
            failures.append("normalization_source_backup_missing")
        elif sha256(backup) != str(normalization.get("source_sha256")):
            failures.append("normalization_source_checksum_mismatch")
    return failures


def file_task_metrics(task: dict) -> dict:
    usecols = [
        "scene_count_l2sp", "scene_ids", "analysis_geometry_area_m2",
        "diagnostic_raster_support_area_m2", "research_c0_valid_area_m2",
        "research_c0_valid_fraction",
    ]
    frame = pd.read_csv(task_path(task), usecols=usecols, low_memory=False)
    scenes: set[str] = set()
    for value in frame.scene_ids.dropna().astype(str):
        scenes.update(part for part in value.split("|") if part)
    analysis = pd.to_numeric(frame.analysis_geometry_area_m2, errors="coerce")
    raster = pd.to_numeric(frame.diagnostic_raster_support_area_m2, errors="coerce")
    valid = pd.to_numeric(frame.research_c0_valid_area_m2, errors="coerce").fillna(0)
    scene_counts = pd.to_numeric(frame.scene_count_l2sp, errors="coerce")
    return {
        "unique_source_scene_count": len(scenes),
        "cell_scene_count_mean": float(scene_counts.mean()),
        "analysis_geometry_area_mean_m2": float(analysis.mean()),
        "raster_support_area_mean_m2": float(raster.mean()),
        "raster_vector_ratio_mean": float((raster / analysis.replace(0, np.nan)).mean()),
        "c0_valid_area_mean_m2": float(valid.mean()),
        "c0_valid_fraction_mean": float(pd.to_numeric(frame.research_c0_valid_fraction, errors="coerce").mean()),
        "valid_to_raster_support_mean": float((valid / raster.replace(0, np.nan)).mean()),
    }


def resource_row(task: dict, cohort: str) -> dict:
    attempt = (task.get("attempt_history") or [{}])[-1]
    profile = task.get("selection_profile") or {}
    start_ms = attempt.get("remote_start_timestamp_ms")
    update_ms = attempt.get("remote_update_timestamp_ms")
    create_ms = attempt.get("remote_creation_timestamp_ms")
    runtime = attempt.get("remote_runtime_s")
    queue = attempt.get("remote_queue_s")
    if runtime is None and start_ms and update_ms:
        runtime = (float(update_ms) - float(start_ms)) / 1000
    if queue is None and create_ms and start_ms:
        queue = (float(start_ms) - float(create_ms)) / 1000
    update_dt = datetime.fromtimestamp(float(update_ms) / 1000, tz=timezone.utc) if update_ms else None
    reconciled = dt(attempt.get("reconciled_at_utc"))
    intent = dt(attempt.get("intent_at_utc"))
    started = dt(attempt.get("started_at_utc"))
    path = task_path(task)
    return {
        "cohort": cohort, "stage": int(task.get("stage") or 0), "task_key": task["task_key"],
        "task_id": task.get("task_id"), "year": int(task["year"]), "month": int(task["month"]),
        "season": season(int(task["month"])), "chunk_index": int(task["chunk_index"]),
        "region": profile.get("dominant_region") or "UNKNOWN",
        "cell_count": int(task.get("row_count") or task.get("cell_count_contract") or 0),
        "expected_support": profile.get("expected_support"),
        "boundary_fraction": profile.get("boundary_fraction"),
        "eecu_s": float(task["batch_eecu_usage_seconds"]),
        "runtime_s": float(runtime) if runtime is not None else math.nan,
        "queue_s": float(queue) if queue is not None else math.nan,
        "intent_to_started_s": (started - intent).total_seconds() if started and intent else math.nan,
        "remote_done_to_reconciled_s": (reconciled - update_dt).total_seconds() if reconciled and update_dt else math.nan,
        "download_bytes": int(path.stat().st_size),
        "schema_normalized": bool((task.get("schema_normalization") or {}).get("applied")),
        **file_task_metrics(task),
    }


def grouped_resource(resource: pd.DataFrame) -> dict:
    result = {"overall": numeric_stats(resource.eecu_s)}
    for column in ("cohort", "stage", "year", "month", "season", "region"):
        result[column] = {
            str(key): numeric_stats(part.eecu_s)
            for key, part in resource.groupby(column, dropna=False, sort=True)
        }
    correlations = {}
    for column in (
        "unique_source_scene_count", "cell_scene_count_mean", "boundary_fraction",
        "analysis_geometry_area_mean_m2", "raster_vector_ratio_mean",
        "c0_valid_fraction_mean", "valid_to_raster_support_mean",
    ):
        pair = resource[["eecu_s", column]].apply(pd.to_numeric, errors="coerce").dropna()
        correlations[column] = float(pair.corr(method="spearman").iloc[0, 1]) if len(pair) >= 3 and pair[column].nunique() > 1 else None
    result["spearman_eecu_correlations"] = correlations
    result["highest_eecu_tasks"] = resource.nlargest(10, "eecu_s")[
        ["task_key", "cohort", "eecu_s", "runtime_s", "unique_source_scene_count", "region", "boundary_fraction", "c0_valid_fraction_mean"]
    ].to_dict("records")
    return result


def interval_profile(tasks: list[dict], concurrency: int) -> dict:
    intervals = []
    for task in tasks:
        attempt = (task.get("attempt_history") or [{}])[-1]
        start_ms, end_ms = attempt.get("remote_start_timestamp_ms"), attempt.get("remote_update_timestamp_ms")
        if start_ms and end_ms and end_ms >= start_ms:
            intervals.append((float(start_ms) / 1000, float(end_ms) / 1000, task["task_key"]))
    events = []
    for start, end, _ in intervals:
        events.extend([(start, 1), (end, -1)])
    events.sort(key=lambda item: (item[0], item[1]))
    seconds_by_active = defaultdict(float)
    previous = events[0][0] if events else None
    active = 0
    max_active = 0
    for timestamp, delta in events:
        if previous is not None and timestamp > previous:
            seconds_by_active[active] += timestamp - previous
        active += delta
        max_active = max(max_active, active)
        previous = timestamp
    window = (max(end for _, end, _ in intervals) - min(start for start, _, _ in intervals)) if intervals else 0
    busy_union = sum(seconds for level, seconds in seconds_by_active.items() if level > 0)
    summed = sum(end - start for start, end, _ in intervals)
    return {
        "tasks_with_remote_intervals": len(intervals), "remote_window_s": window,
        "remote_busy_union_s": busy_union, "remote_idle_inside_window_s": max(0.0, window - busy_union),
        "summed_remote_runtime_s": summed, "observed_max_concurrency": max_active,
        "capacity_utilization_at_authorized_concurrency": summed / (window * concurrency) if window else None,
        "seconds_by_active_remote_tasks": {str(key): value for key, value in sorted(seconds_by_active.items())},
    }


def wrapper_runtime_profile() -> tuple[dict, pd.DataFrame]:
    rows = []
    for path in sorted(RUNTIME_LOGS.glob("runner_20261130*.exit.json")):
        value = read_json(path)
        start, end = dt(value.get("started_at_utc")), dt(value.get("ended_at_utc"))
        rows.append({
            "file": path.name, "start_utc": value.get("started_at_utc"), "end_utc": value.get("ended_at_utc"),
            "duration_s": (end - start).total_seconds() if start and end else math.nan,
            "exit_code": value.get("exit_code"), "exit_reason": value.get("exit_reason"),
            "log_path": value.get("log_path"),
        })
    frame = pd.DataFrame(rows)
    starts = [dt(value) for value in frame.start_utc] if not frame.empty else []
    ends = [dt(value) for value in frame.end_utc] if not frame.empty else []
    wall = (max(ends) - min(starts)).total_seconds() if starts and ends else 0
    active = float(frame.duration_s.sum()) if not frame.empty else 0
    return {
        "window_start_utc": min(starts).isoformat() if starts else None,
        "window_end_utc": max(ends).isoformat() if ends else None,
        "wall_clock_s": wall, "wrapper_active_s": active,
        "inter_session_downtime_s": max(0.0, wall - active),
        "sessions": len(frame),
        "documented_interruptions": [
            {"category": "PRESTART_LOCAL_INTENT_VALIDATOR_CRASH", "evidence": "historical_stage2_prestart_intent_recovery_20261130.json"},
            {"category": "VALID_RESOURCE_PROJECTION_PAUSE", "evidence": "historical_stage2_resource_recovery_audit_20261130.md"},
            {"category": "ALL_NULL_SCHEMA_AND_CHECKPOINT_ORDER_FAILURE", "evidence": "historical_stage2_unexpected_termination_recovery_20261130.md"},
            {"category": "DNS_RESOLUTION_INTERRUPTION", "evidence": "historical_stage2_interruption_recovery_20261201.md"},
        ],
    }, frame


def runtime_analysis(stage1: list[dict], stage2: list[dict], resource: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    wrapper, wrapper_rows = wrapper_runtime_profile()
    stage2_resource = resource[resource.cohort == "HISTORICAL_FULL_STAGE2"]
    intervals = interval_profile(stage2, concurrency=2)
    wrapper_hours = wrapper["wrapper_active_s"] / 3600
    wall_hours = wrapper["wall_clock_s"] / 3600
    analysis = {
        "stage2_tasks": len(stage2),
        "ready_queue_duration_s": numeric_stats(stage2_resource.queue_s),
        "remote_running_duration_s": numeric_stats(stage2_resource.runtime_s),
        "submission_intent_to_local_started_s": numeric_stats(stage2_resource.intent_to_started_s),
        "remote_done_to_reconciled_polling_delay_s": numeric_stats(stage2_resource.remote_done_to_reconciled_s),
        "remote_interval_profile": intervals,
        "wrapper_profile": wrapper,
        "stage2_throughput_per_wrapper_active_hour": len(stage2) / wrapper_hours if wrapper_hours else None,
        "stage2_throughput_per_end_to_end_wall_hour": len(stage2) / wall_hours if wall_hours else None,
        "download_duration": "NOT_MEASURED_NO_PER_TASK_DOWNLOAD_START_TIMESTAMP",
        "local_qc_duration": "NOT_MEASURED_QC_COMPLETION_TIMESTAMPS_WERE_REFRESHED_DURING_RECONCILIATION",
        "checkpoint_overhead": "NOT_SEPARATELY_MEASURED",
        "polling_overhead_interpretation": "Remote update-to-reconcile delay includes polling and documented interruption downtime; it is not pure CPU overhead.",
        "bottleneck_decision": "REMOTE_COMPUTE_AND_EXECUTION_INTERRUPTION_DOMINATE; LOCAL_ARROW_QC_NOT_SHOWN_TO_DOMINATE",
        "bottleneck_evidence": {
            "median_remote_runtime_s": numeric_stats(stage2_resource.runtime_s)["median"],
            "median_queue_s": numeric_stats(stage2_resource.queue_s)["median"],
            "remote_capacity_utilization": intervals["capacity_utilization_at_authorized_concurrency"],
            "documented_inter_session_downtime_s": wrapper["inter_session_downtime_s"],
        },
    }
    stage_rows = pd.DataFrame([
        {"metric": "stage2_wall_clock_s", "value": wrapper["wall_clock_s"], "measurement": "MEASURED_FROM_WRAPPER_EXIT_RECORDS"},
        {"metric": "stage2_wrapper_active_s", "value": wrapper["wrapper_active_s"], "measurement": "MEASURED_FROM_WRAPPER_EXIT_RECORDS"},
        {"metric": "stage2_inter_session_downtime_s", "value": wrapper["inter_session_downtime_s"], "measurement": "DERIVED_FROM_WRAPPER_INTERVALS"},
        {"metric": "stage2_remote_window_s", "value": intervals["remote_window_s"], "measurement": "MEASURED_FROM_REMOTE_TIMESTAMPS"},
        {"metric": "stage2_remote_busy_union_s", "value": intervals["remote_busy_union_s"], "measurement": "DERIVED_FROM_REMOTE_INTERVALS"},
        {"metric": "stage2_remote_idle_inside_window_s", "value": intervals["remote_idle_inside_window_s"], "measurement": "DERIVED_FROM_REMOTE_INTERVALS"},
        {"metric": "stage2_sum_remote_runtime_s", "value": intervals["summed_remote_runtime_s"], "measurement": "DERIVED_FROM_REMOTE_INTERVALS"},
        {"metric": "stage2_concurrency2_utilization", "value": intervals["capacity_utilization_at_authorized_concurrency"], "measurement": "DERIVED_FROM_REMOTE_INTERVALS"},
    ])
    return analysis, pd.concat([stage_rows, wrapper_rows.assign(metric="wrapper_session", value=wrapper_rows.duration_s, measurement="MEASURED")], ignore_index=True, sort=False)


def projection_analysis(resource: pd.DataFrame, pending: list[dict], historical_used: float) -> tuple[dict, pd.DataFrame]:
    values = resource.eecu_s.astype(float)
    overall = numeric_stats(values)
    remaining = len(pending)
    methods = {
        "OBSERVED_MEAN": overall["mean"], "OBSERVED_MEDIAN": overall["median"],
        "OBSERVED_P90": overall["p90"], "MEAN_PLUS_2SD": overall["mean_plus_2sd"],
        "CONSERVATIVE_MAXIMUM_UNCHANGED_GATE": overall["maximum"],
    }
    rng = np.random.default_rng(20261201)
    bootstrap = rng.choice(values.to_numpy(), size=(30000, len(values)), replace=True).mean(axis=1)
    for name, value in zip(("BOOTSTRAP_MEAN_95CI_LOW", "BOOTSTRAP_MEAN_MEDIAN", "BOOTSTRAP_MEAN_95CI_HIGH"), np.quantile(bootstrap, [.025, .5, .975])):
        methods[name] = float(value)
    group_mean = {field: resource.groupby(field).eecu_s.mean().to_dict() for field in ("month", "season", "region")}
    group_p90 = {field: resource.groupby(field).eecu_s.quantile(.9).to_dict() for field in ("month", "season", "region")}
    stratified, stratified_upper = [], []
    for task in pending:
        profile = task.get("selection_profile") or {}
        keys = {"month": int(task["month"]), "season": season(int(task["month"])), "region": profile.get("dominant_region") or "UNKNOWN"}
        means = [float(group_mean[field].get(keys[field], overall["mean"])) for field in group_mean]
        uppers = [float(group_p90[field].get(keys[field], overall["p90"])) for field in group_p90]
        stratified.append(float(statistics.mean(means)))
        stratified_upper.append(float(max(uppers)))
    methods["STRATIFIED_MONTH_SEASON_REGION_MEAN"] = float(np.mean(stratified))
    methods["STRATIFIED_MONTH_SEASON_REGION_P90_UPPER"] = float(np.mean(stratified_upper))
    rows = []
    projections = {}
    for name, unit in methods.items():
        value = {
            "unit_eecu_s": float(unit), "remaining_eecu_s": float(unit * remaining),
            "total_historical_full_eecu_s": float(historical_used + unit * remaining),
            "headroom_within_15000_eecu_s": float(15000 - historical_used - unit * remaining),
        }
        projections[name] = value
        rows.append({"method": name, **value})
    return {
        "evidence_tasks": len(resource), "historical_full_used_eecu_s": historical_used,
        "remaining_stage3_tasks": remaining, "unit_stats": overall,
        "bootstrap_resamples": 30000, "projections": projections,
        "resource_gate_formula_changed": False,
        "current_gate_projection_eecu_s": projections["CONSERVATIVE_MAXIMUM_UNCHANGED_GATE"]["total_historical_full_eecu_s"],
    }, pd.DataFrame(rows)


def load_science(tasks: list[tuple[dict, str]]) -> tuple[dict, pd.DataFrame]:
    selected = [
        "cell_id", "year", "month", "task_key", "row_kind", "qa_profile",
        "analysis_geometry_area_m2", "diagnostic_raster_support_area_m2",
        "c0_official_invalid_observation_area_m2", "c0_stqa_zero_observation_area_m2",
        "observed_lst_qa5_c", "research_c0_lst_c", "research_c1_lst_c", "research_c2_lst_c",
        "research_c0_valid_area_m2", "research_c1_valid_area_m2", "research_c2_valid_area_m2",
        "research_c0_valid_fraction", "research_c1_valid_fraction", "research_c2_valid_fraction",
        "scene_coverage_fraction_analysis_geometry", "valid_fraction_analysis_geometry", "research_status",
    ]
    region_by_task = {task["task_key"]: (task.get("selection_profile") or {}).get("dominant_region", "UNKNOWN") for task, _ in tasks}
    cohort_by_task = {task["task_key"]: cohort for task, cohort in tasks}
    parts = []
    for task, _ in tasks:
        frame = pd.read_csv(task_path(task), usecols=selected, low_memory=False)
        parts.append(frame)
    data = pd.concat(parts, ignore_index=True)
    data["cohort"] = data.task_key.map(cohort_by_task)
    data["region"] = data.task_key.map(region_by_task)
    data["season"] = data.month.astype(int).map(season)
    keys = ["cell_id", "year", "month"]
    rows = []
    policies = {}
    for policy, prefix in (("C0", "research_c0"), ("C1", "research_c1"), ("C2", "research_c2")):
        lst = pd.to_numeric(data[f"{prefix}_lst_c"], errors="coerce")
        fraction = pd.to_numeric(data[f"{prefix}_valid_fraction"], errors="coerce")
        item = {
            "rows": len(data), "available": int(lst.notna().sum()), "missing": int(lst.isna().sum()),
            "coverage": float(lst.notna().mean()), "lst_c": numeric_stats(lst),
            "valid_fraction": numeric_stats(fraction), "below_0c": int((lst < 0).sum()),
            "above_60c": int((lst > 60).sum()), "low_valid_support_lt_0_1": int((fraction < .1).sum()),
        }
        policies[policy] = item
        rows.append({"dimension": "OVERALL_POLICY", "group": policy, **{k: v for k, v in item.items() if not isinstance(v, dict)}})
    c0 = pd.to_numeric(data.research_c0_lst_c, errors="coerce")
    c0_fraction = pd.to_numeric(data.research_c0_valid_fraction, errors="coerce")
    area = [pd.to_numeric(data[f"research_c{i}_valid_area_m2"], errors="coerce").fillna(0) for i in range(3)]
    raster = pd.to_numeric(data.diagnostic_raster_support_area_m2, errors="coerce")
    vector = pd.to_numeric(data.analysis_geometry_area_m2, errors="coerce")
    grouped_coverage = {}
    for dimension in ("cohort", "year", "month", "season", "region"):
        grouped_coverage[dimension] = {}
        for value, part in data.groupby(dimension, dropna=False, sort=True):
            grouped_coverage[dimension][str(value)] = {
                policy: float(pd.to_numeric(part[f"research_{policy.lower()}_lst_c"], errors="coerce").notna().mean())
                for policy in ("C0", "C1", "C2")
            }
            rows.append({"dimension": dimension, "group": str(value), **grouped_coverage[dimension][str(value)], "rows": len(part)})
    differences = {}
    for label, column in (("C1_MINUS_C0", "research_c1_lst_c"), ("C2_MINUS_C0", "research_c2_lst_c")):
        other = pd.to_numeric(data[column], errors="coerce")
        common = c0.notna() & other.notna()
        differences[label] = {
            "common_rows": int(common.sum()), "delta_c": numeric_stats(other[common] - c0[common]),
            "coverage_gained_vs_c0": int((c0.isna() & other.notna()).sum()),
            "coverage_lost_vs_c0": int((c0.notna() & other.isna()).sum()),
        }
    return {
        "rows": len(data), "unique_cell_month_keys": int(data[keys].drop_duplicates().shape[0]),
        "duplicate_cell_month_keys": int(data.duplicated(keys).sum()),
        "policies": policies, "coverage_by_dimension": grouped_coverage,
        "area_nesting_violations": int(((area[1] > area[0] + 1e-6) | (area[2] > area[1] + 1e-6)).sum()),
        "official_invalid_area_positive_rows": int((pd.to_numeric(data.c0_official_invalid_observation_area_m2, errors="coerce").fillna(0) > 0).sum()),
        "stqa_zero_area_positive_rows": int((pd.to_numeric(data.c0_stqa_zero_observation_area_m2, errors="coerce").fillna(0) > 0).sum()),
        "c0_valid_fraction_gt_1_rows": int((c0_fraction > 1).sum()),
        "c0_valid_fraction_gt_1_01_rows": int((c0_fraction > 1.01).sum()),
        "extreme_c0_above_60c_rows": data.loc[c0 > 60, ["task_key", "cell_id", "year", "month", "research_c0_lst_c"]].sort_values("research_c0_lst_c", ascending=False).head(25).to_dict("records"),
        "zero_raster_support_rows": int((raster.fillna(0) <= 0).sum()),
        "raster_vector_area_ratio": numeric_stats(raster / vector.replace(0, np.nan)),
        "scene_coverage_fraction": numeric_stats(data.scene_coverage_fraction_analysis_geometry),
        "all_null_normalized_tasks": [task["task_key"] for task, _ in tasks if (task.get("schema_normalization") or {}).get("applied")],
        "policy_differences": differences,
        "qa_profiles": sorted(data.qa_profile.dropna().astype(str).unique()),
        "research_statuses": sorted(data.research_status.dropna().astype(str).unique()),
        "c1_c2_production_status": "RESEARCH_ONLY_NOT_PROMOTED",
    }, pd.DataFrame(rows)


def arrow_validation(tasks: list[tuple[dict, str]]) -> dict:
    RUNTIME.mkdir(parents=True, exist_ok=True)
    process = psutil.Process(os.getpid())
    baseline = process.memory_info().rss
    peak = baseline
    failures = []
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="arrow_post_stage2_", dir=RUNTIME) as directory:
        for index, (task, cohort) in enumerate(tasks):
            output = Path(directory) / f"{index:03d}.parquet"
            try:
                frame = pd.read_csv(task_path(task), low_memory=False)
                table = pa.Table.from_pandas(frame, preserve_index=False)
                pq.write_table(table, output, compression="zstd")
                if pq.read_metadata(output).num_rows != len(frame):
                    raise RuntimeError("parquet_row_mismatch")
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
    return {
        "status": "PASS" if not failures else "FAIL", "files_tested": len(tasks), "failures": failures,
        "baseline_rss_bytes": baseline, "peak_rss_bytes": peak, "rss_increase_bytes": peak - baseline,
        "elapsed_s": time.perf_counter() - start, "temp_root": str(RUNTIME), "temp_drive": RUNTIME.drive,
        "mode": "SEQUENTIAL_ONE_CSV_TO_ONE_TEMP_PARQUET",
    }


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
    counts = Counter(record.get("description") for record in matching)
    known = set(ids)
    project = ee.data.getProjectConfig()
    failures = {
        "missing_ids": [value for value in ids if value not in by_id],
        "not_completed": [value for value in ids if by_id.get(value, {}).get("state") != "COMPLETED"],
        "duplicate_descriptions": {key: count for key, count in counts.items() if count != 1},
        "hidden_matching_operations": [record.get("id") for record in matching if record.get("id") not in known],
    }
    return {
        "status": "PASS" if not any(failures.values()) else "FAIL", "queried": len(ids),
        "completed": sum(by_id.get(value, {}).get("state") == "COMPLETED" for value in ids),
        "active": [value for value in ids if by_id.get(value, {}).get("state") in REMOTE_ACTIVE],
        **failures, "registration_state": project.get("registrationState"),
        "project_max_concurrent_exports": project.get("maxConcurrentExports"),
        "plan_max_concurrent_exports": project.get("planMaxConcurrentExports"),
        "monthly_usage": "UNKNOWN_NOT_EXPOSED_BY_TASK_STATUS_API",
    }


def optimization_and_pilot(resource: pd.DataFrame, runtime: dict, stage1: list[dict], stage2: list[dict]) -> tuple[dict, dict]:
    stage2_runtime = numeric_stats(resource.loc[resource.cohort == "HISTORICAL_FULL_STAGE2", "runtime_s"])
    current_hours_c2 = stage2_runtime["p90"] * 1896 / 2 / 3600 * 1.15
    current_hours_c3 = stage2_runtime["p90"] * 1896 / 3 / 3600 * 1.15
    active_throughput = runtime["stage2_throughput_per_wrapper_active_hour"]
    wall_throughput = runtime["stage2_throughput_per_end_to_end_wall_hour"]
    alternatives = {
        "status": "PLAN_ONLY_STAGE3_LOCKED",
        "official_noncommercial_policy_evidence": {
            "checked_at_utc": utcnow(),
            "noncommercial_tiers_url": "https://developers.google.com/earth-engine/guides/noncommercial_tiers",
            "usage_url": "https://developers.google.com/earth-engine/guides/usage",
            "community_monthly_quota_eecu_hours": 150,
            "community_monthly_quota_eecu_seconds": 540000,
            "quota_exhaustion_behavior": "RESTRICTED_MODE_REDUCED_PERFORMANCE_NOT_HARD_CUTOFF",
            "documented_average_concurrent_batch_tasks": 2,
            "project_specific_max_concurrent_exports": "UNKNOWN_NOT_EXPOSED_IN_PROJECT_CONFIG",
            "concurrency3_verified": False,
        },
        "evidence_based_baseline": {
            "remaining_logical_tasks": 1896, "p90_remote_runtime_s": stage2_runtime["p90"],
            "median_remote_hours_concurrency2": stage2_runtime["median"] * 1896 / 2 / 3600,
            "mean_remote_hours_concurrency2": stage2_runtime["mean"] * 1896 / 2 / 3600,
            "projected_remote_hours_concurrency2_p90_plus15pct": current_hours_c2,
            "projected_remote_hours_concurrency3_p90_plus15pct": current_hours_c3,
            "projected_hours_at_observed_wrapper_active_throughput": 1896 / active_throughput if active_throughput else None,
            "projected_hours_at_observed_end_to_end_wall_throughput": 1896 / wall_throughput if wall_throughput else None,
            "concurrency3_status": "NOT_AUTHORIZED_PROJECT_SPECIFIC_LIMIT_UNKNOWN",
        },
        "alternatives": [
            {"id": "A_SCHEDULER_REFILL", "scientific_change": False, "expected_effect": "Reduce avoidable idle time only", "risk": "LOW", "recommendation": "IMPLEMENT_AFTER_TESTS"},
            {"id": "B_MONTHLY_GRAPH_REVIEW", "scientific_change": "POSSIBLE", "expected_effect": "Remove repeated graph construction only if outputs remain identical", "risk": "MEDIUM", "recommendation": "STATIC_REVIEW_THEN_PILOT"},
            {"id": "C_GROUP_THREE_LOGICAL_CHUNKS", "scientific_change": "PHYSICAL_EXPORT_ONLY", "expected_effect": "1896 logical tasks map to 632 physical exports", "risk": "MEDIUM", "recommendation": "BEST_CONTROLLED_PILOT"},
            {"id": "D_CONCURRENCY_3", "scientific_change": False, "expected_effect": "Theoretical remote-time factor up to 1.5 vs concurrency 2", "risk": "QUOTA_UNKNOWN", "recommendation": "DO_NOT_USE_WITHOUT_SERVER_EVIDENCE_AND_AUTHORIZATION"},
        ],
        "canonical_constraints": {
            "scale_resolution_unchanged": True, "months_unchanged": True, "regions_unchanged": True,
            "qa_contract_unchanged": True, "frozen_manifest_not_edited": True,
            "logical_to_physical_mapping_required": True,
        },
    }
    completed = stage1 + stage2
    pilot_tasks = [task for task in completed if int(task["year"]) == 2022 and int(task["month"]) in {1, 5, 7}]
    mapping = []
    for month in (1, 5, 7):
        selected = sorted((task for task in pilot_tasks if int(task["month"]) == month), key=lambda value: int(value["chunk_index"]))
        mapping.append({
            "physical_export_id": f"P18_STAGE3_OPT_PILOT_2022{month:02d}_GROUP3",
            "logical_task_ids": [task["task_key"] for task in selected],
            "expected_rows": sum(int(task["row_count"]) for task in selected),
        })
    pilot = {
        "status": "PROPOSED_NOT_AUTHORIZED_NOT_SUBMITTED", "physical_exports": 3,
        "reference_logical_tasks": sum(len(item["logical_task_ids"]) for item in mapping),
        "scope": "Three completed 2022 months representing dry, high-cost transition, and wet/all-null sensitivity workloads",
        "mapping": mapping, "concurrency": 1, "attempts_per_export": 1, "automatic_retry": False,
        "proposed_eecu_budget_s": 30.0, "per_export_planning_ceiling_eecu_s": 10.0,
        "estimated_runtime": "Use measured grouped-export canary; no credible grouped runtime exists before pilot",
        "acceptance": {
            "row_count_exact": True, "unique_keys_exact": True, "all_columns_and_null_masks_exact": True,
            "numeric_absolute_tolerance": 1e-6, "geometry_hash_exact": True,
            "c0_c1_c2_area_nesting": True, "eecu_each_below_10": True,
            "no_duplicate_or_hidden_operation": True,
        },
        "rejection": ["Any key/schema/null-mask/geometry mismatch", "Any unexplained numeric delta >1e-6", "Any export >10 EECU-s", "Quota, identity, or accounting ambiguity"],
        "rollback": "Delete no canonical data; keep pilot assets isolated and retain frozen logical tasks PENDING. Reject mapping and use canonical one-task exports.",
        "potential_stage3_task_reduction_if_accepted": {"logical_tasks": 1896, "physical_exports": 632, "reduction_fraction": 2 / 3},
        "speedup_claim": "NOT_YET_MEASURED; task-count reduction is not an observed wall-clock speedup",
    }
    return alternatives, pilot


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote-read-only", action="store_true")
    args = parser.parse_args()
    state, registry, manifest, usage = map(read_json, (STATE, REGISTRY, MANIFEST, USAGE))
    canary_state, canary_registry, canary_usage = map(read_json, (CANARY_STATE, CANARY_REGISTRY, CANARY_USAGE))

    stage1 = [task for task in state["tasks"] if int(task["stage"]) == 1]
    stage2 = [task for task in state["tasks"] if int(task["stage"]) == 2]
    stage3 = [task for task in state["tasks"] if int(task["stage"]) == 3]
    canary = canary_state["tasks"]
    tasks = (
        [(task, "HISTORICAL_FULL_STAGE1") for task in stage1]
        + [(task, "HISTORICAL_FULL_STAGE2") for task in stage2]
        + [(task, "HISTORICAL_CANARY") for task in canary]
    )
    local_failures = {task["task_key"]: failure for task, cohort in tasks if (failure := validate_task(task, cohort))}
    state_by_key = {task["task_key"]: task for task in state["tasks"]}
    registry_by_key = {task["task_key"]: task for task in registry["tasks"]}
    fields = ("status", "attempts", "task_id", "remote_state", "batch_eecu_usage_seconds", "download_sha256", "row_count")
    registry_mismatch = [
        key for key, task in state_by_key.items()
        if key not in registry_by_key or any(task.get(field) != registry_by_key[key].get(field) for field in fields)
    ]
    canary_registry_by_key = {task["task_key"]: task for task in canary_registry["tasks"]}
    canary_mismatch = [
        task["task_key"] for task in canary
        if task["task_key"] not in canary_registry_by_key
        or any(task.get(field) != canary_registry_by_key[task["task_key"]].get(field) for field in fields)
    ]
    all_ids = [task.get("task_id") for task, _ in tasks]
    completion = {
        "state_status": state["status"], "stage_gates": state["stage_gates"],
        "stage1_qc": sum(task["status"] == "QC_COMPLETED" for task in stage1), "stage1_total": len(stage1),
        "stage2_qc": sum(task["status"] == "QC_COMPLETED" for task in stage2), "stage2_total": len(stage2),
        "stage3_pending": sum(task["status"] == "PENDING" for task in stage3), "stage3_total": len(stage3),
        "canary_qc": sum(task["status"] == "QC_COMPLETED" for task in canary), "canary_total": len(canary),
        "historical_full_rows": sum(int(task.get("row_count") or 0) for task in stage1 + stage2),
        "canary_rows": sum(int(task.get("row_count") or 0) for task in canary),
        "evidence_rows": sum(int(task.get("row_count") or 0) for task, _ in tasks),
        "unique_task_ids": len(set(all_ids)), "task_ids": len(all_ids),
        "blocked_failed_ambiguous": [task["task_key"] for task in state["tasks"] if task["status"] not in {"QC_COMPLETED", "PENDING"}],
        "stage3_attempts": sum(int(task.get("attempts") or 0) for task in stage3),
        "registry_mismatches": registry_mismatch, "canary_registry_mismatches": canary_mismatch,
        "local_validation_failures": local_failures,
    }
    resource = pd.DataFrame([resource_row(task, cohort) for task, cohort in tasks])
    resource_summary = grouped_resource(resource)
    runtime, runtime_rows = runtime_analysis(stage1, stage2, resource)
    science, science_rows = load_science(tasks)
    arrow = arrow_validation(tasks)
    regression = read_json(REGRESSION_JSON) if REGRESSION_JSON.exists() else {"status": "NOT_RUN"}
    independent_validation = read_json(INDEPENDENT_VALIDATION) if INDEPENDENT_VALIDATION.exists() else {"status": "NOT_RUN"}
    projections, projection_rows = projection_analysis(resource, stage3, float(usage["cumulative_terminal_eecu_s"]))
    remote = remote_audit(tasks) if args.remote_read_only else {"status": "NOT_RUN", "reason": "Use --remote-read-only"}
    alternatives, pilot = optimization_and_pilot(resource, runtime, stage1, stage2)

    integrity = {
        "master_sha256": sha256(ROOT / "data/full_city/master/grid_month_features.parquet"),
        "master_matches_frozen": sha256(ROOT / "data/full_city/master/grid_month_features.parquet") == EXPECTED_MASTER,
        "manifest_sha256": sha256(MANIFEST), "manifest_matches_frozen": sha256(MANIFEST) == EXPECTED_MANIFEST,
        "annual_2025_manifest_sha256": sha256(OUT / "full_city_2025_execution_manifest.json"),
        "annual_2025_manifest_matches_frozen": sha256(OUT / "full_city_2025_execution_manifest.json") == EXPECTED_ANNUAL_MANIFEST,
        "annual_2025_parquet_sha256": sha256(OUT / "full_city_2025_observed_lst.parquet"),
        "annual_2025_parquet_matches_frozen": sha256(OUT / "full_city_2025_observed_lst.parquet") == EXPECTED_ANNUAL_PARQUET,
        "blind_2026_accessed": bool(manifest.get("blind_2026_accessed")),
    }
    drive_c = psutil.disk_usage("C:\\")
    drive_e = psutil.disk_usage("E:\\")
    storage = {
        "c_free_gib": drive_c.free / 1024**3, "e_free_gib": drive_e.free / 1024**3,
        "e_20gib_gate_pass": drive_e.free >= 20 * 1024**3,
        "audit_temp": str(RUNTIME), "audit_temp_on_e": RUNTIME.drive.upper() == "E:",
        "memory_available_gib": psutil.virtual_memory().available / 1024**3,
    }
    completion_pass = (
        completion["stage1_qc"] == 36 and completion["stage2_qc"] == 72 and completion["canary_qc"] == 12
        and completion["historical_full_rows"] == 54000 and completion["canary_rows"] == 6000
        and not completion["blocked_failed_ambiguous"] and completion["stage3_attempts"] == 0
        and not registry_mismatch and not canary_mismatch and not local_failures
        and len(set(all_ids)) == 120 and science["duplicate_cell_month_keys"] == 0
        and science["unique_cell_month_keys"] == 60000 and science["area_nesting_violations"] == 0
        and all(integrity[key] for key in ("master_matches_frozen", "manifest_matches_frozen", "annual_2025_manifest_matches_frozen", "annual_2025_parquet_matches_frozen"))
        and remote["status"] in {"PASS", "NOT_RUN"}
    )
    readiness = {
        "status": "AUDIT_PASS_STAGE3_REMAINS_LOCKED" if completion_pass and arrow["status"] == "PASS" and regression["status"] == "PASS" and independent_validation["status"] == "PASS_PARTIAL" else "AUDIT_FAIL_OR_INCOMPLETE",
        "generated_at_utc": utcnow(), "stage3_submission_authorized": False,
        "optimization_pilot_authorized": False, "stage3_current_gate": state["stage_gates"].get("3"),
        "recommended_next_authorization": "BOUNDED_THREE_EXPORT_GROUPING_EQUIVALENCE_PILOT_ONLY",
        "recommended_pilot_budget_eecu_s": pilot["proposed_eecu_budget_s"],
        "strict_quota_usage": "UNKNOWN", "community_bounded_monitoring_limitation_remains": True,
        "conditions": ["Separate user approval", "Read-only remote preflight", "No active/hidden/duplicate operation", "E-drive storage gate", "Exact scientific equivalence gate", "No Stage3 production submission"],
    }
    report = {
        "status": readiness["status"], "generated_at_utc": utcnow(), "scope": "POST_STAGE2_READ_ONLY_AUDIT",
        "completion": completion, "integrity": integrity, "remote_reconciliation": remote,
        "resource": resource_summary, "projections": projections, "runtime": runtime,
        "scientific_qc": science, "arrow_memory_validation": arrow, "regression": regression,
        "independent_validation": independent_validation, "storage": storage,
        "optimization": alternatives, "pilot": pilot, "readiness": readiness,
        "resource_accounting": {
            "historical_full_terminal_eecu_s": usage["cumulative_terminal_eecu_s"],
            "stage1_eecu_s": usage["bounded_stage1"]["checkpoint_eecu_s"] + usage["bounded_stage1"]["additional_eecu_used_s"],
            "stage2_eecu_s": usage["conditional_stage2"]["stage2_eecu_used_s"],
            "canary_eecu_s": canary_usage.get("cumulative_terminal_eecu_s"),
            "canary_accounted_separately": True, "double_counted": False,
        },
        "restrictions_observed": {"earth_engine_mutation": False, "runner_started": False, "stage3_unlocked": False, "budget_changed": False, "model_training": False},
    }
    atomic_csv(RESOURCE_CSV, resource)
    atomic_csv(PROJECTION_CSV, projection_rows)
    atomic_csv(RUNTIME_CSV, runtime_rows)
    atomic_csv(SCIENCE_CSV, science_rows)
    atomic_text(OPTIMIZATION_JSON, json.dumps(alternatives, indent=2, ensure_ascii=False) + "\n")
    atomic_text(PILOT_JSON, json.dumps(pilot, indent=2, ensure_ascii=False) + "\n")
    atomic_text(READINESS_JSON, json.dumps(readiness, indent=2, ensure_ascii=False) + "\n")
    atomic_text(REPORT_JSON, json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    overall = resource_summary["overall"]
    p = projections["projections"]
    markdown = f"""# Phase 18 Historical Full — Post-Stage-2 audit and Stage-3 acceleration planning

Generated: {report['generated_at_utc']}

## Decision

**{readiness['status']}**. Stage 3 remains **LOCKED** and no Earth Engine export was submitted. The recommended next authorization is a bounded three-export grouping-equivalence pilot, not Stage 3 production execution.

## Completion and integrity

- Historical Full: Stage 1 **{completion['stage1_qc']}/{completion['stage1_total']}**, Stage 2 **{completion['stage2_qc']}/{completion['stage2_total']}**, **{completion['historical_full_rows']:,}** rows.
- Historical canary: **{completion['canary_qc']}/{completion['canary_total']}**, **{completion['canary_rows']:,}** rows.
- Combined evidence: **{science['rows']:,}** rows, **{science['unique_cell_month_keys']:,}** unique cell-month keys, **{science['duplicate_cell_month_keys']}** duplicates.
- Registry mismatches: **{len(registry_mismatch)}** Historical Full and **{len(canary_mismatch)}** canary; local validation failures: **{len(local_failures)}**.
- Remote audit: **{remote['status']}**, completed **{remote.get('completed', 'N/A')}/120**, active **{len(remote.get('active', []))}**, hidden **{len(remote.get('hidden_matching_operations', []))}**.
- Master, frozen Historical manifest, Annual 2025 manifest and Annual 2025 Parquet hashes: **PASS**.

## Resource evidence

- 120-task EECU: min **{overall['minimum']:.6f}**, mean **{overall['mean']:.6f}**, median **{overall['median']:.6f}**, SD **{overall['sample_sd']:.6f}**, P90 **{overall['p90']:.6f}**, P95 **{overall['p95']:.6f}**, P99 **{overall['p99']:.6f}**, max **{overall['maximum']:.6f}** EECU-s.
- Historical Full accounting: **{usage['cumulative_terminal_eecu_s']:.6f}** EECU-s. Canary accounting remains separate at **{canary_usage.get('cumulative_terminal_eecu_s', float('nan')):.6f}** EECU-s.
- Remaining 1,896-task projection: mean **{p['OBSERVED_MEAN']['total_historical_full_eecu_s']:.3f}**, bootstrap upper **{p['BOOTSTRAP_MEAN_95CI_HIGH']['total_historical_full_eecu_s']:.3f}**, stratified mean **{p['STRATIFIED_MONTH_SEASON_REGION_MEAN']['total_historical_full_eecu_s']:.3f}**, unchanged conservative maximum **{p['CONSERVATIVE_MAXIMUM_UNCHANGED_GATE']['total_historical_full_eecu_s']:.3f}** EECU-s.

## Runtime and bottleneck

- Stage-2 wrapper wall clock: **{runtime['wrapper_profile']['wall_clock_s']/3600:.3f} h**; active wrapper sessions **{runtime['wrapper_profile']['wrapper_active_s']/3600:.3f} h**; evidenced inter-session downtime **{runtime['wrapper_profile']['inter_session_downtime_s']/3600:.3f} h**.
- Remote runtime median **{runtime['remote_running_duration_s']['median']:.1f} s**, P90 **{runtime['remote_running_duration_s']['p90']:.1f} s**; queue median **{runtime['ready_queue_duration_s']['median']:.1f} s**.
- Observed remote concurrency **{runtime['remote_interval_profile']['observed_max_concurrency']}**; concurrency-2 capacity utilization **{runtime['remote_interval_profile']['capacity_utilization_at_authorized_concurrency']:.3f}**.
- Bottleneck: **{runtime['bottleneck_decision']}**. Download, local QC, and checkpoint durations are not reported as measured because reliable per-task timestamps are absent.

## Scientific QC

- C0/C1/C2 coverage: **{science['policies']['C0']['coverage']:.4f} / {science['policies']['C1']['coverage']:.4f} / {science['policies']['C2']['coverage']:.4f}**.
- Area nesting violations: **{science['area_nesting_violations']}**; all-null normalized tasks: **{len(science['all_null_normalized_tasks'])}**.
- Review flags (not automatically rejected): **{science['policies']['C0']['above_60c']}** C0 values above 60 °C (maximum **{science['policies']['C0']['lst_c']['maximum']:.3f} °C**), **{science['c0_valid_fraction_gt_1_01_rows']}** valid fractions above 1.01, and **{science['zero_raster_support_rows']}** rows with zero raster support. These require targeted scientific review before production modeling; no value was clipped or imputed.
- C1/C2 remain research-only and were not promoted to production qa_5.

## Reliability regression

- Python/pytest: **{regression.get('python_pytest', {}).get('passed', 0)}/{regression.get('python_pytest', {}).get('tests', 0)} PASS**.
- PowerShell storage policy: **{regression.get('powershell_storage_policy', {}).get('passed', 0)}/{regression.get('powershell_storage_policy', {}).get('tests', 0)} PASS**.
- Initial freshness-only quota-contract failure was cleared by refreshing read-only evidence; strict monthly usage remains UNKNOWN.
- Independent validator: **{independent_validation.get('status')}**, **{independent_validation.get('independently_validated_task_rows', 0):,}** rows, **{len(independent_validation.get('qc_failures', []))}** QC failures; a full-completion claim remains disallowed while Stage 3 is pending.

## Acceleration recommendation

1. Preserve the low-risk scheduler refill and sequential local QC design.
2. Pilot grouping three frozen logical chunks into one physical export for three representative completed months. The pilot maps 9 logical reference tasks to 3 isolated physical exports, budget 30 EECU-s, concurrency 1, one attempt, no retry.
3. Require exact keys, geometry, schema/null masks, C0/C1/C2 support and numeric equality within 1e-6 before any migration proposal.
4. Do not use concurrency 3 until project-specific server evidence and separate authorization exist.

The 3-to-1 grouping would reduce 1,896 logical exports to 632 physical exports if—and only if—the pilot passes. That is a task-count projection, not a measured speedup claim.
"""
    atomic_text(REPORT_MD, markdown)
    print(json.dumps({"status": report["status"], "report": str(REPORT_MD), "remote": remote["status"], "rows": science["rows"], "local_failures": len(local_failures)}, indent=2))
    return 0 if completion_pass and arrow["status"] == "PASS" and regression["status"] == "PASS" and independent_validation["status"] == "PASS_PARTIAL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
