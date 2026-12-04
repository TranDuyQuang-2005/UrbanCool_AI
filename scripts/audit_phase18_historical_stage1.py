"""Finalize the bounded Phase 18 Historical Stage 1 evidence audit.

This script is intentionally submission-free.  It runs only after all 36
Stage 1 logical tasks are locally QC-complete, reconciles their remote status,
validates their downloads, and writes resource/runtime evidence for the next
human authorization decision.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import ee
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import run_phase18_historical_full as runner


OUT = ROOT / "reports" / "phase18_annual"
TASK_CSV = OUT / "historical_full_bounded_stage1_resource_evidence.csv"
AUDIT_JSON = OUT / "historical_full_bounded_stage1_final_audit.json"
AUDIT_MD = OUT / "historical_full_bounded_stage1_final_audit.md"
ACTIVE = {"READY", "RUNNING"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def stats(values) -> dict:
    values = [float(value) for value in values]
    mean = statistics.mean(values)
    deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    quantile = lambda value: float(np.quantile(values, value))
    return {
        "n": len(values), "sum": float(sum(values)), "minimum": min(values),
        "low_p10": quantile(.10), "median": quantile(.50), "mean": mean,
        "p90": quantile(.90), "maximum": max(values), "sample_sd": deviation,
        "mean_plus_2sd": mean + 2 * deviation,
        "conservative": max(max(values), quantile(.90), mean + 2 * deviation),
    }


def grouped(rows: list[dict], field: str, value: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(float(row[value]))
    return {key: stats(values) for key, values in sorted(groups.items())}


def season(month: int) -> str:
    # Explicit local two-season convention for this audit.
    return "DRY_NOV_APR" if month in {11, 12, 1, 2, 3, 4} else "WET_MAY_OCT"


def remote_record(task_id: str) -> dict:
    values = runner.read_only_retry(ee.data.getTaskStatus, task_id)
    if not values:
        raise RuntimeError(f"Earth Engine returned no status for {task_id}")
    return values[0]


def source_scene_summary(path: Path) -> dict:
    frame = pd.read_csv(path, usecols=["scene_count_l2sp", "scene_ids"], low_memory=False)
    counts = pd.to_numeric(frame["scene_count_l2sp"], errors="coerce").dropna()
    unique_scenes = set()
    for value in frame["scene_ids"].dropna().astype(str):
        unique_scenes.update(item for item in value.split("|") if item)
    return {
        "scene_count_cell_min": float(counts.min()),
        "scene_count_cell_mean": float(counts.mean()),
        "scene_count_cell_median": float(counts.median()),
        "scene_count_cell_p90": float(counts.quantile(.90)),
        "scene_count_cell_max": float(counts.max()),
        "unique_source_scene_count": len(unique_scenes),
    }


def duration_projection(runtime_stats: dict, task_count: int, concurrency: int) -> dict:
    def hours(unit: float, overhead: float = 1.0) -> float:
        return unit * task_count / concurrency * overhead / 3600.0
    return {
        "task_count": task_count, "concurrency": concurrency,
        "idealized_median_hours": hours(runtime_stats["median"]),
        "idealized_mean_hours": hours(runtime_stats["mean"]),
        "idealized_p90_hours": hours(runtime_stats["p90"]),
        "p90_with_15pct_orchestration_buffer_hours": hours(runtime_stats["p90"], 1.15),
        "note": "Idealized from remote execution runtime; Earth Engine queueing and serialization can increase wall time.",
    }


def main() -> int:
    state = runner.prepare_state()
    authorization = runner.bounded_stage1_authorization(state)
    if authorization is None:
        raise RuntimeError("Bounded Stage 1 authorization is absent")
    stage1 = [task for task in state["tasks"] if int(task["stage"]) == 1]
    later = [task for task in state["tasks"] if int(task["stage"]) > 1]
    if len(stage1) != 36 or any(task["status"] != "QC_COMPLETED" for task in stage1):
        raise RuntimeError("Stage 1 is not 36/36 QC_COMPLETED")
    if any(int(task.get("attempts", 0)) != 0 for task in later):
        raise RuntimeError("A Stage 2/3 task has an attempt, outside authorization")

    runner.initialize()
    task_list = runner.read_only_retry(ee.data.getTaskList)
    stage1_descriptions = {task["description"] for task in stage1}
    matching = [record for record in task_list if record.get("description") in stage1_descriptions]
    by_description = defaultdict(list)
    for record in matching:
        by_description[record.get("description")].append(record)
    duplicates = {key: len(values) for key, values in by_description.items() if len(values) != 1}
    active = [record.get("id") for record in matching if record.get("state") in ACTIVE]
    if duplicates or active:
        raise RuntimeError(f"Remote reconciliation failed: duplicates={duplicates}, active={active}")

    rows = []
    for task in stage1:
        remote = remote_record(task["task_id"])
        if remote.get("state") != "COMPLETED" or remote.get("batch_eecu_usage_seconds") is None:
            raise RuntimeError(f"Remote task is not completed/accounted: {task['task_key']}: {remote}")
        path = ROOT / task["download_path"]
        failures = runner.validate_download(task, path)
        if failures:
            raise RuntimeError(f"Download QC failed for {task['task_key']}: {failures}")
        start_ms = remote.get("start_timestamp_ms")
        update_ms = remote.get("update_timestamp_ms")
        creation_ms = remote.get("creation_timestamp_ms")
        profile = task.get("selection_profile") or {}
        scenes = source_scene_summary(path)
        row = {
            "task_key": task["task_key"], "task_id": task["task_id"],
            "year": int(task["year"]), "month": int(task["month"]),
            "season": season(int(task["month"])), "chunk_index": int(task["chunk_index"]),
            "dominant_region": profile.get("dominant_region"),
            "eecu_s": float(remote["batch_eecu_usage_seconds"]),
            "runtime_s": ((update_ms - start_ms) / 1000.0 if start_ms and update_ms else math.nan),
            "queue_s": ((start_ms - creation_ms) / 1000.0 if creation_ms and start_ms else math.nan),
            "rows": int(task["row_count"]), "download_bytes": int(task["download_bytes"]),
            "remote_state": remote.get("state"), **scenes,
        }
        rows.append(row)

    frame = pd.DataFrame(rows).sort_values(["year", "month", "chunk_index"])
    temporary_csv = TASK_CSV.with_name(f".{TASK_CSV.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary_csv, index=False)
    os.replace(temporary_csv, TASK_CSV)

    eecu_stats = stats(frame["eecu_s"])
    runtime_stats = stats(frame["runtime_s"])
    full_projection = runner.projection(state)
    bounded = runner.bounded_stage1_snapshot(state)
    report = {
        "status": "PASS_STAGE1_COMPLETE_AWAITING_APPROVAL",
        "created_at_utc": now(), "manifest_sha256": state["manifest_sha256"],
        "authorization_sha256": authorization["authorization_sha256"],
        "remote_reconciliation": {
            "stage1_remote_matches": len(matching), "duplicates": duplicates,
            "active": active, "all_completed": True, "stage2_stage3_attempts": 0,
        },
        "stage1": {"qc_completed": 36, "expected": 36, "bounded": bounded},
        "eecu": {
            "overall": eecu_stats, "by_month": grouped(rows, "month", "eecu_s"),
            "by_season": grouped(rows, "season", "eecu_s"),
            "by_year": grouped(rows, "year", "eecu_s"),
            "by_region": grouped(rows, "dominant_region", "eecu_s"),
            "by_unique_source_scene_count": grouped(rows, "unique_source_scene_count", "eecu_s"),
        },
        "runtime": {
            "overall_seconds": runtime_stats,
            "eecu_runtime_pearson": float(frame[["eecu_s", "runtime_s"]].corr().iloc[0, 1]),
            "stage2_projection": duration_projection(runtime_stats, 72, 2),
            "stage3_projection": duration_projection(runtime_stats, 1896, 3),
        },
        "source_scenes": {
            "unique_scene_count_stats": stats(frame["unique_source_scene_count"]),
            "cell_scene_count_mean_stats": stats(frame["scene_count_cell_mean"]),
        },
        "full_execution_resource_projection": full_projection,
        "recommended_minimum_budget_eecu_s": full_projection["projected_conservative_total_eecu_s"],
        "recommended_budget_with_10pct_buffer_eecu_s": full_projection["projected_conservative_total_eecu_s"] * 1.10,
        "stage2_submission_authorized": False,
        "blind_2026_accessed": False,
        "task_evidence_csv": str(TASK_CSV.relative_to(ROOT)),
    }
    atomic_text(AUDIT_JSON, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))

    markdown = f"""# Phase 18 Historical Full — Bounded Stage 1 Final Audit

Status: **{report['status']}**  
Created UTC: {report['created_at_utc']}

## Gate result

- Stage 1: 36/36 QC_COMPLETED.
- Remote matches: {len(matching)}; active: 0; duplicate/ambiguous: 0.
- Stage 2/3 attempts: 0.
- Stage 2 submission remains unauthorized.

## Resource evidence

- Stage 1 EECU used: {bounded['additional_eecu_used_s'] + bounded['checkpoint_eecu_s']:.9f} EECU-s.
- Median task EECU: {eecu_stats['median']:.9f}.
- Mean task EECU: {eecu_stats['mean']:.9f}.
- P90 task EECU: {eecu_stats['p90']:.9f}.
- Conservative unit EECU: {eecu_stats['conservative']:.9f}.
- Full-run conservative projection: {full_projection['projected_conservative_total_eecu_s']:.9f} EECU-s.
- 10% buffered budget estimate: {full_projection['projected_conservative_total_eecu_s'] * 1.10:.9f} EECU-s.

## Runtime forecast

- Actual median remote runtime: {runtime_stats['median']:.3f} s/task.
- Actual mean remote runtime: {runtime_stats['mean']:.3f} s/task.
- Actual P90 remote runtime: {runtime_stats['p90']:.3f} s/task.
- Stage 2 p90 + 15% buffer: {report['runtime']['stage2_projection']['p90_with_15pct_orchestration_buffer_hours']:.3f} hours.
- Stage 3 p90 + 15% buffer: {report['runtime']['stage3_projection']['p90_with_15pct_orchestration_buffer_hours']:.3f} hours.

Detailed month, season (`DRY_NOV_APR` / `WET_MAY_OCT`), year, region, and source-scene statistics are in `historical_full_bounded_stage1_final_audit.json`. No Stage 2/3 task was submitted. Explicit approval is required for the next stage.
"""
    atomic_text(AUDIT_MD, markdown)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
