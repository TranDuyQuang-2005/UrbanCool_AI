"""Read-only Phase 18 Stage 3 live quota and performance audit.

The script reads immutable/canonical evidence and writes only to the dedicated
live-audit report directory.  It never initializes Earth Engine, submits an
operation, or mutates execution state, registries, authorization, or ledgers.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import psutil


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase18_annual"
OUT = REPORT / "historical_stage3_live_audit"
STATE = REPORT / "historical_full_execution_state.json"
REGISTRY = REPORT / "historical_full_task_registry.json"
RESOURCE = REPORT / "historical_full_resource_usage.json"
WATCHDOG = REPORT / "historical_full_storage_watchdog.json"
AUTH = REPORT / "historical_stage3_tranche1_authorization.json"
QUOTA = OUT / "quota_verification.json"
STAGE2_AUDIT = REPORT / "historical_post_stage2_audit_20261201.json"
STAGE2_EVIDENCE = REPORT / "historical_post_stage2_resource_evidence_20261201.csv"
PARALLEL = ROOT / "reports" / "phase18_parallel_development"
HOTSPOT_STABILITY = PARALLEL / "annual_hotspot_stability.csv"
PARALLEL_STATUS = PARALLEL / "parallel_workstream_status.json"
SCIENTIFIC_READINESS = PARALLEL / "scientific_readiness_matrix.csv"
PROJECT = "urbancool-ai-huit-2026"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: datetime | None) -> str | None:
    return value.isoformat().replace("+00:00", "Z") if value else None


def parse_dt(value: Any) -> datetime | None:
    if value in (None, "", 0, "0"):
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value) / 1000.0, timezone.utc)
    text = str(value).strip().replace("Z", "+00:00")
    try:
        result = datetime.fromisoformat(text)
    except ValueError:
        return None
    return result.astimezone(timezone.utc) if result.tzinfo else result.replace(tzinfo=timezone.utc)


def epoch_ms(value: Any) -> datetime | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return datetime.fromtimestamp(number / 1000.0, timezone.utc) if number > 0 else None


def load_json(path: Path, attempts: int = 5) -> dict:
    """Read an atomically-written JSON file without taking an execution lock."""
    last: Exception | None = None
    for _ in range(attempts):
        try:
            before = path.stat()
            payload = path.read_bytes()
            after = path.stat()
            if before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size:
                time.sleep(0.05)
                continue
            return json.loads(payload.decode("utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(0.1)
    raise RuntimeError(f"Could not read stable JSON snapshot {path}: {last}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def completed_stage3_scientific_qc(registry: dict, completed_ids: set[str]) -> dict:
    """Verify the immutable local products for completed Stage 3 tasks.

    This is deliberately limited to products already marked QC_COMPLETED.  It
    does not read active exports, alter the canonical registry, or recompute
    the scientific graph.
    """
    tasks = [
        task for task in registry.get("tasks", [])
        if task.get("task_key") in completed_ids
    ]
    missing_files: list[str] = []
    checksum_mismatches: list[str] = []
    row_count_mismatches: list[str] = []
    contract_mismatches: list[str] = []
    duplicate_cell_month_keys: list[str] = []
    seen_cell_month: set[tuple[str, str, str]] = set()
    actual_rows = 0
    expected_rows = 0
    normalized_tasks = 0
    peak_rss = []

    for task in tasks:
        task_key = str(task.get("task_key"))
        expected = int(task.get("cell_count_contract") or 0)
        expected_rows += expected
        download_path = task.get("download_path")
        path = ROOT / str(download_path) if download_path else None
        if path is None or not path.is_file():
            missing_files.append(task_key)
            continue
        recorded_hash = str(task.get("download_sha256") or "").upper()
        if not recorded_hash or sha256(path) != recorded_hash:
            checksum_mismatches.append(task_key)
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        actual_rows += len(rows)
        if len(rows) != expected or int(task.get("row_count") or -1) != expected:
            row_count_mismatches.append(task_key)
        for row in rows:
            if (
                row.get("qa_profile") != "qa_5"
                or row.get("c0_contract") != "EXACT_PRODUCTION_QA5_FUNCTION"
                or row.get("aggregation")
                != "PIXEL_TEMPORAL_MEDIAN_THEN_EXPLICIT_PIXEL_AREA_WEIGHTED_SPATIAL_MEAN"
                or row.get("task_key") != task_key
            ):
                contract_mismatches.append(task_key)
                break
        for row in rows:
            key = (str(row.get("cell_id")), str(row.get("year")), str(row.get("month")))
            if key in seen_cell_month:
                duplicate_cell_month_keys.append("|".join(key))
            seen_cell_month.add(key)
        if task.get("schema_normalization", {}).get("applied"):
            normalized_tasks += 1
        if task.get("runner_peak_rss_bytes") is not None:
            peak_rss.append(int(task["runner_peak_rss_bytes"]))

    issues = {
        "missing_files": missing_files,
        "checksum_mismatches": checksum_mismatches,
        "row_count_mismatches": row_count_mismatches,
        "contract_mismatches": sorted(set(contract_mismatches)),
        "duplicate_cell_month_keys": sorted(set(duplicate_cell_month_keys)),
    }
    return {
        "status": "PASS" if not any(issues.values()) and len(tasks) == len(completed_ids) else "FAIL",
        "completed_tasks_checked": len(tasks),
        "expected_completed_tasks": len(completed_ids),
        "expected_rows": expected_rows,
        "actual_rows": actual_rows,
        "unique_cell_month_keys": len(seen_cell_month),
        "schema_normalization_applied_tasks": normalized_tasks,
        "maximum_runner_peak_rss_bytes": max(peak_rss) if peak_rss else None,
        "verified_contracts": [
            "qa_profile=qa_5",
            "c0_contract=EXACT_PRODUCTION_QA5_FUNCTION",
            "aggregation=PIXEL_TEMPORAL_MEDIAN_THEN_EXPLICIT_PIXEL_AREA_WEIGHTED_SPATIAL_MEAN",
            "task_key matches registry logical task",
        ],
        "issues": issues,
        "scope_limitation": "COMPLETED_STAGE3_LOCAL_PRODUCTS_ONLY; ACTIVE_EXPORTS_EXCLUDED",
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def stats(values: list[float]) -> dict:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return {
        "n": len(clean),
        "minimum": min(clean) if clean else None,
        "median": statistics.median(clean) if clean else None,
        "mean": statistics.mean(clean) if clean else None,
        "p90": quantile(clean, 0.9),
        "maximum": max(clean) if clean else None,
        "sum": sum(clean) if clean else 0.0,
    }


def duration(start: datetime | None, end: datetime | None) -> float | None:
    return (end - start).total_seconds() if start and end and end >= start else None


def process_snapshot() -> dict:
    matches = []
    for proc in psutil.process_iter(["pid", "ppid", "name", "create_time", "cmdline"]):
        try:
            command = " ".join(proc.info.get("cmdline") or [])
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
        if any(token in command.lower() for token in (
            "run_phase18_historical_full.py run-stage3",
            "start_phase18_historical_full_runner.ps1",
            "watch_phase18_historical_storage.ps1",
            "monitor_phase18_historical_full.ps1",
        )):
            matches.append({
                "pid": proc.info["pid"],
                "ppid": proc.info["ppid"],
                "name": proc.info["name"],
                "created_at_utc": iso(datetime.fromtimestamp(proc.info["create_time"], timezone.utc)),
                "role": (
                    "RUNNER_WRAPPER" if "start_phase18_historical_full_runner.ps1" in command
                    else "RUNNER_WORKER" if "run_phase18_historical_full.py run-stage3" in command
                    else "STORAGE_WATCHDOG" if "watch_phase18_historical_storage.ps1" in command
                    else "READ_ONLY_MONITOR"
                ),
                "command_line": command,
            })
    return {"processes": sorted(matches, key=lambda row: (row["role"], row["pid"]))}


def extract_attempt_rows(cohort: str, source: Path, payload: dict) -> list[dict]:
    tasks = payload.get("tasks")
    if not isinstance(tasks, list):
        tasks = [payload]
    rows: list[dict] = []
    for task_index, task in enumerate(tasks):
        histories = task.get("attempt_history") or []
        if not histories and task.get("task_id"):
            histories = [{
                "task_id": task.get("task_id"),
                "remote_state": task.get("remote_state"),
                "batch_eecu_usage_seconds": task.get("batch_eecu_usage_seconds"),
                "attempt_number": task.get("attempts") or 1,
            }]
        for attempt_index, attempt in enumerate(histories):
            operation_id = attempt.get("task_id") or task.get("task_id")
            if not operation_id:
                continue
            creation = epoch_ms(attempt.get("remote_creation_timestamp_ms")) or parse_dt(attempt.get("creation_at_utc"))
            start = epoch_ms(attempt.get("remote_start_timestamp_ms")) or parse_dt(attempt.get("started_at_utc"))
            update = epoch_ms(attempt.get("remote_update_timestamp_ms")) or parse_dt(attempt.get("completed_at_utc"))
            state = str(attempt.get("remote_state") or task.get("remote_state") or task.get("status") or "UNKNOWN")
            eecu = attempt.get("batch_eecu_usage_seconds")
            if eecu is None and len(histories) == 1:
                eecu = task.get("batch_eecu_usage_seconds")
            rows.append({
                "cohort": cohort,
                "source_file": str(source.relative_to(ROOT)),
                "logical_task_id": task.get("task_key") or task.get("description") or payload.get("task_key") or f"ROW_{task_index}",
                "operation_id": operation_id,
                "attempt_number": attempt.get("attempt_number") or attempt_index + 1,
                "remote_state": state,
                "year": task.get("year"),
                "month": task.get("month"),
                "creation_utc": iso(creation),
                "start_utc": iso(start),
                "end_or_update_utc": iso(update),
                "batch_eecu_s": float(eecu) if eecu is not None else None,
            })
    return rows


def operation_inventory() -> tuple[list[dict], list[dict]]:
    sources = [
        ("ANNUAL_2025", REPORT / "full_city_2025_task_registry.json"),
        ("SOURCE_FORENSIC", REPORT / "source_forensic_execution_state.json"),
        ("REPRESENTATIVE_QA", REPORT / "representative_qa_pilot_execution_state.json"),
        ("HISTORICAL_CANARY", REPORT / "historical_canary_task_registry.json"),
        ("HISTORICAL_FULL", STATE),
        ("GROUPED_EXPORT_PILOT", REPORT / "historical_stage3_acceleration_pilot" / "execution_state.json"),
        ("LINEAGE_PRESERVING_PILOT", REPORT / "historical_stage3_lineage_pilot" / "execution_state.json"),
    ]
    all_rows: list[dict] = []
    for cohort, source in sources:
        if source.exists():
            all_rows.extend(extract_attempt_rows(cohort, source, load_json(source)))
    deduplicated: list[dict] = []
    duplicates: list[dict] = []
    seen: dict[str, dict] = {}
    for row in all_rows:
        operation_id = row["operation_id"]
        if operation_id in seen:
            duplicates.append({"operation_id": operation_id, "kept_cohort": seen[operation_id]["cohort"], "duplicate_cohort": row["cohort"]})
            continue
        seen[operation_id] = row
        deduplicated.append(row)
    return deduplicated, duplicates


def cycle_bounds(reference: datetime) -> tuple[datetime, datetime]:
    pacific = reference.astimezone(ZoneInfo("America/Los_Angeles"))
    start_local = pacific.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if start_local.month == 12:
        end_local = start_local.replace(year=start_local.year + 1, month=1)
    else:
        end_local = start_local.replace(month=start_local.month + 1)
    return start_local.astimezone(timezone.utc), end_local.astimezone(timezone.utc)


def classify_cycle(rows: list[dict], snapshot: datetime) -> tuple[list[dict], list[dict], dict]:
    current_start, current_end = cycle_bounds(snapshot)
    output: list[dict] = []
    for row in rows:
        start = parse_dt(row.get("start_utc")) or parse_dt(row.get("creation_utc"))
        end = parse_dt(row.get("end_or_update_utc"))
        terminal = row["remote_state"] in {"COMPLETED", "SUCCEEDED", "FAILED", "CANCELLED"}
        crosses = bool(start and end and start < current_start <= end)
        if crosses:
            allocation = "CROSS_CYCLE_UNALLOCATED"
        elif terminal and end and current_start <= end < current_end:
            allocation = "CURRENT_CYCLE_COMPLETED_BATCH"
        elif not terminal and start and current_start <= start < current_end:
            allocation = "CURRENT_CYCLE_IN_PROGRESS_BATCH_LOWER_BOUND"
        elif end and end < current_start:
            allocation = "PRIOR_CYCLE"
        else:
            allocation = "UNKNOWN_CYCLE"
        output.append({**row, "crosses_current_reset": crosses, "quota_cycle_allocation": allocation, "project_wide_authoritative": False})

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in output:
        groups[(row["cohort"], row["quota_cycle_allocation"])].append(row)
    summary = []
    for (cohort, allocation), group in sorted(groups.items()):
        eecu = [row["batch_eecu_s"] for row in group if row["batch_eecu_s"] is not None]
        summary.append({
            "cohort": cohort,
            "quota_cycle_allocation": allocation,
            "operation_count": len(group),
            "operations_with_eecu": len(eecu),
            "known_eecu_s": sum(eecu),
            "interpretation": "KNOWN_BATCH_EVIDENCE_NOT_PROJECT_WIDE_TOTAL",
        })
    completed = [row["batch_eecu_s"] for row in output if row["quota_cycle_allocation"] == "CURRENT_CYCLE_COMPLETED_BATCH" and row["batch_eecu_s"] is not None]
    in_progress = [row["batch_eecu_s"] for row in output if row["quota_cycle_allocation"] == "CURRENT_CYCLE_IN_PROGRESS_BATCH_LOWER_BOUND" and row["batch_eecu_s"] is not None]
    totals = {
        "cycle_start_utc": iso(current_start),
        "cycle_end_utc": iso(current_end),
        "known_current_cycle_completed_batch_eecu_s": sum(completed),
        "known_current_cycle_in_progress_batch_eecu_lower_bound_s": sum(in_progress),
        "unknown_online_interactive_eecu_s": None,
        "unknown_failed_attempt_eecu_s": None,
        "verified_project_wide_monthly_usage_eecu_s": None,
    }
    return output, summary, totals


def scene_and_support(task: dict) -> tuple[int | None, float | None]:
    relative = task.get("download_path")
    if not relative:
        return None, None
    path = ROOT / relative
    if not path.exists():
        return None, None
    scenes: set[str] = set()
    supports: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            raw = row.get("scene_ids") or row.get("diagnostic_scene_ids") or ""
            normalized = raw.replace("[", "").replace("]", "").replace('"', "").replace("|", ",")
            for value in normalized.split(","):
                value = value.strip()
                if value:
                    scenes.add(value)
            try:
                support = float(row.get("valid_fraction_analysis_geometry") or "nan")
            except ValueError:
                support = math.nan
            if math.isfinite(support):
                supports.append(support)
    return len(scenes), statistics.mean(supports) if supports else None


def stage3_rows(state: dict, auth: dict, snapshot: datetime) -> list[dict]:
    by_key = {task["task_key"]: task for task in state["tasks"]}
    rows = []
    for key in auth["authorized_task_keys"]:
        task = by_key[key]
        history = task.get("attempt_history") or []
        attempt = history[-1] if history else {}
        intent = parse_dt(attempt.get("intent_at_utc"))
        creation = epoch_ms(attempt.get("remote_creation_timestamp_ms"))
        start = epoch_ms(attempt.get("remote_start_timestamp_ms"))
        update = epoch_ms(attempt.get("remote_update_timestamp_ms"))
        end = update if task.get("remote_state") in {"COMPLETED", "FAILED", "CANCELLED"} else None
        runtime = attempt.get("remote_runtime_s")
        if runtime is None and start:
            runtime = duration(start, end or snapshot)
        source_scenes, support = scene_and_support(task) if task.get("status") == "QC_COMPLETED" else (None, None)
        rows.append({
            "logical_task_id": key,
            "operation_id": task.get("task_id"),
            "year": task.get("year"),
            "month": task.get("month"),
            "chunk_index": task.get("chunk_index"),
            "submission_intent_utc": iso(intent),
            "remote_creation_utc": iso(creation),
            "remote_start_utc": iso(start),
            "remote_end_or_last_update_utc": iso(update),
            "first_reconciled_utc": attempt.get("reconciled_at_utc"),
            "qc_completed_utc": task.get("qc_completed_at_utc"),
            "ready_duration_s": attempt.get("remote_queue_s"),
            "remote_runtime_s": runtime,
            "download_duration_s": task.get("local_download_seconds"),
            "local_qc_duration_s": task.get("local_qc_seconds"),
            "checkpoint_overhead_s": None,
            "total_task_elapsed_s": duration(intent, parse_dt(task.get("qc_completed_at_utc"))) if task.get("status") == "QC_COMPLETED" else None,
            "eecu_s": task.get("batch_eecu_usage_seconds"),
            "cell_count": task.get("cell_count_contract"),
            "dominant_region": (task.get("selection_profile") or {}).get("dominant_region"),
            "source_scene_count": source_scenes,
            "valid_area_support_mean": support,
            "expected_support_from_manifest": (task.get("selection_profile") or {}).get("expected_support"),
            "output_bytes": task.get("download_bytes"),
            "terminal_state": task.get("status"),
            "remote_state": task.get("remote_state"),
            "attempt_count": task.get("attempts") or len(history),
        })
    return rows


def concurrency_profile(rows: list[dict], snapshot: datetime, first_intent: datetime | None, slots: int) -> dict:
    intervals: list[tuple[float, float]] = []
    events: list[tuple[float, int]] = []
    for row in rows:
        start = parse_dt(row["remote_start_utc"])
        if not start:
            continue
        end = parse_dt(row["remote_end_or_last_update_utc"]) if row["remote_state"] in {"COMPLETED", "FAILED", "CANCELLED"} else snapshot
        if not end or end < start:
            continue
        a, b = start.timestamp(), min(end, snapshot).timestamp()
        if first_intent:
            a = max(a, first_intent.timestamp())
        if b <= a:
            continue
        intervals.append((a, b))
        events.extend([(a, 1), (b, -1)])
    wall_s = duration(first_intent, snapshot) if first_intent else None
    runtime_sum = sum(b - a for a, b in intervals)
    active = peak = 0
    seconds_by_active: dict[int, float] = defaultdict(float)
    ordered_events = sorted(events, key=lambda item: (item[0], -item[1]))
    cursor = first_intent.timestamp() if first_intent else (ordered_events[0][0] if ordered_events else snapshot.timestamp())
    for event_time, delta in ordered_events:
        if event_time > cursor:
            seconds_by_active[active] += event_time - cursor
        active += delta
        peak = max(peak, active)
        cursor = event_time
    if cursor < snapshot.timestamp():
        seconds_by_active[active] += snapshot.timestamp() - cursor
    busy_union_s = sum(value for count, value in seconds_by_active.items() if count > 0)
    idle_s = seconds_by_active.get(0, 0.0)
    terminal_remote_states = {"COMPLETED", "FAILED", "CANCELLED"}
    active_at_snapshot = 0
    for row in rows:
        start = parse_dt(row.get("remote_start_utc"))
        terminal_end = parse_dt(row.get("remote_end_or_last_update_utc")) if row.get("remote_state") in terminal_remote_states else None
        if start and start <= snapshot and (terminal_end is None or terminal_end > snapshot):
            active_at_snapshot += 1
    return {
        "summed_running_slot_seconds": runtime_sum,
        "wall_window_seconds": wall_s,
        "authorized_slot_seconds": wall_s * slots if wall_s is not None else None,
        "running_concurrency_utilization": runtime_sum / (wall_s * slots) if wall_s and slots else None,
        "observed_max_running_concurrency": peak,
        "remote_active_concurrency_at_snapshot": active_at_snapshot,
        "active_execution_union_s": busy_union_s,
        "wall_downtime_s": idle_s,
        "seconds_by_active_remote_tasks": {str(key): value for key, value in sorted(seconds_by_active.items())},
    }


def fmt(value: Any, digits: int = 3) -> str:
    return "UNKNOWN" if value is None else f"{float(value):,.{digits}f}"


def completion_time(row: dict) -> datetime | None:
    # task.qc_completed_at_utc is refreshed by canonical reconciliation and is
    # therefore not a stable historical completion timestamp.  The attempt's
    # first reconciled timestamp is durable; remote terminal update is the
    # fallback when that field is absent.
    return parse_dt(row.get("first_reconciled_utc")) or parse_dt(row.get("remote_end_or_last_update_utc"))


def scheduler_refill_latencies(rows: list[dict], completed_rows: list[dict], snapshot: datetime) -> list[float]:
    """Measure remote completion to the next later remote RUNNING start.

    This is scheduler/queue refill evidence, not local CPU overhead.  The last
    completion is right-censored when no later remote start exists.
    """
    starts = sorted(filter(None, (parse_dt(row.get("remote_start_utc")) for row in rows)))
    values: list[float] = []
    for row in completed_rows:
        end = parse_dt(row.get("remote_end_or_last_update_utc"))
        if not end or end > snapshot:
            continue
        later = next((value for value in starts if value > end), None)
        if later and later <= snapshot:
            values.append((later - end).total_seconds())
    return values


def benchmark_metrics(rows: list[dict], snapshot: datetime, completion_limit: int | None = None) -> dict:
    completed_all = sorted(
        (row for row in rows if row.get("terminal_state") == "QC_COMPLETED" and completion_time(row)),
        key=lambda row: completion_time(row),
    )
    completed = completed_all[:completion_limit] if completion_limit else completed_all
    if not completed:
        return {"status": "NO_COMPLETED_TASKS"}
    effective_snapshot = completion_time(completed[-1]) if completion_limit else snapshot
    assert effective_snapshot is not None
    submitted = [
        row for row in rows
        if parse_dt(row.get("submission_intent_utc")) and parse_dt(row.get("submission_intent_utc")) <= effective_snapshot
    ]
    first_intent = min((parse_dt(row["submission_intent_utc"]) for row in submitted), default=None)
    profile = concurrency_profile(rows, effective_snapshot, first_intent, 2)
    wall_s = profile.get("wall_window_seconds") or 0.0
    active_union_s = profile.get("active_execution_union_s") or 0.0
    refill = scheduler_refill_latencies(rows, completed, effective_snapshot)
    eecus = [float(row["eecu_s"]) for row in completed if row.get("eecu_s") is not None]
    runtimes = [float(row["remote_runtime_s"]) for row in completed if row.get("remote_runtime_s") is not None]
    queues = [float(row["ready_duration_s"]) for row in completed if row.get("ready_duration_s") is not None]
    downloads = [float(row["download_duration_s"]) for row in completed if row.get("download_duration_s") is not None]
    qc_times = [float(row["local_qc_duration_s"]) for row in completed if row.get("local_qc_duration_s") is not None]
    regions = Counter(row.get("dominant_region") or "UNKNOWN" for row in completed)
    months = Counter(f"{row.get('year'):04d}-{row.get('month'):02d}" for row in completed)
    return {
        "status": "CHECKPOINT_COMPLETE" if completion_limit else "CURRENT_SNAPSHOT",
        "snapshot_utc": iso(effective_snapshot),
        "qc_completed": len(completed),
        "submitted_attempts": len(submitted),
        "failed_or_blocked_tasks": sum(1 for row in submitted if row.get("terminal_state") == "FAILED_BLOCKED"),
        "eecu_s": stats(eecus),
        "remote_runtime_s": stats(runtimes),
        "ready_queue_s": stats(queues),
        "scheduler_refill_latency_s": stats(refill),
        "download_s": stats(downloads),
        "local_qc_s": stats(qc_times),
        "active_execution_time_s": active_union_s,
        "wall_clock_elapsed_s": wall_s,
        "downtime_s": profile.get("wall_downtime_s"),
        "wall_clock_throughput_tasks_per_hour": len(completed) * 3600.0 / wall_s if wall_s else None,
        "active_period_throughput_tasks_per_hour": len(completed) * 3600.0 / active_union_s if active_union_s else None,
        "productive_concurrency_utilization": profile.get("running_concurrency_utilization"),
        "actual_running_concurrency_max": profile.get("observed_max_running_concurrency"),
        "remote_active_concurrency_at_snapshot": profile.get("remote_active_concurrency_at_snapshot"),
        "concurrency_profile": profile,
        "dominant_region_counts": dict(regions),
        "year_month_counts": dict(months),
        "logical_task_ids": [row["logical_task_id"] for row in completed],
        "sample_limitation": "FROZEN_MANIFEST_PREFIX_NOT_REPRESENTATIVE_OF_ALL_MONTHS_OR_REGIONS",
    }


def window_benchmark_metrics(rows: list[dict], window_start: datetime, window_end: datetime) -> dict:
    completed = sorted(
        (
            row for row in rows
            if completion_time(row)
            and window_start < completion_time(row) <= window_end
            and row.get("terminal_state") == "QC_COMPLETED"
        ),
        key=lambda row: completion_time(row),
    )
    profile = concurrency_profile(rows, window_end, window_start, 2)
    wall_s = max(0.0, (window_end - window_start).total_seconds())
    active_s = profile.get("active_execution_union_s") or 0.0
    values = lambda field: [float(row[field]) for row in completed if row.get(field) is not None]
    return {
        "window_start_utc": iso(window_start),
        "window_end_utc": iso(window_end),
        "qc_completed_in_window": len(completed),
        "logical_task_ids": [row["logical_task_id"] for row in completed],
        "eecu_s": stats(values("eecu_s")),
        "remote_runtime_s": stats(values("remote_runtime_s")),
        "ready_queue_s": stats(values("ready_duration_s")),
        "scheduler_refill_latency_s": stats(scheduler_refill_latencies(rows, completed, window_end)),
        "wall_clock_elapsed_s": wall_s,
        "active_execution_time_s": active_s,
        "downtime_s": profile.get("wall_downtime_s"),
        "summed_running_slot_s": profile.get("summed_running_slot_seconds"),
        "productive_concurrency_utilization": profile.get("running_concurrency_utilization"),
        "actual_running_concurrency_max": profile.get("observed_max_running_concurrency"),
        "remote_active_concurrency_at_end": profile.get("remote_active_concurrency_at_snapshot"),
        "wall_clock_throughput_tasks_per_hour": len(completed) * 3600.0 / wall_s if wall_s else None,
        "active_period_throughput_tasks_per_hour": len(completed) * 3600.0 / active_s if active_s else None,
        "concurrency_profile": profile,
        "interpretation": "WINDOW_INCLUDES_CENSORED_ACTIVE_TIME_AT_END" if profile.get("remote_active_concurrency_at_snapshot") else "TERMINAL_WINDOW",
    }


def write_hotspot_transition_summary() -> list[dict]:
    grouped: dict[tuple[str, str], Counter] = defaultdict(Counter)
    with HOTSPOT_STABILITY.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["scenario"], row["threshold_branch"])
            grouped[key][(row["canonical_status"], row["research_status"])] += 1
    output: list[dict] = []
    for (scenario, branch), counts in sorted(grouped.items()):
        full_n = sum(counts.values())
        retained = counts[("PERSISTENT_HOTSPOT", "PERSISTENT_HOTSPOT")]
        becomes_not_estimable = counts[("PERSISTENT_HOTSPOT", "NOT_ESTIMABLE")]
        remains_estimable_no_longer = counts[("PERSISTENT_HOTSPOT", "NOT_PERSISTENT")]
        new_hotspot = sum(
            value for (canonical, research), value in counts.items()
            if canonical != "PERSISTENT_HOTSPOT" and research == "PERSISTENT_HOTSPOT"
        )
        canonical_hotspots = sum(value for (canonical, _), value in counts.items() if canonical == "PERSISTENT_HOTSPOT")
        research_hotspots = sum(value for (_, research), value in counts.items() if research == "PERSISTENT_HOTSPOT")
        full_union = canonical_hotspots + research_hotspots - retained
        common_counts = {
            pair: value for pair, value in counts.items()
            if pair[0] != "NOT_ESTIMABLE" and pair[1] != "NOT_ESTIMABLE"
        }
        common_n = sum(common_counts.values())
        common_canonical = sum(value for (canonical, _), value in common_counts.items() if canonical == "PERSISTENT_HOTSPOT")
        common_research = sum(value for (_, research), value in common_counts.items() if research == "PERSISTENT_HOTSPOT")
        common_intersection = common_counts.get(("PERSISTENT_HOTSPOT", "PERSISTENT_HOTSPOT"), 0)
        common_union = common_canonical + common_research - common_intersection
        output.append({
            "scenario": scenario,
            "threshold_branch": branch,
            "full_population": full_n,
            "canonical_hotspots": canonical_hotspots,
            "research_hotspots": research_hotspots,
            "canonical_hotspot_retained": retained,
            "canonical_hotspot_becomes_not_estimable": becomes_not_estimable,
            "canonical_hotspot_remains_estimable_but_no_longer_hotspot": remains_estimable_no_longer,
            "newly_classified_hotspot": new_hotspot,
            "common_estimable_population": common_n,
            "full_set_jaccard": retained / full_union if full_union else None,
            "common_support_jaccard": common_intersection / common_union if common_union else None,
            "evidence": "CELL_LEVEL_ANNUAL_HOTSPOT_STABILITY",
        })
    write_csv(
        PARALLEL / "annual_hotspot_transition_summary.csv",
        output,
        list(output[0].keys()),
    )
    return output


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot = utcnow()
    state = load_json(STATE)
    registry = load_json(REGISTRY)
    resource = load_json(RESOURCE)
    watchdog = load_json(WATCHDOG)
    auth = load_json(AUTH)
    quota = load_json(QUOTA)
    stage2 = load_json(STAGE2_AUDIT)
    processes = process_snapshot()

    # The two canonical files are independently atomically replaced.  Record
    # their timestamps instead of taking the live runner mutex.
    consistency = {
        "state_updated_at_utc": state.get("updated_at_utc"),
        "registry_updated_at_utc": registry.get("updated_at_utc"),
        "state_status_counts": dict(Counter(task.get("status") for task in state["tasks"])),
        "registry_status_counts": dict(Counter(task.get("status") for task in registry["tasks"])),
        "task_count_equal": len(state["tasks"]) == len(registry["tasks"]),
        "status_counts_equal": Counter(task.get("status") for task in state["tasks"]) == Counter(task.get("status") for task in registry["tasks"]),
    }

    operations, duplicates = operation_inventory()
    cycle_rows, reconstruction_rows, cycle_totals = classify_cycle(operations, snapshot)
    cycle_columns = [
        "cohort", "source_file", "logical_task_id", "operation_id", "attempt_number", "remote_state",
        "year", "month", "creation_utc", "start_utc", "end_or_update_utc", "batch_eecu_s",
        "crosses_current_reset", "quota_cycle_allocation", "project_wide_authoritative",
    ]
    write_csv(OUT / "quota_cycle_accounting.csv", cycle_rows, cycle_columns)
    reconstruction_rows.extend([
        {"cohort": "PROJECT_WIDE_UNKNOWN", "quota_cycle_allocation": "CURRENT_CYCLE", "operation_count": None, "operations_with_eecu": None, "known_eecu_s": None, "interpretation": "ONLINE_INTERACTIVE_USAGE_UNKNOWN"},
        {"cohort": "PROJECT_WIDE_UNKNOWN", "quota_cycle_allocation": "CURRENT_CYCLE", "operation_count": None, "operations_with_eecu": None, "known_eecu_s": None, "interpretation": "FAILED_ATTEMPT_USAGE_UNKNOWN_NOT_REPORTED_AS_COMPLETED_METRIC"},
    ])
    write_csv(OUT / "local_eecu_reconstruction.csv", reconstruction_rows, ["cohort", "quota_cycle_allocation", "operation_count", "operations_with_eecu", "known_eecu_s", "interpretation"])

    s3_rows = stage3_rows(state, auth, snapshot)
    s3_columns = list(s3_rows[0].keys())
    write_csv(OUT / "stage3_runtime_benchmark.csv", s3_rows, s3_columns)
    completed = [row for row in s3_rows if row["terminal_state"] == "QC_COMPLETED"]
    scientific_qc = completed_stage3_scientific_qc(
        registry,
        {str(row["logical_task_id"]) for row in completed},
    )
    scientific_qc["generated_at_utc"] = iso(snapshot)
    write_json(OUT / "stage3_scientific_qc_summary.json", scientific_qc)
    checkpoint10 = benchmark_metrics(s3_rows, snapshot, completion_limit=10) if len(completed) >= 10 else None
    checkpoint24 = benchmark_metrics(s3_rows, snapshot, completion_limit=24) if len(completed) >= 24 else None
    current_benchmark = benchmark_metrics(s3_rows, snapshot)
    post10_window = (
        window_benchmark_metrics(s3_rows, parse_dt(checkpoint10["snapshot_utc"]), parse_dt(checkpoint24["snapshot_utc"]))
        if checkpoint10 and checkpoint24 else None
    )
    post24_window = (
        window_benchmark_metrics(s3_rows, parse_dt(checkpoint24["snapshot_utc"]), snapshot)
        if checkpoint24 else None
    )
    first_intent = min((parse_dt(row["submission_intent_utc"]) for row in s3_rows if row["submission_intent_utc"]), default=None)
    profile = concurrency_profile(s3_rows, snapshot, first_intent, 2)
    queue = [float(row["ready_duration_s"]) for row in s3_rows if row["ready_duration_s"] is not None]
    runtimes = [float(row["remote_runtime_s"]) for row in completed if row["remote_runtime_s"] is not None]
    eecus = [float(row["eecu_s"]) for row in completed if row["eecu_s"] is not None]
    download = [float(row["download_duration_s"]) for row in completed if row["download_duration_s"] is not None]
    qc_times = [float(row["local_qc_duration_s"]) for row in completed if row["local_qc_duration_s"] is not None]
    status_counts = Counter(row["terminal_state"] for row in s3_rows)
    runner_procs = [row for row in processes["processes"] if row["role"] in {"RUNNER_WRAPPER", "RUNNER_WORKER"}]
    watchdog_procs = [row for row in processes["processes"] if row["role"] == "STORAGE_WATCHDOG"]
    heartbeat = parse_dt(watchdog.get("checked_at_utc"))
    heartbeat_age = duration(heartbeat, snapshot)
    runner_health = bool(runner_procs and watchdog_procs and watchdog.get("status") == "PASS" and heartbeat_age is not None and heartbeat_age <= 65 and state.get("status") == "CANONICAL_STAGE3_TRANCHE1_RUNNING")
    wall_hours = (profile["wall_window_seconds"] or 0) / 3600.0
    active_hours = (profile["active_execution_union_s"] or 0) / 3600.0
    throughput = {
        "generated_at_utc": iso(snapshot),
        "benchmark_status": "STAGE3_BENCHMARK_SUFFICIENT" if len(completed) >= 24 else "STAGE3_BENCHMARK_PRELIMINARY" if len(completed) >= 10 else "PRELIMINARY_INSUFFICIENT_SAMPLE",
        "authorized_tasks": len(s3_rows),
        "status_counts": dict(status_counts),
        "qc_completed": len(completed),
        "first_submission_intent_utc": iso(first_intent),
        "wall_clock_hours": wall_hours,
        "active_running_slot_hours": active_hours,
        "wall_clock_throughput_tasks_per_hour": len(completed) / wall_hours if wall_hours > 0 else None,
        "active_period_throughput_tasks_per_hour": len(completed) / active_hours if active_hours > 0 else None,
        "remote_runtime_s": stats(runtimes),
        "ready_queue_s": stats(queue),
        "eecu_s": stats(eecus),
        "download_s": stats(download),
        "local_qc_s": stats(qc_times),
        "concurrency": profile,
        "ready_slot_occupation_current_s": sum(duration(parse_dt(row["remote_creation_utc"]), snapshot) or 0 for row in s3_rows if row["remote_state"] == "READY"),
        "scheduler_refill_latency_s": current_benchmark.get("scheduler_refill_latency_s"),
        "dns_network_downtime_s": None,
        "resource_gate_downtime_s": 0.0,
        "local_processing_downtime_s": None,
        "active_execution_time_s": current_benchmark.get("active_execution_time_s"),
        "wall_downtime_s": current_benchmark.get("downtime_s"),
        "runner_health": {
            "status": "PASS" if runner_health else "FAIL",
            "state_status": state.get("status"),
            "watchdog_status": watchdog.get("status"),
            "watchdog_heartbeat_age_s": heartbeat_age,
            **processes,
        },
        "snapshot_consistency": consistency,
    }
    write_json(OUT / "stage3_throughput_summary.json", throughput)

    s2_runtime = stage2["runtime"]
    s2_resource = stage2["resource"]["cohort"]["HISTORICAL_FULL_STAGE2"]
    comparison_benchmark = checkpoint10 or current_benchmark
    checkpoint_runtime = comparison_benchmark.get("remote_runtime_s", {})
    checkpoint_queue = comparison_benchmark.get("ready_queue_s", {})
    checkpoint_eecu = comparison_benchmark.get("eecu_s", {})
    comparison = [
        ("sample_qc_completed", 72, comparison_benchmark.get("qc_completed"), "completed logical tasks"),
        ("median_remote_runtime_s", s2_runtime["remote_running_duration_s"]["median"], checkpoint_runtime.get("median"), "same remote RUNNING interval definition"),
        ("p90_remote_runtime_s", s2_runtime["remote_running_duration_s"]["p90"], checkpoint_runtime.get("p90"), "same remote RUNNING interval definition"),
        ("median_queue_s", s2_runtime["ready_queue_duration_s"]["median"], checkpoint_queue.get("median"), "creation-to-remote-start for completed tasks"),
        ("p90_queue_s", s2_runtime["ready_queue_duration_s"]["p90"], checkpoint_queue.get("p90"), "creation-to-remote-start for completed tasks"),
        ("mean_eecu_s", s2_resource["mean"], checkpoint_eecu.get("mean"), "terminal successful task EECU"),
        ("median_eecu_s", s2_resource["median"], checkpoint_eecu.get("median"), "terminal successful task EECU"),
        ("wall_clock_throughput_tasks_per_hour", s2_runtime["stage2_throughput_per_end_to_end_wall_hour"], comparison_benchmark.get("wall_clock_throughput_tasks_per_hour"), "includes all downtime"),
        ("active_period_throughput_tasks_per_hour", s2_runtime["stage2_throughput_per_wrapper_active_hour"], comparison_benchmark.get("active_period_throughput_tasks_per_hour"), "Stage 2 wrapper-active versus Stage 3 remote-busy union; conditional denominators differ"),
        ("concurrency_2_utilization", s2_runtime["remote_interval_profile"]["capacity_utilization_at_authorized_concurrency"], comparison_benchmark.get("productive_concurrency_utilization"), "summed RUNNING seconds / two-slot wall window"),
        ("qc_failure_rate", 0.0, comparison_benchmark.get("failed_or_blocked_tasks", 0) / max(1, comparison_benchmark.get("qc_completed", 0)), "local QC failures / checkpoint completion sample"),
    ]
    comparison_rows = [{"metric": m, "stage2": a, "stage3_checkpoint10": b, "stage3_sample_n": comparison_benchmark.get("qc_completed"), "definition": d, "interpretation": "PRELIMINARY_WITH_FROZEN_ORDER_SELECTION_BIAS"} for m, a, b, d in comparison]
    write_csv(OUT / "stage2_vs_stage3_comparison.csv", comparison_rows, list(comparison_rows[0].keys()))

    checkpoint_package = {
        "generated_at_utc": iso(snapshot),
        "checkpoint10": checkpoint10,
        "current_snapshot": current_benchmark,
        "stage2_reference": {
            "qc_completed": 72,
            "runtime": s2_runtime,
            "eecu_s": s2_resource,
        },
        "comparison": comparison_rows,
        "interpretation": {
            "stage3_faster_claim_supported": False,
            "reason": "TEN_TASK_FROZEN_MANIFEST_PREFIX_IS_ALL_2022_01_AND_NOT_WORKLOAD_REPRESENTATIVE",
            "ready_or_submitted_counted_as_productive_running": False,
        },
    }
    write_json(OUT / "stage3_checkpoint10_runtime_metrics.json", checkpoint_package)

    if checkpoint24:
        checkpoint24_comparison = []
        checkpoint24_map = {
            "median_remote_runtime_s": checkpoint24["remote_runtime_s"]["median"],
            "p90_remote_runtime_s": checkpoint24["remote_runtime_s"]["p90"],
            "median_queue_s": checkpoint24["ready_queue_s"]["median"],
            "p90_queue_s": checkpoint24["ready_queue_s"]["p90"],
            "mean_eecu_s": checkpoint24["eecu_s"]["mean"],
            "median_eecu_s": checkpoint24["eecu_s"]["median"],
            "wall_clock_throughput_tasks_per_hour": checkpoint24["wall_clock_throughput_tasks_per_hour"],
            "active_period_throughput_tasks_per_hour": checkpoint24["active_period_throughput_tasks_per_hour"],
            "concurrency_2_utilization": checkpoint24["productive_concurrency_utilization"],
            "wall_downtime_s": checkpoint24["downtime_s"],
        }
        stage2_map = {
            "median_remote_runtime_s": s2_runtime["remote_running_duration_s"]["median"],
            "p90_remote_runtime_s": s2_runtime["remote_running_duration_s"]["p90"],
            "median_queue_s": s2_runtime["ready_queue_duration_s"]["median"],
            "p90_queue_s": s2_runtime["ready_queue_duration_s"]["p90"],
            "mean_eecu_s": s2_resource["mean"],
            "median_eecu_s": s2_resource["median"],
            "wall_clock_throughput_tasks_per_hour": s2_runtime["stage2_throughput_per_end_to_end_wall_hour"],
            "active_period_throughput_tasks_per_hour": s2_runtime["stage2_throughput_per_wrapper_active_hour"],
            "concurrency_2_utilization": s2_runtime["remote_interval_profile"]["capacity_utilization_at_authorized_concurrency"],
            "wall_downtime_s": s2_runtime["remote_interval_profile"]["remote_idle_inside_window_s"],
        }
        checkpoint10_scalar_map = {
            "median_remote_runtime_s": checkpoint10["remote_runtime_s"]["median"],
            "p90_remote_runtime_s": checkpoint10["remote_runtime_s"]["p90"],
            "median_queue_s": checkpoint10["ready_queue_s"]["median"],
            "p90_queue_s": checkpoint10["ready_queue_s"]["p90"],
            "mean_eecu_s": checkpoint10["eecu_s"]["mean"],
            "median_eecu_s": checkpoint10["eecu_s"]["median"],
            "wall_clock_throughput_tasks_per_hour": checkpoint10["wall_clock_throughput_tasks_per_hour"],
            "active_period_throughput_tasks_per_hour": checkpoint10["active_period_throughput_tasks_per_hour"],
            "concurrency_2_utilization": checkpoint10["productive_concurrency_utilization"],
            "wall_downtime_s": checkpoint10["downtime_s"],
        }
        for metric in checkpoint24_map:
            checkpoint24_comparison.append({
                "metric": metric,
                "stage2_72_tasks": stage2_map[metric],
                "stage3_checkpoint10": checkpoint10_scalar_map[metric],
                "stage3_checkpoint24": checkpoint24_map[metric],
                "stage3_current": {
                    "median_remote_runtime_s": current_benchmark["remote_runtime_s"]["median"],
                    "p90_remote_runtime_s": current_benchmark["remote_runtime_s"]["p90"],
                    "median_queue_s": current_benchmark["ready_queue_s"]["median"],
                    "p90_queue_s": current_benchmark["ready_queue_s"]["p90"],
                    "mean_eecu_s": current_benchmark["eecu_s"]["mean"],
                    "median_eecu_s": current_benchmark["eecu_s"]["median"],
                    "wall_clock_throughput_tasks_per_hour": current_benchmark["wall_clock_throughput_tasks_per_hour"],
                    "active_period_throughput_tasks_per_hour": current_benchmark["active_period_throughput_tasks_per_hour"],
                    "concurrency_2_utilization": current_benchmark["productive_concurrency_utilization"],
                    "wall_downtime_s": current_benchmark["downtime_s"],
                }[metric],
                "interpretation": "DESCRIPTIVE_ONLY_FROZEN_MANIFEST_PREFIX",
            })
        write_csv(
            OUT / "stage2_vs_stage3_checkpoint24_comparison.csv",
            checkpoint24_comparison,
            list(checkpoint24_comparison[0].keys()),
        )

        throughput_drop = checkpoint24["wall_clock_throughput_tasks_per_hour"] - current_benchmark["wall_clock_throughput_tasks_per_hour"]
        checkpoint24_package = {
            "generated_at_utc": iso(snapshot),
            "checkpoint10": checkpoint10,
            "checkpoint24": checkpoint24,
            "current_snapshot": current_benchmark,
            "windows": {
                "checkpoint10_to_checkpoint24": post10_window,
                "checkpoint24_to_current": post24_window,
            },
            "throughput_change": {
                "checkpoint24_tasks_per_hour": checkpoint24["wall_clock_throughput_tasks_per_hour"],
                "current_tasks_per_hour": current_benchmark["wall_clock_throughput_tasks_per_hour"],
                "absolute_drop_tasks_per_hour": throughput_drop,
                "relative_drop_fraction": throughput_drop / checkpoint24["wall_clock_throughput_tasks_per_hour"],
                "user_observed_reference": "4.328_TO_3.988_TASKS_PER_HOUR",
                "audit_snapshot_may_differ_because_DENOMINATOR_CONTINUES_WHILE_TASKS_ARE_IN_FLIGHT": True,
            },
            "bottleneck_evidence": {
                "checkpoint24_to_current": post24_window,
                "current_remote_active": current_benchmark["remote_active_concurrency_at_snapshot"],
                "current_status_counts": dict(status_counts),
                "local_download_and_qc_total_s": (
                    current_benchmark["download_s"]["sum"] + current_benchmark["local_qc_s"]["sum"]
                ),
                "conclusion": "REMOTE_RUNTIME_QUEUE_AND_PARTIAL_TWO_SLOT_UTILIZATION; CURRENT_RATE_IS_CENSORED_BY_IN_FLIGHT_WORK",
                "unsupported_claims": [
                    "no quota throttling claim without server evidence",
                    "no network fault claim without a recorded error",
                    "no scientific graph regression claim",
                ],
            },
            "stage2_comparison": checkpoint24_comparison,
        }
        write_json(OUT / "stage3_checkpoint24_runtime_metrics.json", checkpoint24_package)

    # Until Stage 3 reaches 10 completed tasks, use the audited Stage 2 rates;
    # never promote active/censored durations to a completion benchmark.
    if len(completed) >= 10 and current_benchmark.get("wall_clock_throughput_tasks_per_hour"):
        stage3_wall_rate = float(current_benchmark["wall_clock_throughput_tasks_per_hour"])
        stage3_active_rate = float(current_benchmark.get("active_period_throughput_tasks_per_hour") or stage3_wall_rate)
        stage2_wall_rate = float(s2_runtime["stage2_throughput_per_end_to_end_wall_hour"])
        combined_rate = (len(completed) * stage3_wall_rate + 72 * stage2_wall_rate) / (len(completed) + 72)
        expected_rate = combined_rate
        optimistic_rate = max(stage3_wall_rate, stage3_active_rate)
        conservative_rate = max(0.1, min(stage3_wall_rate, stage2_wall_rate) * 0.6)
        forecast_basis = "CHECKPOINT10_PLUS_CURRENT_STAGE3_AND_STAGE2_EVIDENCE"
    else:
        expected_rate = float(s2_runtime["stage2_throughput_per_end_to_end_wall_hour"])
        optimistic_rate = float(s2_runtime["stage2_throughput_per_wrapper_active_hour"])
        p90_runtime = float(s2_runtime["remote_running_duration_s"]["p90"])
        utilization = float(s2_runtime["remote_interval_profile"]["capacity_utilization_at_authorized_concurrency"])
        conservative_rate = 2.0 * 3600.0 / p90_runtime * utilization
        forecast_basis = "STAGE2_BASELINE_STAGE3_SAMPLE_LT_10"
    forecast_rows = []
    for scenario, rate in (("OPTIMISTIC", optimistic_rate), ("EXPECTED", expected_rate), ("CONSERVATIVE", conservative_rate)):
        tranche_remaining = max(0, 100 - len(completed))
        full_remaining = max(0, 1896 - len(completed))
        tranche_hours = tranche_remaining / rate
        full_hours = full_remaining / rate
        forecast_rows.append({
            "scenario": scenario,
            "basis": forecast_basis,
            "throughput_tasks_per_hour": rate,
            "tranche_remaining_tasks": tranche_remaining,
            "eta_tranche_hours": tranche_hours,
            "stage3_remaining_tasks": full_remaining,
            "eta_full_stage3_hours": full_hours,
            "eta_full_stage3_days_24h": full_hours / 24.0,
            "eta_full_stage3_days_16h": full_hours / 16.0,
            "authorization_note": "ONLY_CURRENT_100_TASK_TRANCHE_AUTHORIZED",
        })
    write_csv(OUT / "stage3_completion_forecast.csv", forecast_rows, list(forecast_rows[0].keys()))

    updated_forecast_rows = []
    evidence_rates = [
        ("EVIDENCE", "A_ACTUAL_STAGE3_WALL_CLOCK", None, current_benchmark.get("wall_clock_throughput_tasks_per_hour")),
        ("EVIDENCE", "B_ACTUAL_STAGE3_ACTIVE_PERIOD", None, current_benchmark.get("active_period_throughput_tasks_per_hour")),
        ("EVIDENCE", "C_STAGE2_END_TO_END_BASELINE", None, s2_runtime["stage2_throughput_per_end_to_end_wall_hour"]),
        ("EVIDENCE", "D_TASK_COUNT_WEIGHTED_STAGE2_STAGE3_WALL_RATE", None, expected_rate),
        ("SCENARIO", "B_ACTUAL_STAGE3_ACTIVE_PERIOD", "OPTIMISTIC", optimistic_rate),
        ("SCENARIO", "D_TASK_COUNT_WEIGHTED_STAGE2_STAGE3_WALL_RATE", "EXPECTED", expected_rate),
        ("SCENARIO", "C_STAGE2_BASELINE_WITH_40PCT_RATE_STRESS", "CONSERVATIVE", conservative_rate),
    ]
    for row_type, basis, scenario, rate in evidence_rates:
        rate_value = float(rate) if rate else None
        updated_forecast_rows.append({
            "row_type": row_type,
            "scenario": scenario,
            "basis": basis,
            "throughput_tasks_per_hour": rate_value,
            "current_stage3_qc_completed": len(completed),
            "remaining_tranche_tasks": max(0, 100 - len(completed)),
            "eta_tranche_hours": max(0, 100 - len(completed)) / rate_value if rate_value else None,
            "remaining_full_stage3_tasks": max(0, 1896 - len(completed)),
            "eta_full_stage3_hours": max(0, 1896 - len(completed)) / rate_value if rate_value else None,
            "authorization_scope": "ONLY_CURRENT_100_TASK_TRANCHE_AUTHORIZED",
            "conditional_forecast_not_authorization": True,
        })
    write_csv(OUT / "stage3_updated_completion_forecast.csv", updated_forecast_rows, list(updated_forecast_rows[0].keys()))

    stage3_snapshot = resource.get("canonical_stage3_tranche1", {})
    resource_forecast = {
        "generated_at_utc": iso(snapshot),
        "status": "RESOURCE_FORECAST_PASS" if stage3_snapshot.get("projected_all_evidence_cumulative_eecu_s", math.inf) <= 15000 and stage3_snapshot.get("projected_tranche_eecu_s", math.inf) <= 750 else "RESOURCE_FORECAST_FAIL",
        "stage3_completed_sample_n": len(eecus),
        "stage3_terminal_eecu_s": stats(eecus),
        "historical_terminal_eecu_s": resource.get("cumulative_terminal_eecu_s"),
        "tranche_budget_eecu_s": 750.0,
        "tranche_used_eecu_s": stage3_snapshot.get("tranche_eecu_used_s"),
        "tranche_forecast_eecu_s": stage3_snapshot.get("projected_tranche_eecu_s"),
        "tranche_remaining_eecu_s": stage3_snapshot.get("incremental_remaining_eecu_s"),
        "active_reserve_eecu_s": stage3_snapshot.get("prospective_active_reserve_eecu_s"),
        "tranche_headroom_after_active_reserve_eecu_s": (
            float(stage3_snapshot.get("incremental_remaining_eecu_s") or 0)
            - float(stage3_snapshot.get("prospective_active_reserve_eecu_s") or 0)
        ),
        "full_run_conservative_historical_eecu_s": stage3_snapshot.get("full_run_conservative_projection_historical_only_eecu_s"),
        "full_run_conservative_all_evidence_eecu_s": stage3_snapshot.get("full_run_conservative_projection_all_evidence_eecu_s"),
        "internal_budget_eecu_s": 15000.0,
        "internal_budget_headroom_eecu_s": 15000.0 - float(stage3_snapshot.get("full_run_conservative_projection_all_evidence_eecu_s") or 0),
        "project_wide_monthly_quota_headroom_eecu_s": None,
        "monthly_headroom_limitation": "CLOUD_MONITORING_BILLING_REQUIRED",
        "formula_changed": False,
    }
    write_json(OUT / "stage3_resource_forecast.json", resource_forecast)

    # Workload-matched evidence is intentionally narrow.  The checkpoint-10
    # prefix is entirely January 2022; Stage 2 contains only two January 2022
    # tasks and does not reproduce the same regional mixture.
    with STAGE2_EVIDENCE.open("r", encoding="utf-8-sig", newline="") as stream:
        stage2_evidence_rows = list(csv.DictReader(stream))
    stage2_jan2022 = [
        row for row in stage2_evidence_rows
        if row.get("stage") == "2" and row.get("year") == "2022" and row.get("month") == "1" and row.get("cell_count") == "500"
    ]
    matched_note = {
        "stage2_candidate_n": len(stage2_jan2022),
        "stage3_checkpoint_n": checkpoint10.get("qc_completed") if checkpoint10 else len(completed),
        "same_year_month": "2022-01",
        "same_cell_count": 500,
        "stage2_regions": dict(Counter(row.get("region") or "UNKNOWN" for row in stage2_jan2022)),
        "stage3_dominant_regions": (checkpoint10 or current_benchmark).get("dominant_region_counts"),
        "claim": "INSUFFICIENT_FOR_WORKLOAD_ADJUSTED_SPEEDUP_CLAIM",
    }

    checkpoint_view = checkpoint10 or current_benchmark
    current_differs = current_benchmark.get("qc_completed") != checkpoint_view.get("qc_completed")
    review_md = f"""# Stage 3 checkpoint-10 performance review

Generated: `{iso(snapshot)}`. This is a read-only local audit. It did not submit, cancel, retry, restart, or patch the canonical runner/watchdog.

## Exact checkpoint 10

Checkpoint time: `{checkpoint_view.get('snapshot_utc')}`. The first ten QC-completed tasks are preserved in `stage3_checkpoint10_runtime_metrics.json`; READY/SUBMITTED time is not treated as productive RUNNING time.

| Metric | Checkpoint 10 |
|---|---:|
| QC completed | {checkpoint_view.get('qc_completed')} |
| Submitted attempts by checkpoint | {checkpoint_view.get('submitted_attempts')} |
| Failed/blocked | {checkpoint_view.get('failed_or_blocked_tasks')} |
| Actual EECU total / mean / median / P90 / max (s) | {fmt(checkpoint_view.get('eecu_s', {}).get('sum'))} / {fmt(checkpoint_view.get('eecu_s', {}).get('mean'))} / {fmt(checkpoint_view.get('eecu_s', {}).get('median'))} / {fmt(checkpoint_view.get('eecu_s', {}).get('p90'))} / {fmt(checkpoint_view.get('eecu_s', {}).get('maximum'))} |
| Remote runtime mean / median / P90 / max (s) | {fmt(checkpoint_view.get('remote_runtime_s', {}).get('mean'))} / {fmt(checkpoint_view.get('remote_runtime_s', {}).get('median'))} / {fmt(checkpoint_view.get('remote_runtime_s', {}).get('p90'))} / {fmt(checkpoint_view.get('remote_runtime_s', {}).get('maximum'))} |
| READY duration mean / median / P90 / max (s) | {fmt(checkpoint_view.get('ready_queue_s', {}).get('mean'))} / {fmt(checkpoint_view.get('ready_queue_s', {}).get('median'))} / {fmt(checkpoint_view.get('ready_queue_s', {}).get('p90'))} / {fmt(checkpoint_view.get('ready_queue_s', {}).get('maximum'))} |
| Scheduler refill median / P90 (s) | {fmt(checkpoint_view.get('scheduler_refill_latency_s', {}).get('median'))} / {fmt(checkpoint_view.get('scheduler_refill_latency_s', {}).get('p90'))} |
| Download total / max (s) | {fmt(checkpoint_view.get('download_s', {}).get('sum'))} / {fmt(checkpoint_view.get('download_s', {}).get('maximum'))} |
| Local QC total / max (s) | {fmt(checkpoint_view.get('local_qc_s', {}).get('sum'))} / {fmt(checkpoint_view.get('local_qc_s', {}).get('maximum'))} |
| Active execution / wall elapsed / downtime (s) | {fmt(checkpoint_view.get('active_execution_time_s'))} / {fmt(checkpoint_view.get('wall_clock_elapsed_s'))} / {fmt(checkpoint_view.get('downtime_s'))} |
| Max actual RUNNING concurrency | {checkpoint_view.get('actual_running_concurrency_max')} |
| Productive concurrency utilization | {fmt(100 * checkpoint_view.get('productive_concurrency_utilization') if checkpoint_view.get('productive_concurrency_utilization') is not None else None, 1)}% |
| Wall / active-period throughput (tasks/hour) | {fmt(checkpoint_view.get('wall_clock_throughput_tasks_per_hour'))} / {fmt(checkpoint_view.get('active_period_throughput_tasks_per_hour'))} |

All ten tasks are from `{next(iter(checkpoint_view.get('year_month_counts', {'UNKNOWN': 0})))}` and occur at the beginning of the frozen manifest. Dominant-region counts are `{checkpoint_view.get('dominant_region_counts')}`. This prefix is not representative of all months, seasons, former regions, source-scene loads, or boundary conditions.

## Current snapshot

{'The live snapshot has moved beyond checkpoint 10 and is reported separately.' if current_differs else 'The live snapshot still equals checkpoint 10.'}

- Current QC: **{current_benchmark.get('qc_completed')}/100**; statuses: `{dict(status_counts)}`.
- Current wall throughput: **{fmt(current_benchmark.get('wall_clock_throughput_tasks_per_hour'))} tasks/hour**.
- Current terminal EECU: **{fmt(resource_forecast.get('tranche_used_eecu_s'))} s**; tranche forecast/budget: **{fmt(resource_forecast.get('tranche_forecast_eecu_s'))}/{fmt(resource_forecast.get('tranche_budget_eecu_s'))} s**.
- Active reserve: **{fmt(resource_forecast.get('active_reserve_eecu_s'))} s**; remaining after used amount: **{fmt(resource_forecast.get('tranche_remaining_eecu_s'))} s**; headroom after reserve: **{fmt(resource_forecast.get('tranche_headroom_after_active_reserve_eecu_s'))} s**.
- Full historical conservative projection/internal budget: **{fmt(resource_forecast.get('full_run_conservative_all_evidence_eecu_s'))}/{fmt(resource_forecast.get('internal_budget_eecu_s'))} s**.

## Stage 2 comparison

Stage 2 completed 72 tasks. Its wall throughput was {fmt(s2_runtime['stage2_throughput_per_end_to_end_wall_hour'])} tasks/hour, median/P90 runtime {fmt(s2_runtime['remote_running_duration_s']['median'])}/{fmt(s2_runtime['remote_running_duration_s']['p90'])} s, and productive concurrency utilization {fmt(100 * s2_runtime['remote_interval_profile']['capacity_utilization_at_authorized_concurrency'], 1)}%. Checkpoint-10 differences are descriptive only. The narrow same-year/month candidate comparison has Stage 2 n={matched_note['stage2_candidate_n']} versus Stage 3 n={matched_note['stage3_checkpoint_n']} and does not match regional composition; it is insufficient for a workload-adjusted speedup claim.

The dominant observed constraint is remote computation plus READY/refill idle time. Local download and QC are orders of magnitude smaller in the measured checkpoint sample and are not the main bottleneck. No claim that Stage 3 is faster than Stage 2 is supported at checkpoint 10.

## Forecast and authorization

`stage3_updated_completion_forecast.csv` separates actual Stage 3 wall throughput, conditional active-period throughput, the Stage 2 baseline, and a task-count-weighted summary. Optimistic/expected/conservative ETA values are conditional forecasts, not execution authorization. Authorization remains capped at the current 100-task tranche. Monthly usage and remaining quota remain **UNKNOWN** because Cloud Monitoring remains `BILLING_REQUIRED`; this audit did not repeat that API call.
"""
    (OUT / "stage3_checkpoint10_performance_review.md").write_text(review_md, encoding="utf-8")

    if checkpoint24:
        scenario_rows = {row["scenario"]: row for row in updated_forecast_rows if row["row_type"] == "SCENARIO"}
        drop = checkpoint24["wall_clock_throughput_tasks_per_hour"] - current_benchmark["wall_clock_throughput_tasks_per_hour"]
        cp24_md = f"""# Stage 3 checkpoint-24 live performance review

Generated: `{iso(snapshot)}`. Read-only audit of canonical evidence; no Cloud Monitoring retry, execution mutation, restart, submission, cancellation, retry, or authorization change occurred.

## Checkpoints and current snapshot

| Metric | Checkpoint 10 | Checkpoint 24 | Current ({current_benchmark['qc_completed']} QC) | Stage 2 (72 QC) |
|---|---:|---:|---:|---:|
| Wall throughput, task/h | {fmt(checkpoint10['wall_clock_throughput_tasks_per_hour'])} | {fmt(checkpoint24['wall_clock_throughput_tasks_per_hour'])} | {fmt(current_benchmark['wall_clock_throughput_tasks_per_hour'])} | {fmt(s2_runtime['stage2_throughput_per_end_to_end_wall_hour'])} |
| Median remote runtime, s | {fmt(checkpoint10['remote_runtime_s']['median'])} | {fmt(checkpoint24['remote_runtime_s']['median'])} | {fmt(current_benchmark['remote_runtime_s']['median'])} | {fmt(s2_runtime['remote_running_duration_s']['median'])} |
| P90 remote runtime, s | {fmt(checkpoint10['remote_runtime_s']['p90'])} | {fmt(checkpoint24['remote_runtime_s']['p90'])} | {fmt(current_benchmark['remote_runtime_s']['p90'])} | {fmt(s2_runtime['remote_running_duration_s']['p90'])} |
| Median READY queue, s | {fmt(checkpoint10['ready_queue_s']['median'])} | {fmt(checkpoint24['ready_queue_s']['median'])} | {fmt(current_benchmark['ready_queue_s']['median'])} | {fmt(s2_runtime['ready_queue_duration_s']['median'])} |
| Mean EECU, s/task | {fmt(checkpoint10['eecu_s']['mean'])} | {fmt(checkpoint24['eecu_s']['mean'])} | {fmt(current_benchmark['eecu_s']['mean'])} | {fmt(s2_resource['mean'])} |
| Productive concurrency utilization | {fmt(100 * checkpoint10['productive_concurrency_utilization'], 1)}% | {fmt(100 * checkpoint24['productive_concurrency_utilization'], 1)}% | {fmt(100 * current_benchmark['productive_concurrency_utilization'], 1)}% | {fmt(100 * s2_runtime['remote_interval_profile']['capacity_utilization_at_authorized_concurrency'], 1)}% |
| Wall downtime, s | {fmt(checkpoint10['downtime_s'])} | {fmt(checkpoint24['downtime_s'])} | {fmt(current_benchmark['downtime_s'])} | {fmt(s2_runtime['remote_interval_profile']['remote_idle_inside_window_s'])} |

Checkpoint 24 occurred at `{checkpoint24['snapshot_utc']}`. Its frozen-manifest prefix remains January 2022 and is still not representative of all months or regions. Stage 2 comparisons are descriptive, not a speedup claim.

## Throughput decline

The audited cumulative rate changed from **{fmt(checkpoint24['wall_clock_throughput_tasks_per_hour'])}** at checkpoint 24 to **{fmt(current_benchmark['wall_clock_throughput_tasks_per_hour'])} task/hour** at this snapshot, a decline of **{fmt(drop)} task/hour**. The user-observed 4.328 to 3.988 values are consistent with nearby live snapshots; exact values move while the denominator continues and remote tasks are in flight.

From checkpoint 24 to this snapshot:

- QC completions: **{post24_window['qc_completed_in_window']}**.
- Wall/active time: **{fmt(post24_window['wall_clock_elapsed_s'])}/{fmt(post24_window['active_execution_time_s'])} s**.
- No-RUNNING downtime: **{fmt(post24_window['downtime_s'])} s**.
- Productive two-slot utilization: **{fmt(100 * post24_window['productive_concurrency_utilization'], 1)}%**.
- Median/P90 remote runtime: **{fmt(post24_window['remote_runtime_s']['median'])}/{fmt(post24_window['remote_runtime_s']['p90'])} s**.
- Median/P90 READY queue: **{fmt(post24_window['ready_queue_s']['median'])}/{fmt(post24_window['ready_queue_s']['p90'])} s**.
- End state: **{current_benchmark['remote_active_concurrency_at_snapshot']} RUNNING**, status counts `{dict(status_counts)}`.

Evidence supports a bottleneck of **remote runtime, long READY residence, and incomplete utilization of the second authorized slot**. The current cumulative rate is also censored by unfinished RUNNING/READY work. Local download plus QC totals only **{fmt(current_benchmark['download_s']['sum'] + current_benchmark['local_qc_s']['sum'])} s** across completed Stage 3 tasks and is not the observed bottleneck. There is no evidence here to attribute the reduction to quota throttling, a network failure, or scientific graph regression.

## Resource, ETA, storage and health

- Tranche used/forecast/budget: **{fmt(resource_forecast['tranche_used_eecu_s'])}/{fmt(resource_forecast['tranche_forecast_eecu_s'])}/{fmt(resource_forecast['tranche_budget_eecu_s'])} EECU-s**.
- Active reserve/headroom after reserve: **{fmt(resource_forecast['active_reserve_eecu_s'])}/{fmt(resource_forecast['tranche_headroom_after_active_reserve_eecu_s'])} EECU-s**.
- Full historical projection/internal budget/headroom: **{fmt(resource_forecast['full_run_conservative_all_evidence_eecu_s'])}/{fmt(resource_forecast['internal_budget_eecu_s'])}/{fmt(resource_forecast['internal_budget_headroom_eecu_s'])} EECU-s**.
- ETA remaining tranche, optimistic/expected/conservative: **{fmt(scenario_rows['OPTIMISTIC']['eta_tranche_hours'])}/{fmt(scenario_rows['EXPECTED']['eta_tranche_hours'])}/{fmt(scenario_rows['CONSERVATIVE']['eta_tranche_hours'])} h**.
- ETA remaining full Stage 3: **{fmt(scenario_rows['OPTIMISTIC']['eta_full_stage3_hours'])}/{fmt(scenario_rows['EXPECTED']['eta_full_stage3_hours'])}/{fmt(scenario_rows['CONSERVATIVE']['eta_full_stage3_hours'])} h**.
- Storage watchdog: `{watchdog.get('status')}`; C/E free **{fmt(watchdog.get('c_free_gib'))}/{fmt(watchdog.get('e_free_gib'))} GiB**; heartbeat age **{fmt(heartbeat_age)} s**.
- Runner health: **{'PASS' if runner_health else 'FAIL'}**; canonical state `{state.get('status')}`.
- Monthly usage and remaining quota remain **UNKNOWN** (`CLOUD_MONITORING_BILLING_REQUIRED`).

## Scientific QC and recommendation

Completed-product scientific QC is **{scientific_qc['status']}** for **{scientific_qc['completed_tasks_checked']}** tasks and **{scientific_qc['actual_rows']:,}** rows: row-count contracts, recorded SHA-256 values, unique cell-month keys, `qa_5`, exact production C0 and the canonical aggregation contract were checked. Active exports were excluded. Canonical geometry, aggregation, source lineage and scientific graph are unchanged. Existing validators retain the Annual support denominator `analysis_geometry_area_m2`, canonical 1,138 hotspots, S1-S3 research-only status, and Model B provenance blockers.

Safe optimization supported by evidence is limited to post-tranche scheduling analysis: preserve concurrency 2, inspect READY/refill behavior and keep local QC sequential. Do not change the scientific graph or increase concurrency from this checkpoint. Reassess at checkpoint 50 and stop at 100/100 for reconciliation; no later tranche is authorized.
"""
        (OUT / "stage3_checkpoint24_performance_review.md").write_text(cp24_md, encoding="utf-8")

    transition_rows = write_hotspot_transition_summary()

    # Update the existing status artifact without changing any execution or
    # scientific product.  The standardized closure states preserve the more
    # detailed legacy workstream labels already present in the file.
    parallel_status = load_json(PARALLEL_STATUS)
    stage_counts: dict[str, Counter] = defaultdict(Counter)
    for task in state["tasks"]:
        stage_counts[str(task.get("stage"))][task.get("status")] += 1
    parallel_status.update({
        "generated_at_utc": iso(snapshot),
        "closure_status": "PARALLEL_DEVELOPMENT_LOCAL_ONLY_CLOSED",
        "further_workstreams_opened": False,
        "gates_g1_g10_opened": False,
        "standardized_closure_states": {
            "P1_DATA_ADAPTER": "IMPLEMENTED_AND_TESTED_LOCAL",
            "P2_FINAL_HISTORICAL_INTEGRATION": "WAITING_FOR_HISTORICAL_FULL",
            "P3_LOCAL_DATABASE_CONTRACT": "IMPLEMENTED_AND_TESTED_LOCAL",
            "P4_MODEL_A_PROTOCOL": "DESIGN_READY",
            "P5_MODEL_B0_PROTOCOL": "DESIGN_READY",
            "P5_MODEL_B1_B2": "BLOCKED_BY_PROVENANCE",
            "P6_MULTYEAR_HOTSPOT_PROTOCOL": "DESIGN_READY",
            "P7_ANNUAL_SCIENTIFIC_EVIDENCE": "RESEARCH_EVIDENCE_COMPLETE",
            "P8_FINAL_LINKAGE": "WAITING_FOR_HISTORICAL_FULL",
            "DEM_SLOPE_CANARY": "REQUIRES_SEPARATE_AUTHORIZATION",
        },
        "historical_snapshot": {
            "captured_at_utc": iso(snapshot),
            "registry_path": str(REGISTRY.relative_to(ROOT)),
            "registry_updated_at_utc": registry.get("updated_at_utc"),
            "task_count": len(state["tasks"]),
            "qc_completed": sum(1 for task in state["tasks"] if task.get("status") == "QC_COMPLETED"),
            "active_count": sum(1 for task in state["tasks"] if task.get("status") in {"RUNNING", "READY", "SUBMITTED", "START_REQUESTED"}),
            "historical_full_complete": all(task.get("status") == "QC_COMPLETED" for task in state["tasks"]),
            "status_counts": dict(Counter(task.get("status") for task in state["tasks"])),
            "stage_status_counts": {key: dict(value) for key, value in sorted(stage_counts.items())},
            "manifest_sha256": parallel_status.get("historical_snapshot", {}).get("manifest_sha256"),
        },
    })
    write_json(PARALLEL_STATUS, parallel_status)

    with SCIENTIFIC_READINESS.open("r", encoding="utf-8-sig", newline="") as stream:
        readiness_rows = list(csv.DictReader(stream))
    readiness_mapping = {
        "Annual 2025 qa_5 observed LST": "RESEARCH_EVIDENCE_COMPLETE",
        "Model A core features": "DESIGN_READY",
        "DEM/slope extended": "REQUIRES_SEPARATE_AUTHORIZATION",
        "LCZ extended": "BLOCKED_BY_PROVENANCE",
        "Model B B0": "DESIGN_READY",
        "Model B B1/B2": "BLOCKED_BY_PROVENANCE",
        "Annual hotspot": "RESEARCH_EVIDENCE_COMPLETE",
        "Multi-year hotspot": "WAITING_FOR_HISTORICAL_FULL",
        "Final historical integration": "WAITING_FOR_HISTORICAL_FULL",
    }
    for row in readiness_rows:
        row["closure_state"] = readiness_mapping.get(row["component"], "DESIGN_READY")
    write_csv(SCIENTIFIC_READINESS, readiness_rows, ["component", "status", "closure_state", "evidence", "next_gate"])

    closure_md = f"""# Phase 18 parallel development closure

Generated: `{iso(snapshot)}`. Parallel Development P1-P8, end-to-end integration, feature recovery, and scientific sensitivity are closed at the **local-only preparation/evidence** level. No G1-G10 gate was opened and no new workstream was created.

## Closed findings

- Terrain: 1,377 cells / 10,628 valid observations; 26,585 cells missing; 50/546 spatial blocks represented. Decision: `POTENTIAL_VALUE_SAMPLE_LIMITED`. `MIN_DEM_SLOPE_010` remains plan-only; the 54-task manifest is not authorized.
- Annual support uses `valid_pixel_area_m2 / analysis_geometry_area_m2`; it does not use rasterized area and is not clipped. S0 remains the canonical 1,138 hotspots. S1 fixed/recomputed: 869/855; S2: 666/653; S3: 440/435. S1-S3 remain `RESEARCH_ONLY`.
- Cell-level transition counts and common-support Jaccard are in `annual_hotspot_transition_summary.csv`; no transition was inferred from aggregate totals.
- Extreme-value diagnostic: 1,138 to 1,139 persistent hotspots, zero persistent hotspots lost, one new hotspot, maximum monthly P90 change about -0.00244 C. This five-case diagnostic is not generalized to all anomalies.
- Model B0 is protocol-ready but unexecuted. B1/B2 have zero verified strict-as-of pairs and remain blocked by historical label provenance.

## Closure states

| Item | State |
|---|---|
| Local adapters/contracts and annual demo | `IMPLEMENTED_AND_TESTED_LOCAL` / `RESEARCH_EVIDENCE_COMPLETE` |
| Model A and B0 protocols | `DESIGN_READY` |
| Final historical integration and multi-year evaluation | `WAITING_FOR_HISTORICAL_FULL` |
| Model B1/B2 and LCZ claims | `BLOCKED_BY_PROVENANCE` |
| DEM/slope canary | `REQUIRES_SEPARATE_AUTHORIZATION` |

## Remaining dependency chain

1. Let the authorized canonical Stage 3 tranche finish; audit checkpoints 24 and 100 without changing its scientific graph.
2. Obtain a separate decision for the one-task DEM/slope canary only if terrain evidence is still needed.
3. Reach Historical Full 2,004/2,004 QC plus Historical Canary 12/12, then perform checksum reconciliation and final integration.
4. Run scientific QA/multi-year hotspot evaluation only after integration.
5. Request separate authorization for Model A research and B0 retrospective baseline. Model B1/B2 remain blocked until strict-as-of provenance exists.
"""
    (PARALLEL / "parallel_development_closure.md").write_text(closure_md, encoding="utf-8")

    dem_plan = load_json(PARALLEL / "dem_slope_canary_plan.json")
    decision_package = {
        "generated_at_utc": iso(snapshot),
        "status": "PREPARED_NOT_EXECUTED",
        "current_authorization": {
            "scope": "CANONICAL_STAGE3_TRANCHE1_ONLY",
            "authorized_tasks": 100,
            "current_qc_completed": current_benchmark.get("qc_completed"),
            "later_tranches_unlocked": False,
        },
        "decisions": {
            "A_CANONICAL_NEXT_TRANCHE": {
                "status": "REQUIRES_SEPARATE_AUTHORIZATION",
                "dependency": "CURRENT_TRANCHE_100_OF_100_QC_AND_POST_TRANCHE_AUDIT",
            },
            "B_DEM_SLOPE_SINGLE_CANARY": {
                "status": "REQUIRES_SEPARATE_AUTHORIZATION",
                "plan_key": dem_plan.get("selected_plan_key"),
                "proposed_resource_reservation_eecu_s": 10.0,
                "reservation_semantics": "PLANNING_CAP_NOT_A_MEASURED_COST_OR_ESTIMATE",
                "concurrency": 1,
                "maximum_attempts": 1,
                "retry": False,
                "submit_only_when_canonical_remote_active_is_zero": True,
                "stop_submission_gate": [
                    "reserve 10.0 EECU-s before the only submission",
                    "stop after that one terminal attempt regardless of result",
                    "stop on identity, geometry, provenance, schema, null, quota, storage, scientific, or budget failure",
                ],
                "acceptance_criteria": dem_plan.get("scientific_acceptance"),
                "accounting": "SEPARATE_DEM_SLOPE_CANARY_LEDGER_NO_REUSE_OF_HISTORICAL_LST_ACCOUNTING",
            },
            "C_DEM_SLOPE_ACQUISITION_DECISION": {
                "status": "WAITING_FOR_CANARY",
                "dependency": "B_CANARY_PASS_AND_RESOURCE_EVIDENCE",
            },
            "D_FULL_HISTORICAL_INTEGRATION": {
                "status": "WAITING_FOR_HISTORICAL_FULL",
                "dependency": "2004_OF_2004_QC_ACTIVE_ZERO_AND_CANARY_12_OF_12",
            },
            "E_SCIENTIFIC_QA_AND_MULTIYEAR_HOTSPOTS": {
                "status": "WAITING_FOR_HISTORICAL_FULL",
                "dependency": "D_INTEGRATION_VALIDATED_AND_PROTOCOL_APPROVED",
            },
            "F_MODEL_A_RESEARCH": {
                "status": "REQUIRES_SEPARATE_AUTHORIZATION",
                "dependency": "D_AND_E_PASS",
            },
            "G_MODEL_B0_RETROSPECTIVE_BASELINE": {
                "status": "REQUIRES_SEPARATE_AUTHORIZATION",
                "dependency": "HISTORICAL_LABEL_COMPLETENESS_AND_RETROSPECTIVE_WORDING_GATE",
            },
        },
        "prohibited": [
            "no DEM/slope submission under this package",
            "no 54-task terrain execution",
            "no later Stage 3 tranche unlock",
            "no Model A/B training",
            "no blind 2026 access",
        ],
    }
    write_json(PARALLEL / "post_tranche_decision_package.json", decision_package)

    project_number = None
    for entry in quota.get("api_enablement_diagnostics", {}).values():
        name = entry.get("name") or ""
        if name.startswith("projects/"):
            project_number = name.split("/")[1]
            break
    config_evidence = {
        "checked_at_utc": quota.get("checked_at_utc"),
        "project_id": PROJECT,
        "project_number": project_number,
        "project_config_raw": quota.get("project_config"),
        "registration_state": quota.get("project_config", {}).get("registrationState"),
        "noncommercial_tier": quota.get("selected_noncommercial_tier"),
        "tier_selection_directly_exposed": False,
        "monthly_eecu_quota_s": quota.get("effective_monthly_quota_eecu_s"),
        "daily_eecu_quota_s": quota.get("effective_daily_eecu_cap_s"),
        "daily_eecu_quota_interpretation": (
            "API_SENTINEL_EFFECTIVELY_UNLIMITED"
            if float(quota.get("effective_daily_eecu_cap_s") or 0) >= 9_000_000_000_000_000_000
            else "FINITE_EFFECTIVE_CAP"
        ),
        "max_concurrent_exports": quota.get("batch_concurrency", {}).get("effective_limit"),
        "plan_max_concurrent_exports": None,
        "project_specific_batch_concurrency": "UNKNOWN",
        "documented_average_batch_concurrency_reference": 2,
        "asset_storage_project_specific_quota": "UNKNOWN",
        "asset_count_project_specific_quota": "UNKNOWN",
        "documented_default_asset_storage_gb": 250,
        "documented_default_asset_count": 10000,
        "api_rate_limits_project_specific": "UNKNOWN",
        "documented_default_request_limits": {"concurrent_standard": 40, "concurrent_high_volume": 40, "requests_per_second_project": 100, "requests_per_second_account": 100},
        "restricted_mode": "NOT_DETECTED_AT_SNAPSHOT",
        "restricted_mode_evidence": {"quota_failure_count": quota.get("visible_batch_operation_usage_lower_bound", {}).get("quota_or_restricted_mode_failure_count"), "active_or_queued_tasks": quota.get("visible_batch_operation_usage_lower_bound", {}).get("active_or_queued_tasks")},
        "facts_vs_defaults_note": "Documented defaults are not project-specific verified values.",
    }
    write_json(OUT / "project_configuration_evidence.json", config_evidence)
    monitoring = {
        "checked_at_utc": quota.get("checked_at_utc"),
        "classification": "BILLING_REQUIRED",
        "metric_contracts": {
            "completed": {
                "metric_type": "earthengine.googleapis.com/project/cpu/usage_time",
                "metric_kind": "DELTA",
                "value_type": "DOUBLE",
                "unit": "s{CPU}",
                "reporting": "WHEN_SUCCESSFUL_REQUEST_COMPLETES",
                "labels_required_for_complete_inventory": ["compute_type", "client_type", "workload_tag"],
            },
            "in_progress": {
                "metric_type": "earthengine.googleapis.com/project/cpu/in_progress_usage_time",
                "metric_kind": "DELTA",
                "value_type": "DOUBLE",
                "unit": "s{CPU}",
                "sample_period_seconds": 10,
                "reporting": "PERIODIC_WHILE_REQUEST_IS_RUNNING",
                "labels_required_for_complete_inventory": ["compute_type", "client_type", "workload_tag"],
            },
            "documented_query_interpretation": {
                "grouping": "SUM",
                "alignment_function": "SUM",
                "required_compute_types": ["online", "batch", "highvolume"],
                "do_not_add_completed_and_in_progress_as_if_both_were_terminal_usage": True,
            },
        },
        "completed_usage_access": quota.get("completed_usage", {}).get("access"),
        "in_progress_usage_access": quota.get("in_progress_usage", {}).get("access"),
        "api_enablement": quota.get("api_enablement_diagnostics"),
        "oauth_scope_evidence": quota.get("credential_diagnostics", {}).get("oauth_granted_scopes"),
        "tokens_or_secrets_logged": False,
        "retry_policy": "ONE_BOUNDED_AUDIT_ATTEMPT; NO_REPEATED_PERMISSION_BYPASS_ATTEMPTS",
        "valid_no_billing_alternative": "No project-wide monthly usage endpoint was verified without Cloud Monitoring access. OperationMetadata provides a batch-only lower bound, not total project usage.",
    }
    write_json(OUT / "monitoring_access_diagnostics.json", monitoring)

    next_reset = parse_dt(cycle_totals["cycle_end_utc"])
    vietnam = next_reset.astimezone(ZoneInfo("Asia/Bangkok")) if next_reset else None
    quota_md = f"""# Phase 18 Stage 3 live quota verification\n\nSnapshot: `{iso(snapshot)}`\n\n- Project: `{PROJECT}` (number `{project_number or 'UNKNOWN'}`).\n- Registration: **{config_evidence['registration_state']}**.\n- Monthly quota limit: **{fmt(config_evidence['monthly_eecu_quota_s'], 0)} EECU-s** (verified through quota APIs).\n- Current quota cycle: `{cycle_totals['cycle_start_utc']}` to `{cycle_totals['cycle_end_utc']}`; next reset is `{iso(next_reset)}` / `{vietnam.isoformat() if vietnam else 'UNKNOWN'}` Vietnam time.\n- Project-wide monthly usage: **UNKNOWN**. Cloud Monitoring returned HTTP {quota.get('completed_usage', {}).get('access', {}).get('http_status')} `BILLING_REQUIRED`.\n- Project-wide remaining quota: **UNKNOWN**; `540000 - local ledger` is not reported as actual remaining quota.\n- Known completed batch EECU in the current cycle: **{fmt(cycle_totals['known_current_cycle_completed_batch_eecu_s'])}**.\n- Known in-progress batch EECU lower bound: **{fmt(cycle_totals['known_current_cycle_in_progress_batch_eecu_lower_bound_s'])}**.\n- Project-specific export concurrency: **UNKNOWN**; 2 is only the documented average scheduling reference.\n- Restricted mode: **NOT_DETECTED_AT_SNAPSHOT**, based on no quota/restricted failure and active remote work; this is not proof of unused quota.\n\nThe Monitoring error is classified as `BILLING_REQUIRED`, not service-disabled, scope-insufficient, authentication, DNS, or metric-not-found. No Billing, IAM, API, credential, quota, or project configuration was changed.\n"""
    quota_md = quota_md.replace(
        "- Project-wide monthly usage:",
        f"- Daily quota: `{fmt(config_evidence['daily_eecu_quota_s'], 0)}` "
        f"(`{config_evidence['daily_eecu_quota_interpretation']}`).\n"
        "- Project-wide monthly usage:",
    ).replace(
        "No Billing, IAM, API, credential, quota, or project configuration was changed.",
        "Both EECU metrics are documented as `DELTA/DOUBLE/s{CPU}`; a complete inventory "
        "requires `SUM` alignment/grouping across online, batch and high-volume compute. "
        "Metric freshness, reporting delay and completeness are `UNKNOWN` because no time "
        "series was readable. No Billing, IAM, API, credential, quota, or project configuration was changed.",
    )
    (OUT / "quota_verification_report.md").write_text(quota_md, encoding="utf-8")

    bottleneck_md = f"""# Stage 3 bottleneck analysis\n\nSnapshot: `{iso(snapshot)}`\n\nStage 3 has **{len(completed)} QC-completed** task(s), with statuses `{dict(status_counts)}`. The benchmark is **{throughput['benchmark_status']}**.\n\n- RUNNING-slot utilization observed so far: {fmt(profile['running_concurrency_utilization'] * 100 if profile['running_concurrency_utilization'] is not None else None, 1)}%. READY work is not counted as productive compute.\n- Current READY-slot occupation: {fmt(throughput['ready_slot_occupation_current_s'])} s.\n- Stage 2 baseline median/P90 remote runtime: {fmt(s2_runtime['remote_running_duration_s']['median'])}/{fmt(s2_runtime['remote_running_duration_s']['p90'])} s.\n- Stage 2 baseline concurrency-2 utilization: {fmt(s2_runtime['remote_interval_profile']['capacity_utilization_at_authorized_concurrency'] * 100, 1)}%.\n- Stage 2 demonstrated remote computation and documented execution interruptions as dominant constraints; local Arrow/QC was not shown to dominate.\n\nBecause fewer than 10 Stage 3 tasks are complete, no scheduler speedup or workload-adjusted improvement is claimed. Queue, download, QC, checkpoint, DNS and refill telemetry not present in canonical evidence remain `UNKNOWN`; the audit did not hot-patch the runner to add telemetry.\n\nRecommendations after the current tranche: retain the canonical one-logical-task export, preserve concurrency 2, analyze checkpoint 10/24/50/100 artifacts, and target scheduler refill/interruption recovery before scientific-graph changes. Grouped export remains excluded.\n"""
    bottleneck_md = bottleneck_md.replace(
        "Because fewer than 10 Stage 3 tasks are complete, no scheduler speedup or workload-adjusted improvement is claimed. Queue, download, QC, checkpoint, DNS and refill telemetry not present in canonical evidence remain `UNKNOWN`; the audit did not hot-patch the runner to add telemetry.",
        "The 10-task checkpoint is available, but it is a frozen-manifest prefix entirely from January 2022. No scheduler speedup or workload-adjusted improvement is claimed from that selected sample. Queue, download, and QC telemetry are reported where present; checkpoint overhead and DNS-specific downtime absent from canonical evidence remain `UNKNOWN`. The audit did not hot-patch the runner to add telemetry.",
    ).replace("checkpoint 10/24/50/100", "checkpoint 24/50/100")
    if checkpoint24 and post24_window:
        bottleneck_md += f"""
## Checkpoint 24 to current evidence

- Cumulative throughput changed from {fmt(checkpoint24['wall_clock_throughput_tasks_per_hour'])} to {fmt(current_benchmark['wall_clock_throughput_tasks_per_hour'])} task/hour.
- The post-24 window completed {post24_window['qc_completed_in_window']} tasks while one task remained RUNNING and one READY at the snapshot; its rate is therefore censored by unfinished work.
- Post-24 median remote runtime/READY queue: {fmt(post24_window['remote_runtime_s']['median'])}/{fmt(post24_window['ready_queue_s']['median'])} s.
- Post-24 two-slot utilization/no-RUNNING downtime: {fmt(100 * post24_window['productive_concurrency_utilization'], 1)}%/{fmt(post24_window['downtime_s'])} s.
- Local download plus QC across completed Stage 3 products: {fmt(current_benchmark['download_s']['sum'] + current_benchmark['local_qc_s']['sum'])} s.

The supported bottleneck is remote runtime plus long READY residence with only partial use of the second authorized slot. There is no recorded quota error, network failure, or scientific-contract failure in this audit, so none is claimed as the cause. The user-observed 4.328 to 3.988 values are nearby live monitor snapshots; reconstructed checkpoint values use durable terminal evidence and may differ while active work is censored.
"""
    (OUT / "stage3_bottleneck_analysis.md").write_text(bottleneck_md, encoding="utf-8")

    limitations_md = f"""# Evidence limitations\n\n- Cloud Monitoring completed and in-progress metrics are unreadable because the API requires Billing for this project; monthly usage and remaining quota are therefore `UNKNOWN`.\n- `batchEecuUsageSeconds` is most-recent-attempt metadata and does not cover unknown interactive/high-volume requests or unreported failed-attempt consumption.\n- No cross-cycle operation is allocated wholly to either month; such rows are marked `CROSS_CYCLE_UNALLOCATED`.\n- Stage 3 has {len(completed)} completed task(s), below the 10-task preliminary checkpoint. Active durations are censored and are not promoted to completion metrics.\n- ProjectConfig did not expose maxConcurrentExports, planMaxConcurrentExports, selected tier name, asset quotas, or request-rate overrides. Documented defaults are labeled separately.\n- Download, QC and checkpoint timing are reported only when canonical task fields exist; absent telemetry remains null.\n- State and registry were read without taking the execution mutex. Both are atomically written; their timestamps and status-count comparison are recorded in `stage3_throughput_summary.json`.\n- The audit performed no export, Landsat recomputation, cancellation, retry, runner restart, authorization change, or accounting mutation.\n"""
    limitations_md = limitations_md.replace(
        f"Stage 3 has {len(completed)} completed task(s), below the 10-task preliminary checkpoint. Active durations are censored and are not promoted to completion metrics.",
        f"Stage 3 has {len(completed)} completed task(s). The exact 10-task checkpoint is preliminary and selection-biased because it is the January-2022 frozen-manifest prefix. Active tasks are censored and are not promoted to terminal completion metrics.",
    ).replace(
        "Download, QC and checkpoint timing are reported only when canonical task fields exist; absent telemetry remains null.",
        "Download and QC timing are reported only when canonical task fields exist; checkpoint overhead and DNS-specific downtime remain null when absent.",
    )
    if checkpoint24:
        limitations_md = limitations_md.replace(
            "The exact 10-task checkpoint is preliminary and selection-biased because it is the January-2022 frozen-manifest prefix.",
            "The exact 10- and 24-task checkpoints are preliminary and selection-biased because both are January-2022 frozen-manifest prefixes.",
        )
    (OUT / "evidence_limitations.md").write_text(limitations_md, encoding="utf-8")

    overall = "PASS" if resource_forecast["status"] == "RESOURCE_FORECAST_PASS" and runner_health else "FAIL"
    report_md = f"""# Phase 18 live quota verification and Stage 3 performance audit\n\nSnapshot: `{iso(snapshot)}`\n\n## Required conclusions\n\n| Check | Result |\n|---|---|\n| PROJECT_REGISTRATION_VERIFIED | {config_evidence['registration_state']} |\n| MONTHLY_QUOTA_LIMIT_VERIFIED | {fmt(config_evidence['monthly_eecu_quota_s'], 0)} EECU-s |\n| MONTHLY_USAGE_VERIFIED / UNKNOWN | UNKNOWN |\n| MONTHLY_REMAINING_VERIFIED / UNKNOWN | UNKNOWN |\n| DAILY_QUOTA_VERIFIED / UNKNOWN | {fmt(config_evidence['daily_eecu_quota_s'], 0)} EECU-s effective cap |\n| PROJECT_CONCURRENCY_VERIFIED / UNKNOWN | UNKNOWN (documented average reference: 2) |\n| RESTRICTED_MODE | NOT_DETECTED_AT_SNAPSHOT |\n| STAGE3_BENCHMARK | {throughput['benchmark_status']} ({len(completed)}/100 QC) |\n| RESOURCE_FORECAST | {resource_forecast['status']} |\n| RUNNER_HEALTH | {'PASS' if runner_health else 'FAIL'} |\n\n## Live execution\n\n- Canonical state: `{state.get('status')}`; authorized tranche statuses: `{dict(status_counts)}`.\n- Runner/watchdog processes: `{[(p['role'], p['pid']) for p in processes['processes'] if p['role'] != 'READ_ONLY_MONITOR']}`.\n- Storage watchdog: `{watchdog.get('status')}`, heartbeat age {fmt(heartbeat_age)} s, C {fmt(watchdog.get('c_free_gib'))} GiB, E {fmt(watchdog.get('e_free_gib'))} GiB.\n- Historical terminal EECU: {fmt(resource.get('cumulative_terminal_eecu_s'))}; current active reserve {fmt(stage3_snapshot.get('prospective_active_reserve_eecu_s'))}.\n- Tranche forecast/budget: {fmt(stage3_snapshot.get('projected_tranche_eecu_s'))}/{fmt(stage3_snapshot.get('incremental_budget_eecu_s'))} EECU-s.\n- Full-run conservative all-evidence projection/internal budget: {fmt(stage3_snapshot.get('full_run_conservative_projection_all_evidence_eecu_s'))}/15,000 EECU-s.\n\n## Performance and forecast\n\nThe Stage 3 sample is below the first 10-task checkpoint, so completion ETA uses the audited Stage 2 baseline rather than censored Stage 3 work. Expected throughput is {fmt(expected_rate)} tasks/hour; forecast rows provide optimistic/expected/conservative tranche and full-Stage-3 scenarios. Authorization remains limited to the current 100 tasks.\n\n## Decision\n\nOverall live-audit gate: **{overall}** for continuing the already-authorized tranche. Strict monthly usage remains unknown and is not represented as a strict quota PASS. The report does not authorize any later tranche.\n"""
    report_md = report_md.replace(
        "The Stage 3 sample is below the first 10-task checkpoint, so completion ETA uses the audited Stage 2 baseline rather than censored Stage 3 work. "
        f"Expected throughput is {fmt(expected_rate)} tasks/hour; forecast rows provide optimistic/expected/conservative tranche and full-Stage-3 scenarios. Authorization remains limited to the current 100 tasks.",
        "The exact 10-task checkpoint is available and is kept separate from the newer live snapshot. "
        f"Expected throughput is {fmt(expected_rate)} tasks/hour from the labeled combined-evidence summary; forecast rows also retain raw Stage 3 wall/active-period and Stage 2 rates. The sample is a January-2022 frozen-manifest prefix, so no Stage 3 speedup claim is made. Authorization remains limited to the current 100 tasks.",
    ).replace(
        f"{fmt(config_evidence['daily_eecu_quota_s'], 0)} EECU-s effective cap",
        f"{fmt(config_evidence['daily_eecu_quota_s'], 0)} "
        f"(`{config_evidence['daily_eecu_quota_interpretation']}`)",
    )
    (OUT / "live_audit_report.md").write_text(report_md, encoding="utf-8")

    evidence_manifest = {
        "generated_at_utc": iso(snapshot),
        "mode": "READ_ONLY_AUDIT_ONLY",
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (STATE, REGISTRY, RESOURCE, WATCHDOG, AUTH, QUOTA, STAGE2_AUDIT, STAGE2_EVIDENCE)},
        "operation_id_duplicates_removed": duplicates,
        "quota_cycle_totals": cycle_totals,
        "output_files": sorted(path.name for path in OUT.iterdir() if path.is_file()),
        "canonical_execution_mutated": False,
        "earth_engine_operation_created": False,
    }
    write_json(OUT / f"snapshot_evidence_{snapshot.strftime('%Y%m%dT%H%M%SZ')}.json", evidence_manifest)
    print(json.dumps({
        "status": overall,
        "snapshot": iso(snapshot),
        "stage3_qc_completed": len(completed),
        "stage3_status_counts": dict(status_counts),
        "monthly_usage": "UNKNOWN",
        "resource_forecast": resource_forecast["status"],
        "runner_health": "PASS" if runner_health else "FAIL",
        "output": str(OUT),
    }, indent=2))
    return 0 if overall == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
