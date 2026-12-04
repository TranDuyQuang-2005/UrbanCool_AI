"""Safe local snapshot reads for manifests concurrently replaced by schedulers."""
from __future__ import annotations

import json
import shutil
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def safe_read_json(path: str | Path, retries: int = 5, delay_seconds: float = 0.05) -> dict[str, Any]:
    target = Path(path)
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            before = target.stat()
            raw = target.read_bytes()
            after = target.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError("file changed during read")
            parsed = json.loads(raw.decode("utf-8-sig"))
            if not isinstance(parsed, dict):
                raise ValueError("snapshot root must be an object")
            return parsed
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, RuntimeError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(delay_seconds * (attempt + 1))
    raise RuntimeError(f"Unable to read stable JSON snapshot {target}: {last_error}")


def _task_counts(tasks: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for task in tasks:
        status = str(task.get("status", "UNKNOWN"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def _review_count_read_only(path: Path, fallback: int) -> int:
    if not path.exists():
        return fallback
    try:
        connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=2)
        try:
            return int(connection.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])
        finally:
            connection.close()
    except sqlite3.Error:
        return fallback


def _observed_rate(state: dict[str, Any]) -> tuple[float | None, float | None]:
    waves = state.get("completed_waves", [])
    if len(waves) < 2:
        return None, None
    start = datetime.fromisoformat(waves[0]["created_at_utc"])
    end = datetime.fromisoformat(waves[-1]["completed_at_utc"])
    hours = (end - start).total_seconds() / 3600
    partitions = sum(len(wave.get("task_keys", [])) for wave in waves)
    return (partitions / hours, hours) if hours > 0 else (None, None)


def build_dashboard_snapshot(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    state = safe_read_json(root / "data/outputs/phase13_scheduler_state.json")
    core = safe_read_json(root / "data/outputs/phase13_full_city_manifest.json")
    static = safe_read_json(root / "reports/phase13_static_coverage.json")
    roads = safe_read_json(root / "reports/phase13_roads_validation.json")
    review = safe_read_json(root / "reports/landcover_review_summary.json")
    tasks = core.get("tasks", [])
    counts = _task_counts(tasks)
    merged = sum(status in {"MERGED", "QC_PASSED"} for status in (str(task.get("status")) for task in tasks))
    covered_rows = sum(int(task.get("expected_rows", 0)) for task in tasks if task.get("status") in {"MERGED", "QC_PASSED"})
    success_eecu = sum(float(task.get("batch_eecu_usage_seconds") or 0) for task in tasks if task.get("status") in {"MERGED", "QC_PASSED", "COMPLETED"})
    failed_eecu = sum(float(task.get("batch_eecu_usage_seconds") or 0) for task in tasks if task.get("status") in {"FAILED", "BLOCKED"})
    usage = shutil.disk_usage(root)
    errors = [
        {"batch_id": task.get("batch_id"), "status": task.get("status"), "error": task.get("error_message")}
        for task in tasks if task.get("error_message")
    ][-10:]
    rate, rate_window_hours = _observed_rate(state)
    remaining = max(len(tasks) - merged, 0)
    eta_hours = remaining / rate if rate else None
    reviewed_samples = _review_count_read_only(
        root / "data/validation/landcover_reviews.sqlite3",
        int(review.get("independently_reviewed", 0)),
    )
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scheduler_status": state.get("scheduler_status", "UNKNOWN"),
        "active_wave": (state.get("active_wave") or {}).get("wave_id"),
        "completed_waves": len(state.get("completed_waves", [])),
        "partitions_merged": merged,
        "partitions_total": len(tasks),
        "running_tasks": counts.get("RUNNING", 0),
        "pending_tasks": counts.get("PENDING", 0),
        "failed_tasks": counts.get("FAILED", 0),
        "covered_rows": covered_rows,
        "expected_rows": int(core.get("expected_rows", 0)),
        "static_verified_cells": static.get("verified_cells", 0),
        "dem_valid": static.get("dem_valid", 0),
        "lcz_valid": static.get("lcz_valid", 0),
        "roads_cells": roads.get("feature_rows", 0),
        "reviewed_samples": reviewed_samples,
        "review_total": review.get("rows", 0),
        "successful_eecu_seconds": success_eecu,
        "failed_eecu_seconds": failed_eecu,
        "disk_free_gb": usage.free / (1024 ** 3),
        "qc_issues": static.get("status_counts", {}),
        "recent_errors": errors,
        "source_updates": {
            "scheduler": state.get("updated_at_utc"),
            "core_manifest": core.get("updated_at_utc"),
            "static": static.get("generated_at_utc"),
        },
        "observed_partitions_per_hour": rate,
        "rate_window_hours": rate_window_hours,
        "eta_hours": eta_hours,
        "eta_note": "Observed-rate ETA is uncertain and is not a guaranteed completion time. Remote queueing, tile size and retries can change the rate."
    }
