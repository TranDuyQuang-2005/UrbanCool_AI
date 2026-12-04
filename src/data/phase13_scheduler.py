"""Pure Phase-13 scheduling and partition-QC helpers.

The remote Earth Engine client is intentionally kept out of this module so
that lifecycle decisions can be regression-tested without credentials.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd


TERMINAL_COVERAGE_STATES = {"QC_PASSED", "MERGED"}
ACTIVE_STATES = {"SUBMITTED", "READY", "RUNNING", "REMOTE_COMPLETED"}


def logical_key(task: Mapping[str, object]) -> str:
    return f"{task['export_tile_id']}:{int(task['year']):04d}-{int(task['month']):02d}"


def priority_key(task: Mapping[str, object]) -> tuple[int, int, int, str]:
    """Prioritise January--April across 2022--2025, then May--December."""
    month = int(task["month"])
    return (0 if month <= 4 else 1, int(task["year"]), month, str(task["export_tile_id"]))


def choose_wave(tasks: Iterable[Mapping[str, object]], size: int = 24) -> list[str]:
    if not 1 <= size <= 24:
        raise ValueError("wave size must be between 1 and 24")
    eligible = [
        task for task in tasks
        if task.get("status") in {"PENDING", "FAILED_RETRYABLE"}
        and int(task.get("attempts", 0)) < int(task.get("max_attempts", 3))
    ]
    return [logical_key(task) for task in sorted(eligible, key=priority_key)[:size]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _truthy(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def validate_observation_partition(
    frame: pd.DataFrame,
    *,
    expected_cell_ids: set[str],
    year: int,
    month: int,
) -> dict[str, object]:
    """Run the non-negotiable key, source, missingness and range checks."""
    required = {
        "cell_id", "year", "month", "lst_median_c", "lst_missing",
        "sr_missing", "dw_missing", "climate_missing", "population_missing",
        "dw_source", "climate_source", "population_source_year",
    }
    checks: dict[str, object] = {
        "required_schema": required <= set(frame.columns),
        "row_count": len(frame) == len(expected_cell_ids),
    }
    if not checks["required_schema"]:
        checks["missing_required_columns"] = sorted(required - set(frame.columns))
        return checks
    cell_ids = frame["cell_id"].astype(str)
    checks.update({
        "cell_set": set(cell_ids) == expected_cell_ids,
        "period": bool(frame["year"].eq(year).all() and frame["month"].eq(month).all()),
        "unique_keys": not frame.assign(cell_id=cell_ids).duplicated(["cell_id", "year", "month"]).any(),
    })
    lst_missing = _truthy(frame["lst_missing"])
    checks["lst_null_policy"] = bool(frame.loc[lst_missing, "lst_median_c"].isna().all())
    observed_lst = pd.to_numeric(frame.loc[~lst_missing, "lst_median_c"], errors="coerce")
    checks["lst_range"] = bool(observed_lst.notna().all() and observed_lst.between(-80, 80).all())
    probability_columns = [column for column in frame if column.startswith("dw_") and column.endswith("_prob")]
    checks["dw_probability_range"] = all(
        pd.to_numeric(frame[column], errors="coerce").dropna().between(0, 1).all()
        for column in probability_columns
    )
    checks["missing_flags_present"] = all(
        column in frame for column in ("lst_missing", "sr_missing", "dw_missing", "climate_missing", "population_missing")
    )
    checks["source_labels_present"] = bool(
        frame["dw_source"].notna().all()
        and frame["climate_source"].notna().all()
        and frame["population_source_year"].notna().all()
    )
    return checks


def checks_pass(checks: Mapping[str, object]) -> bool:
    return all(value is True for key, value in checks.items() if key != "missing_required_columns") and not checks.get("missing_required_columns")


def coverage_frame(tasks: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    rows = []
    for task in tasks:
        rows.append({
            "logical_key": logical_key(task),
            "export_tile_id": task["export_tile_id"],
            "year": int(task["year"]),
            "month": int(task["month"]),
            "expected_rows": int(task["expected_rows"]),
            "status": task["status"],
            "covered": task["status"] in TERMINAL_COVERAGE_STATES,
            "source_type": task.get("source_type"),
            "task_id": task.get("task_id"),
            "output_csv": task.get("output_csv"),
            "partition_path": task.get("partition_path"),
            "sha256": task.get("sha256"),
            "qc_passed_at_utc": task.get("qc_passed_at_utc"),
        })
    return pd.DataFrame(rows).sort_values(["year", "month", "export_tile_id"]).reset_index(drop=True)


def begin_resume(state: Mapping[str, object]) -> dict[str, object]:
    """Release user control flags while preserving wave/checkpoint identity."""
    resumed = dict(state)
    resumed["pause_requested"] = False
    resumed["stop_requested"] = False
    resumed["scheduler_status"] = "RUNNING"
    return resumed
