"""Bounded-memory integration contracts for observed LST datasets.

This module does not impute targets.  In particular, a slot that has not yet
been collected is not equivalent to a collected null satellite observation.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd


PRIMARY_KEY = ("cell_id", "year", "month")
EXPECTED_YEARS = (2022, 2023, 2024, 2025)
EXPECTED_MONTHS = tuple(range(1, 13))


class ObservationStatus(str, Enum):
    NOT_COLLECTED_YET = "NOT_COLLECTED_YET"
    COLLECTED_NO_SOURCE = "COLLECTED_NO_SOURCE"
    COLLECTED_INSUFFICIENT_VALID_SUPPORT = "COLLECTED_INSUFFICIENT_VALID_SUPPORT"
    OBSERVED_VALID = "OBSERVED_VALID"
    OBSERVED_ANOMALY_FLAGGED = "OBSERVED_ANOMALY_FLAGGED"
    REJECTED_BY_APPROVED_QA = "REJECTED_BY_APPROVED_QA"
    ESTIMATED_RESEARCH_ONLY = "ESTIMATED_RESEARCH_ONLY"
    FORECAST_RESEARCH_ONLY = "FORECAST_RESEARCH_ONLY"


def classify_observation_status(
    *,
    collected: bool,
    source_scene_count: int | None,
    accepted_by_qa: bool | None,
    observed_lst_c: float | None,
    sufficient_valid_support: bool | None,
    anomaly_flagged: bool = False,
    estimated: bool = False,
    forecast: bool = False,
) -> ObservationStatus:
    """Classify one cell-month without conflating collection and missingness."""

    if forecast:
        return ObservationStatus.FORECAST_RESEARCH_ONLY
    if estimated:
        return ObservationStatus.ESTIMATED_RESEARCH_ONLY
    if not collected:
        return ObservationStatus.NOT_COLLECTED_YET
    if not source_scene_count:
        return ObservationStatus.COLLECTED_NO_SOURCE
    if accepted_by_qa is False:
        return ObservationStatus.REJECTED_BY_APPROVED_QA
    if sufficient_valid_support is False or observed_lst_c is None or pd.isna(observed_lst_c):
        return ObservationStatus.COLLECTED_INSUFFICIENT_VALID_SUPPORT
    if anomaly_flagged:
        return ObservationStatus.OBSERVED_ANOMALY_FLAGGED
    return ObservationStatus.OBSERVED_VALID


def validate_key_domain(
    frame: pd.DataFrame,
    *,
    known_cell_ids: Iterable[str] | None = None,
    years: Sequence[int] = EXPECTED_YEARS,
    months: Sequence[int] = EXPECTED_MONTHS,
) -> dict[str, Any]:
    """Validate keys for a bounded frame or partition."""

    missing_columns = [column for column in PRIMARY_KEY if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing primary-key columns: {missing_columns}")
    duplicated = frame.duplicated(list(PRIMARY_KEY), keep=False)
    bad_year = ~frame["year"].isin(years)
    bad_month = ~frame["month"].isin(months)
    bad_cells = pd.Series(False, index=frame.index)
    if known_cell_ids is not None:
        known = set(map(str, known_cell_ids))
        bad_cells = ~frame["cell_id"].astype(str).isin(known)
    return {
        "rows": int(len(frame)),
        "unique_keys": int(frame[list(PRIMARY_KEY)].drop_duplicates().shape[0]),
        "duplicate_rows": int(duplicated.sum()),
        "unexpected_year_rows": int(bad_year.sum()),
        "unexpected_month_rows": int(bad_month.sum()),
        "unexpected_cell_rows": int(bad_cells.sum()),
        "pass": bool(not duplicated.any() and not bad_year.any() and not bad_month.any() and not bad_cells.any()),
    }


def expected_key_count(cell_count: int, years: Sequence[int] = EXPECTED_YEARS) -> int:
    return int(cell_count) * len(years) * 12


def read_consistent_json(path: Path, *, retries: int = 5, delay_seconds: float = 0.1) -> Any:
    """Read an atomically replaced JSON file without taking the runner lock."""

    last_error: Exception | None = None
    for _ in range(retries):
        try:
            before = path.stat()
            with path.open("r", encoding="utf-8-sig") as handle:
                value = json.load(handle)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
                return value
        except (OSError, json.JSONDecodeError) as exc:
            last_error = exc
        time.sleep(delay_seconds)
    raise RuntimeError(f"Could not obtain a consistent JSON snapshot: {path}") from last_error


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def qc_completed_outputs(registry_path: Path, *, verify_checksums: bool = True) -> list[dict[str, Any]]:
    """Return only local outputs whose canonical status is QC_COMPLETED."""

    registry = read_consistent_json(registry_path)
    tasks = registry.get("tasks", [])
    result: list[dict[str, Any]] = []
    for task in tasks:
        if task.get("status") != "QC_COMPLETED":
            continue
        download = task.get("download_path")
        if not download:
            continue
        path = Path(download)
        if not path.is_file() or path.suffix.lower() == ".part":
            continue
        expected = str(task.get("download_sha256") or "").upper()
        actual = sha256_file(path) if verify_checksums and expected else None
        if verify_checksums and expected and actual != expected:
            raise ValueError(f"Checksum mismatch for {task.get('task_key')}: {path}")
        result.append(
            {
                "task_key": task.get("task_key"),
                "year": task.get("year"),
                "month": task.get("month"),
                "stage": task.get("stage"),
                "path": str(path),
                "row_count": task.get("row_count"),
                "sha256": expected or actual,
            }
        )
    return result


def atomic_json_write(path: Path, value: Mapping[str, Any]) -> None:
    """Write a development artifact atomically on the destination volume."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
