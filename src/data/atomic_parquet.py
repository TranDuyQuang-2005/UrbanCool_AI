"""Validated same-filesystem atomic Parquet writes and artifact audits."""
from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Iterable

import pandas as pd
import pyarrow.parquet as pq


MIN_FREE_BYTES = 5 * 1024**3


def ensure_disk_space(path: Path, minimum_free_bytes: int = MIN_FREE_BYTES) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path.parent).free
    if free < minimum_free_bytes:
        raise OSError(f"DISK_SPACE_SAFETY_GATE: free={free}, required={minimum_free_bytes}, path={path}")
    return free


def classify_parquet(
    path: Path,
    *,
    expected_rows: int | None = None,
    expected_cell_ids: set[str] | None = None,
    key_columns: Iterable[str] = (),
    required_columns: Iterable[str] = (),
) -> tuple[str, dict[str, object]]:
    details: dict[str, object] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return "MISSING", details
    details["size_bytes"] = path.stat().st_size
    details["last_write_time"] = path.stat().st_mtime
    if path.stat().st_size == 0:
        return "ZERO_BYTE", details
    try:
        metadata = pq.ParquetFile(path).metadata
        details["metadata_rows"] = metadata.num_rows
        details["row_groups"] = metadata.num_row_groups
        frame = pd.read_parquet(path)
    except Exception as exc:
        details["error"] = f"{type(exc).__name__}: {exc}"
        return "CORRUPTED", details
    details["rows"] = len(frame)
    details["columns"] = list(frame.columns)
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        details["missing_columns"] = missing
        return "SCHEMA_MISMATCH", details
    if expected_rows is not None and len(frame) != expected_rows:
        details["expected_rows"] = expected_rows
        return "ROW_COUNT_MISMATCH", details
    keys = list(key_columns)
    if keys and all(column in frame for column in keys) and frame.duplicated(keys).any():
        details["duplicate_keys"] = int(frame.duplicated(keys).sum())
        return "DUPLICATE_KEYS", details
    if expected_cell_ids is not None:
        if "cell_id" not in frame:
            details["missing_columns"] = ["cell_id"]
            return "SCHEMA_MISMATCH", details
        actual = set(frame.cell_id.astype(str))
        if actual != expected_cell_ids:
            details["missing_cell_ids"] = sorted(expected_cell_ids - actual)[:20]
            details["unexpected_cell_ids"] = sorted(actual - expected_cell_ids)[:20]
            return "CELL_SET_MISMATCH", details
    return "VALID", details


def atomic_write_parquet(
    frame: pd.DataFrame,
    target: Path,
    *,
    expected_rows: int | None = None,
    expected_cell_ids: set[str] | None = None,
    key_columns: Iterable[str] = (),
    required_columns: Iterable[str] = (),
    minimum_free_bytes: int = MIN_FREE_BYTES,
) -> dict[str, object]:
    """Write, validate, then atomically replace target without risking it."""
    ensure_disk_space(target, minimum_free_bytes)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp.parquet")
    try:
        frame.to_parquet(temporary, index=False)
        state, details = classify_parquet(
            temporary,
            expected_rows=expected_rows if expected_rows is not None else len(frame),
            expected_cell_ids=expected_cell_ids,
            key_columns=key_columns,
            required_columns=required_columns,
        )
        if state != "VALID":
            raise ValueError(f"Atomic Parquet validation failed: {state}: {details}")
        os.replace(temporary, target)
        return details
    finally:
        temporary.unlink(missing_ok=True)
