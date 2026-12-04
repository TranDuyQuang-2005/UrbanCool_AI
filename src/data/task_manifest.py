"""Pure helpers for safe resume/retry decisions."""
from __future__ import annotations

import pandas as pd


TERMINAL = {"COMPLETED", "VALIDATED"}


def resumable_tasks(manifest: pd.DataFrame) -> pd.DataFrame:
    """Return pending or retryable failed tasks; never resubmit terminal/running tasks."""
    pending = manifest["status"].eq("PENDING")
    retryable = manifest["status"].eq("FAILED") & manifest["attempts"].lt(manifest["max_attempts"])
    return manifest[pending | retryable].copy()


def validate_completed_keys(frame: pd.DataFrame, expected_cell_ids: set[str], year: int, month: int) -> None:
    required = {"cell_id", "year", "month"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing key columns: {required - set(frame.columns)}")
    if frame.duplicated(["cell_id", "year", "month"]).any():
        raise ValueError("Duplicate output keys")
    if set(frame.cell_id) != expected_cell_ids:
        raise ValueError("Output cell set differs from task tile")
    if not frame.year.eq(year).all() or not frame.month.eq(month).all():
        raise ValueError("Output period differs from task")

