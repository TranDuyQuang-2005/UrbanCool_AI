"""Guards for temporal/spatial splits and the protected final test."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


class ProtectedTargetError(RuntimeError):
    pass


FIT_OPERATIONS = {
    "feature_selection", "imputer_fit", "scaler_fit", "hyperparameter_tuning",
    "model_selection", "threshold_calibration", "feature_ablation", "metric_computation",
}


def assert_target_access(years: Iterable[int], operation: str, protected_year: int = 2026, model_locked: bool = False) -> None:
    if protected_year in {int(year) for year in years} and operation in FIT_OPERATIONS and not model_locked:
        raise ProtectedTargetError(f"Protected {protected_year} targets cannot be used for {operation} before model lock")


def spatial_temporal_split(
    frame: pd.DataFrame,
    *,
    year_column: str = "year",
    block_column: str = "spatial_block_id",
    validation_year: int = 2024,
    development_test_year: int = 2025,
    protected_year: int = 2026,
    heldout_blocks: Iterable[str] = (),
) -> pd.Series:
    if frame[[year_column, block_column]].isna().any().any():
        raise ValueError("Split columns cannot contain nulls")
    labels = pd.Series("TRAIN", index=frame.index, dtype="object")
    labels.loc[frame[year_column].eq(validation_year)] = "VALIDATION"
    labels.loc[frame[year_column].eq(development_test_year)] = "DEVELOPMENT_TEST"
    labels.loc[frame[year_column].eq(protected_year)] = "PROTECTED_FINAL_TEST"
    block_mask = frame[block_column].astype(str).isin({str(value) for value in heldout_blocks})
    labels.loc[block_mask & frame[year_column].lt(protected_year)] = "SPATIAL_HOLDOUT"
    return labels


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_lock(lock_path: str | Path, dataset_manifest_path: str | Path) -> bool:
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    expected = lock.get("final_test_manifest_sha256")
    return bool(expected) and expected == sha256_file(dataset_manifest_path)

