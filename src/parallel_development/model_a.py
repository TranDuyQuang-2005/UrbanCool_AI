"""Model A protocol utilities only; no fitting or tuning is performed here."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


KEY_COLUMNS = ("cell_id", "year", "month")


def assert_disjoint_keys(*frames: pd.DataFrame) -> None:
    seen: set[tuple[object, ...]] = set()
    for index, frame in enumerate(frames):
        missing = set(KEY_COLUMNS).difference(frame.columns)
        if missing:
            raise ValueError(f"Frame {index} missing keys: {sorted(missing)}")
        keys = set(map(tuple, frame[list(KEY_COLUMNS)].itertuples(index=False, name=None)))
        overlap = seen.intersection(keys)
        if overlap:
            raise ValueError(f"Key leakage detected in frame {index}: {next(iter(overlap))}")
        seen.update(keys)


def support_aware_mask(
    frame: pd.DataFrame,
    *,
    scenario: str,
    random_state: int = 2026,
    fraction: float = 0.2,
) -> pd.Series:
    """Create synthetic evaluation masks without inspecting target values."""

    required = set(KEY_COLUMNS) | {"spatial_block_id"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing mask columns: {sorted(missing)}")
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie in (0, 1)")
    scenario = scenario.upper()
    rng = np.random.default_rng(random_state)
    if scenario == "ISOLATED_MISSINGNESS":
        return pd.Series(rng.random(len(frame)) < fraction, index=frame.index)
    if scenario == "CONTIGUOUS_GAP":
        periods = frame[["year", "month"]].drop_duplicates().sort_values(["year", "month"])
        count = max(1, int(np.ceil(len(periods) * fraction)))
        selected = set(map(tuple, periods.head(count).itertuples(index=False, name=None)))
        return pd.Series(
            [(row.year, row.month) in selected for row in frame[["year", "month"]].itertuples(index=False)],
            index=frame.index,
        )
    if scenario in {"LARGE_MISSING_REGION", "SPARSE_SUPPORT", "NEAR_ZERO_SUPPORT"}:
        blocks = sorted(frame["spatial_block_id"].dropna().astype(str).unique())
        count = max(1, int(np.ceil(len(blocks) * fraction)))
        selected = set(blocks[:count])
        return frame["spatial_block_id"].astype(str).isin(selected)
    raise ValueError(f"Unsupported scenario: {scenario}")


def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float]:
    actual = np.asarray(list(y_true), dtype=float)
    predicted = np.asarray(list(y_pred), dtype=float)
    if actual.shape != predicted.shape or not actual.size:
        raise ValueError("Non-empty y_true and y_pred must have equal shape")
    residual = predicted - actual
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "median_absolute_error": float(np.median(np.abs(residual))),
        "mean_bias_error": float(np.mean(residual)),
        "coverage": 1.0,
    }
