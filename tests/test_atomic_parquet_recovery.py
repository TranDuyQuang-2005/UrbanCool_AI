import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.atomic_parquet import atomic_write_parquet, classify_parquet, ensure_disk_space
from src.data.phase13_scheduler import begin_resume


def frame():
    return pd.DataFrame({"cell_id": ["a", "b"], "year": [2022, 2022], "month": [1, 1], "value": [1.0, 2.0]})


def test_zero_byte_and_corrupted_parquet_are_classified(tmp_path: Path):
    zero = tmp_path / "zero.parquet"
    zero.touch()
    assert classify_parquet(zero)[0] == "ZERO_BYTE"
    corrupt = tmp_path / "corrupt.parquet"
    corrupt.write_bytes(b"not parquet")
    assert classify_parquet(corrupt)[0] == "CORRUPTED"


def test_atomic_write_validates_rows_keys_schema_and_cell_set(tmp_path: Path):
    target = tmp_path / "valid.parquet"
    atomic_write_parquet(
        frame(), target, expected_rows=2, expected_cell_ids={"a", "b"},
        key_columns=["cell_id", "year", "month"], required_columns=["cell_id", "value"],
        minimum_free_bytes=0,
    )
    state, _ = classify_parquet(
        target, expected_rows=2, expected_cell_ids={"a", "b"},
        key_columns=["cell_id", "year", "month"], required_columns=["cell_id", "value"],
    )
    assert state == "VALID"


def test_failed_atomic_serialization_preserves_valid_target(tmp_path: Path):
    target = tmp_path / "preserved.parquet"
    atomic_write_parquet(frame(), target, minimum_free_bytes=0)
    before = target.read_bytes()
    invalid = pd.DataFrame({"cell_id": ["a"], "bad": [{}]})
    with pytest.raises(Exception):
        atomic_write_parquet(invalid, target, minimum_free_bytes=0)
    assert target.read_bytes() == before
    assert classify_parquet(target)[0] == "VALID"


def test_interrupted_temporary_write_does_not_replace_destination(tmp_path: Path):
    target = tmp_path / "destination.parquet"
    atomic_write_parquet(frame(), target, minimum_free_bytes=0)
    partial = tmp_path / ".destination.parquet.crash.tmp.parquet"
    partial.touch()
    assert classify_parquet(target)[0] == "VALID"
    assert classify_parquet(partial)[0] == "ZERO_BYTE"


def test_disk_gate_blocks_without_touching_destination(tmp_path: Path):
    target = tmp_path / "destination.parquet"
    atomic_write_parquet(frame(), target, minimum_free_bytes=0)
    before = target.read_bytes()
    with pytest.raises(OSError, match="DISK_SPACE_SAFETY_GATE"):
        atomic_write_parquet(frame(), target, minimum_free_bytes=10**30)
    assert target.read_bytes() == before


def test_resume_clears_control_flags_and_preserves_active_wave():
    state = {
        "scheduler_status": "PAUSED", "pause_requested": True, "stop_requested": False,
        "active_wave": {"wave_id": "W0002", "task_keys": ["a"]}, "completed_waves": [{"wave_id": "W0001"}],
    }
    resumed = begin_resume(state)
    assert resumed["scheduler_status"] == "RUNNING"
    assert resumed["pause_requested"] is False and resumed["stop_requested"] is False
    assert resumed["active_wave"] == state["active_wave"]
    assert resumed["completed_waves"] == state["completed_waves"]
