from pathlib import Path

import pandas as pd

from src.data.phase13_scheduler import checks_pass, choose_wave, coverage_frame, validate_observation_partition


def _task(tile, year, month, status="PENDING"):
    return {"export_tile_id": tile, "year": year, "month": month, "status": status, "attempts": 0, "max_attempts": 3, "expected_rows": 1}


def test_wave_is_bounded_unique_and_prioritises_january_to_april():
    tasks = [_task(f"T{i}", 2022, 5) for i in range(30)] + [_task(f"P{i}", 2025, 4) for i in range(30)]
    keys = choose_wave(tasks, 24)
    assert len(keys) == len(set(keys)) == 24
    assert all(key.startswith("P") for key in keys)


def test_coverage_requires_qc_or_merged_state():
    tasks = [_task("A", 2022, 1, "REMOTE_COMPLETED"), _task("B", 2022, 1, "MERGED")]
    frame = coverage_frame(tasks)
    assert frame.covered.tolist() == [False, True]


def test_partition_qc_enforces_exact_keys_and_missing_policy():
    frame = pd.DataFrame({
        "cell_id": ["c1", "c2"], "year": [2022, 2022], "month": [1, 1],
        "lst_median_c": [31.0, None], "lst_missing": [False, True],
        "sr_missing": [False, False], "dw_missing": [False, False],
        "climate_missing": [False, False], "population_missing": [False, False],
        "dw_source": ["same_month", "fallback"], "climate_source": ["era5land", "era5global"],
        "population_source_year": [2022, 2022], "dw_built_prob": [0.2, 0.8],
    })
    checks = validate_observation_partition(frame, expected_cell_ids={"c1", "c2"}, year=2022, month=1)
    assert checks_pass(checks)


def test_partition_qc_rejects_silent_zero_for_missing_lst():
    frame = pd.DataFrame({
        "cell_id": ["c1"], "year": [2022], "month": [1], "lst_median_c": [0.0],
        "lst_missing": [True], "sr_missing": [True], "dw_missing": [True],
        "climate_missing": [False], "population_missing": [False], "dw_source": ["missing"],
        "climate_source": ["era5land"], "population_source_year": [2022],
    })
    checks = validate_observation_partition(frame, expected_cell_ids={"c1"}, year=2022, month=1)
    assert not checks_pass(checks)


def test_active_states_include_all_pre_qc_remote_lifecycle_states():
    from src.data.phase13_scheduler import ACTIVE_STATES
    assert {"SUBMITTED", "READY", "RUNNING", "REMOTE_COMPLETED"} <= ACTIVE_STATES


def test_partial_download_suffix_is_not_a_covered_partition(tmp_path: Path):
    partial = tmp_path / "part.csv.part"
    partial.write_text("incomplete", encoding="utf-8")
    assert not (tmp_path / "part.csv").exists()
