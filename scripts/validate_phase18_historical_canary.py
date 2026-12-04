"""Independent local validation for the Phase 18 historical canary package.

This module intentionally does not import the submitter or finalizer.  It
reconstructs the frozen cell-month contract from the manifest and validates
the downloaded/final artifacts from disk.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MANIFEST = OUT / "historical_canary_manifest.json"
PROTOCOL = OUT / "historical_canary_protocol.json"
STATE = OUT / "historical_canary_execution_state.json"
REGISTRY = OUT / "historical_canary_task_registry.json"
USAGE = OUT / "historical_canary_resource_usage.json"
PARQUET = OUT / "historical_canary_observed_lst.parquet"
CSV_GZ = OUT / "historical_canary_observed_lst.csv.gz"
DIAGNOSTICS = OUT / "historical_canary_qa_diagnostics.csv"
COVERAGE = OUT / "historical_canary_coverage.csv"
VALIDATION = OUT / "independent_historical_canary_validation.json"
MASTER = ROOT / "data/full_city/master/grid_month_features.parquet"
GRID = ROOT / "data/spatial/hcm_2025_grid_500m.parquet"
BOUNDARY = ROOT / "data/spatial/hcm_2025_boundary.parquet"
ROADMAP = OUT / "historical_36_month_manifest.json"

EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_GRID = "B49C70F10D360B2EAB36AF32C20D33CAD6CFE8036D8563CBD065E1D66BEE21F4"
EXPECTED_BOUNDARY = "5B4752502B387B1808989ED729CACDA745511AFBD8C45F985995D998336E6272"
EXPECTED_ROADMAP = "CE671880EC2AD6F1364A23A9FCA20FFDC33F0BDC64922658A25C0D1EC965E3CA"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def hash_values(values: list[str]) -> str:
    return hashlib.sha256("\n".join(str(value) for value in values).encode("utf-8")).hexdigest().upper()


def close_or_both_null(left: pd.Series, right: pd.Series, tolerance: float = 1e-6) -> pd.Series:
    left_num = pd.to_numeric(left, errors="coerce")
    right_num = pd.to_numeric(right, errors="coerce")
    return (left_num.isna() & right_num.isna()) | ((left_num - right_num).abs() <= tolerance)


def main() -> None:
    required = [MANIFEST, PROTOCOL, STATE, REGISTRY, USAGE, PARQUET, CSV_GZ, DIAGNOSTICS, COVERAGE]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        payload = {
            "status": "FAIL",
            "validated_at_utc": now(),
            "checks": {"required_artifacts_present": False},
            "missing": missing,
        }
        write_json(VALIDATION, payload)
        raise SystemExit(json.dumps(payload, indent=2))

    manifest = read_json(MANIFEST)
    protocol = read_json(PROTOCOL)
    state = read_json(STATE)
    usage = read_json(USAGE)
    frame = pd.read_parquet(PARQUET)
    frame["cell_id"] = frame["cell_id"].astype(str)

    expected_keys: set[tuple[str, int, int]] = set()
    expected_by_task: dict[str, set[str]] = {}
    manifest_cell_hashes_ok = True
    for task in manifest["tasks"]:
        cells = [str(value) for value in task["cell_ids"]]
        manifest_cell_hashes_ok &= hash_values(cells) == task["cell_ids_sha256"]
        expected_by_task[task["task_key"]] = set(cells)
        expected_keys.update((cell, int(task["year"]), int(task["month"])) for cell in cells)

    actual_keys = set(
        zip(frame["cell_id"], frame["year"].astype(int), frame["month"].astype(int), strict=False)
    )
    task_identity_ok = True
    for task_key, cells in expected_by_task.items():
        actual = set(frame.loc[frame["task_key"].eq(task_key), "cell_id"])
        task_identity_ok &= actual == cells

    state_by_key = {task["task_key"]: task for task in state["tasks"]}
    attempts = [task.get("attempts") for task in state["tasks"]]
    operation_ids = [task.get("task_id") for task in state["tasks"]]
    eecu = [task.get("batch_eecu_usage_seconds") for task in state["tasks"]]

    raster = pd.to_numeric(frame["diagnostic_raster_support_area_m2"], errors="coerce")
    c0_area = pd.to_numeric(frame["research_c0_valid_area_m2"], errors="coerce").fillna(0)
    c1_area = pd.to_numeric(frame["research_c1_valid_area_m2"], errors="coerce").fillna(0)
    c2_area = pd.to_numeric(frame["research_c2_valid_area_m2"], errors="coerce").fillna(0)
    geometry_area = pd.to_numeric(frame["analysis_geometry_area_m2"], errors="coerce")
    support_area = pd.to_numeric(frame["rasterized_support_area_m2"], errors="coerce")

    checks = {
        "required_artifacts_present": not missing,
        "source_master_sha256": sha256(MASTER) == EXPECTED_MASTER,
        "source_grid_sha256": sha256(GRID) == EXPECTED_GRID,
        "source_boundary_sha256": sha256(BOUNDARY) == EXPECTED_BOUNDARY,
        "source_roadmap_sha256": sha256(ROADMAP) == EXPECTED_ROADMAP,
        "manifest_sha256_matches_protocol": sha256(MANIFEST) == protocol["manifest_sha256"],
        "manifest_is_frozen_12": len(manifest["tasks"]) == 12 and manifest["task_count"] == 12,
        "manifest_cell_hashes": bool(manifest_cell_hashes_ok),
        "state_has_exact_manifest_tasks": set(state_by_key) == set(expected_by_task),
        "state_12_qc_completed": all(task.get("status") == "QC_COMPLETED" for task in state["tasks"]),
        "one_attempt_each": attempts == [1] * 12,
        "unique_operation_id_each": len(set(operation_ids)) == 12 and None not in operation_ids,
        "remote_completed_each": all(task.get("remote_state") == "COMPLETED" for task in state["tasks"]),
        "download_hash_each": all(
            task.get("download_path")
            and sha256(ROOT / task["download_path"]) == task.get("download_sha256")
            for task in state["tasks"]
        ),
        "rows_exactly_6000": len(frame) == 6000,
        "keys_exactly_frozen_manifest": actual_keys == expected_keys,
        "keys_unique": not frame.duplicated(["cell_id", "year", "month"]).any(),
        "task_cell_identity": bool(task_identity_ok),
        "years_only_2022_2024": set(frame["year"].astype(int)) == {2022, 2023, 2024},
        "months_only_january_july": set(frame["month"].astype(int)) == {1, 7},
        "no_blind_2026": not frame["year"].astype(int).eq(2026).any(),
        "c0_exactly_matches_production_output": bool(
            close_or_both_null(frame["observed_lst_qa5_c"], frame["research_c0_lst_c"]).all()
        ),
        "c2_subset_c1_subset_c0_area": bool(((c2_area <= c1_area + 1e-6) & (c1_area <= c0_area + 1e-6)).all()),
        "c0_within_raster_support": bool((c0_area <= raster.fillna(0) + 1e-6).all()),
        "raster_support_nonnegative": bool((raster.fillna(0) >= 0).all()),
        "geometry_area_positive": bool((geometry_area > 0).all()),
        "rasterized_support_nonnegative": bool((support_area.fillna(0) >= 0).all()),
        "lineage_scene_count_consistent": bool(
            frame["scene_count_l2sp"].astype(int).eq(frame["diagnostic_scene_count"].astype(int)).all()
        ),
        "lineage_scene_ids_consistent": bool(
            frame["scene_ids"].fillna("").astype(str).eq(frame["diagnostic_scene_ids"].fillna("").astype(str)).all()
        ),
        "qa_profile_is_qa5": set(frame["qa_profile"].dropna().astype(str)) == {"qa_5"},
        "research_status_unapproved": set(frame["research_status"].dropna().astype(str)) == {"UNAPPROVED_DIAGNOSTIC"},
        "all_terminal_eecu_reported": all(value is not None and math.isfinite(float(value)) for value in eecu),
        "each_attempt_within_10_eecu": max(float(value) for value in eecu) <= 10.0,
        "total_within_120_eecu": sum(float(value) for value in eecu) <= 120.0,
        "usage_attempts_match_state": usage["attempts_submitted"] == 12 and usage["terminal_attempts"] == 12,
        "usage_total_matches_state": abs(usage["cumulative_terminal_eecu_s"] - sum(float(value) for value in eecu)) <= 1e-9,
        "final_csv_rows_match_parquet": len(pd.read_csv(CSV_GZ, low_memory=False)) == len(frame),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    payload = {
        "status": status,
        "validated_at_utc": now(),
        "validator_independence": "Does not import or call the runner/finalizer and performs no Earth Engine operation.",
        "checks": checks,
        "rows": len(frame),
        "unique_keys": len(actual_keys),
        "expected_keys": len(expected_keys),
        "task_count": len(state["tasks"]),
        "attempt_count": sum(int(value) for value in attempts),
        "total_eecu_s": sum(float(value) for value in eecu),
        "maximum_attempt_eecu_s": max(float(value) for value in eecu),
        "hashes": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (MANIFEST, STATE, REGISTRY, USAGE, PARQUET, CSV_GZ, DIAGNOSTICS, COVERAGE)
        },
    }
    write_json(VALIDATION, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
