"""Independent local validator for Phase 18 historical-full execution.

This module deliberately does not import the execution runner or finalizer and
contains no Earth Engine submission API calls.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MANIFEST = OUT / "historical_full_execution_manifest.json"
STATE = OUT / "historical_full_execution_state.json"
USAGE = OUT / "historical_full_resource_usage.json"
CANARY_MANIFEST = OUT / "historical_canary_manifest.json"
CANARY_PARQUET = OUT / "historical_canary_observed_lst.parquet"
STAGE2_RECOVERY_AUTHORIZATION = OUT / "historical_stage2_resource_recovery_authorization.json"
RESULT = OUT / "independent_historical_full_validation.json"
EXPECTED_MANIFEST = "D86812D85F760F6803823B34D9B3AE4F2D0A6A8CA2E5707FC3760D83138D9381"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    manifest, state, usage, canary = read(MANIFEST), read(STATE), read(USAGE), read(CANARY_MANIFEST)
    recovery = read(STAGE2_RECOVERY_AUTHORIZATION)
    tasks = manifest["tasks"]
    actual = state["tasks"]
    lookup = {task["task_key"]: task for task in actual}
    manifest_keys = [task["task_key"] for task in tasks]
    canary_keys = [task["task_key"] for task in canary["tasks"]]
    checks: dict[str, bool] = {
        "manifest_sha256_pinned": sha256(MANIFEST) == EXPECTED_MANIFEST,
        "master_sha256_pinned": manifest.get("master_sha256") == state.get("master_sha256") == EXPECTED_MASTER,
        "authorized_2004_tasks": len(tasks) == len(actual) == 2004,
        "exact_1000632_new_rows": sum(int(task["cell_count_contract"]) for task in tasks) == 1_000_632,
        "task_keys_unique": len(manifest_keys) == len(set(manifest_keys)) == 2004,
        "state_keys_exactly_manifest": [task["task_key"] for task in actual] == manifest_keys,
        "canary_12_exactly_excluded": len(canary_keys) == len(set(canary_keys)) == 12 and not set(canary_keys) & set(manifest_keys),
        "stage_counts_exact": Counter(int(task["stage"]) for task in tasks) == Counter({1: 36, 2: 72, 3: 1896}),
        "batches_at_most_100": max(Counter(int(task["batch_index"]) for task in tasks).values()) <= 100,
        "one_attempt_maximum": all(int(task.get("attempts") or 0) <= 1 and len(task.get("attempt_history", [])) <= 1 for task in actual),
        "no_blind_2026": not state.get("blind_2026_accessed") and all(int(task["year"]) < 2026 for task in tasks),
        "original_manifest_budget_4000_unchanged": float(manifest["additional_budget_eecu_s"]) == 4000,
        "effective_recovery_budget_15000_pinned": (
            float(recovery["effective_internal_total_budget_eecu_s"]) == 15000
            and float(usage["total_authorized_eecu_s"]) == 15000
            and float(usage["cumulative_terminal_eecu_s"]) <= 15000
        ),
        "attempt_ceiling_10": float(usage["maximum_attempt_eecu_s"]) <= 10,
        "terminal_eecu_complete": int(usage["terminal_attempts_missing_eecu"]) == 0,
    }
    qc_failures = []
    validated_rows = 0
    for frozen in tasks:
        task = lookup[frozen["task_key"]]
        if task["status"] != "QC_COMPLETED":
            continue
        path = ROOT / str(task.get("download_path") or "")
        if not path.is_file() or sha256(path) != task.get("download_sha256"):
            qc_failures.append(f"{task['task_key']}: missing or checksum mismatch")
            continue
        frame = pd.read_csv(path, low_memory=False)
        expected = set(str(value) for value in frozen["cell_ids"])
        if len(frame) != len(expected) or set(frame.cell_id.astype(str)) != expected or frame.cell_id.astype(str).duplicated().any():
            qc_failures.append(f"{task['task_key']}: key/cardinality mismatch")
            continue
        required = {"observed_lst_qa5_c", "research_c0_lst_c", "research_c0_valid_area_m2", "research_c1_valid_area_m2", "research_c2_valid_area_m2", "analysis_geometry_hash"}
        if not required.issubset(frame.columns):
            qc_failures.append(f"{task['task_key']}: missing scientific columns")
            continue
        c0 = pd.to_numeric(frame.research_c0_valid_area_m2, errors="coerce").fillna(0)
        c1 = pd.to_numeric(frame.research_c1_valid_area_m2, errors="coerce").fillna(0)
        c2 = pd.to_numeric(frame.research_c2_valid_area_m2, errors="coerce").fillna(0)
        left = pd.to_numeric(frame.observed_lst_qa5_c, errors="coerce")
        right = pd.to_numeric(frame.research_c0_lst_c, errors="coerce")
        if (c1 > c0 + 1e-6).any() or (c2 > c1 + 1e-6).any() or not left.isna().equals(right.isna()) or (left.sub(right).abs().dropna() > 1e-6).any():
            qc_failures.append(f"{task['task_key']}: C0 compatibility or policy nesting failure")
            continue
        validated_rows += len(frame)
    qc_completed = sum(task["status"] == "QC_COMPLETED" for task in actual)
    checks["all_qc_completed_files_independently_valid"] = not qc_failures and (qc_completed < 2004 or validated_rows == 1_000_632)
    final = qc_completed == 2004
    if final:
        historical = OUT / "historical_full_2022_2024_observed_lst.parquet"
        integrated = OUT / "full_2022_2025_observed_reference.parquet"
        if historical.is_file():
            h = pd.read_parquet(historical, columns=["cell_id", "year", "month"])
            checks["historical_1006632_unique_keys"] = len(h) == 1_006_632 and not h.duplicated(["cell_id", "year", "month"]).any() and h.cell_id.astype(str).nunique() == 27962
        else:
            checks["historical_1006632_unique_keys"] = False
        if integrated.is_file():
            f = pd.read_parquet(integrated, columns=["cell_id", "year", "month"])
            checks["integrated_1342176_unique_keys"] = len(f) == 1_342_176 and not f.duplicated(["cell_id", "year", "month"]).any() and f.cell_id.astype(str).nunique() == 27962
        else:
            checks["integrated_1342176_unique_keys"] = False
    status = "PASS_COMPLETE" if final and all(checks.values()) else ("PASS_PARTIAL" if all(checks.values()) else "FAIL")
    result = {
        "status": status, "validated_at_utc": now(), "checks": checks,
        "qc_completed": qc_completed, "pending_or_active": 2004 - qc_completed,
        "independently_validated_task_rows": validated_rows, "qc_failures": qc_failures,
        "complete_claim_allowed": status == "PASS_COMPLETE", "submission_code_imported": False,
    }
    RESULT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if status == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
