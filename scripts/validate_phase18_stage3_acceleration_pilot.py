"""Independent fail-closed validator for the Stage 3 acceleration pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import ee
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
PILOT = OUT / "historical_stage3_acceleration_pilot"
RESULT = PILOT / "independent_validation.json"
REGRESSION = PILOT / "regression_report.json"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_HISTORICAL_MANIFEST = "D86812D85F760F6803823B34D9B3AE4F2D0A6A8CA2E5707FC3760D83138D9381"
EXPECTED_ANNUAL_MANIFEST = "4C2D2DF512A1BF2B51E6833ADE12914183E39DBA66192FDBE198507CD2ABE956"
EXPECTED_ANNUAL_PARQUET = "17154029374BCDD41D1250790B90774FF8FB500BA1E53948D79B9559FE35CB5C"
EXPECTED_FAILED_FIELDS = {
    "diagnostic_product_ids", "diagnostic_scene_count", "diagnostic_scene_ids",
    "product_ids", "scene_count_l2sp", "scene_ids",
}
DESCRIPTIONS = {
    "P18_STAGE3_OPT_PILOT_202201_GROUP3",
    "P18_STAGE3_OPT_PILOT_202205_GROUP3",
    "P18_STAGE3_OPT_PILOT_202207_GROUP3",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, payload) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def validate(remote: bool) -> dict:
    state = read(PILOT / "execution_state.json")
    registry = read(PILOT / "task_registry.json")
    ledger = read(PILOT / "resource_ledger.json")
    equivalence = read(PILOT / "scientific_equivalence.json")
    qc = read(PILOT / "qc_report.json")
    readiness = read(PILOT / "updated_readiness.json")
    proposal = read(PILOT / "stage3_optimized_execution_proposal.json")
    historical = read(OUT / "historical_full_execution_state.json")
    fields = pd.read_csv(PILOT / "per_field_numerical_comparison.csv")
    failed = set(fields.loc[
        fields["value_equal"].astype(str).eq("False")
        | pd.to_numeric(fields["rows_over_tolerance"], errors="coerce").fillna(0).gt(0)
        | fields["null_mask_equal"].astype(str).eq("False"), "field"
    ].astype(str))
    tree = ET.parse(PILOT / "regression.xml")
    suite = tree.getroot()
    tests = sum(int(item.attrib.get("tests", 0)) for item in suite.findall("testsuite"))
    failures = sum(int(item.attrib.get("failures", 0)) + int(item.attrib.get("errors", 0)) for item in suite.findall("testsuite"))
    submitted = [task for task in state["tasks"] if int(task.get("attempts", 0)) > 0]
    unsubmitted = [task for task in state["tasks"] if int(task.get("attempts", 0)) == 0]
    checks = {
        "master_frozen": sha256(ROOT / "data/full_city/master/grid_month_features.parquet") == EXPECTED_MASTER,
        "historical_manifest_frozen": sha256(OUT / "historical_full_execution_manifest.json") == EXPECTED_HISTORICAL_MANIFEST,
        "annual_manifest_frozen": sha256(OUT / "full_city_2025_execution_manifest.json") == EXPECTED_ANNUAL_MANIFEST,
        "annual_parquet_frozen": sha256(OUT / "full_city_2025_observed_lst.parquet") == EXPECTED_ANNUAL_PARQUET,
        "stage1_complete": sum(task.get("stage") == 1 and task.get("status") == "QC_COMPLETED" for task in historical["tasks"]) == 36,
        "stage2_complete": sum(task.get("stage") == 2 and task.get("status") == "QC_COMPLETED" for task in historical["tasks"]) == 72,
        "stage3_production_unsubmitted": sum(task.get("stage") == 3 and int(task.get("attempts", 0)) for task in historical["tasks"]) == 0,
        "stage3_locked": state.get("stage3_production_gate") == "LOCKED" and readiness.get("stage3_production_gate") == "LOCKED",
        "pilot_fail_closed": state.get("status") == "PILOT_STOPPED_SCIENTIFIC_EQUIVALENCE_FAIL",
        "one_export_submitted": len(submitted) == 1 and len(unsubmitted) == 2,
        "one_attempt_no_retry": len(submitted) == 1 and submitted[0].get("attempts") == 1 and len(submitted[0].get("attempt_history", [])) == 1,
        "submitted_remote_completed": submitted[0].get("remote_state") == "COMPLETED",
        "terminal_eecu_complete": ledger.get("terminal_attempts") == 1 and ledger.get("terminal_attempts_missing_eecu") == 0,
        "terminal_eecu_within_caps": float(ledger.get("cumulative_terminal_eecu_s", 999)) <= 30 and float(ledger.get("maximum_attempt_eecu_s", 999)) <= 10,
        "equivalence_failed": equivalence.get("status") == "FAIL" and qc.get("scientific_equivalence") == "FAIL",
        "failure_fields_exact": failed == EXPECTED_FAILED_FIELDS,
        "null_masks_still_exact": not fields["null_mask_equal"].astype(str).eq("False").any(),
        "proposal_rejected": proposal.get("status") == "REJECTED_BY_PILOT" and proposal.get("projection_disposition") == "NOT_APPLICABLE_PILOT_FAILED_SCIENTIFIC_EQUIVALENCE",
        "failed_projection_not_published": proposal.get("projected_eecu_mean_s") is None and proposal.get("projected_remote_hours_concurrency_1") is None,
        "registry_matches_state": registry.get("tasks") == state.get("tasks"),
        "regression_pass": tests == 288 and failures == 0,
    }
    remote_evidence = None
    if remote:
        ee.Initialize(project="urbancool-ai-huit-2026")
        config = ee.data.getProjectConfig()
        tasks = [item for item in ee.data.getTaskList() if item.get("description") in DESCRIPTIONS]
        counts = {description: len([item for item in tasks if item.get("description") == description]) for description in DESCRIPTIONS}
        active = [item for item in tasks if item.get("state") in {"READY", "RUNNING"}]
        remote_evidence = {
            "registration_state": config.get("registrationState"),
            "matching_operations": [{key: item.get(key) for key in ("id", "description", "state", "batch_eecu_usage_seconds")} for item in tasks],
            "active": active, "description_counts": counts,
        }
        checks.update({
            "remote_noncommercial": config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
            "remote_exactly_one_pilot_operation": len(tasks) == 1 and tasks[0].get("id") == submitted[0].get("task_id"),
            "remote_pilot_completed": len(tasks) == 1 and tasks[0].get("state") == "COMPLETED",
            "remote_no_active_pilot": not active,
            "remote_no_duplicate_descriptions": max(counts.values(), default=0) <= 1,
        })
    status = "PASS_VALIDATED_FAIL_CLOSED" if all(checks.values()) else "FAIL_VALIDATION"
    regression = {"status": "PASS" if failures == 0 else "FAIL", "tests": tests, "failures_or_errors": failures, "warning_count": 1, "junit_xml": str((PILOT / "regression.xml").relative_to(ROOT))}
    write(REGRESSION, regression)
    result = {"status": status, "validated_at_utc": now(), "checks": checks, "failed_fields": sorted(failed), "remote": remote_evidence, "regression": regression}
    write(RESULT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote", action="store_true")
    args = parser.parse_args()
    print(json.dumps(validate(args.remote), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
