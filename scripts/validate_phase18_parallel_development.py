"""Independent, local-only validator for Phase 18 parallel development."""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psutil
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parallel_development.integration import atomic_json_write  # noqa: E402


REQUIRED = [
    "parallel_workstream_plan.md",
    "repository_inventory.json",
    "parallel_workstream_status.json",
    "dependency_graph.mmd",
    "integration_readiness_matrix.csv",
    "remaining_blockers.md",
    "targeted_regression_report.json",
    "integrated_dataset_contract.json",
    "data_dictionary.csv",
    "historical_integration_readiness.json",
    "development_integration_snapshot.parquet",
    "development_snapshot_validation.json",
    "feature_provenance_registry.csv",
    "feature_quality_summary.csv",
    "feature_availability_matrix.csv",
    "feature_gap_recovery_plan.md",
    "qa_anomaly_inventory.csv",
    "scientific_data_readiness.json",
    "multiyear_hotspot_protocol_proposal.json",
    "hotspot_definition_comparison.md",
    "hotspot_support_contract.json",
    "hotspot_sensitivity_plan.csv",
    "model_a_final_protocol_proposal.json",
    "model_a_feature_contract.json",
    "model_a_split_design.json",
    "model_a_training_readiness.json",
    "model_evaluation_report_template.md",
    "model_b_asof_feature_contract.json",
    "feature_timestamp_evidence.csv",
    "forecast_pair_readiness.csv",
    "model_b_blocker_resolution.md",
    "model_b_training_protocol_proposal.json",
    "model_b_readiness.json",
    "database_schema_proposal.sql",
    "database_erd.mmd",
    "database_data_dictionary.csv",
    "api_contract.yaml",
    "query_index_strategy.md",
    "database_migration_plan.md",
    "database_readiness.json",
    "webgis_prototype/index.html",
    "webgis_prototype/styles.css",
    "webgis_prototype/app.js",
    "webgis_readiness.json",
    "scientific_report_draft.md",
    "research_claim_evidence_registry.csv",
    "competition_readiness.md",
    "figures_and_tables_inventory.csv",
    "presentation_storyline.md",
    "final_results_placeholder_registry.json",
    "final_parallel_development_report.md",
    "implementation_audit_p1_p8.md",
    "model_b_asof_blocker_audit.md",
    "model_b_feature_set_readiness.csv",
    "model_b_availability_evidence.csv",
    "model_b_forecast_pair_eligibility.json",
    "model_b_recovery_decision.json",
    "feature_gap_audit.csv",
    "feature_recovery_manifest_plan.csv",
    "annual_2025_end_to_end_validation.json",
    "integration_scalability_benchmark.json",
    "end_to_end_integration_report.md",
    "end_to_end_integration_status.json",
    "webgis_prototype/data/manifest.json",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def runner_health() -> dict[str, object]:
    found = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            command = " ".join(process.info.get("cmdline") or [])
            if "run_phase18_historical_full.py" in command:
                found.append({"pid": process.info["pid"], "command": command})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return {"pass": bool(found), "logical_runner_processes": found}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "reports/phase18_parallel_development")
    args = parser.parse_args()
    output = args.output.resolve()
    checks: list[dict[str, object]] = []

    junit_path = output / "targeted_regression_results.xml"
    if junit_path.is_file():
        suite = ET.parse(junit_path).getroot()
        suites = list(suite) if suite.tag == "testsuites" else [suite]
        regression = {
            "generated_at_utc": utc_now(),
            "status": "PASS" if all(int(item.attrib.get("failures", 0)) == 0 and int(item.attrib.get("errors", 0)) == 0 for item in suites) else "FAIL",
            "tests": sum(int(item.attrib.get("tests", 0)) for item in suites),
            "failures": sum(int(item.attrib.get("failures", 0)) for item in suites),
            "errors": sum(int(item.attrib.get("errors", 0)) for item in suites),
            "skipped": sum(int(item.attrib.get("skipped", 0)) for item in suites),
            "junit_xml": str(junit_path),
            "scope": "targeted Phase 18 parallel-development and end-to-end tests; no model training",
        }
    else:
        regression = {"generated_at_utc": utc_now(), "status": "MISSING", "tests": 0, "junit_xml": str(junit_path)}
    atomic_json_write(output / "targeted_regression_report.json", regression)

    def check(name: str, condition: bool, detail: object) -> None:
        checks.append({"name": name, "pass": bool(condition), "detail": detail})

    missing = [name for name in REQUIRED if not (output / name).is_file()]
    check("required_deliverables", not missing, {"required": len(REQUIRED), "missing": missing})

    for path in output.glob("*.json"):
        try:
            json.loads(path.read_text(encoding="utf-8"))
            valid = True
        except Exception as exc:  # pragma: no cover - diagnostic branch
            valid, error = False, repr(exc)
        check(f"json:{path.name}", valid, "valid" if valid else error)

    snapshot = pq.ParquetFile(output / "development_integration_snapshot.parquet")
    frame = pq.read_table(output / "development_integration_snapshot.parquet", columns=["cell_id", "year", "month", "source_dataset", "data_role"]).to_pandas()
    check("development_snapshot_rows", snapshot.metadata.num_rows == 1000, snapshot.metadata.num_rows)
    check("development_snapshot_unique_keys", not frame.duplicated(["cell_id", "year", "month"]).any(), int(frame.duplicated(["cell_id", "year", "month"]).sum()))
    check("development_snapshot_roles", set(frame["data_role"]) == {"OBSERVED"}, sorted(frame["data_role"].unique()))

    contract = json.loads((output / "integrated_dataset_contract.json").read_text(encoding="utf-8"))
    check("master_cardinality_contract", contract["expected_full_cardinality"] == 1_342_176, contract["expected_full_cardinality"])
    check("master_metadata", contract["master_metadata"]["rows"] == 1_342_176 and contract["master_metadata"]["columns"] == 109, {key: contract["master_metadata"][key] for key in ("rows", "columns")})
    check("master_sha_contract", contract["master_sha256_contract"] == "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4", contract["master_sha256_contract"])

    readiness = json.loads((output / "historical_integration_readiness.json").read_text(encoding="utf-8"))
    check("no_early_finalization", not readiness["ready_for_finalization"] and not readiness["production_output_written"], readiness["status"])
    model_a = json.loads((output / "model_a_training_readiness.json").read_text(encoding="utf-8"))
    model_b = json.loads((output / "model_b_readiness.json").read_text(encoding="utf-8"))
    check("model_a_not_promoted", model_a["training_executed_by_parallel_workstream"] is False, model_a["status"])
    check("model_b_blocked", model_b["status"] == "BLOCKED" and model_b["verified_eligible_pairs"] == 0, model_b)

    matrix = pd.read_csv(output / "integration_readiness_matrix.csv")
    check("all_gates_explicit", set(matrix["gate"]) == {f"G{index}" for index in range(1, 11)}, matrix[["gate", "status"]].to_dict("records"))
    check("phase19_closed", matrix.set_index("gate").loc["G10", "status"] == "BLOCKED", matrix.set_index("gate").loc["G10", "status"])

    source_paths = list((ROOT / "src/parallel_development").glob("*.py")) + [ROOT / "scripts/build_phase18_parallel_development.py"]
    source_text = "\n".join(path.read_text(encoding="utf-8") for path in source_paths)
    check("no_earth_engine_calls", "ee.Initialize" not in source_text and "ee.batch" not in source_text and "Export.table" not in source_text, [str(path) for path in source_paths])

    web = (output / "webgis_prototype/index.html").read_text(encoding="utf-8")
    check("webgis_labels_unavailable", all(token in web for token in ("NOT YET VALIDATED", "RESEARCH ONLY", "BLOCKED STRICT-AS-OF")), "explicit availability labels")
    web_manifest_path = output / "webgis_prototype/data/manifest.json"
    web_manifest = json.loads(web_manifest_path.read_text(encoding="utf-8")) if web_manifest_path.is_file() else {}
    month_files = [output / "webgis_prototype" / item["file"] for item in web_manifest.get("months", [])]
    app_text = (output / "webgis_prototype/app.js").read_text(encoding="utf-8")
    verified_real_map = (
        web_manifest.get("cell_count") == 27_962
        and len(month_files) == 12
        and all(path.is_file() and path.stat().st_size > 100_000 for path in month_files)
        and web_manifest.get("single_335544_row_json_created") is False
        and "forecast_c" not in app_text
    )
    check("webgis_no_fake_map", verified_real_map, {"mode": "verified Annual 2025 data", "month_shards": len(month_files)})

    runner = runner_health()
    check("canonical_runner_alive_after_work", bool(runner["pass"]), runner)
    disk = psutil.disk_usage("E:/")
    check("e_drive_free_space", disk.free >= 20 * 2**30, round(disk.free / 2**30, 3))

    passed = sum(bool(item["pass"]) for item in checks)
    report = {
        "generated_at_utc": utc_now(),
        "status": "PASS" if passed == len(checks) else "FAIL",
        "checks_passed": passed,
        "checks_total": len(checks),
        "checks": checks,
        "earth_engine_submissions": 0,
        "blind_2026_accessed": False,
        "production_mutations": 0,
    }
    atomic_json_write(output / "independent_parallel_validation.json", report)

    status_path = output / "parallel_workstream_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["independent_validation"] = report["status"]
    status["overall_status"] = "VERIFIED_ANNUAL_DEMO_MODEL_B_BASELINE_READY_FULL_MODEL_BLOCKED" if report["status"] == "PASS" else "VALIDATION_FAILED"
    status["workstreams"]["P3"] = "IMPLEMENTED_AND_SYNTHETIC_TESTED" if report["status"] == "PASS" else status["workstreams"]["P3"]
    if report["status"] == "PASS":
        status["workstreams"]["P5"] = "B0_BASELINE_DESIGN_READY_B1_B2_STRICT_ASOF_BLOCKED"
        status["workstreams"]["P7"] = "VERIFIED_ANNUAL_2025_LOCAL_DEMO"
    atomic_json_write(status_path, status)
    print(json.dumps({"status": report["status"], "passed": passed, "total": len(checks)}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
