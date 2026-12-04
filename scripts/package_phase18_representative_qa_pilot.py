"""Gate and atomically package the Phase 18 representative QA pilot audit."""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT_HINT = Path(__file__).resolve().parents[1]
if str(ROOT_HINT) not in sys.path:
    sys.path.insert(0, str(ROOT_HINT))
from scripts.finalize_phase18_representative_qa_pilot import PACKAGE, ROOT, package_files, sha, write_json


OUT = ROOT / "reports" / "phase18_annual"
INVENTORY = OUT / "representative_qa_pilot_audit_inventory.json"
VERIFICATION = OUT / "representative_qa_pilot_package_verification.json"

MEMBERS = [
    OUT / "representative_qa_pilot_execution_state.json",
    OUT / "representative_qa_pilot_resource_usage.json",
    OUT / "representative_qa_pilot_raw_evidence.csv.gz",
    OUT / "representative_qa_pilot_policy_aggregates.csv",
    OUT / "representative_qa_pilot_retention_metrics.csv",
    OUT / "representative_qa_pilot_group_disparities.csv",
    OUT / "representative_qa_pilot_anomaly_decisions.csv",
    OUT / "representative_qa_pilot_report.md",
    OUT / "direct_usgs_crosscheck_report.json",
    OUT / "historical_48_month_qa_strategy.md",
    OUT / "independent_representative_qa_pilot_validation.json",
    OUT / "full_regression_test_report.json",
    OUT / "representative_qa_pilot_regression_results.xml",
    OUT / "representative_qa_pilot_manifest.json",
    OUT / "representative_qa_pilot_protocol.json",
    OUT / "representative_qa_pilot_resource_estimate.json",
    OUT / "representative_qa_pilot_remote_preflight.json",
    OUT / "qa_candidate_contracts.json",
    OUT / "official_band_specification_audit.json",
    OUT / "support_metric_definition_audit.json",
    OUT / "support_metric_definition_audit.md",
    OUT / "historical_36_month_resource_estimate.json",
    OUT / "source_forensic_resource_usage.json",
    ROOT / "scripts" / "prepare_phase18_final_qa.py",
    ROOT / "scripts" / "run_phase18_representative_qa_pilot.py",
    ROOT / "scripts" / "finalize_phase18_representative_qa_pilot.py",
    ROOT / "scripts" / "direct_usgs_representative_crosscheck.py",
    ROOT / "scripts" / "package_phase18_representative_qa_pilot.py",
    ROOT / "tests" / "test_phase18_final_qa_preparation.py",
    ROOT / "tests" / "test_phase18_representative_qa_pilot.py",
    ROOT / "tests" / "test_phase18_representative_qa_pilot_outputs.py",
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def gate() -> None:
    missing = [str(path) for path in MEMBERS if not path.is_file()]
    if missing:
        raise RuntimeError(f"Missing package members: {missing}")
    state = read_json(OUT / "representative_qa_pilot_execution_state.json")
    usage = read_json(OUT / "representative_qa_pilot_resource_usage.json")
    validation = read_json(OUT / "independent_representative_qa_pilot_validation.json")
    regression = read_json(OUT / "full_regression_test_report.json")
    if not (state["status"] == "QC_COMPLETED" and state["attempts"] == 1):
        raise RuntimeError("Single-attempt execution completion gate failed")
    if not (usage["attempts_submitted"] == 1 and usage["accounted_eecu_s"] <= 25):
        raise RuntimeError("Resource authorization gate failed")
    if validation["status"] != "PASS" or not all(validation["checks"].values()):
        raise RuntimeError("Independent validation gate failed")
    if regression["status"] != "PASS" or regression["counts"]["failed"] or regression["counts"]["errors"]:
        raise RuntimeError("Regression gate failed")


def inventory_payload() -> dict:
    return {
        "status": "REPRESENTATIVE_QA_PILOT_DIAGNOSTIC_AUDIT",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_qa_promoted": False,
        "member_files_excluding_inventory": [
            {
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": sha(path),
            }
            for path in MEMBERS
        ],
    }


def verify(expected_members: list[Path], package_result: dict) -> dict:
    expected_names = [str(path.relative_to(ROOT)).replace("\\", "/") for path in expected_members]
    with zipfile.ZipFile(PACKAGE) as archive:
        names = archive.namelist()
        bad = archive.testzip()
        hashes_match = all(
            hashlib.sha256(archive.read(name)).hexdigest().upper() == sha(path)
            for name, path in zip(names, expected_members)
        ) if names == expected_names else False
    return {
        "status": "PASS" if bad is None and names == expected_names and hashes_match else "FAIL",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "absolute_path": str(PACKAGE.resolve()),
        "bytes": PACKAGE.stat().st_size,
        "sha256": sha(PACKAGE),
        "member_count": len(names),
        "members": names,
        "crc_test": "PASS" if bad is None else f"FAIL:{bad}",
        "member_order_and_set_match": names == expected_names,
        "member_hashes_match_source": hashes_match,
        "package_result": package_result,
    }


def main() -> int:
    gate()
    write_json(INVENTORY, inventory_payload())
    members = MEMBERS + [INVENTORY]
    result = package_files(members)
    verification = verify(members, result)
    write_json(VERIFICATION, verification)
    if verification["status"] != "PASS":
        raise RuntimeError("Final ZIP verification failed")
    print(json.dumps(verification, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
