"""Create a deterministic full or accurately labelled partial audit ZIP."""
from __future__ import annotations

import hashlib
import json
import os
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
EXPORTS = ROOT / "exports"
ZIP = EXPORTS / "UrbanCool_AI_Phase18_Historical_Canary_Audit.zip"
INVENTORY = OUT / "historical_canary_audit_inventory.json"
REQUIRED_RESULTS = [
    "historical_canary_observed_lst.parquet", "historical_canary_observed_lst.csv.gz",
    "historical_canary_qa_diagnostics.csv", "historical_canary_coverage.csv",
]
MEMBERS = [
    OUT / name for name in [
        "historical_canary_manifest.json", "historical_canary_protocol.json",
        "historical_canary_execution_state.json", "historical_canary_task_registry.json",
        "historical_canary_resource_usage.json", "historical_canary_remote_preflight.json",
        *REQUIRED_RESULTS, "historical_canary_report.md", "corrected_48_month_resource_estimate.json",
        "historical_remaining_scaleup_plan.md", "feature_completion_roadmap.md",
        "independent_historical_canary_validation.json", "full_regression_test_report.json",
    ]
] + [
    ROOT / "scripts" / "prepare_phase18_historical_canary.py",
    ROOT / "scripts" / "run_phase18_historical_canary.py",
    ROOT / "scripts" / "finalize_phase18_historical_canary.py",
    ROOT / "scripts" / "validate_phase18_historical_canary.py",
    ROOT / "scripts" / "package_phase18_historical_canary.py",
    ROOT / "tests" / "test_phase18_historical_canary.py",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_json(path: Path, payload) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    validation = json.loads((OUT / "independent_historical_canary_validation.json").read_text(encoding="utf-8"))
    missing_results = [name for name in REQUIRED_RESULTS if not (OUT / name).exists()]
    complete = validation.get("status") == "PASS" and not missing_results
    existing = [path for path in MEMBERS if path.exists()]
    inventory = {
        "status": "COMPLETE" if complete else "PARTIAL_BLOCKED_NO_REMOTE_OUTPUT",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "missing_required_result_files": missing_results,
        "member_count_excluding_inventory": len(existing),
        "members": {str(path.relative_to(ROOT)): {"size_bytes": path.stat().st_size, "sha256": sha256(path)} for path in existing},
    }
    write_json(INVENTORY, inventory)
    existing.append(INVENTORY)
    EXPORTS.mkdir(parents=True, exist_ok=True)
    temporary = ZIP.with_suffix(".zip.part")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(existing, key=lambda item: str(item.relative_to(ROOT))):
            archive.write(path, str(path.relative_to(ROOT)).replace("\\", "/"))
    os.replace(temporary, ZIP)
    with zipfile.ZipFile(ZIP) as archive:
        bad = archive.testzip()
        names = archive.namelist()
    result = {"status": inventory["status"], "zip": str(ZIP), "size_bytes": ZIP.stat().st_size, "sha256": sha256(ZIP), "member_count": len(names), "crc_bad_member": bad}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
