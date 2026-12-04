"""Create a compact, explicitly partial historical-full audit package."""
from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
EXPORTS = ROOT / "exports"
ZIP = EXPORTS / "UrbanCool_AI_Phase18_Historical_Full_Partial_Audit.zip"
VERIFY = OUT / "historical_full_partial_package_verification.json"

FILES = [
    "reports/phase18_annual/historical_full_execution_manifest.json",
    "reports/phase18_annual/historical_full_execution_protocol.json",
    "reports/phase18_annual/historical_full_execution_state.json",
    "reports/phase18_annual/historical_full_task_registry.json",
    "reports/phase18_annual/historical_full_resource_usage.json",
    "reports/phase18_annual/historical_full_remote_preflight.json",
    "reports/phase18_annual/historical_full_storage_gate_decision.json",
    "reports/phase18_annual/historical_full_completion_report.md",
    "reports/phase18_annual/independent_historical_full_validation.json",
    "reports/phase18_annual/full_regression_test_report.json",
    "reports/phase18_annual/historical_canary_report.md",
    "reports/phase18_annual/independent_historical_canary_validation.json",
    "scripts/prepare_phase18_historical_full.py",
    "scripts/run_phase18_historical_full.py",
    "scripts/validate_phase18_historical_full.py",
    "scripts/start_phase18_historical_full_runner.ps1",
    "scripts/monitor_phase18_historical_full.ps1",
    "scripts/reconcile_phase18_historical_full.ps1",
    "tests/test_phase18_historical_full.py",
]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    missing = [name for name in FILES if not (ROOT / name).is_file()]
    if missing:
        raise RuntimeError(f"Partial-package inputs missing: {missing}")
    EXPORTS.mkdir(parents=True, exist_ok=True)
    inventory = {name: sha(ROOT / name) for name in FILES}
    inventory_payload = {
        "status": "PARTIAL_NOT_COMPLETE", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "members": inventory, "new_tasks_submitted": 0, "complete_claim_allowed": False,
    }
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in FILES:
            archive.write(ROOT / name, name)
        archive.writestr("AUDIT_INVENTORY.json", json.dumps(inventory_payload, indent=2))
    with zipfile.ZipFile(ZIP) as archive:
        bad = archive.testzip()
        names = archive.namelist()
    result = {
        "status": "PASS_PARTIAL_PACKAGE", "path": str(ZIP), "size_bytes": ZIP.stat().st_size,
        "sha256": sha(ZIP), "member_count": len(names), "crc_failure": bad,
        "complete_claim_allowed": False, "members": names,
    }
    VERIFY.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
