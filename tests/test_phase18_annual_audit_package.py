from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import package_phase18_annual_audit as audit_package
import complete_phase18_annual_audit as audit_completion


def test_allowlist_never_contains_raw_tasks_master_or_blind_2026() -> None:
    paths = [str(item.source).replace("\\", "/").lower() for item in audit_package.explicit_artifacts()]
    assert not any("/raw_tasks/" in path for path in paths)
    assert not any("grid_month_features.parquet" in path for path in paths)
    assert not any("blind_2026" in path for path in paths)
    assert not any("/.env" in path for path in paths)


def test_safe_source_rejects_master_and_secret_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "project"
    root.mkdir()
    master = root / "grid_month_features.parquet"
    master.write_bytes(b"master")
    secret = root / ".env"
    secret.write_text("TOKEN=do-not-package", encoding="utf-8")
    monkeypatch.setattr(audit_package, "ROOT", root)
    monkeypatch.setattr(audit_package, "MASTER", master)
    with pytest.raises(RuntimeError, match="master"):
        audit_package.assert_safe_source(master)
    with pytest.raises(RuntimeError, match="secret-bearing"):
        audit_package.assert_safe_source(secret)


def test_csv_gzip_companion_preserves_keys_nulls_and_precision(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    destination = tmp_path / "source.csv.gz"
    frame = pd.DataFrame({
        "cell_id": ["1_2", "3_4"], "year": [2025, 2025], "month": [1, 2],
        "value": [1.2345678901234567, np.nan], "flag": pd.Series([True, pd.NA], dtype="boolean"),
    })
    frame.to_parquet(source, index=False)
    audit_package.write_csv_gzip(source, destination)
    restored = pd.read_csv(destination, compression="gzip")
    assert restored[["cell_id", "year", "month"]].to_dict("records") == frame[["cell_id", "year", "month"]].to_dict("records")
    assert restored.loc[0, "value"] == pytest.approx(frame.loc[0, "value"], abs=1e-15)
    assert pd.isna(restored.loc[1, "value"])
    assert pd.isna(restored.loc[1, "flag"])


def test_complete_gate_refuses_unvalidated_state(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {
        "complete": False, "validation_status": "MISSING", "logical_tasks": 520,
        "qc_completed": 123, "master_sha256": audit_package.EXPECTED_MASTER,
    }
    monkeypatch.setattr(audit_package, "readiness", lambda: state)
    with pytest.raises(RuntimeError, match="COMPLETE package gate refused"):
        audit_package.package(allow_partial=False)


def test_zip_verification_checks_crc_and_member_hashes(tmp_path: Path) -> None:
    staging = tmp_path / audit_package.STAGING_NAME
    staging.mkdir()
    (staging / "README_AUDIT.md").write_text("audit", encoding="utf-8")
    target = tmp_path / "audit.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(staging / "README_AUDIT.md", f"{audit_package.STAGING_NAME}/README_AUDIT.md")
    result = audit_package.verify_zip(target, staging)
    assert result["crc_and_hash_verification"] == "PASS"
    assert result["actual_extraction_verification"] == "PASS"
    assert result["file_count"] == 1


def test_checksum_manifest_covers_all_staged_files_except_itself(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    nested = tmp_path / "nested" / "b.txt"
    nested.parent.mkdir()
    nested.write_text("beta", encoding="utf-8")
    lines = [
        f"{audit_package.sha256(tmp_path / 'a.txt')}  a.txt",
        f"{audit_package.sha256(nested)}  nested/b.txt",
    ]
    (tmp_path / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = audit_package.verify_checksum_manifest(tmp_path)
    assert result == {"status": "PASS", "declared_file_count": 2, "self_excluded": True}


def test_security_scan_rejects_private_key_marker(tmp_path: Path) -> None:
    marker = ("-" * 5) + "BEGIN " + "PRIVATE KEY" + ("-" * 5)
    (tmp_path / "report.txt").write_text(marker + "\nsynthetic-not-a-real-key", encoding="utf-8")
    failures = audit_package.security_scan(tmp_path)
    assert failures and "private key marker" in failures[0]


def test_security_scanner_source_and_synthetic_fixture_do_not_self_match(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    for source in (
        ROOT / "scripts" / "package_phase18_annual_audit.py",
        ROOT / "tests" / "test_phase18_annual_audit_package.py",
    ):
        (source_dir / source.name).write_bytes(source.read_bytes())
    assert audit_package.security_scan(source_dir) == []


def test_security_scan_checks_nested_zip_members(tmp_path: Path) -> None:
    marker = ("-" * 5) + "BEGIN " + "RSA PRIVATE KEY" + ("-" * 5)
    nested = tmp_path / "nested.zip"
    with zipfile.ZipFile(nested, "w") as archive:
        archive.writestr("nested/report.txt", marker + "\nsynthetic-not-a-real-key")
    failures = audit_package.security_scan(tmp_path)
    assert any("nested.zip!/nested/report.txt" in failure for failure in failures)


def test_package_manifest_status_only_is_json_serializable() -> None:
    payload = audit_package.readiness()
    json.dumps(payload)
    assert payload["master_sha256"] == audit_package.EXPECTED_MASTER


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("ANNUAL_RUNNING", False), ("ANNUAL_COMPLETED", True),
        ("PAUSED_RUNTIME_LIMIT", True), ("PAUSED_ANNUAL_RESOURCE_GATE", True),
        ("BLOCKED_CANARIES_INCOMPLETE", True), ("FAIL_STOP", True),
    ],
)
def test_completion_watcher_terminal_state_contract(status: str, expected: bool) -> None:
    assert audit_completion.terminal({"status": status}) is expected
