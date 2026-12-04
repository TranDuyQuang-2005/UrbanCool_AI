"""Verify the clean GitHub submission without private datasets or runtime state."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {
    ".parquet", ".feather", ".tif", ".tiff", ".gpkg", ".pbf",
    ".joblib", ".cbm", ".sqlite3", ".zip", ".gz",
}
FORBIDDEN_PARTS = {
    ".runtime", ".vercel", ".pytest_cache", "__pycache__", "private", "backups",
    "raw", "master", "blind_2026", "final_test",
}
SECRET_PATTERNS = {
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "github_token": re.compile(r"(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}"),
    "google_api_key": re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "oauth_token": re.compile(r"ya29\.[0-9A-Za-z_-]{20,}"),
}
TEXT_SUFFIXES = {
    ".py", ".ps1", ".js", ".html", ".css", ".json", ".md", ".txt",
    ".toml", ".yaml", ".yml", ".sql", ".csv", ".mmd",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    errors: list[str] = []
    required = [
        "README.md", "NOTICE.md", "SECURITY.md", "pyproject.toml",
        "data/DATA_MANIFEST.json", "data/sample_cell_month.csv",
        "architecture/api_contract.yaml", "architecture/database_schema_proposal.sql",
        "webgis/index.html", "webgis/app.js", "webgis/data/manifest.json",
    ]
    for relative in required:
        if not (ROOT / relative).is_file():
            errors.append(f"missing:{relative}")

    files = [
        path for path in ROOT.rglob("*")
        if path.is_file() and ".git" not in path.parts and ".pytest_cache" not in path.parts
    ]
    for path in files:
        relative = path.relative_to(ROOT)
        lowered_parts = {part.lower() for part in relative.parts}
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden_suffix:{relative.as_posix()}")
        if lowered_parts & FORBIDDEN_PARTS:
            errors.append(f"forbidden_path:{relative.as_posix()}")
        if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
            errors.append(f"environment_file:{relative.as_posix()}")
        if path.suffix.lower() in TEXT_SUFFIXES and path.stat().st_size <= 5 * 1024 * 1024:
            text = path.read_text(encoding="utf-8", errors="replace")
            if relative.as_posix() != "scripts/verify_public_snapshot.py" and re.search(
                r"C:\\Users\\[^\\]+|file:///", text, flags=re.IGNORECASE
            ):
                errors.append(f"personal_path:{relative.as_posix()}")
            for name, pattern in SECRET_PATTERNS.items():
                if pattern.search(text):
                    errors.append(f"secret_pattern:{name}:{relative.as_posix()}")

    with (ROOT / "data/sample_cell_month.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 3 or any(row.get("is_synthetic") != "true" for row in rows):
        errors.append("synthetic_sample_contract")

    webgis_files = [path for path in (ROOT / "webgis").rglob("*") if path.is_file()]
    if len(webgis_files) != 25:
        errors.append(f"webgis_file_count:{len(webgis_files)}")
    provenance_text = (ROOT / "webgis/data/provenance.js").read_text(encoding="utf-8")
    provenance = json.loads(provenance_text.split("=", 1)[1].rstrip(";\r\n"))
    audit = provenance["annual_audit"]
    expected_audit = {"cells": 27962, "rows": 335544, "accepted": 221829}
    for key, expected_value in expected_audit.items():
        if audit.get(key) != expected_value:
            errors.append(f"webgis_metric:{key}:{audit.get(key)}")
    annual_text = (ROOT / "webgis/data/annual_hotspots.js").read_text(encoding="utf-8")
    annual = json.loads(annual_text.split("=", 1)[1].rstrip(";\r\n"))
    persistent = sum(record[4] is True for record in annual["records"])
    insufficient = sum(record[1] == "NOT_ESTIMABLE" for record in annual["records"])
    if persistent != 1138:
        errors.append(f"webgis_metric:persistent:{persistent}")
    if insufficient != 10826:
        errors.append(f"webgis_metric:insufficient:{insufficient}")

    manifest_path = ROOT / "SUBMISSION_MANIFEST.json"
    checked_manifest_files = 0
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = manifest.get("files", [])
        checked_manifest_files = len(entries)
        expected = {entry["path"] for entry in entries}
        actual = {
            path.relative_to(ROOT).as_posix()
            for path in files
            if path != manifest_path
        }
        if expected != actual:
            errors.append("submission_manifest_file_set")
        for entry in entries:
            path = ROOT / entry["path"]
            if not path.is_file():
                continue
            if path.stat().st_size != entry["size_bytes"] or sha256(path) != entry["sha256"]:
                errors.append(f"submission_manifest_hash:{entry['path']}")

    result = {
        "status": "PASS" if not errors else "FAIL",
        "files_scanned": len(files),
        "manifest_files_checked": checked_manifest_files,
        "webgis_files": len(webgis_files),
        "synthetic_rows": len(rows),
        "errors": errors,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

