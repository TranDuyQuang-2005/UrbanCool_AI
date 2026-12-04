"""Build and verify the Phase 18 annual scientific audit package.

The builder is deliberately allowlist-only.  It refuses a COMPLETE package
until the independent annual validator passes, never copies the full master or
raw GEE task outputs, and records requested-but-unavailable artifacts instead
of inventing them.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
EXPORTS = ROOT / "exports"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
STAGING_NAME = "UrbanCool_AI_Phase18_Annual_Audit"
MAX_PREFERRED_ZIP_BYTES = 100 * 1024 * 1024


@dataclass(frozen=True)
class Artifact:
    source: Path
    category: str
    purpose: str
    package_path: str | None = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def package_path_for(artifact: Artifact) -> str:
    if artifact.package_path:
        return artifact.package_path.replace("\\", "/")
    return str(artifact.source.relative_to(ROOT)).replace("\\", "/")


def readiness() -> dict:
    result = {
        "checked_at_utc": now(),
        "master_exists": MASTER.exists(),
        "master_sha256": sha256(MASTER) if MASTER.exists() else None,
        "registry_exists": (OUT / "full_city_2025_task_registry.json").exists(),
        "logical_tasks": None,
        "qc_completed": None,
        "validation_status": "MISSING",
        "completion_report_exists": (OUT / "phase18_annual_completion_report.md").exists(),
    }
    registry_path = OUT / "full_city_2025_task_registry.json"
    if registry_path.exists():
        tasks = load_json(registry_path).get("tasks", [])
        result["logical_tasks"] = len(tasks)
        result["qc_completed"] = sum(task.get("status") == "QC_COMPLETED" for task in tasks)
    validation_path = OUT / "independent_annual_validation.json"
    if validation_path.exists():
        result["validation_status"] = load_json(validation_path).get("status", "UNKNOWN")
    result["complete"] = bool(
        result["master_sha256"] == EXPECTED_MASTER
        and result["logical_tasks"] == 520
        and result["qc_completed"] == 520
        and result["validation_status"] == "PASS"
        and result["completion_report_exists"]
    )
    return result


def explicit_artifacts() -> list[Artifact]:
    report_purposes = {
        "full_city_2025_execution_manifest.json": "Frozen 520-task annual execution manifest",
        "full_city_2025_task_registry.json": "Actual task IDs, attempts, retries, hashes and QC state",
        "full_city_2025_resource_usage.json": "Final EECU, task and download resource accounting",
        "full_city_2025_execution_state.json": "Checkpoint/resume execution state",
        "full_city_2025_remote_preflight.json": "Earth Engine remote preflight evidence",
        "annual_resource_policy.json": "Frozen resource and concurrency gates",
        "annual_canary_resource_audit.json": "Sequential canary results and measured resource evidence",
        "exact_reuse_audit.json": "Exact reuse eligibility and lineage audit",
        "hotspot_support_protocol.json": "Predeclared observed hotspot support protocol",
        "full_city_2025_observed_lst.parquet": "Complete 2025 cell-month observed-LST table with real missingness",
        "full_city_2025_monthly_hotspot.parquet": "Observed-only monthly relative-hotspot evidence",
        "full_city_2025_persistent_hotspot.parquet": "One-year persistent-hotspot support table",
        "full_city_2025_coverage.csv": "Coverage by month, region, block, boundary, surface and support",
        "full_city_2025_missingness_audit.csv": "Cell-month missingness and nearest-observation distance evidence",
        "full_city_2025_missingness_components.csv": "Connected missingness components by month",
        "full_city_2025_transition_matrix.csv": "Original-to-recovered/rejected target transition counts",
        "full_city_2025_block_support.csv": "Spatial-block coverage and zero-support audit",
        "unverified_region_assignment_audit.json": "Boundary/region assignment evidence without grid mutation",
        "hotspot_support_audit.json": "Thresholds, support, insufficient-support and persistence audit",
        "full_city_2025_audit.json": "Annual cardinality, quality and scientific status audit",
        "spatial_temporal_masking_targets.parquet": "Frozen synthetic masking keys and evaluation roles",
        "spatial_temporal_masking_manifest.json": "Mask seed, hashes and leakage exclusions",
        "model_a_feature_contracts.json": "A1/A2/A3 feature whitelist and forbidden predictors",
        "model_a_feature_provenance_audit.csv": "Feature availability and source-vintage evidence",
        "hybrid_model_a_experimental_protocol.json": "Frozen A1/A2/A3/A4 research protocol",
        "model_a_research_metrics.csv": "Prediction metrics by branch, role, scenario and support",
        "model_a_spatial_block_metrics.csv": "Spatial-block model metrics",
        "model_a_research_predictions.parquet": "Prediction-level evidence for metric reproduction",
        "gap_size_sensitivity.csv": "Distance/support sensitivity metrics",
        "accuracy_coverage_tradeoff.csv": "Adaptive uncertainty-gate coverage tradeoff",
        "model_a_adaptive_candidates.parquet": "Frozen ungated masked-evaluation candidate universe",
        "a1_idw_residual_degeneracy.json": "Direct IDW versus A1 plus residual-IDW equivalence audit",
        "uncertainty_calibration.json": "Validation-residual empirical uncertainty calibration",
        "model_a_adaptive_policy.json": "Validation-selected adaptive method and abstention policy",
        "model_a_research_summary.json": "Annual Model A research decision summary",
        "historical_36_month_manifest.json": "Unsubmitted 2022-2024 roadmap manifest",
        "historical_36_month_resource_estimate.json": "Measured annual-to-historical resource scenarios",
        "historical_existing_qa5_reuse_audit.json": "Historical candidate-reuse provenance blocker audit",
        "model_b_availability_readiness.json": "Model B strict-as-of readiness and blockers",
        "phase18_annual_output_inventory.json": "Finalizer-created source artifact hashes",
        "phase18_annual_completion_report.md": "Phase 18 annual completion report",
        "updated_project_readiness.md": "Post-annual scientific and operational readiness",
        "independent_annual_validation.json": "Independent annual validation result",
        "scientific_correctness_audit.md": "Local LST, support, feature and model-correctness forensic audit",
        "lst_physical_plausibility_audit.csv": "All accepted qa_5 physical-plausibility and adjacency evidence",
        "spatial_support_sensitivity.csv": "Support-threshold coverage, distribution, hotspot and rank sensitivity",
        "feature_quality_audit.csv": "A1 feature coverage, distribution, provenance, shift and missingness audit",
        "cross_scenario_leakage_audit.json": "Pre-correction overlap evidence and corrected disjoint split verification",
        "masking_support_contract.json": "Frozen corrected score-target versus support-exclusion contract",
        "masking_support_validation.csv": "Pre-correction, contract-simulation and post-rerun support distances",
        "lst_remote_forensic_proposal.json": "Unsubmitted five-cell native-pixel forensic proposal",
        "scientific_correctness_regression_results.xml": "Machine-readable regression results for scientific recovery",
        "remote_runtime_reconciliation.json": "Read-only local/remote Earth Engine task-state reconciliation",
        "abnormal_termination_recovery_audit.json": "Shutdown evidence, immutable backups, reconciliation and safe-resume audit",
        "second_execution_interruption_recovery_audit.json": "Second interruption traceback-loss, remote reconciliation and reliability-fix audit",
        "third_execution_asset_collision_recovery_audit.json": "Third interruption asset-collision root cause, content validation, reconciliation and safe-resume audit",
        "execution_mutex_recovery_20261127.md": "Execution mutex ownership, Windows state-write recovery and regression evidence",
        "final_validation_recovery_audit.json": "Final validator, security scanner, warning and scientific-artifact recovery audit",
        "final_validation_recovery_report.md": "Human-readable final validation and scientific recovery report",
        "full_city_2025_asset_collision_audit.json": "Read-only Earth Engine asset/task collision forensic audit",
        "full_city_2025_asset_reconciliation.csv": "Per-logical-task asset, task-history and local-artifact reconciliation",
    }
    data_names = {
        "full_city_2025_observed_lst.parquet",
        "full_city_2025_monthly_hotspot.parquet",
        "full_city_2025_persistent_hotspot.parquet",
        "spatial_temporal_masking_targets.parquet",
    }
    model_names = {
        "model_a_feature_contracts.json", "model_a_feature_provenance_audit.csv",
        "hybrid_model_a_experimental_protocol.json", "model_a_research_metrics.csv",
        "model_a_spatial_block_metrics.csv", "model_a_research_predictions.parquet",
        "gap_size_sensitivity.csv", "accuracy_coverage_tradeoff.csv",
        "uncertainty_calibration.json", "model_a_adaptive_policy.json",
        "model_a_research_summary.json", "spatial_temporal_masking_manifest.json",
        "model_a_adaptive_candidates.parquet", "a1_idw_residual_degeneracy.json",
        "cross_scenario_leakage_audit.json", "masking_support_contract.json",
        "masking_support_validation.csv",
    }
    artifacts = []
    for name, purpose in report_purposes.items():
        category = "data" if name in data_names else ("modelA" if name in model_names else "reports")
        artifacts.append(Artifact(OUT / name, category, purpose))

    source_files = [
        "scripts/prepare_phase18_annual.py",
        "scripts/run_phase18_annual.py",
        "scripts/analyze_phase18_annual.py",
        "scripts/prepare_phase18_annual_model_a.py",
        "scripts/run_phase18_annual_model_a.py",
        "scripts/audit_phase18_annual_scientific_correctness.py",
        "scripts/prepare_phase18_historical_roadmap.py",
        "scripts/finalize_phase18_annual.py",
        "scripts/validate_phase18_annual.py",
        "scripts/package_phase18_annual_audit.py",
        "scripts/complete_phase18_annual_audit.py",
        "scripts/inspect_phase18_annual_remote.py",
        "scripts/audit_phase18_annual_asset_collisions.py",
        "scripts/recover_phase18_annual_validated_asset_collision.py",
        "scripts/audit_phase18_annual_final_recovery.py",
        "scripts/start_phase18_annual_runner.ps1",
        "scripts/start_phase18_annual_watcher.ps1",
        "scripts/monitor_phase18_annual.ps1",
        "scripts/run_phase18_continuation.py",
        "scripts/run_phase18_controlled.py",
        "tests/test_phase18_annual_guards.py",
        "tests/test_phase18_annual_audit_package.py",
        "tests/test_phase18_annual_recovery.py",
        "tests/test_phase18_annual_scientific_correctness.py",
        "requirements.txt",
        "pyproject.toml",
    ]
    artifacts.extend(
        Artifact(ROOT / relative, "source", "Executed Phase 18 annual source, imported module, test or dependency specification")
        for relative in source_files
    )

    # Existing Model B evidence is copied for audit only; no retraining occurs.
    prior_model_b = [
        "reports/phase18_scaleup/model_b_retrospective_contract.json",
        "reports/phase18_scaleup/model_b_research_decision.json",
        "reports/phase18_scaleup/model_b_retrospective_summary.json",
        "reports/phase18_scaleup/model_b_retrospective_metrics.csv",
        "reports/phase18_scaleup/prospective_availability_registry_contract.json",
        "reports/phase18_continuation/model_b_feature_availability_registry.csv",
        "reports/phase18_continuation/model_b_strict_asof_remediation.json",
    ]
    artifacts.extend(Artifact(ROOT / relative, "reports", "Existing retrospective Model B/readiness evidence; not retrained") for relative in prior_model_b)
    artifacts.extend([
        Artifact(OUT / "phase18_annual_postprocess_status.json", "reports", "Terminal post-processing/package orchestration status"),
        Artifact(EXPORTS / "phase18_annual_audit_orchestrator.log", "reports", "Local post-processing command log", "reports/phase18_annual/phase18_annual_audit_orchestrator.log"),
        Artifact(
            ROOT / "reports" / "phase18_annual" / "recovery_evidence" / "scientific_correctness_20261128T124635Z" / "pre_correction_hashes.json",
            "reports", "Pre-correction scientific artifact and original audit ZIP hashes",
            "reports/phase18_annual/recovery_evidence/scientific_correctness_20261128T124635Z/pre_correction_hashes.json",
        ),
    ])
    return artifacts


def dynamic_artifacts() -> list[Artifact]:
    result: list[Artifact] = []
    for directory, category, purpose in (
        (OUT / "figures", "maps", "Annual observed-LST, coverage or hotspot map"),
        (OUT / "model_a_figures", "modelA", "Actual Model A diagnostic figure"),
        (OUT / "model_a_research", "modelA", "Research-only checkpoint/preprocessing artifact"),
    ):
        if directory.exists():
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    result.append(Artifact(path, category, purpose))
    return result


def assert_safe_source(path: Path) -> None:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"Artifact outside project root: {path}") from exc
    lowered_parts = {part.lower() for part in relative.parts}
    forbidden_parts = {".git", ".venv", "__pycache__", ".codex", "blind_2026", "phase19"}
    if lowered_parts & forbidden_parts:
        raise RuntimeError(f"Forbidden package path: {relative}")
    lowered_name = path.name.lower()
    if lowered_name.startswith(".env") or any(token in lowered_name for token in ("credential", "oauth", "private_key", "service_account")):
        raise RuntimeError(f"Potential secret-bearing path rejected: {relative}")
    if resolved == MASTER.resolve():
        raise RuntimeError("Full master dataset is forbidden from the package")


def tabular_shape(path: Path) -> tuple[int | None, int | None, list[dict]]:
    try:
        if path.suffix.lower() == ".parquet":
            frame = pd.read_parquet(path)
        elif path.suffix.lower() == ".csv":
            frame = pd.read_csv(path, low_memory=False)
        elif path.name.lower().endswith(".csv.gz"):
            frame = pd.read_csv(path, compression="gzip", low_memory=False)
        else:
            return None, None, []
    except Exception:
        return None, None, []
    columns = [
        {"name": str(column), "dtype": str(frame[column].dtype), "null_count": int(frame[column].isna().sum())}
        for column in frame.columns
    ]
    return len(frame), len(frame.columns), columns


def write_csv_gzip(source: Path, destination: Path) -> None:
    frame = pd.read_parquet(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                frame.to_csv(text, index=False, na_rep="", float_format="%.17g", lineterminator="\n")


def build_modeling_subset(destination: Path) -> dict:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed before modeling subset materialization")
    contracts_path = OUT / "model_a_feature_contracts.json"
    annual_path = OUT / "full_city_2025_observed_lst.parquet"
    contracts = load_json(contracts_path)
    features = contracts["feature_sets"]["A1_COMPACT"]
    columns = list(dict.fromkeys(["cell_id", "year", "month", "former_region", "spatial_block_id", "grid_col", "grid_row"] + features))
    master = pd.read_parquet(MASTER, columns=columns)
    master = master[master.year.eq(2025)].copy()
    master["cell_id"] = master.cell_id.astype(str)
    annual = pd.read_parquet(annual_path, columns=["cell_id", "year", "month", "accepted_observed_lst_c", "accepted_qa5"])
    annual["cell_id"] = annual.cell_id.astype(str)
    subset = annual.merge(master, on=["cell_id", "year", "month"], how="left", validate="one_to_one")
    if len(subset) != 335544 or subset.duplicated(["cell_id", "year", "month"]).any():
        raise RuntimeError("Exact Model A audit subset cardinality/key contract failed")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subset.to_parquet(destination, index=False)
    return {
        "rows": len(subset), "columns": len(subset.columns),
        "logical_key": ["cell_id", "year", "month"],
        "master_sha256": EXPECTED_MASTER,
        "annual_input_sha256": sha256(annual_path),
        "feature_contract_sha256": sha256(contracts_path),
        "feature_columns": features,
        "interpretation": "Exact 2025 projection and one-to-one join consumed by run_phase18_annual_model_a.py; derived for audit without copying the full master.",
    }


def runtime_environment() -> dict:
    packages = {}
    for name in ("earthengine-api", "pandas", "numpy", "scipy", "scikit-learn", "catboost", "pyarrow", "geopandas", "matplotlib", "joblib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "NOT_INSTALLED"
    return {
        "generated_at_utc": now(), "python": sys.version, "executable_name": Path(sys.executable).name,
        "platform": platform.platform(), "packages": packages,
        "credentials_included": False,
    }


def copy_artifacts(staging: Path, artifacts: Iterable[Artifact]) -> tuple[list[dict], list[dict]]:
    included, missing = [], []
    seen = set()
    for artifact in artifacts:
        package_path = package_path_for(artifact)
        if package_path in seen:
            continue
        seen.add(package_path)
        if not artifact.source.exists():
            missing.append({
                "requested_artifact": package_path, "status": "MISSING_NOT_EMITTED",
                "reason": "The approved workflow did not emit this artifact at package time.",
                "purpose": artifact.purpose,
            })
            continue
        assert_safe_source(artifact.source)
        target = staging / package_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(artifact.source, target)
        rows, columns, schema = tabular_shape(target)
        included.append({
            "relative_file_path": package_path, "source_path": str(artifact.source.relative_to(ROOT)).replace("\\", "/"),
            "category": artifact.category, "file_size_bytes": target.stat().st_size,
            "sha256": sha256(target), "row_count": rows, "column_count": columns,
            "purpose": artifact.purpose, "execution_status": "ACTUAL_EXISTING_ARTIFACT",
            "source_provenance": "Copied byte-for-byte from project allowlist", "schema": schema,
        })
    return included, missing


def add_generated(staging: Path, included: list[dict], relative: str, category: str, purpose: str, provenance: str) -> None:
    path = staging / relative
    rows, columns, schema = tabular_shape(path)
    included.append({
        "relative_file_path": relative, "source_path": None, "category": category,
        "file_size_bytes": path.stat().st_size, "sha256": sha256(path),
        "row_count": rows, "column_count": columns, "purpose": purpose,
        "execution_status": "GENERATED_AUDIT_COMPANION", "source_provenance": provenance,
        "schema": schema,
    })


def write_inventory(path: Path, included: list[dict], missing: list[dict]) -> None:
    fields = [
        "relative_file_path", "source_path", "category", "file_size_bytes", "sha256",
        "row_count", "column_count", "purpose", "execution_status", "source_provenance", "missing_reason",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in sorted(included, key=lambda value: value["relative_file_path"]):
            writer.writerow({key: item.get(key) for key in fields})
        for item in missing:
            writer.writerow({
                "relative_file_path": item["requested_artifact"], "purpose": item["purpose"],
                "execution_status": item["status"], "missing_reason": item["reason"],
            })


def private_key_markers() -> tuple[str, ...]:
    # Assemble markers at runtime so the scanner source and its synthetic tests
    # do not trigger their own exact-marker rule when those files are packaged.
    boundary = "-" * 5
    return tuple(
        f"{boundary}BEGIN {label}{boundary}"
        for label in ("PRIVATE KEY", "RSA PRIVATE KEY", "EC PRIVATE KEY", "OPENSSH PRIVATE KEY")
    )


def contains_private_key_marker(text: str) -> bool:
    return any(marker in text for marker in private_key_markers())


def security_scan(staging: Path) -> list[str]:
    failures = []
    binary_suffixes = {".parquet", ".png", ".joblib", ".cbm", ".gz"}
    forbidden_parts = {".git", ".venv", "__pycache__", "blind_2026", "phase19"}

    def inspect_text(label: str, data: bytes) -> None:
        if contains_private_key_marker(data.decode("utf-8", errors="ignore")):
            failures.append(f"private key marker: {label}")

    def inspect_zip(label: str, data: bytes, depth: int = 0) -> None:
        if depth > 3:
            failures.append(f"nested archive depth exceeded: {label}")
            return
        try:
            with zipfile.ZipFile(io.BytesIO(data), "r") as archive:
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    member_label = f"{label}!/{member.filename}"
                    parts = set(Path(member.filename).parts)
                    if {part.lower() for part in parts} & forbidden_parts:
                        failures.append(f"forbidden path: {member_label.lower()}")
                    member_data = archive.read(member)
                    if member.filename.lower().endswith(".zip"):
                        inspect_zip(member_label, member_data, depth + 1)
                    elif Path(member.filename).suffix.lower() not in binary_suffixes:
                        inspect_text(member_label.lower(), member_data)
        except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
            failures.append(f"unreadable nested archive: {label}: {type(exc).__name__}")

    for path in staging.rglob("*"):
        if not path.is_file():
            continue
        relative = str(path.relative_to(staging)).replace("\\", "/").lower()
        if set(relative.split("/")) & forbidden_parts:
            failures.append(f"forbidden path: {relative}")
        if path.suffix.lower() == ".zip":
            inspect_zip(relative, path.read_bytes())
        elif path.suffix.lower() not in binary_suffixes:
            inspect_text(relative, path.read_bytes())
    return failures


def zip_paths(staging: Path, destination: Path, categories: set[str] | None, included: list[dict]) -> int:
    metadata = {"README_AUDIT.md", "artifact_inventory.csv", "package_manifest.json", "SHA256SUMS.txt"}
    category_by_path = {item["relative_file_path"]: item["category"] for item in included}
    selected = []
    for path in staging.rglob("*"):
        if not path.is_file():
            continue
        relative = str(path.relative_to(staging)).replace("\\", "/")
        if categories is None or relative in metadata or category_by_path.get(relative) in categories:
            selected.append((path, f"{STAGING_NAME}/{relative}"))
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for path, archive_name in sorted(selected, key=lambda item: item[1]):
            archive.write(path, archive_name)
    return len(selected)


def verify_checksum_manifest(staging: Path) -> dict:
    checksum_path = staging / "SHA256SUMS.txt"
    declared = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        declared[relative] = digest
    actual_paths = {
        str(path.relative_to(staging)).replace("\\", "/"): path
        for path in staging.rglob("*") if path.is_file() and path.name != "SHA256SUMS.txt"
    }
    if set(declared) != set(actual_paths):
        raise RuntimeError("SHA256SUMS file set does not match staged package files")
    failures = [relative for relative, path in actual_paths.items() if sha256(path) != declared[relative]]
    if failures:
        raise RuntimeError(f"SHA256SUMS mismatch: {failures}")
    return {"status": "PASS", "declared_file_count": len(declared), "self_excluded": True}


def verify_zip(path: Path, staging: Path) -> dict:
    with zipfile.ZipFile(path, "r") as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP CRC failure in {path.name}: {bad}")
        members = [item for item in archive.infolist() if not item.is_dir()]
        for member in members:
            relative = Path(member.filename).relative_to(STAGING_NAME)
            expected = staging / relative
            if not expected.exists():
                raise RuntimeError(f"Unexpected ZIP member: {member.filename}")
            digest = hashlib.sha256(archive.read(member.filename)).hexdigest().upper()
            if digest != sha256(expected):
                raise RuntimeError(f"ZIP member hash mismatch: {member.filename}")
        with tempfile.TemporaryDirectory(prefix="phase18_zip_verify_", dir=str(path.parent)) as temporary:
            archive.extractall(temporary)
            extracted_root = Path(temporary) / STAGING_NAME
            for member in members:
                relative = Path(member.filename).relative_to(STAGING_NAME)
                if sha256(extracted_root / relative) != sha256(staging / relative):
                    raise RuntimeError(f"Extracted ZIP member hash mismatch: {member.filename}")
    return {
        "absolute_path": str(path.resolve()), "size_bytes": path.stat().st_size,
        "sha256": sha256(path), "file_count": len(members), "crc_and_hash_verification": "PASS",
        "actual_extraction_verification": "PASS",
        "preferred_under_100_mib": path.stat().st_size <= MAX_PREFERRED_ZIP_BYTES,
    }


def package(allow_partial: bool = False) -> dict:
    state = readiness()
    if not state["complete"] and not allow_partial:
        raise RuntimeError(f"COMPLETE package gate refused: {json.dumps(state, ensure_ascii=False)}")
    completion = "COMPLETE_VALIDATED_RESEARCH_ONLY" if state["complete"] else "PARTIAL_OR_BLOCKED"
    EXPORTS.mkdir(parents=True, exist_ok=True)
    staging = EXPORTS / STAGING_NAME
    if staging.exists():
        if staging.resolve().parent != EXPORTS.resolve() or staging.name != STAGING_NAME:
            raise RuntimeError(f"Refusing unsafe staging cleanup: {staging}")
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    artifacts = explicit_artifacts() + dynamic_artifacts()
    if not state["complete"]:
        artifacts.extend([
            Artifact(OUT / "full_city_2025_partial_status.json", "reports", "Explicit partial execution status at the safe stop"),
            Artifact(OUT / "full_city_2025_partial_task_index.csv", "reports", "Per-task partial completion index at the safe stop"),
        ])
    included, missing = copy_artifacts(staging, artifacts)
    if state["complete"]:
        subset_path = staging / "data" / "model_a_modeling_dataset.parquet"
        subset_provenance = build_modeling_subset(subset_path)
        add_generated(staging, included, "data/model_a_modeling_dataset.parquet", "data", "Exact derived Model A annual input projection", json.dumps(subset_provenance, ensure_ascii=False))

        parquet_companions = {
            "reports/phase18_annual/full_city_2025_observed_lst.parquet": "data/csv_companions/full_city_2025_observed_lst.csv.gz",
            "reports/phase18_annual/full_city_2025_monthly_hotspot.parquet": "data/csv_companions/full_city_2025_monthly_hotspot.csv.gz",
            "reports/phase18_annual/full_city_2025_persistent_hotspot.parquet": "data/csv_companions/full_city_2025_persistent_hotspot.csv.gz",
            "reports/phase18_annual/model_a_research_predictions.parquet": "modelA/csv_companions/model_a_research_predictions.csv.gz",
            "data/model_a_modeling_dataset.parquet": "data/csv_companions/model_a_modeling_dataset.csv.gz",
        }
        for source_rel, destination_rel in parquet_companions.items():
            source = staging / source_rel
            if source.exists():
                write_csv_gzip(source, staging / destination_rel)
                add_generated(staging, included, destination_rel, "modelA" if destination_rel.startswith("modelA/") else "data", "Gzip CSV audit companion preserving keys/nulls/float precision", f"Deterministic conversion from {source_rel}; empty CSV fields represent source nulls")

    env_path = staging / "source" / "environment_runtime.json"
    dump_json(env_path, runtime_environment())
    add_generated(staging, included, "source/environment_runtime.json", "source", "Runtime and dependency versions without credentials", "Generated from Python runtime and installed distribution metadata")

    commands_path = staging / "source" / "execution_commands.txt"
    commands_path.write_text(
        "\n".join([
            r"E:\UrbanCool_AI\.venv\Scripts\python.exe scripts\run_phase18_annual.py annual --max-runtime-minutes 720 --poll-seconds 15",
            r"E:\UrbanCool_AI\.venv\Scripts\python.exe scripts\analyze_phase18_annual.py",
            r"E:\UrbanCool_AI\.venv\Scripts\python.exe scripts\prepare_phase18_annual_model_a.py",
            r"E:\UrbanCool_AI\.venv\Scripts\python.exe scripts\run_phase18_annual_model_a.py",
            r"E:\UrbanCool_AI\.venv\Scripts\python.exe scripts\prepare_phase18_historical_roadmap.py",
            r"E:\UrbanCool_AI\.venv\Scripts\python.exe scripts\finalize_phase18_annual.py",
            r"E:\UrbanCool_AI\.venv\Scripts\python.exe scripts\validate_phase18_annual.py",
            r"E:\UrbanCool_AI\.venv\Scripts\python.exe -m pytest tests\test_phase18_annual_guards.py tests\test_phase18_annual_audit_package.py",
            r"E:\UrbanCool_AI\.venv\Scripts\python.exe scripts\package_phase18_annual_audit.py",
        ]) + "\n", encoding="utf-8"
    )
    add_generated(staging, included, "source/execution_commands.txt", "source", "Reproducible execution command record", "Recorded from approved annual workflow")

    missing.extend([
        {"requested_artifact": "modelA/dedicated_monthly_metrics.csv", "status": "NOT_SEPARATELY_EMITTED", "reason": "Monthly/scenario evidence remains in prediction-level Parquet and aggregate metrics; no standalone file was emitted.", "purpose": "Requested Model A monthly metrics"},
        {"requested_artifact": "modelA/dedicated_hotspot_metrics.csv", "status": "NOT_SEPARATELY_EMITTED", "reason": "Hotspot top-10 F1 is present in model_a_research_metrics.csv; no duplicate standalone file was emitted.", "purpose": "Requested hotspot model metrics"},
        {"requested_artifact": "maps/model_comparison.png", "status": "NOT_EMITTED", "reason": "Approved runner emitted only actual-vs-predicted and residual plots; no model-comparison figure was generated.", "purpose": "Requested optional model comparison figure"},
        {"requested_artifact": "maps/uncertainty_calibration.png", "status": "NOT_EMITTED", "reason": "Calibration evidence is JSON/tabular; no plot was emitted.", "purpose": "Requested optional uncertainty calibration figure"},
        {"requested_artifact": "maps/spatial_error_map.png", "status": "NOT_EMITTED", "reason": "Spatial block error evidence is tabular; no error map was emitted.", "purpose": "Requested optional spatial error map"},
        {"requested_artifact": "reports/phase18_annual/execution_stdout.log", "status": "NOT_PERSISTED", "reason": "Runner stdout was streamed to the controlled execution session; registry, state, task histories and resource accounting are the persisted execution log of record.", "purpose": "Requested important execution log"},
        {"requested_artifact": "reports/phase18_annual/hotspot_ranking_sensitivity.csv", "status": "NOT_SEPARATELY_EMITTED", "reason": "The frozen top-10% monthly protocol and actual thresholds are preserved, but no separate ranking-sensitivity experiment was emitted.", "purpose": "Requested hotspot ranking sensitivity"},
        {"requested_artifact": "modelB/new_checkpoint", "status": "SCIENTIFIC_GATE_BLOCKED", "reason": "Model B strict-as-of verified feature-bearing pairs are zero; retraining was explicitly prohibited.", "purpose": "Model B checkpoint"},
        {"requested_artifact": "historical_2022_2024_outputs", "status": "NOT_AUTHORIZED_NOT_SUBMITTED", "reason": "Historical manifest is roadmap-only and no historical GEE tasks were submitted.", "purpose": "Historical observation outputs"},
    ])

    schema_contract = {
        "generated_at_utc": now(), "master_sha256_only": EXPECTED_MASTER,
        "master_dataset_included": False,
        "csv_null_semantics": "Empty CSV fields represent Parquet null/NA; missing hotspots remain missing and are never converted to non-hotspot.",
        "logical_keys": {
            "full_city_2025_observed_lst": ["cell_id", "year", "month"],
            "full_city_2025_monthly_hotspot": ["cell_id", "year", "month"],
            "full_city_2025_persistent_hotspot": ["cell_id"],
            "model_a_research_predictions": ["scenario", "cell_id", "year", "month", "branch", "method"],
            "spatial_temporal_masking_targets": ["scenario", "cell_id", "year", "month"],
        },
        "units": {"*_c": "degrees Celsius", "*_m": "metres", "*_m2": "square metres", "*_fraction": "unitless 0-1", "*_prob": "unitless probability 0-1", "coverage": "unitless 0-1"},
        "tables": {item["relative_file_path"]: {"rows": item["row_count"], "columns": item["schema"]} for item in included if item.get("row_count") is not None},
    }
    schema_path = staging / "metadata" / "schema_and_data_dictionary.json"
    dump_json(schema_path, schema_contract)
    add_generated(staging, included, "metadata/schema_and_data_dictionary.json", "reports", "Schemas, logical keys, units and null semantics", "Generated directly from packaged table schemas and frozen contracts")

    inventory_path = staging / "artifact_inventory.csv"
    write_inventory(inventory_path, included, missing)
    cardinalities = {
        item["relative_file_path"]: {"rows": item["row_count"], "columns": item["column_count"]}
        for item in included if item.get("row_count") is not None
    }
    manifest = {
        "package_name": STAGING_NAME, "generated_at_utc": now(), "completion_status": completion,
        "readiness_gate": state, "master_sha256": EXPECTED_MASTER, "master_included": False,
        "blind_2026_accessed": False, "phase19_started": False,
        "included_artifact_count": len(included), "missing_or_blocked_count": len(missing),
        "dataset_cardinalities": cardinalities, "included_artifacts": included,
        "missing_or_blocked_artifacts": missing,
        "security_policy": "Explicit allowlist; no credentials, .env, .git, .venv, raw GEE tasks, blind 2026 or full master.",
    }
    dump_json(staging / "package_manifest.json", manifest)
    readme = f"""# UrbanCool AI Phase 18 Annual Scientific Audit

- Package status: **{completion}**
- Generated UTC: {manifest['generated_at_utc']}
- Independent validation: **{state['validation_status']}**
- GEE logical tasks QC-complete: **{state['qc_completed']}/{state['logical_tasks']}**
- Frozen master SHA-256: `{EXPECTED_MASTER}` (master data intentionally excluded)
- Scientific status: annual 2025 observation product; Model A artifacts are research-only; Model B is not retrained; historical 2022-2024 is roadmap-only.

`artifact_inventory.csv` lists every included and missing/blocked artifact. `package_manifest.json` records dataset cardinalities, provenance and scientific gates. `SHA256SUMS.txt` covers every package file except itself. CSV.gz companions preserve keys and floating-point precision; empty fields retain source null semantics. Missing hotspot is never interpreted as non-hotspot.

Security: the package uses an explicit allowlist and excludes credentials, tokens, `.env`, `.git`, `.venv`, caches, raw Earth Engine task outputs, blind 2026, Phase 19 and the full master dataset.
"""
    (staging / "README_AUDIT.md").write_text(readme, encoding="utf-8")

    scan_failures = security_scan(staging)
    if scan_failures:
        raise RuntimeError(f"Security scan failed: {scan_failures}")
    checksum_lines = []
    for path in sorted(staging.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            checksum_lines.append(f"{sha256(path)}  {str(path.relative_to(staging)).replace(os.sep, '/')}")
    (staging / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    checksum_verification = verify_checksum_manifest(staging)

    payload_size = sum(path.stat().st_size for path in staging.rglob("*") if path.is_file())
    zip_records = []
    main_zip = EXPORTS / "UrbanCool_AI_Phase18_Annual_Audit.zip"
    category_zips = {
        "reports": EXPORTS / "UrbanCool_AI_Phase18_Annual_Reports.zip",
        "data": EXPORTS / "UrbanCool_AI_Phase18_Annual_Data.zip",
        "modelA": EXPORTS / "UrbanCool_AI_Phase18_Annual_Model_A.zip",
        "source": EXPORTS / "UrbanCool_AI_Phase18_Annual_Source.zip",
        "maps": EXPORTS / "UrbanCool_AI_Phase18_Annual_Maps.zip",
    }
    for target in [main_zip, *category_zips.values()]:
        if target.exists():
            target.unlink()
    if payload_size <= MAX_PREFERRED_ZIP_BYTES:
        zip_paths(staging, main_zip, None, included)
        zip_records.append(verify_zip(main_zip, staging))
    else:
        for category, target in category_zips.items():
            count = zip_paths(staging, target, {category}, included)
            if count > 4:  # metadata plus at least one category artifact
                zip_records.append(verify_zip(target, staging))

    verification = {
        "status": "PASS", "generated_at_utc": now(), "completion_status": completion,
        "staging_file_count": sum(path.is_file() for path in staging.rglob("*")),
        "staging_payload_bytes": payload_size, "zip_archives": zip_records,
        "security_scan": "PASS", "checksum_manifest": checksum_verification,
        "master_sha256": sha256(MASTER),
    }
    dump_json(EXPORTS / "UrbanCool_AI_Phase18_Annual_Audit_verification.json", verification)
    return verification


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status-only", action="store_true", help="Report readiness without writing a package")
    parser.add_argument("--allow-partial", action="store_true", help="Create an explicitly PARTIAL/BLOCKED package")
    args = parser.parse_args()
    if args.status_only:
        print(json.dumps(readiness(), ensure_ascii=False, indent=2))
        return 0
    try:
        result = package(allow_partial=args.allow_partial)
    except RuntimeError as exc:
        print(json.dumps({"status": "BLOCKED", "error": str(exc), "readiness": readiness()}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
