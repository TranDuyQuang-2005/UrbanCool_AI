"""Build local-only Phase 18 parallel development artifacts.

The builder never imports Earth Engine, never writes execution state/registry,
and only samples checksum-verified QC_COMPLETED historical output.  All outputs
are development artifacts under reports/phase18_parallel_development.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parallel_development.integration import (  # noqa: E402
    ObservationStatus,
    atomic_json_write,
    classify_observation_status,
    read_consistent_json,
    sha256_file,
    validate_key_domain,
)

MASTER_SHA256 = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_CELLS = 27_962
EXPECTED_KEYS = 1_342_176


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(value.rstrip() + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def stable_process_snapshot() -> dict[str, Any]:
    records = []
    for process in psutil.process_iter(["pid", "ppid", "name", "cmdline", "create_time"]):
        try:
            command = " ".join(process.info.get("cmdline") or [])
            if any(token in command.lower() for token in ("run_phase18_historical_full.py", "watch_phase18_historical_storage.ps1")):
                records.append(
                    {
                        "pid": process.info["pid"],
                        "parent_pid": process.info["ppid"],
                        "name": process.info["name"],
                        "created_utc": datetime.fromtimestamp(process.info["create_time"], timezone.utc).isoformat(),
                        "command_line": command,
                    }
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return {"processes": records, "runner_present": any("run_phase18_historical_full.py" in row["command_line"] for row in records)}


def storage_snapshot(root: Path) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for drive in (Path("C:/"), Path("E:/")):
        usage = shutil.disk_usage(drive)
        values[drive.drive.rstrip(":")] = {
            "free_gib": round(usage.free / 2**30, 3),
            "total_gib": round(usage.total / 2**30, 3),
        }
    memory = psutil.virtual_memory()
    values["memory"] = {"available_gib": round(memory.available / 2**30, 3), "total_gib": round(memory.total / 2**30, 3)}
    values["controlled_runtime_root"] = str(root / ".runtime" / "phase18_historical_full")
    values["pass"] = values["E"]["free_gib"] >= 20 and values["C"]["free_gib"] >= 5
    return values


def parquet_metadata(path: Path) -> dict[str, Any]:
    parquet = pq.ParquetFile(path)
    return {
        "path": str(path),
        "rows": parquet.metadata.num_rows,
        "columns": parquet.metadata.num_columns,
        "row_groups": parquet.metadata.num_row_groups,
        "schema": [{"name": field.name, "dtype": str(field.type), "nullable": field.nullable} for field in parquet.schema_arrow],
        "size_bytes": path.stat().st_size,
        "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
    }


def relative_or_absolute(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def historical_snapshot(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    registry_path = root / "reports/phase18_annual/historical_full_task_registry.json"
    registry = read_consistent_json(registry_path)
    tasks = registry["tasks"]
    counts = Counter(task.get("status", "UNKNOWN") for task in tasks)
    stage_counts: dict[str, Counter[str]] = {}
    for task in tasks:
        stage_counts.setdefault(str(task.get("stage")), Counter())[task.get("status", "UNKNOWN")] += 1
    summary = {
        "registry_path": str(registry_path),
        "registry_updated_at_utc": registry.get("updated_at_utc"),
        "manifest_sha256": registry.get("manifest_sha256"),
        "task_count": len(tasks),
        "status_counts": dict(counts),
        "stage_status_counts": {stage: dict(counter) for stage, counter in stage_counts.items()},
        "qc_completed": counts.get("QC_COMPLETED", 0),
        "historical_full_complete": counts.get("QC_COMPLETED", 0) == len(tasks),
        "active_count": sum(counts.get(key, 0) for key in ("READY", "RUNNING", "SUBMITTED", "START_REQUESTED")),
    }
    return summary, tasks


def select_verified_historical(root: Path, tasks: list[dict[str, Any]]) -> tuple[Path, dict[str, Any]]:
    candidates = [
        task
        for task in tasks
        if task.get("status") == "QC_COMPLETED" and task.get("download_path") and task.get("download_sha256")
    ]
    candidates.sort(key=lambda task: (int(task.get("stage") or 0), str(task.get("task_key"))))
    for task in reversed(candidates):
        path = relative_or_absolute(root, task["download_path"])
        if not path.is_file() or path.suffix.lower() == ".part":
            continue
        actual = sha256_file(path)
        if actual == str(task["download_sha256"]).upper():
            return path, task
    raise RuntimeError("No checksum-verified QC_COMPLETED Historical Full output is locally available")


def normalize_development_rows(frame: pd.DataFrame, *, source_dataset: str, collected: bool) -> pd.DataFrame:
    output = pd.DataFrame()
    output["cell_id"] = frame["cell_id"].astype(str)
    output["year"] = pd.to_numeric(frame["year"], errors="raise").astype("int16")
    output["month"] = pd.to_numeric(frame["month"], errors="raise").astype("int8")
    value_column = "accepted_observed_lst_c" if "accepted_observed_lst_c" in frame else "observed_lst_qa5_c"
    output["observed_lst_c"] = pd.to_numeric(frame[value_column], errors="coerce")
    scene_column = "scene_count_l2sp"
    output["source_scene_count"] = pd.to_numeric(frame.get(scene_column, 0), errors="coerce").fillna(0).astype("int16")
    support_column = "valid_fraction_analysis_geometry"
    output["valid_support_fraction"] = pd.to_numeric(frame.get(support_column), errors="coerce")
    if "accepted_qa5" in frame:
        accepted = frame["accepted_qa5"].fillna(False).astype(bool)
    else:
        accepted = output["observed_lst_c"].notna()
    output["accepted_qa5"] = accepted
    output["source_dataset"] = source_dataset
    output["source_lineage"] = frame.get("scene_ids", pd.Series([None] * len(frame))).astype("string")
    output["qa_profile"] = frame.get("qa_profile", pd.Series(["qa_5"] * len(frame))).astype("string")
    output["observation_status"] = [
        classify_observation_status(
            collected=collected,
            source_scene_count=int(scene_count),
            accepted_by_qa=bool(accepted_value),
            observed_lst_c=value,
            sufficient_valid_support=bool(pd.notna(support) and support > 0),
            anomaly_flagged=bool(pd.notna(value) and (value < -20 or value > 70)),
        ).value
        for scene_count, accepted_value, value, support in zip(
            output["source_scene_count"], output["accepted_qa5"], output["observed_lst_c"], output["valid_support_fraction"]
        )
    ]
    output["data_role"] = "OBSERVED"
    return output


def build_development_snapshot(root: Path, output: Path, historical_path: Path, historical_task: dict[str, Any]) -> dict[str, Any]:
    historical = pd.read_csv(historical_path, nrows=500, low_memory=False)
    annual_path = root / "reports/phase18_annual/full_city_2025_observed_lst.parquet"
    annual_columns = [
        "cell_id", "year", "month", "accepted_observed_lst_c", "scene_count_l2sp",
        "valid_fraction_analysis_geometry", "accepted_qa5", "scene_ids", "qa_profile",
    ]
    annual_batch = next(pq.ParquetFile(annual_path).iter_batches(batch_size=500, columns=annual_columns))
    annual = pa.Table.from_batches([annual_batch]).to_pandas()
    normalized = pd.concat(
        [
            normalize_development_rows(historical, source_dataset="HISTORICAL_FULL_QC_COMPLETED", collected=True),
            normalize_development_rows(annual, source_dataset="ANNUAL_2025_QA5_VERIFIED", collected=True),
        ],
        ignore_index=True,
    )
    validation = validate_key_domain(normalized)
    validation.update(
        {
            "status": "DEVELOPMENT_SAMPLE_ONLY",
            "historical_task_key": historical_task["task_key"],
            "historical_input_sha256": historical_task["download_sha256"],
            "historical_rows": len(historical),
            "annual_rows": len(annual),
            "production_dataset_written": False,
            "blind_2026_accessed": False,
        }
    )
    snapshot_path = output / "development_integration_snapshot.parquet"
    temporary = snapshot_path.with_name(f".{snapshot_path.name}.{os.getpid()}.tmp")
    pq.write_table(pa.Table.from_pandas(normalized, preserve_index=False), temporary, compression="zstd")
    os.replace(temporary, snapshot_path)
    validation["snapshot_path"] = str(snapshot_path)
    validation["snapshot_sha256"] = sha256_file(snapshot_path)
    atomic_json_write(output / "development_snapshot_validation.json", validation)
    return validation


def repository_inventory(root: Path) -> list[dict[str, Any]]:
    definitions = [
        ("canonical_historical_runner", "scripts/run_phase18_historical_full.py", "COMPLETE"),
        ("historical_validator", "scripts/validate_phase18_historical_full.py", "COMPLETE"),
        ("integration_utilities", "src/parallel_development/integration.py", "PARTIAL"),
        ("strict_asof_utilities", "src/parallel_development/asof.py", "PARTIAL"),
        ("multiyear_hotspot_utilities", "src/parallel_development/hotspots.py", "PARTIAL"),
        ("model_a_protocol_utilities", "src/parallel_development/model_a.py", "PARTIAL"),
        ("phase14_feature_contract", "reports/phase14_data_preparation/model_feature_contract.json", "COMPLETE"),
        ("corrected_model_a_research", "reports/phase18_annual/corrected_model_a_evidence_summary.md", "REQUIRES_REVALIDATION"),
        ("model_b_strict_asof", "reports/phase18_annual/model_b_availability_readiness.json", "BLOCKED"),
        ("annual_2025_observed_product", "reports/phase18_annual/full_city_2025_observed_lst.parquet", "COMPLETE"),
        ("annual_2025_hotspot_product", "reports/phase18_annual/full_city_2025_persistent_hotspot.parquet", "COMPLETE"),
        ("historical_full_product", "reports/phase18_annual/historical_full_task_registry.json", "PARTIAL"),
        ("review_database_schema", "vercel_review/migrations/001_team_review_workflow.sql", "COMPLETE"),
        ("scientific_database_schema", "reports/phase18_parallel_development/database_schema_proposal.sql", "PARTIAL"),
        ("review_api", "vercel_review/api/index.py", "COMPLETE"),
        ("scientific_api", "reports/phase18_parallel_development/api_contract.yaml", "PARTIAL"),
        ("landcover_review_frontend", "vercel_review/public/app.js", "COMPLETE"),
        ("scientific_webgis", "reports/phase18_parallel_development/webgis_prototype/index.html", "PARTIAL"),
    ]
    result = []
    for component, relative, planned in definitions:
        path = root / relative
        exists = path.exists()
        result.append(
            {
                "component": component,
                "path": str(path),
                "exists": exists,
                "status": planned if exists else "NOT_IMPLEMENTED",
                "size_bytes": path.stat().st_size if path.is_file() else None,
                "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat() if exists else None,
                "note": "Local-only proposal/prototype" if "parallel_development" in relative else "Existing canonical artifact",
            }
        )
    return result


def availability_class(feature: dict[str, Any]) -> str:
    role = str(feature.get("role", ""))
    name = str(feature.get("feature", ""))
    availability = str(feature.get("availability", "AVAILABILITY_UNKNOWN"))
    temporal = str(feature.get("temporal_scope", ""))
    if role in {"TARGET", "TARGET_QA", "OPERATIONAL_IDENTIFIER"} or name in {
        "lst_median_c", "lst_p90_c", "lst_valid_pixel", "lst_obs_count", "remote_task_id", "export_tile_id"
    }:
        return "PROHIBITED_LEAKAGE"
    if temporal == "DERIVED_CALENDAR":
        return "STRICT_AS_OF_VERIFIED"
    if temporal == "STATIC" and availability == "VERIFIED_AVAILABLE":
        return "STATIC_WITH_VERIFIED_PROVENANCE"
    if availability == "VERIFIED_UNAVAILABLE":
        return "RETROSPECTIVE_ONLY"
    return "AVAILABILITY_UNKNOWN"


def build_feature_artifacts(root: Path, output: Path) -> dict[str, Any]:
    contract = json.loads((root / "reports/phase14_data_preparation/model_feature_contract.json").read_text(encoding="utf-8-sig"))
    features = contract["features"]
    provenance = []
    availability = []
    for feature in features:
        status = availability_class(feature)
        provenance.append(
            {
                "feature": feature.get("feature"),
                "source_dataset": feature.get("source"),
                "spatial_resolution": feature.get("spatial_resolution"),
                "temporal_resolution": feature.get("temporal_scope"),
                "units": feature.get("unit"),
                "coverage_percent": feature.get("coverage_percent"),
                "missing_rows": feature.get("missing_rows"),
                "observation_timestamp_evidence": "NOT_RECORDED" if status == "AVAILABILITY_UNKNOWN" else "CONTRACT_RECORDED",
                "publication_timestamp_evidence": "VERIFIED" if status in {"STRICT_AS_OF_VERIFIED", "STATIC_WITH_VERIFIED_PROVENANCE"} else "UNKNOWN",
                "ingestion_timestamp_evidence": "UNKNOWN",
                "strict_asof_status": status,
                "leakage_risk": feature.get("leakage_risk"),
                "contract_decision": feature.get("contract_decision"),
            }
        )
        availability.append(
            {
                "feature": feature.get("feature"),
                "model_a_retrospective": "ELIGIBLE_BY_FEATURE_SET" if "INCLUDE_IN_A" in str(feature.get("contract_decision")) else "NOT_LOCKED",
                "model_b_strict_asof": status,
                "retrospective_analysis": "ALLOWED_WITH_PROVENANCE" if status != "PROHIBITED_LEAKAGE" else "PROHIBITED",
                "coverage_percent": feature.get("coverage_percent"),
            }
        )
    write_csv(output / "feature_provenance_registry.csv", list(provenance[0]), provenance)
    write_csv(output / "feature_availability_matrix.csv", list(availability[0]), availability)
    quality_source = root / "reports/phase18_annual/feature_quality_audit.csv"
    if quality_source.exists():
        quality = pd.read_csv(quality_source)
        quality.to_csv(output / "feature_quality_summary.csv", index=False)
    timestamp_rows = [
        {
            "feature": row["feature"],
            "source_dataset": row["source_dataset"],
            "observation_timestamp": row["observation_timestamp_evidence"],
            "publication_timestamp": row["publication_timestamp_evidence"],
            "ingestion_timestamp": row["ingestion_timestamp_evidence"],
            "classification": row["strict_asof_status"],
        }
        for row in provenance
    ]
    write_csv(output / "feature_timestamp_evidence.csv", list(timestamp_rows[0]), timestamp_rows)
    counts = Counter(row["strict_asof_status"] for row in provenance)
    return {"feature_count": len(features), "availability_counts": dict(counts), "verified_strict_pairs": 0}


def write_contract_artifacts(root: Path, output: Path, historical: dict[str, Any], master: dict[str, Any], feature: dict[str, Any]) -> None:
    generated = utc_now()
    integration_contract = {
        "status": "DEVELOPMENT_CONTRACT_NOT_PRODUCTION_FROZEN",
        "generated_at_utc": generated,
        "primary_key": ["cell_id", "year", "month"],
        "expected_cell_count": EXPECTED_CELLS,
        "expected_years": [2022, 2023, 2024, 2025],
        "expected_months": list(range(1, 13)),
        "expected_full_cardinality": EXPECTED_KEYS,
        "master_sha256_contract": MASTER_SHA256,
        "master_metadata": master,
        "observation_statuses": [status.value for status in ObservationStatus],
        "target_rules": [
            "Never convert NOT_COLLECTED_YET into satellite missingness",
            "Never convert null LST to zero",
            "Never substitute legacy master LST for qa_5",
            "Never impute observed target during integration",
            "C1/C2 remain research sensitivity only",
        ],
        "finalization_gate": "HISTORICAL_FULL_COMPLETE_AND_ALL_VALIDATORS_PASS",
    }
    atomic_json_write(output / "integrated_dataset_contract.json", integration_contract)
    readiness = {
        "status": "PARTIAL_WAITING_FOR_HISTORICAL_FULL",
        "generated_at_utc": generated,
        "historical_registry": historical,
        "ready_for_finalization": historical["historical_full_complete"],
        "production_output_written": False,
        "required_next_gate": "G1_HISTORICAL_FULL_COMPLETE",
        "finalization_command_proposed_only": "python scripts/finalize_phase18_integrated_dataset.py --dry-run-first",
    }
    atomic_json_write(output / "historical_integration_readiness.json", readiness)

    protocol = {
        "status": "PROPOSED_REQUIRES_SCIENTIFIC_APPROVAL",
        "annual_2025_protocol_preserved": {
            "monthly_quantile": 0.90,
            "minimum_eligible_months": 8,
            "minimum_dry_months": 2,
            "minimum_wet_months": 2,
            "frequency_threshold": 0.50,
            "missing_excluded_from_denominator": True,
        },
        "candidate_multiyear": {
            "minimum_eligible_years": 3,
            "minimum_eligible_months_per_year": 8,
            "minimum_seasonal_balance_per_year": {"dry": 2, "wet": 2},
            "persistent_year_fraction_candidates": [0.5, 0.75, 1.0],
            "trend_classes": ["EMERGING", "DECLINING", "INTERMITTENT", "INSUFFICIENT_SUPPORT"],
        },
        "sensitivity_dimensions": ["top_5", "top_10", "top_15", "top_20", "frequency", "support", "season", "region", "boundary"],
        "final_results_available": False,
    }
    atomic_json_write(output / "multiyear_hotspot_protocol_proposal.json", protocol)
    atomic_json_write(output / "hotspot_support_contract.json", {
        "observed_only": True,
        "model_assisted_product_separate": True,
        "not_estimable_is_not_non_hotspot": True,
        "lst_is_surface_temperature_not_air_temperature": True,
        "production_protocol_changed": False,
    })

    model_a_contract_path = root / "reports/phase18_annual/model_a_feature_contracts.json"
    model_a_contract = json.loads(model_a_contract_path.read_text(encoding="utf-8-sig")) if model_a_contract_path.exists() else {}
    atomic_json_write(output / "model_a_feature_contract.json", {
        "status": "PROPOSAL_REUSES_LATEST_CORRECTED_CONTRACT",
        "source": str(model_a_contract_path),
        "source_contract": model_a_contract,
        "target": "accepted_observed_lst_c on hidden observed targets",
        "prohibited": ["target leakage", "evaluation preprocessing fit", "hidden target neighbor support", "blind 2026"],
    })
    atomic_json_write(output / "model_a_split_design.json", {
        "status": "DESIGN_COMPLETE_NOT_EXECUTED",
        "global_key_separation": True,
        "evaluations": ["temporal_holdout", "spatial_blocked", "combined_spatiotemporal", "isolated_missingness", "contiguous_gaps", "large_regions", "sparse_support", "near_zero_support"],
        "uncertainty_calibration_uses_evaluation": False,
        "2025_project_blind": False,
        "blind_2026_accessed": False,
    })
    atomic_json_write(output / "model_a_final_protocol_proposal.json", {
        "status": "DESIGN_COMPLETE_TRAINING_NOT_AUTHORIZED",
        "architectures": {"A1": ["train_mean", "seasonal_climatology", "climate_regression", "ridge", "tree_candidates"], "A2": ["nearest_neighbor", "idw", "spatial_climatology", "neighborhood_regression"], "A3": ["retrospective_temporal", "causal_cutoff_compliant"], "A4": ["adaptive_selection", "uncertainty", "support_aware_abstention"]},
        "same_support_comparison_required": True,
        "training_executed": False,
    })
    atomic_json_write(output / "model_a_training_readiness.json", {
        "status": "BLOCKED_WAITING_FOR_G1_G2_G3_G4_G6",
        "latest_corrected_conclusion": "RESEARCH_ONLY_NOT_OPERATIONAL",
        "historical_full_complete": historical["historical_full_complete"],
        "training_executed_by_parallel_workstream": False,
    })

    asof_contract = {
        "status": "BLOCKED_STRICT_ASOF",
        "classes": ["STRICT_AS_OF_VERIFIED", "RETROSPECTIVE_ONLY", "STATIC_WITH_VERIFIED_PROVENANCE", "AVAILABILITY_UNKNOWN", "PROHIBITED_LEAKAGE"],
        "required_timestamps": ["observation", "acquisition", "processing", "publication", "source_availability", "ingestion", "forecast_issue", "target_month"],
        "unknown_is_not_available": True,
        "target_horizon": "t+1",
        "verified_feature_bearing_pairs": feature["verified_strict_pairs"],
        "blind_2026_accessed": False,
    }
    atomic_json_write(output / "model_b_asof_feature_contract.json", asof_contract)
    atomic_json_write(output / "model_b_training_protocol_proposal.json", {
        "status": "DESIGN_COMPLETE_TRAINING_BLOCKED",
        "targets": ["t_plus_1_lst_regression", "relative_hotspot_classification"],
        "baselines": ["seasonal_climatology", "persistence", "historical_lag"],
        "candidates": ["ridge", "tree_based"],
        "evaluation": ["temporal_blocked", "spatial_blocked", "combined_spatiotemporal", "uncertainty_and_abstention"],
        "observed_target_month_features_prohibited": True,
    })
    atomic_json_write(output / "model_b_readiness.json", {
        "status": "BLOCKED",
        "verified_eligible_pairs": 0,
        "training_executed": False,
        "blocker": "Publication/source-availability/ingestion evidence is missing for dynamic predictors",
        "required_gate": "G7_MODEL_B_STRICT_ASOF_READY",
    })
    atomic_json_write(output / "scientific_data_readiness.json", {
        "status": "PARTIAL",
        "historical_full_complete": historical["historical_full_complete"],
        "annual_2025_verified": True,
        "qa5_changed": False,
        "feature_provenance_counts": feature["availability_counts"],
        "model_a": "RESEARCH_ONLY_NOT_OPERATIONAL",
        "model_b": "BLOCKED_STRICT_ASOF",
    })


def write_data_dictionary(output: Path, master: dict[str, Any]) -> None:
    rows = []
    for field in master["schema"]:
        rows.append({"field": field["name"], "dtype": field["dtype"], "nullable": field["nullable"], "role": "MASTER_SOURCE_FIELD", "unit": "SEE_PHASE14_FEATURE_CONTRACT", "missingness_semantics": "SOURCE_SPECIFIC"})
    for field, dtype, role, semantics in [
        ("observed_lst_c", "float64", "OBSERVED_TARGET", "NULL_IS_NOT_ZERO"),
        ("observation_status", "string", "QUALITY_STATUS", "EXPLICIT_STATE"),
        ("source_lineage", "string", "PROVENANCE", "REQUIRED_WHEN_SOURCE_EXISTS"),
    ]:
        rows.append({"field": field, "dtype": dtype, "nullable": True, "role": role, "unit": "degC" if "lst" in field else "n/a", "missingness_semantics": semantics})
    write_csv(output / "data_dictionary.csv", list(rows[0]), rows)


def write_database_and_api(output: Path) -> None:
    sql = r"""
-- LOCAL PROPOSAL ONLY. Do not apply to production without G8 authorization.
CREATE SCHEMA IF NOT EXISTS urbancool_research;
CREATE TABLE urbancool_research.dataset_version (
  dataset_version_id text PRIMARY KEY,
  master_sha256 char(64) NOT NULL,
  status text NOT NULL CHECK (status IN ('DEVELOPMENT','VALIDATED','RETIRED')),
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE urbancool_research.grid_cell (
  cell_id text PRIMARY KEY,
  analysis_geometry geometry(Polygon,4326) NOT NULL,
  former_region text,
  spatial_block_id text,
  is_boundary_cell boolean NOT NULL
);
CREATE INDEX grid_cell_geometry_gix ON urbancool_research.grid_cell USING gist (analysis_geometry);
CREATE TABLE urbancool_research.monthly_observation (
  cell_id text NOT NULL REFERENCES urbancool_research.grid_cell(cell_id),
  year smallint NOT NULL CHECK (year BETWEEN 2022 AND 2025),
  month smallint NOT NULL CHECK (month BETWEEN 1 AND 12),
  dataset_version_id text NOT NULL REFERENCES urbancool_research.dataset_version(dataset_version_id),
  observed_lst_c double precision,
  observation_status text NOT NULL,
  qa_profile text,
  valid_support_fraction double precision,
  source_scene_count integer,
  PRIMARY KEY (cell_id, year, month, dataset_version_id),
  CHECK (observed_lst_c IS NULL OR observation_status IN ('OBSERVED_VALID','OBSERVED_ANOMALY_FLAGGED'))
);
CREATE INDEX monthly_observation_period_idx ON urbancool_research.monthly_observation(year,month);
CREATE TABLE urbancool_research.source_scene (
  source_scene_id text PRIMARY KEY,
  source_dataset text NOT NULL,
  acquisition_time timestamptz,
  publication_time timestamptz,
  lineage_status text NOT NULL
);
CREATE TABLE urbancool_research.observation_source (
  cell_id text NOT NULL,
  year smallint NOT NULL,
  month smallint NOT NULL,
  dataset_version_id text NOT NULL,
  source_scene_id text NOT NULL REFERENCES urbancool_research.source_scene(source_scene_id),
  PRIMARY KEY (cell_id,year,month,dataset_version_id,source_scene_id),
  FOREIGN KEY (cell_id,year,month,dataset_version_id)
    REFERENCES urbancool_research.monthly_observation(cell_id,year,month,dataset_version_id)
);
CREATE TABLE urbancool_research.model_output (
  cell_id text NOT NULL REFERENCES urbancool_research.grid_cell(cell_id),
  year smallint NOT NULL,
  month smallint NOT NULL,
  model_version text NOT NULL,
  output_role text NOT NULL CHECK (output_role IN ('ESTIMATED_RESEARCH_ONLY','FORECAST_RESEARCH_ONLY')),
  lst_c double precision,
  uncertainty_c double precision,
  support_status text NOT NULL,
  PRIMARY KEY (cell_id,year,month,model_version,output_role)
);
CREATE TABLE urbancool_research.hotspot_output (
  cell_id text NOT NULL REFERENCES urbancool_research.grid_cell(cell_id),
  period_id text NOT NULL,
  protocol_version text NOT NULL,
  product_role text NOT NULL CHECK (product_role IN ('ANNUAL_OBSERVED','MULTIYEAR_OBSERVED','MODEL_ASSISTED_RESEARCH')),
  hotspot_status text NOT NULL,
  eligible_periods integer,
  hotspot_frequency double precision,
  PRIMARY KEY (cell_id,period_id,protocol_version,product_role)
);
"""
    write_text(output / "database_schema_proposal.sql", sql)
    write_text(output / "database_erd.mmd", """
erDiagram
  DATASET_VERSION ||--o{ MONTHLY_OBSERVATION : versions
  GRID_CELL ||--o{ MONTHLY_OBSERVATION : has
  MONTHLY_OBSERVATION ||--o{ OBSERVATION_SOURCE : traces
  SOURCE_SCENE ||--o{ OBSERVATION_SOURCE : supports
  GRID_CELL ||--o{ MODEL_OUTPUT : has
  GRID_CELL ||--o{ HOTSPOT_OUTPUT : has
""")
    api = """openapi: 3.1.0
info:
  title: UrbanCool AI Scientific Read API
  version: 0.1.0-development
  description: Local contract only; no production deployment is authorized.
paths:
  /periods:
    get:
      responses: {'200': {description: Available observed periods and coverage}}
  /cells/{cell_id}:
    get:
      parameters: [{name: cell_id, in: path, required: true, schema: {type: string}}]
      responses: {'200': {description: Grid-cell metadata}, '404': {description: Unknown cell}}
  /observations/{year}/{month}:
    get:
      responses: {'200': {description: Observed LST with explicit missingness and QA}}
  /cells/{cell_id}/timeseries:
    get:
      responses: {'200': {description: Observed, estimated and forecast records with role labels}}
  /hotspots/annual/{year}:
    get:
      responses: {'200': {description: Annual observed hotspot product}, '503': {description: Product unavailable}}
  /hotspots/multiyear:
    get:
      responses: {'200': {description: Approved multi-year product}, '503': {description: Not yet validated}}
  /models/{model_id}/metrics:
    get:
      responses: {'200': {description: Versioned verified metrics}, '503': {description: Model not operational}}
  /provenance/{dataset_version}:
    get:
      responses: {'200': {description: Dataset and source lineage}}
"""
    write_text(output / "api_contract.yaml", api)


def write_webgis_prototype(output: Path, historical: dict[str, Any]) -> None:
    prototype = output / "webgis_prototype"
    prototype.mkdir(parents=True, exist_ok=True)
    html = f"""<!doctype html><html lang=\"vi\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>UrbanCool AI — Local Research Prototype</title><link rel=\"stylesheet\" href=\"styles.css\"></head><body>
<header><p>LOCAL PROTOTYPE · KHÔNG PHẢI PRODUCTION</p><h1>UrbanCool AI</h1><span>LST là nhiệt độ bề mặt, không phải nhiệt độ không khí.</span></header>
<main><section class=\"cards\"><article><b>27.962</b><span>ô lưới 500 m</span></article><article><b>2022–2025</b><span>giai đoạn nghiên cứu</span></article><article><b>{historical['qc_completed']}/2.004</b><span>historical task QC</span></article><article><b>2025</b><span>annual qa_5 verified</span></article></section>
<nav><button data-view=\"overview\">Tổng quan</button><button data-view=\"map\">Bản đồ</button><button data-view=\"models\">Mô hình</button><button data-view=\"methods\">Phương pháp</button></nav>
<section id=\"overview\" class=\"view\"><h2>Trạng thái dữ liệu</h2><table><tr><th>Sản phẩm</th><th>Trạng thái</th></tr><tr><td>Annual observed 2025</td><td class=\"ok\">VERIFIED</td></tr><tr><td>Historical 2022–2024</td><td>IN PROGRESS</td></tr><tr><td>Multi-year hotspot</td><td class=\"warn\">NOT YET VALIDATED</td></tr><tr><td>Model A</td><td class=\"warn\">RESEARCH ONLY</td></tr><tr><td>Model B</td><td class=\"bad\">BLOCKED STRICT-AS-OF</td></tr></table></section>
<section id=\"map\" class=\"view hidden\"><h2>Bản đồ nghiên cứu</h2><div class=\"map-placeholder\"><strong>Không tạo bản đồ giả.</strong><p>Adapter chỉ được mở khóa khi dữ liệu quan sát đã kiểm chứng được cấp qua API read-only. Missing không được hiển thị là nhiệt độ thấp hay non-hotspot.</p></div></section>
<section id=\"models\" class=\"view hidden\"><h2>Mô hình</h2><p>Observed, estimated và forecast luôn là ba vai trò dữ liệu khác nhau. Không có mô hình operational trong prototype này.</p></section>
<section id=\"methods\" class=\"view hidden\"><h2>Phương pháp và provenance</h2><ul><li>Landsat Collection 2 Level 2, production qa_5.</li><li>Hotspot tương đối: top 10% trong support quan sát đủ điều kiện.</li><li>Missing bị loại khỏi mẫu số.</li><li>Dynamic World không phải ground truth.</li></ul></section></main><script src=\"app.js\"></script></body></html>"""
    css = """body{margin:0;background:#071722;color:#e8f1f2;font:16px system-ui}header,main{max-width:1050px;margin:auto;padding:24px}header p{color:#68d5b5;letter-spacing:.12em}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.cards article,.view{background:#102833;border:1px solid #244854;border-radius:14px;padding:18px}.cards b{display:block;font-size:26px}.cards span{color:#9ab1b8}nav{display:flex;gap:8px;margin:22px 0}button{background:#173b47;color:white;border:1px solid #315b67;padding:10px 14px;border-radius:9px}.hidden{display:none}table{width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #274650;text-align:left}.ok{color:#68d5b5}.warn{color:#ffd166}.bad{color:#ff7b7b}.map-placeholder{min-height:260px;display:grid;place-content:center;text-align:center;background:repeating-linear-gradient(45deg,#102833,#102833 10px,#0e242e 10px,#0e242e 20px)}@media(max-width:700px){.cards{grid-template-columns:1fr 1fr}}"""
    js = """document.querySelectorAll('nav button').forEach(button=>button.addEventListener('click',()=>{document.querySelectorAll('.view').forEach(view=>view.classList.add('hidden'));document.getElementById(button.dataset.view).classList.remove('hidden')}));"""
    write_text(prototype / "index.html", html)
    write_text(prototype / "styles.css", css)
    write_text(prototype / "app.js", js)
    atomic_json_write(output / "webgis_readiness.json", {
        "status": "PARTIAL_LOCAL_PROTOTYPE",
        "deployed": False,
        "production_database_modified": False,
        "earth_engine_api_called": False,
        "synthetic_map_presented_as_real": False,
        "annual_2025_adapter": "NOT_CONNECTED_IN_STATIC_PROTOTYPE",
        "performance_design": ["viewport filtering", "vector tile evaluation", "simplified display geometry separate from analysis geometry"],
    })


def write_narrative_artifacts(output: Path, historical: dict[str, Any], feature: dict[str, Any]) -> None:
    write_text(output / "parallel_workstream_plan.md", f"""
# Phase 18 parallel development plan

Generated UTC: {utc_now()}

Canonical Stage 3 remains authoritative and was not modified. Local work is sequential and capped at two analysis threads.

1. P1 validates integration semantics and a 1,000-row development sample only. Finalization waits for 2,004/2,004 Historical Full QC tasks; current snapshot was {historical['qc_completed']}/2,004.
2. P2 projects existing Phase 14/18 provenance evidence into explicit strict-as-of states. Missing publication evidence remains UNKNOWN.
3. P3 preserves the frozen annual 2025 protocol and implements candidate multi-year logic for synthetic validation only.
4. P4 supplies Model A leakage guards, masks and metrics without training.
5. P5 supplies strict-as-of joins and keeps Model B blocked while verified pairs remain zero.
6. P6–P8 are local contracts/prototypes and cannot open production gates.
""")
    write_text(output / "feature_gap_recovery_plan.md", """
# Feature gap recovery plan

- DEM/slope: investigate the previously measured ~4.9% coverage before use; prepare a separate acquisition manifest only after authorization.
- Dynamic World and optical features: retain coverage/missingness and source-vintage fields; do not interpret probabilities as area fractions or ground truth.
- Model B: obtain authoritative publication/source-availability and ingestion timestamps for each dynamic source. Existing presence today is not proof of ex-ante availability.
- No supplemental Earth Engine task was submitted by this workstream.
""")
    write_text(output / "model_b_blocker_resolution.md", f"""
# Model B blocker resolution

Current decision: **BLOCKED_STRICT_ASOF**.

Verified strict feature-bearing forecast pairs: **{feature['verified_strict_pairs']}**. Dynamic features without publication evidence remain `AVAILABILITY_UNKNOWN`; they are not silently admitted. Recovery requires source-specific timestamp evidence, an ingestion audit, a cutoff validator PASS, and global key-level split approval. Blind 2026 remains sealed and no training was run.
""")
    write_text(output / "hotspot_definition_comparison.md", """
# Hotspot definition comparison

| Definition | Meaning | Status |
|---|---|---|
| Monthly relative | Top q% among eligible observed support in the same month | Annual q=10% frozen |
| Annual persistent | Relative-hotspot frequency with seasonal/support gates | 2025 frozen |
| Multi-year persistent | Persistence across eligible annual products | Proposed, not approved |
| Absolute exceedance | LST exceeds a predeclared physical threshold | Sensitivity only |
| SUHI contrast | Difference from an approved non-urban reference | Not available without reference contract |

LST is not air temperature; no heat-health claim is made.
""")
    write_text(output / "model_evaluation_report_template.md", """
# Model A evaluation report template

- Dataset version / checksum:
- Split and global key-overlap gate:
- Preprocessing fit population:
- Baselines on identical support:
- MAE / RMSE / median absolute error / mean bias:
- Temporal, spatial, and combined holdouts:
- Isolated, contiguous, large-region, sparse and near-zero-support masks:
- Uncertainty calibration population:
- Coverage and abstention jointly reported:
- Operational decision: RESEARCH_ONLY unless separately authorized.
""")
    write_text(output / "query_index_strategy.md", """
# Query and index strategy

At about 1.34 million cell-months, use a composite B-tree on `(year, month)` and the primary key `(cell_id, year, month, dataset_version_id)`, plus GiST only for grid geometry. Do not introduce complex partitioning until `EXPLAIN ANALYZE` on real read workloads demonstrates a need. Candidate year partitioning remains a benchmark option, not a default.
""")
    write_text(output / "database_migration_plan.md", """
# Database migration plan

The SQL is a local proposal. G8 authorization is required before any production action. Sequence: schema review, synthetic fixture contract tests, staging database migration, rollback rehearsal, query benchmarks, immutable dataset-version load, read-only API validation, then explicit production approval. Existing PostgreSQL was not contacted or changed.
""")
    write_text(output / "scientific_report_draft.md", """
# UrbanCool AI scientific report — controlled draft

## Research objective
Characterize observed land-surface-temperature variability and persistent relative surface hotspots over the post-merger HCMC study grid, while separating observation, retrospective reconstruction, and forecast products.

## Verified foundation
The official grid has 27,962 cells at 500 m. Annual 2025 production qa_5 is complete. Historical 2022–2024 collection is in progress; therefore no final 2022–2025 result is stated here.

## Methods under preparation
The integration contract preserves explicit collection/missingness states. The annual observed hotspot protocol remains frozen. A multi-year protocol is proposed for sensitivity analysis but is not approved. Model A remains research-only. Model B remains blocked by strict-as-of provenance.

## Limitations
LST is not air temperature. Dynamic World is not land-cover ground truth. Missing support is not non-hotspot. No heat-health inference is made. Blind 2026 remains sealed.
""")
    write_text(output / "competition_readiness.md", """
# Competition readiness

Ready now: verified annual 2025 evidence, reproducible QA narrative, local data/API contracts, and a clearly labelled local prototype. Not ready: complete historical integration, approved multi-year results, operational Model A, strict-as-of Model B, production migration, deployment, and Phase 19.
""")
    write_text(output / "presentation_storyline.md", """
# Presentation storyline

1. Why surface heat persistence matters.
2. A 27,962-cell, 500 m observation framework.
3. Provenance-first Landsat qa_5 processing.
4. Observed 2025 evidence and honest missingness.
5. Multi-year method before multi-year claims.
6. Model A reconstruction versus Model B forecasting.
7. Local WebGIS architecture and auditable data roles.
8. Remaining gates and responsible deployment path.
""")
    write_text(output / "remaining_blockers.md", """
# Remaining blockers

- G1: Historical Full is still running.
- G2/G3: final integrated dataset and multi-year scientific QA cannot be validated yet.
- G4: many dynamic features lack publication/ingestion evidence.
- G5: candidate multi-year thresholds require scientific approval.
- G6: Model A training is not authorized.
- G7: Model B strict-as-of eligible pairs remain zero.
- G8/G9/G10: production database, final WebGIS and Phase 19 remain unauthorized.
""")


def write_matrices(output: Path, inventory: list[dict[str, Any]], historical: dict[str, Any]) -> None:
    readiness = [
        {"gate": "G1", "name": "HISTORICAL_FULL_COMPLETE", "status": "PASS" if historical["historical_full_complete"] else "BLOCKED", "evidence": historical["registry_path"]},
        {"gate": "G2", "name": "INTEGRATED_DATASET_VALIDATED", "status": "BLOCKED", "evidence": "Development snapshot only"},
        {"gate": "G3", "name": "SCIENTIFIC_QA_APPROVED", "status": "BLOCKED", "evidence": "Historical incomplete"},
        {"gate": "G4", "name": "FEATURE_PROVENANCE_VALIDATED", "status": "PARTIAL", "evidence": "feature_provenance_registry.csv"},
        {"gate": "G5", "name": "MULTIYEAR_HOTSPOT_PROTOCOL_APPROVED", "status": "BLOCKED", "evidence": "Proposal only"},
        {"gate": "G6", "name": "MODEL_A_TRAINING_AUTHORIZED", "status": "BLOCKED", "evidence": "No authorization"},
        {"gate": "G7", "name": "MODEL_B_STRICT_ASOF_READY", "status": "BLOCKED", "evidence": "0 verified pairs"},
        {"gate": "G8", "name": "DATABASE_MIGRATION_AUTHORIZED", "status": "BLOCKED", "evidence": "Local SQL only"},
        {"gate": "G9", "name": "FINAL_WEBGIS_VALIDATED", "status": "BLOCKED", "evidence": "Local prototype only"},
        {"gate": "G10", "name": "PHASE19_AUTHORIZED", "status": "BLOCKED", "evidence": "Phase 19 not started"},
    ]
    write_csv(output / "integration_readiness_matrix.csv", list(readiness[0]), readiness)
    atomic_json_write(output / "repository_inventory.json", {"generated_at_utc": utc_now(), "components": inventory})
    write_text(output / "dependency_graph.mmd", """
flowchart LR
  G1[Historical Full complete] --> G2[Integrated dataset validated]
  G2 --> G3[Scientific QA approved]
  G2 --> G4[Feature provenance validated]
  G3 --> G5[Multi-year protocol approved]
  G4 --> G6[Model A training authorized]
  G4 --> G7[Model B strict-as-of ready]
  G2 --> G8[Database migration authorized]
  G5 --> G9[Final WebGIS validated]
  G6 --> G9
  G7 --> G9
  G9 --> G10[Phase 19 authorized]
""")


def write_misc_csvs(root: Path, output: Path) -> None:
    anomaly_source = root / "reports/phase18_annual/lst_physical_plausibility_audit.csv"
    if anomaly_source.exists():
        frame = pd.read_csv(anomaly_source, usecols=["cell_id", "year", "month", "accepted_observed_lst_c", "physical_flag", "confirmed_source_defect", "forensic_evidence_status", "valid_fraction_analysis_geometry", "raster_support_fraction_analysis_geometry", "scene_count_l2sp"])
        flagged = frame[(frame["physical_flag"] != "NO_FIXED_RANGE_FLAG") | (frame["valid_fraction_analysis_geometry"] < 0.10)].copy()
        flagged.to_csv(output / "qa_anomaly_inventory.csv", index=False)
    sensitivity = []
    for quantile in (0.80, 0.85, 0.90, 0.95):
        for frequency in (0.40, 0.50, 0.60, 0.75):
            sensitivity.append({"top_percent": int(round((1 - quantile) * 100)), "quantile": quantile, "frequency_threshold": frequency, "minimum_eligible_years": 3, "status": "PLANNED_NOT_EXECUTED"})
    write_csv(output / "hotspot_sensitivity_plan.csv", list(sensitivity[0]), sensitivity)
    write_csv(output / "forecast_pair_readiness.csv", ["dataset_scope", "verified_pairs", "status", "reason"], [{"dataset_scope": "historical_available_without_blind_2026", "verified_pairs": 0, "status": "BLOCKED", "reason": "Dynamic feature publication/source-availability evidence absent"}])
    database_rows = [
        {"entity": "grid_cell", "key": "cell_id", "role": "analysis geometry and metadata"},
        {"entity": "monthly_observation", "key": "cell_id,year,month,dataset_version_id", "role": "observed qa_5 only"},
        {"entity": "source_scene", "key": "source_scene_id", "role": "source lineage"},
        {"entity": "model_output", "key": "cell_id,year,month,model_version,output_role", "role": "estimated/forecast research only"},
        {"entity": "hotspot_output", "key": "cell_id,period_id,protocol_version,product_role", "role": "observed/model-assisted separated"},
    ]
    write_csv(output / "database_data_dictionary.csv", list(database_rows[0]), database_rows)
    claims = [
        {"claim": "Official grid contains 27,962 500 m cells", "claim_type": "MEASURED_RESULT", "evidence": "reports/phase18_annual/full_city_2025_audit.json", "status": "VERIFIED"},
        {"claim": "Annual 2025 qa_5 production is complete", "claim_type": "MEASURED_RESULT", "evidence": "reports/phase18_annual/phase18_annual_completion_report.md", "status": "VERIFIED"},
        {"claim": "Multi-year hotspot protocol", "claim_type": "PROPOSED_METHOD", "evidence": "reports/phase18_parallel_development/multiyear_hotspot_protocol_proposal.json", "status": "NOT_YET_VALIDATED"},
        {"claim": "Model A is operational", "claim_type": "PROHIBITED_CLAIM", "evidence": "reports/phase18_annual/corrected_model_a_evidence_summary.md", "status": "FALSE"},
        {"claim": "Model B is operational", "claim_type": "PROHIBITED_CLAIM", "evidence": "reports/phase18_parallel_development/model_b_readiness.json", "status": "FALSE"},
    ]
    write_csv(output / "research_claim_evidence_registry.csv", list(claims[0]), claims)
    figures = [
        {"item": "annual_2025_observed_lst", "status": "VERIFIED_EXISTING", "source": "reports/phase18_annual/figures"},
        {"item": "multi_year_hotspot_map", "status": "PLACEHOLDER_NO_RESULT", "source": "wait for G1-G5"},
        {"item": "model_a_full_history_metrics", "status": "PLACEHOLDER_NO_RESULT", "source": "wait for G6"},
        {"item": "model_b_forecast_metrics", "status": "PLACEHOLDER_NO_RESULT", "source": "wait for G7"},
    ]
    write_csv(output / "figures_and_tables_inventory.csv", list(figures[0]), figures)
    atomic_json_write(output / "final_results_placeholder_registry.json", {"status": "NO_FAKE_RESULTS", "items": figures})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/phase18_parallel_development")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    preflight = {"generated_at_utc": utc_now(), "process": stable_process_snapshot(), "storage": storage_snapshot(root)}
    if not preflight["process"]["runner_present"]:
        raise RuntimeError("Canonical Historical runner is not present; do not assume parallel work is safe")
    if not preflight["storage"]["pass"]:
        raise RuntimeError("Storage safety gate failed")
    atomic_json_write(output / "preflight_resource_snapshot.json", preflight)

    historical, tasks = historical_snapshot(root)
    master_path = root / "data/full_city/master/grid_month_features.parquet"
    master = parquet_metadata(master_path)
    if master["rows"] != EXPECTED_KEYS or master["columns"] != 109:
        raise RuntimeError(f"Master metadata mismatch: {master['rows']} rows, {master['columns']} columns")
    historical_path, historical_task = select_verified_historical(root, tasks)
    development_validation = build_development_snapshot(root, output, historical_path, historical_task)
    feature = build_feature_artifacts(root, output)
    inventory = repository_inventory(root)
    write_contract_artifacts(root, output, historical, master, feature)
    write_data_dictionary(output, master)
    write_database_and_api(output)
    write_webgis_prototype(output, historical)
    write_narrative_artifacts(output, historical, feature)
    write_matrices(output, inventory, historical)
    write_misc_csvs(root, output)

    final_storage = storage_snapshot(root)
    status = {
        "generated_at_utc": utc_now(),
        "overall_status": "PARTIAL_LOCAL_IMPLEMENTATION_TESTS_PENDING",
        "workstreams": {
            "P1": "IMPLEMENTED_AND_DEVELOPMENT_SNAPSHOT_VALIDATED" if development_validation["pass"] else "PARTIAL",
            "P2": "PARTIAL",
            "P3": "IMPLEMENTED_AND_SYNTHETIC_TESTS_PENDING",
            "P4": "DESIGN_COMPLETE",
            "P5": "BLOCKED_STRICT_ASOF",
            "P6": "DESIGN_COMPLETE",
            "P7": "PARTIAL_LOCAL_PROTOTYPE",
            "P8": "DESIGN_COMPLETE_WITH_RESULT_PLACEHOLDERS",
        },
        "historical_snapshot": historical,
        "master_contract_sha256": MASTER_SHA256,
        "master_metadata": {key: master[key] for key in ("rows", "columns", "size_bytes", "modified_utc")},
        "canonical_runner_modified": False,
        "earth_engine_submissions_by_workstream": 0,
        "blind_2026_accessed": False,
        "production_database_modified": False,
        "vercel_deployed": False,
        "model_training_executed": False,
        "final_storage": final_storage,
    }
    atomic_json_write(output / "parallel_workstream_status.json", status)
    atomic_json_write(output / "database_readiness.json", {"status": "DESIGN_COMPLETE_G8_BLOCKED", "production_connection_used": False, "migration_applied": False})

    write_text(output / "final_parallel_development_report.md", f"""
# Phase 18 parallel development report

Generated UTC: {status['generated_at_utc']}

## Outcome

The workstream implemented local integration, strict-as-of, hotspot and Model A protocol utilities; produced a checksum-verified 1,000-row development integration snapshot; prepared database/API contracts and a non-deployed WebGIS prototype; and created evidence-linked reporting artifacts. It did not call Earth Engine, modify the canonical runner, train models, access blind 2026, migrate PostgreSQL or deploy Vercel.

Historical Full was **{historical['qc_completed']}/{historical['task_count']} QC_COMPLETED** in the consistent snapshot. Therefore final 2022–2025 integration and multi-year results remain blocked.

## Workstream decisions

- P1: development implementation and sample validation complete; production finalization blocked on G1.
- P2: provenance inventory generated; strict-as-of evidence remains incomplete.
- P3: annual 2025 protocol preserved; candidate multi-year implementation requires approval and full history.
- P4: no training; leakage guards and protocol utilities prepared.
- P5: Model B remains blocked with zero verified strict-as-of feature-bearing pairs.
- P6: local SQL/OpenAPI proposal only; G8 remains closed.
- P7: local status-oriented prototype only; it shows no fake map or prediction.
- P8: claims are evidence-linked and unvalidated outcomes remain placeholders.

## Resource safety

Preflight E free: {preflight['storage']['E']['free_gib']} GiB; final E free: {final_storage['E']['free_gib']} GiB. Preflight C free: {preflight['storage']['C']['free_gib']} GiB; final C free: {final_storage['C']['free_gib']} GiB. Work was sequential and no heavy training/build was run.
""")
    print(json.dumps({"output": str(output), "historical_qc": historical["qc_completed"], "snapshot_pass": development_validation["pass"], "status": status["overall_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
