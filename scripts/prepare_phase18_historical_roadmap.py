"""Create the non-executing 2022-2024 historical observation roadmap."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
GRID = ROOT / "data" / "spatial" / "hcm_2025_grid_500m.parquet"
REGISTRY = OUT / "full_city_2025_task_registry.json"
USAGE = OUT / "full_city_2025_resource_usage.json"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
PHASE17_TARGETS = ROOT / "reports" / "phase17_data_recovery" / "pilot_target_quality.parquet"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def hash_values(values) -> str:
    return hashlib.sha256("\n".join(str(value) for value in values).encode("utf-8")).hexdigest().upper()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def main() -> None:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    annual_registry = load(REGISTRY)
    if len(annual_registry["tasks"]) != 520 or any(task["status"] != "QC_COMPLETED" for task in annual_registry["tasks"]):
        raise RuntimeError("Actual annual resource evidence is required for the historical roadmap")
    usage = load(USAGE)
    attempts = [attempt for task in annual_registry["tasks"] for attempt in task.get("attempt_history", [])]
    eecu = np.asarray([
        float(attempt["batch_eecu_usage_seconds"])
        for attempt in attempts if attempt.get("batch_eecu_usage_seconds") is not None
    ])
    duration = np.asarray([
        float(attempt["duration_ms"]) / 1000.0
        for attempt in attempts if attempt.get("duration_ms") is not None
    ])
    if len(eecu) < 520:
        raise RuntimeError("Annual EECU evidence is incomplete")

    official_ids = sorted(pd.read_parquet(GRID, columns=["cell_id"]).cell_id.astype(str).unique())
    if len(official_ids) != 27962:
        raise RuntimeError("Official cell universe mismatch")
    chunks = [official_ids[index:index + 500] for index in range(0, len(official_ids), 500)]
    tasks = []
    for year in (2022, 2023, 2024):
        for month in range(1, 13):
            for chunk_index, cell_ids in enumerate(chunks):
                tasks.append({
                    "task_key": f"P18HIST_OBS_{year}{month:02d}_C{chunk_index:03d}",
                    "year": year,
                    "month": month,
                    "chunk_index": chunk_index,
                    "cell_count_contract": len(cell_ids),
                    "cell_ids": cell_ids,
                    "cell_ids_sha256": hash_values(cell_ids),
                    "status": "PROPOSED_NOT_AUTHORIZED_NOT_SUBMITTED",
                })
    if len(tasks) != 2016:
        raise RuntimeError("Historical 36-month task count must be exactly 2,016")

    phase17 = pd.read_parquet(PHASE17_TARGETS)
    phase17["cell_id"] = phase17.cell_id.astype(str)
    phase17_keys = phase17.dropna(subset=["year", "month"])
    candidate_checks = {
        "rows": len(phase17),
        "unique_keys": int(phase17_keys.drop_duplicates(["cell_id", "year", "month"]).shape[0]),
        "qa5_rows": int(phase17.qa_profile.eq("qa_5").sum()),
        "accepted_targets": int(phase17.accepted_observed_lst_c.notna().sum()),
        "years": sorted(phase17_keys.year.astype(int).unique().tolist()),
        "official_cells_only": bool(set(phase17.cell_id).issubset(set(official_ids))),
        "boundary_clipped_area_present": bool(pd.to_numeric(phase17.analysis_geometry_area_m2, errors="coerce").gt(0).all()),
        "geometry_hash_present": "analysis_geometry_hash" in phase17.columns,
        "scene_lineage_present": "scene_ids" in phase17.columns or "product_ids" in phase17.columns,
        "monthly_reducer_metadata_present": "aggregation" in phase17.columns,
        "processing_version_present": "processing_versions" in phase17.columns,
    }
    exact_reuse_confirmed = all([
        candidate_checks["rows"] == 8000,
        candidate_checks["unique_keys"] == 8000,
        candidate_checks["qa5_rows"] == 8000,
        candidate_checks["official_cells_only"],
        candidate_checks["boundary_clipped_area_present"],
        candidate_checks["geometry_hash_present"],
        candidate_checks["scene_lineage_present"],
        candidate_checks["monthly_reducer_metadata_present"],
        candidate_checks["processing_version_present"],
    ])
    observed_monthly_qa5_reuse_rows = 8000 if exact_reuse_confirmed else 0
    dump(OUT / "historical_existing_qa5_reuse_audit.json", {
        "status": "PASS_EXACT_REUSE" if exact_reuse_confirmed else "CANDIDATE_NOT_EXACTLY_REUSABLE_WITHOUT_PROVENANCE_RECONCILIATION",
        "generated_at_utc": now(),
        "source": str(PHASE17_TARGETS.relative_to(ROOT)),
        "source_sha256": sha256(PHASE17_TARGETS),
        "checks": candidate_checks,
        "candidate_logical_rows": 8000,
        "candidate_accepted_qa5_targets_for_research": candidate_checks["accepted_targets"],
        "exact_full_city_observation_rows_reused": observed_monthly_qa5_reuse_rows,
        "decision": "The 8,000 Phase-17 qa_5 rows remain valid development evidence, but missing geometry hash, scene lineage, reducer and processing metadata prevent silent exact reuse in the future full-city observation product.",
    })
    manifest = {
        "status": "ROADMAP_ONLY_NOT_AUTHORIZED_NOT_SUBMITTED",
        "generated_at_utc": now(),
        "phase": 18,
        "years": [2022, 2023, 2024],
        "months": 36,
        "official_cells": 27962,
        "expected_logical_rows": 1006632,
        "compatible_existing_monthly_qa5_rows": observed_monthly_qa5_reuse_rows,
        "candidate_existing_qa5_rows_pending_exact_provenance_reconciliation": 8000,
        "candidate_accepted_qa5_targets_for_research": candidate_checks["accepted_targets"],
        "remaining_logical_rows": 1006632 - observed_monthly_qa5_reuse_rows,
        "maximum_batch_size": 500,
        "proposed_tasks": len(tasks),
        "qa_profile": "qa_5",
        "tasks": tasks,
        "submitted": False,
        "seasonal_canary_plan": "at least one dry and one wet month per year, spatially separated chunks, before bulk execution",
        "stop_conditions": [
            "separate user authorization absent", "master or qa_5 contract changes",
            "per-task/resource budget exceeded", "quota unavailable", "output QC failure",
            "duplicate remote task or asset", "resource metadata unavailable",
        ],
    }
    manifest_path = OUT / "historical_36_month_manifest.json"
    dump(manifest_path, manifest)

    new_rows = sum(int(task.get("row_count") or 0) for task in annual_registry["tasks"])
    download_bytes = sum(int(task.get("download_bytes") or 0) for task in annual_registry["tasks"])
    runtime_low = float(np.quantile(duration, .10) * len(tasks)) if len(duration) else None
    runtime_central = float(np.quantile(duration, .50) * len(tasks)) if len(duration) else None
    runtime_high = float(np.quantile(duration, .90) * len(tasks)) if len(duration) else None
    estimate = {
        "status": "ROADMAP_ONLY_NOT_AUTHORIZED_NOT_SUBMITTED",
        "generated_at_utc": now(),
        "manifest_sha256": sha256(manifest_path),
        "basis": {
            "annual_attempts": len(eecu),
            "annual_reported_eecu_s": float(eecu.sum()),
            "annual_rows_downloaded": new_rows,
            "annual_download_bytes": download_bytes,
        },
        "historical_tasks": len(tasks),
        "historical_rows": 1006632,
        "eecu_scenarios": {
            "low": float(np.quantile(eecu, .10) * len(tasks)),
            "central": float(np.quantile(eecu, .50) * len(tasks)),
            "high": float(np.quantile(eecu, .90) * len(tasks)),
            "maximum_observed_unit_projection": float(eecu.max() * len(tasks)),
        },
        "runtime_seconds_sequential_equivalent": {"low": runtime_low, "central": runtime_central, "high": runtime_high},
        "runtime_seconds_at_concurrency_three_idealized": {
            "low": runtime_low / 3 if runtime_low is not None else None,
            "central": runtime_central / 3 if runtime_central is not None else None,
            "high": runtime_high / 3 if runtime_high is not None else None,
            "interpretation": "idealized lower bound; queueing, retries and downloads are not included",
        },
        "download_bytes_central_linear_projection": int(download_bytes / new_rows * 1006632) if new_rows else None,
        "required_before_execution": [
            "separate authorization", "historical seasonal canaries", "quota refresh",
            "staged stop-submission ceilings", "duplicate prevention", "no blind 2026",
        ],
    }
    dump(OUT / "historical_36_month_resource_estimate.json", estimate)

    strict = load(ROOT / "reports" / "phase18_continuation" / "model_b_strict_asof_remediation.json")
    dump(OUT / "model_b_availability_readiness.json", {
        "status": "BLOCKED_STRICT_ASOF_RESEARCH_REMAINS_IN_SCOPE",
        "generated_at_utc": now(),
        "verified_feature_bearing_pairs": strict["verified_feature_bearing_pairs"],
        "training_executed": False,
        "retrospective_failures_preserved": True,
        "required": [
            "verified feature publication and ingestion timestamps", "forecast issue cutoff",
            "lagged qa_5 observations", "seasonal climatology", "strict chronological validation",
            "prospective availability registry",
        ],
        "assumed_delays_not_verified_evidence": True,
        "historical_availability_fabricated": False,
    })
    print(json.dumps({
        "status": manifest["status"], "tasks": len(tasks), "rows": 1006632,
        "eecu_scenarios": estimate["eecu_scenarios"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
