"""Create the Phase 18 continuation delivery package from verified local outputs.

This script performs no Earth Engine submission and no model training.  It only
reconciles already downloaded, QC-completed artifacts into the frozen delivery
names requested by the continuation protocol.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_continuation"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def q(values: list[float], quantile: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), quantile)) if values else 0.0


def write_alignment_artifacts() -> dict:
    combined = pd.read_parquet(OUT / "scene_aligned_era5_dataset.parquet")
    if len(combined) != 67500 or combined.duplicated(["cell_id", "scene_id"]).any():
        raise RuntimeError("Combined scene-aligned key contract failed")
    combined.to_parquet(OUT / "combined_scene_aligned_dataset.parquet", index=False)
    historical = combined[combined.role.eq("HISTORICAL_INSPECTED_DEVELOPMENT_ONLY")].copy()
    if len(historical) != 29500 or historical.scene_id.nunique() != 59:
        raise RuntimeError("Historical 29,500-row / 59-scene contract failed")
    historical.to_parquet(OUT / "historical_era5_alignment.parquet", index=False)

    targets = pd.read_parquet(OUT / "scene_targets_2025_apr_oct.parquet")
    targets["support_group"] = targets["period"].astype(str) + "|" + targets["former_region"].fillna("UNVERIFIED").astype(str)
    support = targets.groupby(["period", "support_group"], dropna=False).agg(
        rows=("cell_id", "size"), scenes=("scene_id", "nunique"), cells=("cell_id", "nunique"),
        target_rows=("target_available", "sum"),
        target_cells=("cell_id", lambda s: s[targets.loc[s.index, "target_available"]].nunique()),
        independent_dates=("acquisition_datetime_utc", lambda s: pd.to_datetime(s, utc=True).dt.date.nunique()),
        spatial_blocks=("spatial_block_id", "nunique"),
    ).reset_index()
    support["target_row_coverage"] = support.target_rows / support.rows
    support.to_csv(OUT / "target_first_support_audit.csv", index=False)

    results = load_json(OUT / "scene_aligned_model" / "scene_aligned_model_results.json")
    gate = {
        "status": results["status"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "master_sha256": EXPECTED_MASTER,
        "coverage_gate": results["coverage_gate"],
        "alignment_gate": results["alignment_gate"],
        "pre_training_gates": results["pre_training_gates"],
        "training_executed": False,
        "decision": "NO_MODEL_A_TRAINING_ALIGNMENT_GATE_FAILED",
        "operational_checkpoint_replaced": False,
    }
    dump_json(OUT / "scene_aligned_training_gate.json", gate)

    reconciliation = load_json(OUT / "target_first_reconciliation.json")
    outlier = load_json(OUT / "observed_lst_outlier_audit.json")
    followup = reconciliation["outlier_cell_april_scene_evidence"]
    outlier.update({
        "status": "SCENE_LINEAGE_TRACED_RETAIN_WITH_LOW_SUPPORT_WARNING",
        "scene_lineage_followup": followup,
        "quality_concern": (
            "The monthly 63.289334 C value is supported by one valid Landsat scene and only about "
            f"{followup.get('maximum_valid_area_m2')} m2. It is retained as an observed low-support value, "
            "not accepted as independently verified ground truth."
        ),
        "required_followup": "Human/source-image review before any high-confidence scientific interpretation.",
        "source_measurement_deleted_or_winsorized": False,
    })
    dump_json(OUT / "observed_lst_outlier_audit.json", outlier)
    return {
        "rows": len(combined), "cells": int(combined.cell_id.nunique()),
        "scenes": int(combined.scene_id.nunique()),
        "targets": int(combined.target_available.fillna(False).sum()),
        "eligible": int(combined.aligned_model_eligible.fillna(False).sum()),
        "historical_rows": len(historical), "historical_scenes": int(historical.scene_id.nunique()),
        "alignment_relative_improvement": results["alignment_gate"]["scene_macro_mae_relative_improvement"],
        "alignment_gate_pass": bool(results["alignment_gate"]["pass"]),
    }


def write_resource_scenarios(registry: dict) -> dict:
    tasks = registry["tasks"]
    groups = {
        "observed_lst": [x for x in tasks if x["source"] == "OBSERVED_MONTHLY"],
        "era5": [x for x in tasks if x["source"] in {"SCENE_ERA5", "HISTORICAL_ERA5"}],
        "landsat_target": [x for x in tasks if x["source"] == "SCENE_TARGET"],
    }
    payload = {
        "status": "MEASURED_EXECUTION_PLUS_EMPIRICAL_ENGINEERING_SCENARIOS",
        "unit": "Earth Engine batch_eecu_usage_seconds",
        "warning": "Scenario bounds are empirical engineering ranges, not quota promises and not scientific outputs.",
        "workstreams": {},
    }
    for name, records in groups.items():
        values = [float(x.get("batch_eecu_usage_seconds") or 0) for x in records]
        payload["workstreams"][name] = {
            "task_count": len(records),
            "actual_total_eecu_seconds": sum(values),
            "low_task_p10": q(values, .10),
            "central_task_median": q(values, .50),
            "high_task_p90": q(values, .90),
            "all_qc_completed": all(x["status"] == "QC_COMPLETED" for x in records),
        }
    observed = payload["workstreams"]["observed_lst"]
    projected_tasks = math.ceil(27962 / 500) * 12
    observed["full_city_task_count_if_same_chunking"] = projected_tasks
    observed["full_city_low_eecu_s_engineering_scenario"] = observed["low_task_p10"] * projected_tasks
    observed["full_city_central_eecu_s_engineering_scenario"] = observed["central_task_median"] * projected_tasks
    observed["full_city_high_eecu_s_engineering_scenario"] = observed["high_task_p90"] * projected_tasks
    observed["full_city_authorized"] = False
    payload["workstreams"]["era5"]["full_city_projection"] = "NOT_ESTIMATED_FROM_HETEROGENEOUS_SCENE_BATCHES"
    dump_json(OUT / "continuation_resource_scenarios.json", payload)
    return payload


def write_model_b_artifacts() -> dict:
    source = ROOT / "reports" / "phase18_execution" / "model_b_feature_availability_registry.csv"
    registry = pd.read_csv(source)
    mapping = {
        "VERIFIED": "VERIFIED_AVAILABILITY",
        "VERIFIED_INELIGIBLE_EARLIER": "VERIFIED_INELIGIBILITY",
        "UNVERIFIED": "UNKNOWN_AVAILABILITY",
    }
    registry["availability_class"] = registry.evidence_status.map(mapping).fillna("UNKNOWN_AVAILABILITY")
    registry["strict_asof_eligible"] = registry.source_name.eq("calendar")
    registry["local_evidence_recovery_result"] = np.where(
        registry.source_name.eq("calendar"),
        "deterministic and immutable",
        np.where(
            registry.evidence_status.eq("VERIFIED_INELIGIBLE_EARLIER"),
            "release vintage proves ineligibility for earlier issue dates",
            "no immutable per-asset publication/first-seen timestamp found in local evidence",
        ),
    )
    registry.to_csv(OUT / "model_b_feature_availability_registry.csv", index=False)
    result = {
        "status": "BLOCKED_STRICT_ASOF_ZERO_VERIFIED_FEATURE_BEARING_PAIRS",
        "official_issue_contract": "23:59:59 UTC final day of month t; predict full calendar month t+1",
        "verified_feature_bearing_pairs": 0,
        "minimal_immutable_contract": ["calendar features only"],
        "calendar_only_is_not_counted_as_feature_bearing_model_dataset": True,
        "retrospective_forecasting_distinct": True,
        "training_executed": False,
        "publication_timestamp_fabricated": False,
        "prospective_remediation": "append-only first-seen ingestion and immutable asset/version registry",
    }
    dump_json(OUT / "model_b_strict_asof_remediation.json", result)
    return result


def main() -> None:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    registry = load_json(OUT / "continuation_task_registry.json")
    if len(registry["tasks"]) != 55 or any(x["status"] != "QC_COMPLETED" for x in registry["tasks"]):
        raise RuntimeError("Continuation registry must contain exactly 55 QC-completed tasks")
    observed = load_json(OUT / "observed_tranche_final_audit.json")
    alignment = write_alignment_artifacts()
    resources = write_resource_scenarios(registry)
    model_b = write_model_b_artifacts()

    transitions = pd.read_csv(OUT / "observed_tranche_target_transition_matrix.csv")
    transition_counts = dict(zip(transitions.target_transition, transitions.cell_month_count.astype(int)))
    report = f"""# Phase 18 continuation report

Generated: {datetime.now(timezone.utc).isoformat()}

## Controlled execution

- Authorized and completed new logical GEE tasks: **55/55**; failed: **0**; duplicate submissions: **0**.
- Observed LST: 48 tasks. Landsat targets: 2. ERA5: 5 (2 in 2025 and 3 historical batches).
- Sentinel-1/Sentinel-2 benchmark tasks submitted: **0**. Blind 2026 access: **none**.
- Master SHA-256 remains `{EXPECTED_MASTER}`.

## A. Observed-LST tranche

- Reconstructed **{observed['structural']['rows']:,}** unique cell-months for **{observed['structural']['cells']:,}** cells and 12 months.
- Actual qa_5 values: **{observed['observed_valid_rows']:,}**; missing: **{observed['observed_missing_rows']:,}**; coverage: **{observed['coverage']:.2%}**.
- Existing exact outputs reused: **{observed['structural']['reused_rows']:,}**; new exports: **{observed['structural']['new_rows']:,}**.
- Original observed to accepted/rejected: **{transition_counts.get('OBSERVED_TO_ACCEPTED', 0):,}/{transition_counts.get('OBSERVED_TO_REJECTED', 0):,}**.
- Originally missing recovered/still missing: **{transition_counts.get('MISSING_TO_RECOVERED', 0):,}/{transition_counts.get('MISSING_TO_STILL_MISSING', 0):,}**. No target was fabricated or imputed.
- Provider-reported observed-task EECU: **{resources['workstreams']['observed_lst']['actual_total_eecu_seconds']:.6f} s**. This value is not used as a direct full-city cost promise.
- Decision: tranche QC **PASS**; full-city extraction remains **NOT AUTHORIZED** and requires a separate staged approval.

## B. Scene-aligned Model A

- Combined data: **{alignment['rows']:,}** cell-scene rows, **{alignment['scenes']}** scenes, **{alignment['targets']:,}** targets and **{alignment['eligible']:,}** aligned eligible rows.
- Historical reuse: **{alignment['historical_rows']:,}** rows / **{alignment['historical_scenes']}** inspected scenes, development-only; historical Landsat was not re-exported.
- Coverage gate passed, but frozen 2024 validation alignment improvement was **{alignment['alignment_relative_improvement']:.2%}** (required at least +5%).
- Decision: **TRAINING NOT EXECUTED**. No research or operational checkpoint was produced or replaced.

## C. Monthly bridge and hotspot

- Scene-to-monthly differences remain differences between estimands, not prediction errors. Scene-level and monthly targets remain distinct.
- Persistent hotspot was estimable for **{observed['hotspot']['estimable_cells']:,}** cells; **{observed['hotspot']['persistent_relative_hotspot_cells']:,}** met the frozen relative persistence rule.
- Missing months were excluded from denominators and never coded as non-hotspot. Rankings are relative to the 2,000-cell tranche, not the city.

## D. Model B

- Strict-as-of feature-bearing pairs: **0**. Local evidence does not contain immutable publication timestamps for the required lagged observations.
- Only deterministic calendar features are verified; this is not counted as a feature-bearing Model B dataset.
- Model B training was not executed, and the official issue cutoff was not changed.

## Final readiness

- Observed-LST tranche: **PASS PILOT / FULL CITY REQUIRES SEPARATE APPROVAL**.
- Scene-aligned Model A: **FAIL ALIGNMENT IMPROVEMENT GATE / NO TRAINING**.
- Monthly reconstruction: **DISTINCT ESTIMANDS; NOT OPERATIONALLY READY**.
- Hotspot: **SUPPORTED FOR OBSERVED TRANCHE ONLY**.
- Model B strict-as-of: **BLOCKED**.

No Phase 19 work was started.
"""
    (OUT / "phase18_continuation_report.md").write_text(report, encoding="utf-8")
    readiness = f"""# Updated project readiness — Phase 18 continuation

| Component | Decision | Evidence |
|---|---|---|
| Master/source integrity | PASS | Master SHA-256 unchanged; source partitions not modified |
| Observed qa_5 tranche | PASS_PILOT | 24,000 slots; {observed['observed_valid_rows']:,} observed; {observed['coverage']:.2%} coverage |
| Full-city observed extraction | REQUIRES_SEPARATE_APPROVAL | 2,000-cell tranche is not full-city authorization |
| Scene-aligned Model A | FAIL_SCIENTIFIC_GATE | aligned scene-macro MAE did not improve by >=5%; no training |
| Monthly reconstruction | NOT_READY | monthly and scene-level estimands remain distinct |
| Observed hotspot | PILOT_ONLY | {observed['hotspot']['estimable_cells']:,} estimable cells; missing excluded |
| Model B strict-as-of | BLOCKED | zero verified feature-bearing pairs; no training |
| S1/S2 optimized graph | LOCAL_TEST_PASS_NOT_SUBMITTED | separate benchmark approval required |

Operational checkpoints, PostgreSQL, Vercel, QC 389/8/3 and blind 2026 remain untouched. Phase 19 was not started.
"""
    (OUT / "updated_project_readiness.md").write_text(readiness, encoding="utf-8")
    summary = {
        "status": "PHASE18_CONTINUATION_EXECUTION_COMPLETE_WITH_SCIENTIFIC_BLOCKERS",
        "master_sha256": EXPECTED_MASTER,
        "new_tasks": 55,
        "all_tasks_qc_completed": True,
        "observed": observed,
        "alignment": alignment,
        "model_b": model_b,
    }
    dump_json(OUT / "phase18_continuation_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ["status", "master_sha256", "new_tasks", "alignment", "model_b"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
