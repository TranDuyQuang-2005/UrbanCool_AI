"""Create the Phase 18 resume hand-off after independent data materialization.

This script is deliberately local-only.  It refuses to report completion until
the frozen 104-task registry and the 55,924-row two-period dataset are complete.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_scaleup"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
REVISION_ID = "PHASE18_FULL_CITY_RESUME_2026_11_26"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    generated = datetime.now(timezone.utc).isoformat()
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")

    registry = load(OUT / "full_city_two_period_task_registry.json")
    tasks = registry["tasks"]
    if len(tasks) != 104 or any(task["status"] != "QC_COMPLETED" for task in tasks):
        raise RuntimeError("Cannot finalize: all 104 frozen tasks are not QC_COMPLETED")
    usage = load(OUT / "staged_execution_resource_usage.json")
    if usage.get("revision_id") != REVISION_ID or usage.get("terminal_attempts") != 101:
        raise RuntimeError("Cannot finalize: revised execution accounting is incomplete")
    if usage.get("active_attempts") or usage.get("terminal_attempts_missing_eecu"):
        raise RuntimeError("Cannot finalize: active attempt or missing EECU metadata remains")

    dataset_path = OUT / "full_city_two_period_observed_lst.parquet"
    frame = pd.read_parquet(dataset_path)
    if len(frame) != 55924 or frame.cell_id.nunique() != 27962:
        raise RuntimeError("Final dataset cardinality is not 55,924 / 27,962")
    if frame.duplicated(["cell_id", "year", "month"]).any():
        raise RuntimeError("Duplicate logical key in final dataset")
    if set(frame.month.unique()) != {2, 9}:
        raise RuntimeError("Unauthorized month in final dataset")

    audit = load(OUT / "full_city_two_period_audit.json")
    total_resource = load(OUT / "full_city_two_period_resource_usage.json")
    comparison = pd.read_csv(OUT / "full_city_vs_2000_tranche_coverage.csv")
    transitions = pd.read_csv(OUT / "full_city_two_period_transition_matrix.csv")
    clusters = pd.read_csv(OUT / "full_city_missingness_cluster_audit.csv")
    model_b = load(ROOT / "reports" / "phase18_continuation" / "model_b_strict_asof_remediation.json")
    revision_audit = load(OUT / "resource_gate_revision_audit.json")
    independent_path = OUT / "independent_resume_validation.json"
    independent = load(independent_path) if independent_path.exists() else None
    validation_summary = (
        f"**{independent['status']} ({independent['checks_passed']}/{independent['checks_total']} checks)**"
        if independent else "pending the separate independent validator run"
    )
    old_gate = OUT / "full_city_two_period_resource_gate_audit.json"
    if sha256(old_gate) != revision_audit["original_gate_sha256_preserved"]:
        raise RuntimeError("Historical resource-gate audit was modified")

    required = [
        OUT / "revised_resource_policy.json",
        OUT / "resource_gate_revision_audit.json",
        OUT / "full_city_two_period_task_registry.json",
        OUT / "staged_execution_resource_usage.json",
        dataset_path,
        OUT / "full_city_two_period_coverage.csv",
        OUT / "full_city_two_period_transition_matrix.csv",
        OUT / "full_city_missingness_audit.csv",
        OUT / "full_city_missingness_cluster_audit.csv",
        OUT / "full_city_observed_hotspot_monthly.parquet",
        OUT / "model_a_full_city_evaluation_protocol.json",
        OUT / "remaining_46_months_resource_estimate.json",
    ]
    for month in (2, 9):
        required.extend([
            OUT / "figures" / f"observed_lst_2025{month:02d}_full_city.png",
            OUT / "figures" / f"observed_missingness_2025{month:02d}_full_city.png",
            OUT / "figures" / f"observed_relative_hotspot_2025{month:02d}_full_city.png",
        ])
    missing_files = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing_files:
        raise RuntimeError(f"Required outputs missing: {missing_files}")

    inventory = {
        str(path.relative_to(ROOT)): {
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in required
    }
    dump(OUT / "phase18_scaleup_resume_output_inventory.json", {
        "status": "COMPLETE_HASHED_OUTPUT_SET",
        "generated_at_utc": generated,
        "artifacts": inventory,
    })

    full_city_rows = comparison[comparison.support.eq("FULL_CITY")].sort_values("month")
    tranche_rows = comparison[comparison.support.eq("EXISTING_2000_CELL_TRANCHE")].sort_values("month")
    transition_text = ", ".join(
        f"{row.target_transition}={int(row.cell_month_count):,}"
        for row in transitions.itertuples(index=False)
    )
    cluster_summary = []
    for month in (2, 9):
        month_clusters = clusters[clusters.month.eq(month)]
        cluster_summary.append({
            "month": month,
            "components": int(len(month_clusters)),
            "largest_component": int(month_clusters.missing_cell_count.max()) if len(month_clusters) else 0,
        })

    report = f"""# Phase 18 full-city scale-up resume report

Generated: {generated}

## Final decision

**FULL_CITY_TWO_PERIOD_OBSERVATION_COMPLETED**

The frozen February/September 2025 `qa_5` execution is complete for all 27,962 approved cells. The result contains **55,924 unique cell-month slots**: 51,924 newly processed rows plus 4,000 exact reused rows. Logical completeness does not imply valid LST in every slot; actual null observations remain null.

## Execution and resource control

- Frozen manifest: 104 logical tasks; QC completed: 104; remaining: 0.
- Historical tasks reused without rerun: 3; newly executed under revision: 101.
- Additional attempts: {usage['attempts_submitted']}; retries: {usage['attempts_submitted'] - 101}; active: 0.
- Reported additional EECU: **{usage['reported_additional_eecu_s']:.3f} / 505.000 EECU-s**; remaining approved budget: **{usage['remaining_additional_budget_eecu_s']:.3f} EECU-s**.
- Stage 1: {usage['stage1_terminal_attempts']} sequential tasks, **{usage['stage1_reported_eecu_s']:.3f} / 50.000 EECU-s**.
- Maximum revised-attempt EECU: **{usage['maximum_attempt_eecu_s']:.3f} / 5.000 EECU-s**.
- Total measured 104-task usage, including the historical three: **{total_resource['batch_eecu_usage_seconds']:.3f} EECU-s**.
- February task EECU: sum **{total_resource['per_month_distribution']['2']['sum_eecu_s']:.3f}**, median **{total_resource['per_month_distribution']['2']['median_eecu_s']:.3f}**, p95 **{total_resource['per_month_distribution']['2']['p95_eecu_s']:.3f}**, max **{total_resource['per_month_distribution']['2']['max_eecu_s']:.3f}**.
- September task EECU: sum **{total_resource['per_month_distribution']['9']['sum_eecu_s']:.3f}**, median **{total_resource['per_month_distribution']['9']['median_eecu_s']:.3f}**, p95 **{total_resource['per_month_distribution']['9']['p95_eecu_s']:.3f}**, max **{total_resource['per_month_distribution']['9']['max_eecu_s']:.3f}**.
- Downloaded bytes for all 104 task outputs: {total_resource['download_bytes']:,}.

The earlier resource-gate artifact remains byte-for-byte preserved (SHA-256 `{revision_audit['original_gate_sha256_preserved']}`). Thresholds were stop-submission gates; no threshold increase was made.

## Observed target and coverage

- Accepted observed `qa_5` targets: **{audit['accepted']:,}**.
- Missing/insufficient-support slots: **{audit['missing']:,}**.
- Overall observed coverage: **{audit['coverage']:.3%}**.
- February full-city coverage: **{full_city_rows.iloc[0].coverage:.3%}** versus 2,000-cell tranche **{tranche_rows.iloc[0].coverage:.3%}**.
- September full-city coverage: **{full_city_rows.iloc[1].coverage:.3%}** versus 2,000-cell tranche **{tranche_rows.iloc[1].coverage:.3%}**.
- Target transitions: {transition_text}.
- Missingness clusters (4-neighbour): February {cluster_summary[0]['components']} components, largest {cluster_summary[0]['largest_component']} cells; September {cluster_summary[1]['components']} components, largest {cluster_summary[1]['largest_component']} cells.

Coverage tables stratify month, former region, spatial block, boundary category, surface proxy, Dynamic World proxy availability and historical missingness. Null targets were not imputed, winsorized or converted to non-hotspots.

## Observed hotspot semantics

Monthly relative top-10% rankings were calculated independently for February and September on eligible observed support only. Missing observations have `relative_hotspot = NA`. No two-month persistent-hotspot claim is made, and no modeled temperature is presented as observed.

## Model readiness

No model was trained in this resume execution. The future Model A protocol covers isolated gaps, contiguous blocks, large regions, sparse and near-zero support, wet/dry conditions, distance-to-nearest-observation, uncertainty and abstention, with hidden targets excluded from neighbor features. Existing conclusions remain unchanged: Model A2 MAE 1.874 C does not outperform IDW 1.862 C, and its large-gap MAE is 4.645 C.

Model B remains in scope but blocked for strict as-of work: verified feature-bearing pairs = **{model_b['verified_feature_bearing_pairs']}**. No publication timestamp was fabricated and no checkpoint was replaced.

The 46-month resource estimate is roadmap-only. No additional historical task, blind-2026 access, Phase 19 execution, database update or website deployment occurred.

## Validation

Independent validation: {validation_summary}. Details are recorded in `independent_resume_validation.json`. Artifact hashes are recorded in `phase18_scaleup_resume_output_inventory.json`.
"""
    (OUT / "phase18_scaleup_resume_report.md").write_text(report, encoding="utf-8")

    readiness = f"""# Updated project readiness — Phase 18 full-city resume

Generated: {generated}

| Workstream | Status | Evidence |
|---|---|---|
| Feb/Sep 2025 full-city observed scale-up | COMPLETE | 104/104 tasks QC; 55,924 unique slots; 27,962 cells |
| Observed `qa_5` target support | COMPLETE_WITH_REAL_MISSINGNESS | {audit['accepted']:,} accepted; {audit['missing']:,} missing; {audit['coverage']:.3%} coverage |
| Monthly relative hotspot | READY_FOR_TWO_PERIOD_RESEARCH | Separate Feb/Sep observed-support rankings; missing remains NA |
| Persistent hotspot | NOT_CLAIMED | Two months are insufficient for persistence |
| Model A1 | RESEARCH_NOT_OPERATIONAL | Existing MAE 5.051 C versus seasonal baseline 4.644 C |
| Model A2 | RESEARCH_PROMISING_NOT_OPERATIONAL | Existing MAE 1.874 C versus IDW 1.862 C; large-gap MAE 4.645 C |
| Model A full-city evaluation | PROTOCOL_READY_NOT_EXECUTED | Frozen local masking/evaluation protocol; no training in this execution |
| Model B retrospective | RESEARCH_ONLY | Preserved; no retraining |
| Model B strict as-of | BLOCKED | Zero verified feature-bearing pairs |
| Remaining 46 months | ROADMAP_ONLY | Estimate prepared; not authorized or submitted |
| Phase 19 | NOT_STARTED | Outside authorization |

Final execution status: **FULL_CITY_TWO_PERIOD_OBSERVATION_COMPLETED**. The final UrbanCool AI objective remains unchanged: 27,962 cells, Model A, Model B, persistent-hotspot research and uncertainty-aware WebGIS.
"""
    (OUT / "updated_project_readiness.md").write_text(readiness, encoding="utf-8")
    print(json.dumps({
        "status": "FULL_CITY_TWO_PERIOD_OBSERVATION_COMPLETED",
        "rows": len(frame),
        "cells": int(frame.cell_id.nunique()),
        "accepted": audit["accepted"],
        "missing": audit["missing"],
        "additional_eecu_s": usage["reported_additional_eecu_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
