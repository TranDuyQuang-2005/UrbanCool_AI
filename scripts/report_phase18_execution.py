"""Build the Phase 18 execution report and readiness documents from real artifacts."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_execution"
PREP = ROOT / "reports" / "phase18_preparation"


def load(name, base=OUT):
    return json.loads((base / name).read_text(encoding="utf-8"))


def sha_payload(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest().upper()


def main() -> None:
    observed = pd.read_parquet(OUT / "observed_canary_monthly.parquet")
    scene = pd.read_parquet(OUT / "scene_aligned_dataset.parquet")
    obs_ready = load("observed_canary_readiness.json")
    resource = load("scene_aligned_resource_usage.json")
    gate = load("scene_aligned_training_gate.json")
    bridge = load("scene_to_monthly_bridge_readiness.json")
    valid = load("independent_execution_validation.json")
    preflight = load("earth_engine_preflight.json")
    landcover = load("landcover_proxy_audit.json")
    modelb = load("model_b_strict_asof_remediation.json")

    month = observed.groupby("month").agg(rows=("cell_id", "size"), accepted=("qa5_accepted", "sum"))
    month["coverage_pct"] = month.accepted / month.rows * 100
    region = observed.groupby("former_region").agg(rows=("cell_id", "size"), accepted=("qa5_accepted", "sum"))
    region["coverage_pct"] = region.accepted / region.rows * 100
    sr = scene.groupby(["period", "former_region"]).agg(slots=("cell_id", "size"), target_rows=("target_available", "sum"), common_rows=("common_model_eligible", "sum"))

    sampling = load("scene_aligned_sampling_manifest.json", PREP)
    historical = {
        "status": "PROPOSED_NOT_SUBMITTED_REQUIRES_SEPARATE_APPROVAL_AND_COST_REDESIGN",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Retrieve aligned ERA5/S1/S2 predictors for 59 already-inspected 2022-2024 scene targets; development evidence only, not project-blind evaluation.",
        "cells": 500,
        "cell_ids_sha256": sha_payload(sorted(str(x["cell_id"]) for x in sampling["existing_cells"])),
        "scenes": 59,
        "scene_ids_sha256": sha_payload(sorted(str(x["scene_id"]) for x in sampling["existing_scenes"])),
        "scene_records": sampling["existing_scenes"],
        "sources_requested": ["ERA5-Land Hourly", "Sentinel-1 GRD", "Sentinel-2 SR Harmonized"],
        "target_retrieval": "NOT_REQUIRED_EXISTING_QA5_SCENE_TARGETS_RETAINED",
        "feature_contract": "reports/phase18_preparation/scene_aligned_feature_contract.json",
        "qa_and_geometry": "same frozen 500 cells and boundary-clipped geometry; no target semantics change",
        "evaluation_role": "DEVELOPMENT_ONLY_PREVIOUSLY_INSPECTED",
        "logical_task_count": None,
        "logical_task_count_reason": "Must redesign/benchmark S1/S2 graph after measured 2025 canary cost; no task count or cost is fabricated.",
        "submitted": False,
        "blind_2026": "UNTOUCHED",
    }
    (OUT / "historical_alignment_manifest.json").write_text(json.dumps(historical, indent=2, ensure_ascii=False), encoding="utf-8")

    report = f"""# Phase 18 controlled execution report

Generated: {datetime.now(timezone.utc).isoformat()}

## Executive decision

Phase 18 completed the authorized engineering canaries, but **did not pass the scientific training gate**. Twelve logical Earth Engine tasks were submitted and QC-completed (4 observed monthly + 8 scene-aligned); the remaining 8 authorized scene tasks were not submitted and are `PAUSED_COST_GATE`. No full-city task, blind-2026 access, Model B training, PostgreSQL/Vercel action, or operational checkpoint replacement occurred.

Scientific statuses:

- Observed LST: **OBSERVED_TRANCHE_READY_FOR_APPROVAL**, with explicit representativeness and raster-support limitations.
- Scene-aligned Model A: **INSUFFICIENT_INDEPENDENT_TEMPORAL_SUPPORT**, **HISTORICAL_ALIGNMENT_RETRIEVAL_REQUIRED**, **DATA_FEATURE_LIMITATION_REMAINS**.
- Hotspot: **NOT_ESTIMABLE** because the scene-model training/support gate failed.
- Model B: **STRICT_ASOF_BLOCKER_REMAINS**; zero verified strict-as-of pairs and no training.

## Preflight and scope

- Earth Engine authentication/export preflight: `{preflight.get('status')}`; project `urbancool-ai-huit-2026`.
- Noncommercial registration: `{preflight.get('registration_state', 'see preflight artifact')}` (verified: `{preflight.get('noncommercial_registration_verified')}`).
- Exact approved scope: 500 cells; master remains 1,342,176 rows / 109 columns.
- Master SHA-256 before and after: `4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4`.
- Scene enumeration: 76 usable L2SP scenes across Jan/Apr/Jul/Oct 2025; zero L2SR in those windows. Only Jan (20) and Jul (18) were executed for the scene canary.
- Geometry: 500 valid clipped geometries, including 70 boundary cells. All four sources join to the same 500 geometry hashes.

## Workstream A — observed qa5 canary

Actual result: {len(observed):,} cell-month rows, {int(observed.qa5_accepted.sum()):,} accepted ({observed.qa5_accepted.mean()*100:.2f}%). No missing target was fabricated.

| Month 2025 | Rows | Accepted | Coverage |
|---:|---:|---:|---:|
{chr(10).join(f'| {int(i):02d} | {int(r.rows)} | {int(r.accepted)} | {r.coverage_pct:.1f}% |' for i, r in month.iterrows())}

| Former region | Rows | Accepted | Coverage |
|---|---:|---:|---:|
{chr(10).join(f'| {i} | {int(r.rows)} | {int(r.accepted)} | {r.coverage_pct:.1f}% |' for i, r in region.iterrows())}

Target transition matrix: 1,093 `OBSERVED_TO_ACCEPTED`, 341 `OBSERVED_TO_REJECTED`, 566 `MISSING_TO_STILL_MISSING`, and 0 recovered. The explicit area-weighted reducer differs from the prior reducer by at most {obs_ready['explicit_area_weighted_vs_previous_reducer_max_abs_delta_c']:.8f} °C, confirming numerical equivalence for accepted support.

Temperature range is {obs_ready['temperature_c']['min']:.2f}–{obs_ready['temperature_c']['max']:.2f} °C. The 63.29 °C maximum is retained as an observed qa5 outlier and should be inspected before expansion; it was not deleted or winsorized.

Raster support disclosure: {obs_ready['raster_support_disclosure']['rows_valid_fraction_above_one']} monthly rows have raster valid-area/vector-area > 1, maximum {obs_ready['raster_support_disclosure']['maximum_valid_fraction']:.6f}. Earth Engine's center-in-geometry rasterization counts full pixel area at boundary pixels. Values remain un-clamped; vector analysis area and rasterized support are reported separately.

The completed canary is not an exact first chunk of the proposed 2,000-cell tranche. Therefore reuse is not asserted and the gross remaining plan is 48 tasks, not 44. Any tranche execution needs separate approval.

## Workstream B — scene-aligned canary

The four wide source outputs were reshaped and joined into {len(scene):,} unique cell-scene rows: 500 cells × 38 scenes. All 19,000 keys joined one-to-one for target, ERA5, S1 and S2; 914 rows contain qa5 target and 866 contain target plus the common cutoff-compliant predictor set.

| Period / former region | Rectangular slots | qa5 target | Common eligible |
|---|---:|---:|---:|
{chr(10).join(f'| {p} / {r} | {int(v.slots)} | {int(v.target_rows)} | {int(v.common_rows)} |' for (p, r), v in sr.iterrows())}

Among target-bearing rows, common predictor support is {gate['common_support_of_target']*100:.2f}%. This does **not** pass the overall scientific coverage gate because July has zero qa5 target in Bình Dương and UNVERIFIED, only 6 in HCM, and 156 in Bà Rịa–Vũng Tàu. It is heavily spatially imbalanced and contains only one development month and one evaluation month.

Timestamp and feature checks:

- ERA5 cutoff timestamp never exceeds Landsat acquisition; retrospective after-hour interpolation is stored separately and excluded from cutoff-compliant eligibility.
- S1/S2 acquisition ages have no negative value; post-scene observations are disabled.
- ERA5 precipitation and solar fields use catalog hourly interval bands ending no later than cutoff.
- NDBI and NDMI are retained in storage but are exact negatives (`max |NDBI + NDMI| = 0`) and must not both enter a model as independent features.
- Dynamic World was not retrieved or used as training truth. Frozen surface proxies remain metadata/covariates only.

No scene-aligned model, prediction, hotspot metric, uncertainty metric, checkpoint or figure was created because gates failed. July evaluation outcomes were used only for predeclared eligibility/schema auditing, never tuning.

## Resource gate

- Observed canary: {resource['batch_eecu_observed']:.3f} batch EECU-s.
- Scene canary: {resource['batch_eecu_scene_canary']:.3f} batch EECU-s.
- Total: {resource['batch_eecu_total']:.3f} batch EECU-s; downloads {resource['download_bytes']:,} bytes.
- Simple source-matched projection for all 16 scene tasks: {resource['projected_full_16_scene_task_eecu']:.3f} batch EECU-s, above the 18,000 high planning scenario.
- Peak local RSS and CPU utilization were not instrumented by the runner; GPU usage was 0/not used. These values are not fabricated.

S1 July used 4,160.353 EECU-s and S2 July used 11,089.304 EECU-s, demonstrating strong source/period heterogeneity. The remaining Apr/Oct tasks were paused, not failed.

Final remote-status refresh limitation: after all 12 outputs had already reached remote `COMPLETED` and local QC pass, a final read-only refresh attempt was rejected by the execution environment before launch because approval credits were unavailable. No workaround or resubmission was attempted. The durable registry retains the 12 task IDs/completion evidence; the 8 paused entries have no task ID and were never submitted.

## Scene-to-monthly bridge

There are {bridge['paired_rows']} paired cell-month comparisons. Median-of-scene-means minus spatial-mean-of-pixel-temporal-median has mean {bridge['mean_difference_c']:.3f} °C, MAE {bridge['mae_difference_c']:.3f} °C, p95 absolute difference {bridge['p95_absolute_difference_c']:.3f} °C, and maximum {bridge['max_absolute_difference_c']:.3f} °C. The estimands are not interchangeable; the monthly master target was not replaced.

## Land-cover representativeness

WorldCover provenance is categorical mode (`ee.Reducer.mode`), not arithmetic class averaging. Its near-total missingness in the original sampling metadata came from a bounded 12-cell static extraction, not a meaningful 500-cell land-cover census. The canary retains the existing Dynamic World probability-argmax proxy distribution (143 TREES, 121 BUILT, 83 CROPS, 81 WATER, 21 GRASS, 20 FLOODED_VEGETATION, 15 SHRUB/SCRUB, 10 BARE, 6 unavailable), explicitly not independent truth. No extra land-cover task was submitted.

## Model B availability

Retrospective data remain 1,130,046 rows, 968,202 core pairs and 38,154 extended pairs, but verified strict-as-of pairs remain 0. Publication/processing/ingestion evidence is absent for key historical features; assumed lags were not converted into verified timestamps. The official month-end issue cutoff is unchanged. A delayed nowcast is recorded only as an unadopted alternative research contract.

## Independent validation

Independent local validation: **{valid['status']} {valid['checks_passed']}/{valid['checks_total']}**. It verifies the master checksum, 20-task ceiling, 12 remote task IDs/hashes, exact 500-cell scope, 19,000 unique joins, time cutoffs, accumulation semantics, cross-source geometry, separate estimands, Phase 17 task registries (72+12+12), blind-2026 preservation, and negative tests for leakage/duplicates/geometry/cumulative misuse/missing-hotspot semantics.

## Exact next authorization recommendation

1. Do not submit the paused Apr/Oct graph in its present form. First optimize and locally inspect the S1/S2 aggregation graph; then request a **separate, minimal cost-validation authorization** before retrying any logical key.
2. Keep the 59-scene historical alignment manifest as `PROPOSED_NOT_SUBMITTED`; redesign its batching only after the cost issue is resolved. These scenes are development evidence, not blind evaluation.
3. If observed mapping is prioritized independently, separately approve the 48-task 2,000-cell tranche, with explicit boundary-raster disclosure and outlier review. Do not infer full-city readiness from this canary alone.
4. Do not train scene-aligned Model A until multi-period/region target support and historical aligned predictors satisfy frozen gates. Do not train Model B until verified strict-as-of pairs exist.
5. Do not authorize full-city extraction yet.
"""
    (OUT / "phase18_execution_report.md").write_text(report, encoding="utf-8")

    readiness = f"""# Updated project readiness after Phase 18 controlled execution

| Workstream | Status | Evidence / blocker |
|---|---|---|
| Observed LST canary | OBSERVED_TRANCHE_READY_FOR_APPROVAL | 2,000 real rows; 54.65% qa5 coverage; reducer equivalence verified; canary not full-city proof |
| 2,000-cell observed tranche | AWAITING_SEPARATE_APPROVAL | 48 gross remaining tasks because exact chunk reuse was not verified |
| Full-city observed mapping | NOT_AUTHORIZED | requires representative tranche and explicit boundary-raster/outlier review |
| Scene-aligned Model A | INSUFFICIENT_INDEPENDENT_TEMPORAL_SUPPORT | 914 targets, but only Jan/Jul and July is spatially imbalanced; training not executed |
| Historical alignment | HISTORICAL_ALIGNMENT_RETRIEVAL_REQUIRED | 59 inspected scenes need aligned ERA5/S1/S2; proposed manifest only, no submission |
| Relative/persistent hotspot | NOT_ESTIMABLE | no accepted scene model; missing observations were not treated as non-hotspot |
| Model B | STRICT_ASOF_BLOCKER_REMAINS | zero verified strict-as-of pairs; no training |
| WebGIS / operational deployment | UNCHANGED | PostgreSQL, Vercel, checkpoints and production WebGIS untouched |

Master SHA-256 remains `4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4`.

Validation: **{valid['status']} {valid['checks_passed']}/{valid['checks_total']}**. The official geographic scope remains all post-merger HCMC; no scientific claim has been narrowed, but expansion remains gated.
"""
    (OUT / "updated_project_readiness.md").write_text(readiness, encoding="utf-8")

    artifacts = []
    for p in sorted(OUT.iterdir()):
        if p.is_file():
            artifacts.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size})
    (OUT / "artifact_inventory.json").write_text(json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(), "files": artifacts}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"report": str(OUT / 'phase18_execution_report.md'), "readiness": str(OUT / 'updated_project_readiness.md'), "artifact_count": len(artifacts)}, indent=2))


if __name__ == "__main__":
    main()
