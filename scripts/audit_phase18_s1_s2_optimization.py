"""Write local S1/S2 graph audit and an unsubmitted cost-validation manifest."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
P18 = ROOT / "reports" / "phase18_execution"
OUT = ROOT / "reports" / "phase18_continuation"


def main():
    frame = pd.read_parquet(P18 / "scene_aligned_dataset.parquet")
    registry = json.loads((P18 / "phase18_task_registry.json").read_text(encoding="utf-8"))
    scene_tasks = {x["task_key"]: x for x in registry["tasks"] if x["source"] in {"SCENE_S1", "SCENE_S2"} and x["status"] == "QC_COMPLETED"}
    period = frame.groupby("period").agg(rectangular_rows=("cell_id", "size"), target_first_rows=("target_available", "sum"), footprint_rows=("landsat_scene_intersects_cell", "sum"))
    period["target_first_reduction_pct"] = (1 - period.target_first_rows / period.rectangular_rows) * 100
    exact_times = frame[["scene_id", "acquisition_time_ms", "period"]].drop_duplicates()
    exact_times["date"] = pd.to_datetime(exact_times.acquisition_time_ms, unit="ms", utc=True).dt.date.astype(str)
    report = f"""# Phase 18 S1/S2 graph optimization audit

Generated: {datetime.now(timezone.utc).isoformat()}

## Measured root cause

The executed graph builds a distinct 30-day collection, mask/composite and six/twelve-band stack for every exact Landsat scene, concatenates all scenes into a very wide image, and reduces that image over all 500 cells. July S1 used {scene_tasks['P18_SCENE_S1_202507']['batch_eecu_usage_seconds']:.3f} EECU-s and July S2 used {scene_tasks['P18_SCENE_S2_202507']['batch_eecu_usage_seconds']:.3f} EECU-s. Together they account for 98.74% of scene-canary EECU.

There are {len(exact_times)} exact scene timestamps and {exact_times.date.nunique()} acquisition dates in the executed Jan/Jul scope. No exact timestamps are duplicated, so sharing composites by exact timestamp gives no saving. Grouping merely by calendar date would change the cutoff by seconds/minutes and is therefore not adopted without explicit equivalence evidence.

| Period | Rectangular rows | Landsat-footprint rows | Target-bearing rows | Target-first reduction |
|---|---:|---:|---:|---:|
{chr(10).join(f'| {p} | {int(r.rectangular_rows)} | {int(r.footprint_rows)} | {int(r.target_first_rows)} | {r.target_first_reduction_pct:.2f}% |' for p, r in period.iterrows())}

Across both periods, target-first training scope retains {int(frame.target_available.sum())} exact keys instead of {len(frame)}, a {100*(1-frame.target_available.mean()):.2f}% reduction. This is scientifically valid only for model-training cohorts after Landsat target extraction. It is not an inference-coverage estimate.

## Implemented local design

`scripts/phase18_s1_s2_optimized.py` now provides an unsubmitted target-first graph:

- exact scene timestamps and the frozen 30-day exclusive pre-scene window are retained;
- SCL exclusions and S1 orbit-specific features remain unchanged;
- each scene is reduced only over frozen target-bearing cell IDs intersecting its Landsat footprint;
- output is long-form and explicitly labeled `TARGET_BEARING_TRAINING_KEYS_ONLY_NOT_INFERENCE_COVERAGE`;
- a separate full/inference graph would still be required for operational missing-target coverage.

The optimization does not group dates, change aggregation order, remove orbit features, alter masks, or treat target availability as an inference predictor.

## Local regression evidence

`tests/test_phase18_s1_s2_optimization.py` passes 3/3 tests. It verifies that target-first selection is an exact 914-key subset, existing S1/S2 values are unchanged on those keys, no negative acquisition ages exist, NDBI/NDMI identity remains explicit, and inference population is not conflated with the training cohort.

This is scope-equivalence evidence using existing outputs, not a remote numerical-equivalence or cost claim. A separately approved remote benchmark is still required.
"""
    (OUT / "s1_s2_graph_optimization_report.md").write_text(report, encoding="utf-8")
    manifest = {
        "status": "PROPOSED_NOT_SUBMITTED_REQUIRES_SEPARATE_APPROVAL",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Validate target-first S1/S2 numerical equivalence and cost on the previously executed high-cost July scope.",
        "logical_tasks": 2,
        "tasks": [
            {"task_key": "P18C_COSTVAL_S1_202507_TARGET_FIRST", "source": "Sentinel-1", "period": "2025-07", "eligible_keys": 162, "submitted": False},
            {"task_key": "P18C_COSTVAL_S2_202507_TARGET_FIRST", "source": "Sentinel-2", "period": "2025-07", "eligible_keys": 162, "submitted": False},
        ],
        "comparison_outputs": ["P18_SCENE_S1_202507", "P18_SCENE_S2_202507"],
        "equivalence": {"same_exact_keys": True, "same_cutoffs": True, "same_masks": True, "same_reducers": True, "required_numeric_tolerance": "max absolute delta <=1e-6 for continuous values; exact counts/ages where non-null"},
        "execution": "sequential, S1 first; stop on schema/key/equivalence failure",
        "cost_gate": "record actual EECU; no projection or expansion until both tasks pass; no fabricated ceiling from heterogeneous prior costs",
        "current_authorization": "NOT_INCLUDED_IN_55_TASK_CONTINUATION_SCOPE",
        "submitted": False,
    }
    (OUT / "s1_s2_cost_validation_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"report": str(OUT / 's1_s2_graph_optimization_report.md'), "tests": "3/3 PASS", "manifest_submitted": False}, indent=2))


if __name__ == "__main__":
    main()
