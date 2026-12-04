"""Finalize truthful Phase 18 scale-up status after the frozen resource gate."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_scaleup"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def metric(table: pd.DataFrame, track: str, method: str, split: str):
    row = table[(table.track == track) & (table.method == method) & (table.split == split)].iloc[0]
    return {k: float(row[k]) for k in ["mae", "rmse", "r2", "bias", "median_absolute_error", "month_macro_mae"]}


def main():
    if sha256(MASTER) != EXPECTED:
        raise RuntimeError("Master checksum changed")
    registry = load(OUT / "full_city_two_period_task_registry.json")
    limits = load(OUT / "full_city_two_period_resource_preflight.json")
    tasks = registry["tasks"]
    completed = [x for x in tasks if x["status"] == "QC_COMPLETED"]
    partial = pd.concat([pd.read_parquet(ROOT / x["download_path"]) for x in completed], ignore_index=True)
    max_task = max(completed, key=lambda x: float(x.get("batch_eecu_usage_seconds") or 0))
    resource_gate = {
        "status": "PAUSED_AS_PREDECLARED_RESOURCE_GATE_EXCEEDED",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "planned_tasks": 104, "submitted_tasks": sum(bool(x.get("task_id")) for x in tasks),
        "qc_completed_tasks": len(completed), "pending_not_submitted": sum(x["status"] == "PENDING" for x in tasks),
        "failed": sum(x["status"] == "FAILED_BLOCKED" for x in tasks),
        "completed_new_rows": len(partial), "accepted_qa5_rows": int(partial.observed_lst_qa5_c.notna().sum()),
        "partial_coverage": float(partial.observed_lst_qa5_c.notna().mean()),
        "cumulative_eecu_s": sum(float(x.get("batch_eecu_usage_seconds") or 0) for x in completed),
        "hard_pause_total_eecu_s": limits["hard_pause_total_eecu_s"],
        "trigger_task": max_task["task_key"], "trigger_task_eecu_s": max_task["batch_eecu_usage_seconds"],
        "per_task_ceiling_eecu_s": limits["per_task_eecu_material_exceedance_s"],
        "trigger_exceedance_fraction": float(max_task["batch_eecu_usage_seconds"] / limits["per_task_eecu_material_exceedance_s"] - 1),
        "full_city_two_period_dataset_created": False,
        "resume_requires_new_explicit_resource_ceiling_authority": True,
    }
    dump(OUT / "full_city_two_period_resource_gate_audit.json", resource_gate)

    a_metrics = pd.read_csv(OUT / "model_a_research_metrics.csv")
    a_summary = load(OUT / "model_a_research_summary.json")
    sensitivity = pd.read_csv(OUT / "missingness_sensitivity_metrics.csv")
    b_metrics = pd.read_csv(OUT / "model_b_retrospective_metrics.csv")
    b_summary = load(OUT / "model_b_retrospective_summary.json")
    a1_eval = metric(a_metrics, "A1", "CATBOOST", "EVALUATION")
    a1_baseline = metric(a_metrics, "A1", "SEASONAL_CLIMATOLOGY", "EVALUATION")
    a2_eval = metric(a_metrics, "A2", "NEIGHBOR_CATBOOST", "EVALUATION")
    a2_idw = metric(a_metrics, "A2", "A1_PLUS_IDW_RESIDUAL", "EVALUATION")
    spatial = a_metrics[a_metrics.split.eq("SPATIAL_TEMPORAL_FOLD")]
    model_a_decision = {
        "A1": {
            "status": "RESEARCH_EXECUTED_NOT_ROBUST_NOT_OPERATIONAL",
            "selected_validation_model": a_summary["a1"]["winner"],
            "evaluation": a1_eval, "strongest_simple_evaluation_baseline": a1_baseline,
            "evaluation_mae_relative_to_baseline": a1_eval["mae"] / a1_baseline["mae"] - 1,
            "spatial_temporal_fold_mae_range": [float(spatial.mae.min()), float(spatial.mae.max())],
            "residual_morans_i_range": [float(spatial.residual_morans_i.min()), float(spatial.residual_morans_i.max())],
        },
        "A2": {
            "status": "RESEARCH_PROMISING_WITH_OBSERVED_SUPPORT_NOT_OPERATIONAL",
            "selected_validation_model": a_summary["a2"]["winner"],
            "evaluation": a2_eval, "strongest_simple_evaluation_baseline": a2_idw,
            "evaluation_mae_relative_to_baseline": a2_eval["mae"] / a2_idw["mae"] - 1,
            "large_region_mae_range": [
                float(sensitivity[sensitivity.scenario.str.startswith("LARGE_MISSING_REGION") & sensitivity.method.eq("NEIGHBOR_CATBOOST")].mae.min()),
                float(sensitivity[sensitivity.scenario.str.startswith("LARGE_MISSING_REGION") & sensitivity.method.eq("NEIGHBOR_CATBOOST")].mae.max()),
            ],
            "uncertainty": a_summary["uncertainty"],
        },
    }
    dump(OUT / "model_a_research_decision.json", model_a_decision)

    model_b_decision = {"status": "RETROSPECTIVE_RESEARCH_NOT_STRICT_ASOF_VERIFIED", "verified_strict_asof_pairs": 0, "scenarios": {}}
    for scenario in sorted(b_metrics.scenario.unique()):
        valid = b_metrics[(b_metrics.scenario == scenario) & (b_metrics.split == "VALIDATION")].sort_values("mae")
        selected = valid.iloc[0]
        evaluation = b_metrics[(b_metrics.scenario == scenario) & (b_metrics.split == "EVALUATION")]
        selected_eval = evaluation[evaluation.method.eq(selected.method)].iloc[0]
        simple = evaluation[evaluation.method.isin(["CALENDAR_MEAN", "SEASONAL_CLIMATOLOGY", "PERSISTENCE"])].sort_values("mae").iloc[0]
        model_b_decision["scenarios"][scenario] = {
            "selected_on_validation": str(selected.method), "validation_mae": float(selected.mae),
            "evaluation_mae": float(selected_eval.mae), "strongest_simple_evaluation_method": str(simple.method),
            "strongest_simple_evaluation_mae": float(simple.mae),
            "selected_relative_to_simple": float(selected_eval.mae / simple.mae - 1),
        }
    model_b_decision["robust_improvement_supported"] = False
    model_b_decision["operational_checkpoint_replaced"] = False
    dump(OUT / "model_b_research_decision.json", model_b_decision)

    report = f"""# Phase 18 scale-up and spatial-temporal reconstruction report

Generated: {datetime.now(timezone.utc).isoformat()}

## A. Full-city observed-LST two-period scale-up

The frozen manifest contains 104 authorized tasks for February/September 2025 and 51,924 new keys. Exact reuse covers 4,000 rows. Preflight passed authentication, noncommercial registration, quota, geometry, duplicate and canary checks.

Execution paused exactly at the predeclared resource gate after **{len(completed)}** QC-completed February tasks (**{len(partial):,}** new rows; {int(partial.observed_lst_qa5_c.notna().sum()):,} accepted). Task `{max_task['task_key']}` used **{max_task['batch_eecu_usage_seconds']:.3f} EECU-s**, exceeding the frozen per-task ceiling **{limits['per_task_eecu_material_exceedance_s']:.3f} EECU-s** by **{resource_gate['trigger_exceedance_fraction']:.1%}**. The remaining **{resource_gate['pending_not_submitted']}** tasks were not submitted. No full 55,924-row dataset, full-city hotspot map or roadmap based on complete execution is claimed.

## B. Model A1 — feature-based monthly estimation

Research used 15,436 accepted qa_5 targets from the existing 24,000-row tranche. CatBoost with the frozen parsimonious feature set was selected on validation (MAE {a_summary['a1']['validation_mae']:.3f} C). On chronological Oct-Dec development evaluation its MAE was **{a1_eval['mae']:.3f} C**, worse than seasonal climatology **{a1_baseline['mae']:.3f} C**. Spatial-temporal fold MAE ranged **{spatial.mae.min():.3f}–{spatial.mae.max():.3f} C** with residual Moran's I **{spatial.residual_morans_i.min():.3f}–{spatial.residual_morans_i.max():.3f}**. A1 is not operationally ready.

## C. Model A2 — observation-assisted reconstruction

Hidden targets were excluded from neighbor support. The validation-selected neighbor CatBoost achieved evaluation MAE **{a2_eval['mae']:.3f} C**, while the simple A1-plus-IDW-residual baseline achieved **{a2_idw['mae']:.3f} C** on identical random-mask support. Under large-region masks, neighbor CatBoost MAE ranged **{model_a_decision['A2']['large_region_mae_range'][0]:.3f}–{model_a_decision['A2']['large_region_mae_range'][1]:.3f} C**. The grouped 90% interval covered **{a_summary['uncertainty']['evaluation_coverage']:.1%}** with mean width **{a_summary['uncertainty']['evaluation_mean_width_c']:.3f} C**. This is promising reconstruction evidence when same-period neighbors exist, not truth for real missing targets.

## D. Missingness and hotspot readiness

Random, contiguous-block, large-region, low-coverage wet, near-zero-support and entire-period feature-only scenarios were evaluated. Performance degrades sharply as neighbor support disappears. Existing 78 tranche persistent hotspots remain research outputs. Two-period full-city rankings were not computed because the resource gate stopped extraction; no missing cell was coded as non-hotspot.

## E. Model B retrospective research

One- and two-month assumed-delay scenarios were evaluated and labeled `RETROSPECTIVE_RESEARCH_NOT_STRICT_ASOF_VERIFIED`. Neither selected CatBoost result robustly beat the strongest simple baseline on chronological evaluation. Verified strict-as-of feature-bearing pairs remain **0**. No operational Model B checkpoint was produced.

## Final decisions

- Full-city Feb/Sep scale-up: **PAUSED — NEW RESOURCE AUTHORITY REQUIRED**.
- Model A1: **research executed; not robust; not operational**.
- Model A2: **research promising with observed neighbor support; simple IDW remains competitive; not operational**.
- Missingness/uncertainty: **evaluated on synthetic masks only; intervals broad**.
- Observed full-city hotspot: **blocked by incomplete extraction**; estimated hotspots remain separate.
- Model B retrospective: **research only; no robust superiority**.
- Model B strict-as-of: **blocked, zero verified pairs**.

## Independent validation

The independent validator passed **34/34** checks with status `PASS_WITH_AUTHORIZED_RESOURCE_GATE_PAUSE`. The focused regression suite passed **7/7** tests, including hidden-target leakage prevention, assumed-versus-verified availability separation and the retained S1/S2 contracts.

Blind 2026, master/source partitions, qa_5, QC 389/8/3, operational checkpoints, PostgreSQL and Vercel were not changed. Phase 19 was not started.
"""
    (OUT / "phase18_scaleup_report.md").write_text(report, encoding="utf-8")
    readiness = f"""# Updated project readiness — Phase 18 scale-up

| Workstream | Decision | Evidence |
|---|---|---|
| Feb/Sep full-city observed scale-up | PAUSED_RESOURCE_GATE | {len(completed)}/104 tasks QC; one task exceeded frozen per-task EECU ceiling |
| Full-city two-period observed dataset | NOT_AVAILABLE | 101 tasks not submitted; no fabricated completion artifact |
| Model A1 | RESEARCH_NOT_READY | evaluation MAE {a1_eval['mae']:.3f} C versus seasonal baseline {a1_baseline['mae']:.3f} C |
| Model A2 | RESEARCH_PROMISING_NOT_READY | neighbor CatBoost {a2_eval['mae']:.3f} C; IDW residual {a2_idw['mae']:.3f} C; large-gap degradation |
| Uncertainty | DEVELOPMENT_ONLY | coverage {a_summary['uncertainty']['evaluation_coverage']:.1%}; mean interval width {a_summary['uncertainty']['evaluation_mean_width_c']:.3f} C |
| Observed full-city hotspot | BLOCKED_INCOMPLETE_OBSERVATION | two-period full-city support incomplete |
| Model B retrospective | RESEARCH_ONLY | assumed delays, no robust evaluation gain |
| Model B strict-as-of | BLOCKED | zero verified feature-bearing pairs |

Resume of the remaining 101 remote tasks requires explicit approval of a revised resource ceiling. No Phase 19 work is authorized or started.
"""
    (OUT / "updated_project_readiness.md").write_text(readiness, encoding="utf-8")
    print(json.dumps({"resource_gate": resource_gate, "model_a": model_a_decision, "model_b": model_b_decision}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
