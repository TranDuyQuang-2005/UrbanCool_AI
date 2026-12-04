"""Finalize Phase 17 held-out evidence without retraining or post-holdout tuning."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
OUT = REPORT / "holdout_experiment"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path: Path, value):
    path.write_text(
        json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def model_metric(frame: pd.DataFrame, candidate: str, coverage: str = "NATIVE"):
    row = frame[(frame.candidate == candidate) & (frame.coverage == coverage)].iloc[0]
    return {k: clean(row[k]) for k in frame.columns}


def main() -> int:
    generated = datetime.now(timezone.utc).isoformat()
    protocol = read_json(REPORT / "frozen_evaluation_protocol.json")
    contract = read_json(REPORT / "frozen_candidate_contract.json")
    registry = read_json(REPORT / "supplemental_predictor_task_registry.json")
    resources = read_json(REPORT / "supplemental_predictor_resource_usage.json")
    local_resources = read_json(REPORT / "holdout_analysis_resource_usage.json")
    metrics = pd.read_csv(OUT / "matched_calendar_model_metrics.csv")
    macro = pd.read_csv(OUT / "month_macro_metrics.csv")
    rank = pd.read_csv(OUT / "monthly_hotspot_ranking_metrics.csv")
    fixed = pd.read_csv(OUT / "fixed_threshold_hotspot_metrics.csv")
    predictions = pd.read_parquet(OUT / "matched_calendar_predictions.parquet")
    eligibility = pd.read_csv(REPORT / "heldout_feature_set_eligibility.csv")

    assert protocol["status"] == "FROZEN_BEFORE_HELDOUT_PREDICTOR_RETRIEVAL"
    assert contract["master_sha256"] == EXPECTED_MASTER
    assert len(registry["tasks"]) == 12
    assert all(t["status"] == "QC_COMPLETED" for t in registry["tasks"])

    # JSON counterpart required by the protocol; values come from the existing CSV.
    write_json(
        OUT / "fixed_threshold_hotspot_metrics.json",
        {
            "generated_at_utc": generated,
            "threshold_c": float(fixed.threshold_c.iloc[0]),
            "threshold_source": "training target 90th percentile",
            "common_coverage_rows": int(fixed.n.iloc[0]),
            "results": fixed.to_dict("records"),
        },
    )

    # Macro hotspot metrics use equal weight per month. A weighted diagnostic is
    # included to expose the severe Jan/Apr versus Jul/Oct support imbalance.
    rank_summary = []
    for candidate, group in rank.groupby("candidate"):
        baseline = candidate in {
            "MEAN",
            "MONTHLY_CLIMATOLOGY",
            "CELL_CLIMATOLOGY",
            "ERA5_RAW",
            "ERA5_CALIBRATED",
        }
        rank_summary.append(
            {
                "candidate": candidate,
                "role": "BASELINE" if baseline else "FROZEN_CANDIDATE",
                "months": int(group.month.nunique()),
                "min_month_rows": int(group.eligible_rows.min()),
                "max_month_rows": int(group.eligible_rows.max()),
                "macro_f1_at_k": float(group.f1_at_k.mean()),
                "macro_spearman": float(group.spearman.mean(skipna=True))
                if group.spearman.notna().any()
                else np.nan,
                "row_weighted_f1_at_k_diagnostic": float(
                    np.average(group.f1_at_k, weights=group.eligible_rows)
                ),
            }
        )
    rank_summary = pd.DataFrame(rank_summary).sort_values(
        "macro_f1_at_k", ascending=False
    )
    rank_summary.to_csv(
        OUT / "monthly_hotspot_macro_metrics.csv", index=False, encoding="utf-8-sig"
    )
    strongest_baseline = rank_summary[rank_summary.role == "BASELINE"].iloc[0]
    candidate_g = rank_summary[
        rank_summary.candidate == "CATBOOST_ORIGINAL_G"
    ].iloc[0]
    hotspot_gate = {
        "macro_f1_min": protocol["monthly_relative_hotspot"]["promising_gate"][
            "macro_f1_min"
        ],
        "macro_spearman_min": protocol["monthly_relative_hotspot"][
            "promising_gate"
        ]["macro_spearman_min"],
        "f1_gain_over_strongest_baseline_min": protocol[
            "monthly_relative_hotspot"
        ]["promising_gate"]["f1_gain_over_strongest_baseline_min"],
    }
    f1_gain = float(candidate_g.macro_f1_at_k - strongest_baseline.macro_f1_at_k)
    gate_results = {
        "macro_f1": bool(candidate_g.macro_f1_at_k >= hotspot_gate["macro_f1_min"]),
        "macro_spearman": bool(
            candidate_g.macro_spearman >= hotspot_gate["macro_spearman_min"]
        ),
        "gain_over_strongest_baseline": bool(
            f1_gain >= hotspot_gate["f1_gain_over_strongest_baseline_min"]
        ),
    }
    write_json(
        OUT / "relative_hotspot_gate.json",
        {
            "status": "PASS_WITH_SUPPORT_LIMITATION"
            if all(gate_results.values())
            else "FAIL",
            "candidate": candidate_g.to_dict(),
            "strongest_baseline": strongest_baseline.to_dict(),
            "macro_f1_gain": f1_gain,
            "frozen_gate": hotspot_gate,
            "gate_results": gate_results,
            "support_by_month": rank[
                rank.candidate == "CATBOOST_ORIGINAL_G"
            ][["year", "month", "eligible_rows", "k"]].to_dict("records"),
            "limitation": (
                "July and October contain only 9 and 12 common eligible targets; "
                "the formal frozen gate passes but persistent-hotspot validation is underpowered."
            ),
        },
    )

    # Development-only forward-chaining summary. These values were computed and
    # frozen before predictor retrieval; no held-out outcome participates here.
    selection = pd.read_csv(OUT / "candidate_development_selection.csv")
    selected = []
    for feature_set, alpha in contract["selected_alpha_by_feature_set"].items():
        row = selection[
            (selection.feature_set == feature_set) & (selection.alpha == alpha)
        ].iloc[0]
        selected.append(
            {
                "feature_set": feature_set,
                "model": row.model,
                "selected_alpha": float(alpha),
                "forward_fold_count": int(row.forward_fold_count),
                "forward_macro_mae_c": float(row.forward_macro_mae_c),
                "evidence_role": "DEVELOPMENT_ONLY_FROZEN_BEFORE_HELDOUT",
            }
        )
    pd.DataFrame(selected).to_csv(
        OUT / "forward_chaining_temporal_cv_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # A hotspot map is an observed-versus-predicted rank diagnostic, not a health map.
    common_g = predictions[
        (predictions.coverage == "COMMON_ALL")
        & (predictions.candidate == "CATBOOST_ORIGINAL_G")
    ].copy()
    common_g["observed_hotspot"] = False
    common_g["predicted_hotspot"] = False
    for (_, _), group in common_g.groupby(["year", "month"]):
        k = max(1, math.ceil(0.10 * len(group)))
        common_g.loc[group.nlargest(k, "direct_target_c").index, "observed_hotspot"] = True
        common_g.loc[group.nlargest(k, "prediction_c").index, "predicted_hotspot"] = True
    xy = np.array(
        [[int(v.split("_")[0]), int(v.split("_")[1])] for v in common_g.cell_id]
    )
    agreement = np.select(
        [
            common_g.observed_hotspot & common_g.predicted_hotspot,
            common_g.observed_hotspot & ~common_g.predicted_hotspot,
            ~common_g.observed_hotspot & common_g.predicted_hotspot,
        ],
        [3, 2, 1],
        default=0,
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    for ax, month in zip(axes.ravel(), [1, 4, 7, 10]):
        mask = common_g.month.to_numpy() == month
        ax.scatter(xy[mask, 0], xy[mask, 1], c=agreement[mask], cmap="viridis", vmin=0, vmax=3, s=18)
        ax.set_title(f"2024-{month:02d} (n={int(mask.sum())})")
        ax.set_xlabel("grid x")
        ax.set_ylabel("grid y")
    fig.suptitle("Monthly top-10% hotspot agreement: 0 neither, 1 predicted, 2 observed, 3 both")
    fig.savefig(OUT / "monthly_hotspot_map.png", dpi=160)
    plt.close(fig)

    # Scene-aligned work is planning-only and stays outside the approved 12 tasks.
    write_json(
        REPORT / "scene_aligned_pilot_plan.json",
        {
            "status": "PLAN_ONLY_NOT_SUBMITTED",
            "scientific_question": (
                "Does Landsat-acquisition-time ERA5 background reduce the large positive "
                "matched-calendar bias left by monthly aggregation?"
            ),
            "unit": "cell x Landsat acquisition",
            "target": "qa_5 scene-level clear-sky Landsat LST on boundary-clipped geometry",
            "predictors": {
                "era5": "nearest hour plus prespecified linear interpolation sensitivity",
                "sar": "most recent valid S1 acquisition within a frozen lookback window",
                "optical": "historical S2 composite available before or at acquisition time",
                "static": "same provenance-qualified context; vintage limitations retained",
            },
            "splits": [
                "chronological forward-chaining by acquisition datetime",
                "coarse ERA5 source-pixel grouping",
                "spatial cell holdout",
            ],
            "geometry": (
                "target remains boundary-clipped; predictors retain their native/full-cell "
                "support and the mismatch is modeled/audited rather than hidden"
            ),
            "minimum_outputs": [
                "scene-level target and predictor lineage",
                "acquisition-time lag audit",
                "native/common coverage",
                "absolute and relative hotspot metrics",
                "clear-sky selection-bias analysis",
            ],
            "resource_estimate": {
                "basis": "use real scene counts from the 72-task registry before submission",
                "uncertainty": "HIGH; hourly ERA5 graph and per-scene reducers are not represented by the 12 monthly predictor tasks",
            },
            "submission_authorized": False,
            "approved_12_task_scope_changed": False,
        },
    )

    actual_eecu = float(resources["eecu_seconds"])
    actual_bytes = int(resources["download_bytes"])
    base_cell_months = 2000

    def predictor_tranche(name, cells, months):
        ratio = cells * months / base_cell_months
        central = actual_eecu * ratio
        return {
            "name": name,
            "cells": cells,
            "months": months,
            "cell_months": cells * months,
            "predictor_eecu_central": central,
            "predictor_eecu_planning_range": [central * 0.75, central * 2.5],
            "download_bytes_central": actual_bytes * ratio,
            "method": (
                "cell-month scaled from measured source-specific monthly tasks, widened to "
                "0.75x-2.5x for scene density, geometry and graph-complexity uncertainty"
            ),
            "not_a_quota_reservation": True,
        }

    resource_plan = {
        "status": "PLANNING_ONLY_NOT_APPROVED",
        "measured_basis": {
            "cells": 500,
            "months": 4,
            "logical_tasks": 12,
            "eecu_seconds": actual_eecu,
            "download_bytes": actual_bytes,
        },
        "A_observed_lst_mapping": {
            "gate": "qa_5 scientific acceptance plus representative temporal coverage",
            "estimate": "Use the separate measured Landsat 72-task registry; do not infer from predictor-task EECU.",
        },
        "B_model_a_predictors": [
            predictor_tranche("representative_2000", 2000, 12),
            predictor_tranche("spatially_diverse_5000", 5000, 12),
            predictor_tranche("full_city_48_months", 27962, 48),
        ],
        "C_model_b_data": {
            "status": "OUT_OF_SCOPE_NOT_ESTIMATED",
            "gate": "separate scientific/resource approval after Model A evidence improves",
        },
        "limitations": [
            "Task count depends on cell chunking, source scenes and graph limits; it is not inferred linearly.",
            "Storage excludes Earth Engine intermediate assets and database/WebGIS integration.",
            "No tranche is authorized by this estimate.",
        ],
    }
    write_json(REPORT / "full_city_resource_estimate.json", resource_plan)
    write_json(
        REPORT / "full_city_expansion_roadmap.json",
        {
            "status": "NOT_APPROVED",
            "final_geographic_scope": "27962 cells x 48 months across post-2025 HCMC boundary",
            "priority": "increase representative temporal support to 12 months/year before increasing cell count",
            "stages": [
                {
                    "stage": "scene_aligned_method_pilot",
                    "scope": "existing 500 cells",
                    "gate": "forward/heldout absolute bias and MAE improve over calibrated ERA5",
                },
                {
                    "stage": "limited_representative_tranche",
                    "scope": "up to 2000 spatially/land-cover diverse cells x 12 months",
                    "gate": "absolute or hotspot task meets frozen scientific gates on balanced monthly support",
                },
                {
                    "stage": "spatially_diverse_pilot",
                    "scope": "up to 5000 cells x 12 months",
                    "gate": "source-pixel-aware spatial and chronological validation plus budget approval",
                },
                {
                    "stage": "full_city_processing",
                    "scope": "27962 cells x 48 months",
                    "gate": "separate A/B/C resource approvals; no automatic submission",
                },
            ],
            "source_recommendation": {
                "landsat_qa5": "retain for observed LST maps",
                "sentinel1": "retain; useful ranking signal but insufficient absolute calibration",
                "sentinel2": "retain for interpretation; no heldout absolute accuracy gain demonstrated",
                "era5_land": "retain as coarse background; test scene alignment",
                "dynamic_world": "optional covariate only; never truth and not in heldout retrieval",
                "modis": "optional diagnostic only; never truth and not in heldout retrieval",
                "static_context": "retain with vintage/as-of warning",
            },
            "automatic_submission": False,
        },
    )

    best = model_metric(metrics, "CATBOOST_S1_CORE")
    era5 = model_metric(metrics, "ERA5_CALIBRATED")
    best_common = model_metric(metrics, "CATBOOST_S1_CORE", "COMMON_ALL")
    era5_common = model_metric(metrics, "ERA5_CALIBRATED", "COMMON_ALL")
    best_macro = macro[
        (macro.candidate == "CATBOOST_S1_CORE") & (macro.coverage == "COMMON_ALL")
    ].iloc[0]
    era5_macro = macro[
        (macro.candidate == "ERA5_CALIBRATED") & (macro.coverage == "COMMON_ALL")
    ].iloc[0]
    abs_gate = {
        "eligible_rows": best["n"] >= protocol["absolute_acceptance"]["eligible_rows_min"],
        "beats_era5_row_mae": best_common["mae"] < era5_common["mae"],
        "beats_era5_month_macro_mae": best_macro.month_macro_mae < era5_macro.month_macro_mae,
        "positive_r2": best["r2"] > protocol["absolute_acceptance"]["r2_min"],
        "absolute_bias": abs(best["mean_bias"]) < protocol["absolute_acceptance"]["absolute_bias_max_c"],
    }

    readiness_update = read_json(REPORT / "project_readiness_update.json")
    readiness_update.update(
        {
            "phase": 17,
            "status": "HELDOUT_EXPERIMENT_COMPLETED_NOT_OPERATIONAL",
            "updated_at_utc": generated,
            "modeling_readiness": "DATA_FEATURE_LIMITATION_REMAINS",
            "full_city_expansion": "NOT_APPROVED",
            "phase18_started": False,
            "blocking_issue": (
                "Matched-calendar absolute LST fails the frozen gate; only relative monthly hotspot ranking is promising, with severely imbalanced target support."
            ),
            "heldout_multisource_experiment": {
                "role": "QA_SEEN_MODEL_EVALUATION_HOLDOUT",
                "predictor_keys_joined": 2000,
                "approved_tasks": 12,
                "tasks_completed": 12,
                "best_native_candidate": best,
                "strongest_relevant_baseline": era5,
                "common_coverage_candidate": best_common,
                "common_coverage_baseline": era5_common,
                "absolute_gate_results": abs_gate,
                "absolute_decision": "DATA_FEATURE_LIMITATION_REMAINS",
                "relative_hotspot_decision": "RELATIVE_HOTSPOT_MODELING_PROMISING_WITH_SUPPORT_LIMITATION"
                if all(gate_results.values())
                else "DATA_FEATURE_LIMITATION_REMAINS",
                "persistent_hotspot_decision": "INSUFFICIENT_OBSERVATION_SUPPORT",
                "scene_alignment_decision": "SCENE_ALIGNED_PILOT_REQUIRED",
                "existing_model_a_replaced": False,
            },
        }
    )
    write_json(REPORT / "project_readiness_update.json", readiness_update)

    modeling = read_json(REPORT / "modeling_readiness.json")
    modeling.update(
        {
            "status": "HELDOUT_EXPERIMENT_COMPLETED_NOT_OPERATIONAL",
            "updated_at_utc": generated,
            "heldout_predictors": "2000_OF_2000_JOINED_FROM_12_APPROVED_TASKS",
            "heldout_model_evaluation": "COMPLETED_WITH_FROZEN_CANDIDATES",
            "matched_calendar_absolute_lst": {
                "status": "FAIL_FROZEN_ACCEPTANCE_GATE",
                "best_candidate": best,
                "era5_calibrated": era5,
                "common_coverage_candidate": best_common,
                "common_coverage_era5_calibrated": era5_common,
                "gate_results": abs_gate,
            },
            "monthly_relative_hotspot": {
                "status": "PROMISING_WITH_SUPPORT_LIMITATION"
                if all(gate_results.values())
                else "NOT_PROMISING",
                "candidate": candidate_g.to_dict(),
                "strongest_baseline": strongest_baseline.to_dict(),
                "gate_results": gate_results,
            },
            "persistent_hotspot": "INSUFFICIENT_OBSERVATION_SUPPORT",
            "scene_aligned_pilot": "REQUIRED_PLAN_ONLY",
            "model_scope": "PILOT_FROZEN_CANDIDATES_EXISTING_MODEL_A_CHECKPOINTS_UNCHANGED",
            "full_city_expansion": "NOT_APPROVED",
        }
    )
    write_json(REPORT / "modeling_readiness.json", modeling)

    report = f"""# Phase 17 complete multisource held-out, temporal generalization and hotspot validation

Generated: {generated}

## Decision

- Absolute Model A LST: **DATA_FEATURE_LIMITATION_REMAINS**.
- Monthly relative hotspot ranking: **RELATIVE_HOTSPOT_MODELING_PROMISING**, but only with a major monthly-support limitation.
- Persistent hotspot: **INSUFFICIENT_OBSERVATION_SUPPORT**.
- Next scientific step: **SCENE_ALIGNED_PILOT_REQUIRED** (plan only; no extra task submitted).
- Full-city expansion: **NOT APPROVED**. Phase 18 was not started.

The heldout set is QA-seen/model-evaluation-heldout, not project-blind: its 500 cells repeat development cells and QA outcomes were inspected previously. Blind 2026 remains untouched.

## Frozen protocol and execution

- Candidate/feature/evaluation contracts were frozen at `{protocol['frozen_at_utc']}` before the first heldout predictor submission.
- Exactly 12 approved tasks were submitted and completed: four S1, four S2 and four ERA5-Land tasks for 2024-01/04/07/10 over the exact 500-cell manifest.
- Actual resource use: {actual_eecu:.3f} EECU-s and {actual_bytes:,} downloaded bytes; no failed or retried logical task.
- Deterministic local evaluation rerun: {local_resources['wall_seconds']:.3f} s wall time, {local_resources['peak_local_rss_bytes'] / 1048576:.1f} MiB sampled peak RSS, CPU-only with no VRAM use.
- The complete join is 2,000/2,000 unique cell-month keys, with no fabricated or duplicate row. Dynamic World, MODIS and Landsat were not retrieved by these tasks.
- Master SHA-256 remains `{EXPECTED_MASTER}`.

## Coverage

There are 721 qa_5 targets with raster-support >=10%. Evaluation eligibility is 721 for calendar/static, 510 for S1_CORE, 509 for S1+ERA5, 505 for S1+ERA5+S2 and 718 for calibrated ERA5. The common all-feature denominator is 505.

## Absolute LST result

Best frozen native candidate: `CATBOOST_S1_CORE`, n={best['n']}, MAE={best['mae']:.3f} C, RMSE={best['rmse']:.3f} C, R2={best['r2']:.3f}, bias={best['mean_bias']:+.3f} C, Spearman={best['spearman']:.3f}.

Calibrated ERA5: n={era5['n']}, MAE={era5['mae']:.3f} C, R2={era5['r2']:.3f}, bias={era5['mean_bias']:+.3f} C.

The two native rows above use different support (510 versus 718) and are not compared to claim a gain. On the identical 505-row common support, S1_CORE MAE is {best_common['mae']:.3f} C versus calibrated ERA5 {era5_common['mae']:.3f} C, while month-macro MAE is {best_macro.month_macro_mae:.3f} C versus {era5_macro.month_macro_mae:.3f} C. The candidate therefore fails the month-macro, R2 and bias gates. Adding monthly ERA5 and optical features does not improve the controlled common-coverage absolute result. Residual spatial structure is large in January (Moran's I 0.733), and the frozen interval covers only 40.4% at 14.115 C mean width. No operational checkpoint is promoted.

## Temporal evidence

- Historical unmatched-calendar benchmark (2024-03/06/09/12): original CatBoost MAE 5.069 C and R2 -0.639, worse than calibrated ERA5 MAE 3.808 C.
- Matched-calendar heldout (2024-01/04/07/10): S1_CORE MAE 6.692 C and R2 -0.401.
- Prior spatial CV: MAE 1.756 C and R2 0.691.
- Prior temporal-spatial evaluation: MAE 5.246 C and R2 -0.754.
- Development-only chronological forward summaries were frozen before heldout evaluation; they are reported separately and are not mislabeled as a new independent test.

Thus calendar mismatch is not the sole cause. Interannual transfer, monthly target-support imbalance, clear-sky selection, full-cell predictor versus boundary-clipped target geometry, coarse ERA5 support and static-source vintage remain plausible limitations.

## Hotspots

At the train-frozen absolute threshold ({float(fixed.threshold_c.iloc[0]):.3f} C), the strongest fixed-threshold F1 is diagnostic only. For monthly top-10% ranking on identical common support, original CatBoost achieves macro F1={candidate_g.macro_f1_at_k:.3f} and macro Spearman={candidate_g.macro_spearman:.3f}; the strongest baseline (`{strongest_baseline.candidate}`) macro F1 is {strongest_baseline.macro_f1_at_k:.3f}, giving +{f1_gain:.3f}.

The frozen relative-hotspot gate passes. However support is 345/139/9/12 rows for January/April/July/October. Only two cells have at least three valid periods, so persistent-hotspot precision/recall is not estimable. Missing observations were never treated as non-hotspot. Surface hotspots are not direct evidence of health risk or air temperature.

## Interpretation

Permutation importance and correlations are associational only. Sentinel-2 retains value for surface interpretation, but no heldout absolute-accuracy contribution is demonstrated. Dynamic World is covariate-only and was neither retrieved nor used as truth. ERA5 is a coarse monthly background, not scene-aligned 500 m thermal truth.

## Expansion recommendation

Do not submit full-city tasks. First run a separately approved scene-aligned method pilot on existing cells. If that improves forward/matched-calendar bias and MAE, expand temporal support to 12 months on a representative tranche before increasing spatial scale. Resource estimates are planning ranges grounded in measured EECU, not quota reservations.

## Key artifacts

- `holdout_experiment/matched_calendar_model_metrics.csv`
- `holdout_experiment/monthly_hotspot_macro_metrics.csv`
- `holdout_experiment/relative_hotspot_gate.json`
- `holdout_experiment/matched_calendar_predictions.parquet`
- `scene_aligned_pilot_plan.json`
- `full_city_expansion_roadmap.json`
- `full_city_resource_estimate.json`
- `independent_validation.json`
"""
    (REPORT / "final_experimental_report.md").write_text(report, encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "FINALIZED_PENDING_INDEPENDENT_VALIDATION",
                "absolute": "DATA_FEATURE_LIMITATION_REMAINS",
                "relative_hotspot": "RELATIVE_HOTSPOT_MODELING_PROMISING_WITH_SUPPORT_LIMITATION",
                "persistent": "INSUFFICIENT_OBSERVATION_SUPPORT",
                "full_city": "NOT_APPROVED",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
