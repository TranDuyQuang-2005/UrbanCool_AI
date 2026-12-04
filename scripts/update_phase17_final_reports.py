"""Publish final Phase-17 reconciliation/modeling status into current reports."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
MODEL = REPORT / "pilot_modeling_artifacts"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def main() -> int:
    updated = datetime.now(timezone.utc).isoformat()
    completion = load(MODEL / "pilot_modeling_completion.json")
    validation = load(REPORT / "final_reconciliation_independent_validation.json")
    resource = load(MODEL / "training_resource_report.json")
    hotspot = load(MODEL / "hotspot_metrics.json")
    uncertainty = load(MODEL / "uncertainty_interval.json")
    spatial = load(MODEL / "residual_spatial_autocorrelation.json")
    retrieval = load(REPORT / "supplemental_predictor_manifest.json")
    metrics = pd.read_csv(MODEL / "pilot_metrics.csv")
    tuning = pd.read_csv(MODEL / "training_history_temporal_tuning.csv")
    model_data = pd.read_parquet(REPORT / "pilot_modeling_dataset.parquet")
    feature_contract = load(REPORT / "pilot_model_feature_contract.json")

    prediction_rows = []
    missing_groups = {
        "ALL_QA5_TARGET_MISSING": model_data.direct_target_c.isna(),
        "ORIGINAL_MASTER_MISSING": model_data.target_transition.eq("ORIGINAL_MISSING_TO_STILL_MISSING_OR_REJECTED"),
        "ORIGINAL_MASTER_OBSERVED_QA_REJECTED": model_data.target_transition.eq("ORIGINAL_OBSERVED_TO_QA_REJECTED"),
    }
    for role in model_data.data_role.unique():
        role_mask = model_data.data_role.eq(role)
        for missing_name, missing_mask in missing_groups.items():
            for set_name, features in feature_contract["feature_sets"].items():
                population = role_mask & missing_mask
                ready = population & model_data[features].notna().all(axis=1)
                prediction_rows.append({
                    "data_role": role, "missing_target_group": missing_name, "feature_set": set_name,
                    "missing_target_rows": int(population.sum()), "predictor_complete_rows": int(ready.sum()),
                    "predictor_complete_fraction": float(ready.sum() / population.sum()) if population.sum() else None,
                    "interpretation": "PREDICTOR_AVAILABILITY_ONLY_NOT_GROUND_TRUTH_OR_VALIDATED_PREDICTION_COVERAGE",
                })
    pd.DataFrame(prediction_rows).to_csv(REPORT / "missing_target_prediction_eligibility.csv", index=False, encoding="utf-8-sig")
    pilot_readiness_path = REPORT / "pilot_modeling_readiness.json"
    pilot_readiness = load(pilot_readiness_path)
    pilot_readiness["missing_target_prediction_eligibility_artifact"] = "missing_target_prediction_eligibility.csv"
    pilot_readiness["missing_target_prediction_policy"] = "Predictor completeness is separate from training eligibility; it is not verified accuracy and predictions are not ground truth."
    dump(pilot_readiness_path, pilot_readiness)

    def row(**where):
        x = metrics.copy()
        for key, value in where.items(): x = x[x[key].eq(value)]
        if len(x) != 1: raise RuntimeError(f"Metric selector not unique: {where} -> {len(x)}")
        return x.iloc[0].to_dict()

    cat = row(scope="HISTORICAL_TEMPORAL_BENCHMARK", coverage="PRIMARY_NATIVE", feature_set="S1_ERA5_OPTICAL", target_form="DIRECT", model="CATBOOST")
    era5cal = row(scope="HISTORICAL_TEMPORAL_BENCHMARK", coverage="PRIMARY_NATIVE", feature_set="S1_ERA5_OPTICAL", target_form="BASELINE", model="ERA5_CALIBRATED")
    residual = row(scope="HISTORICAL_TEMPORAL_BENCHMARK", coverage="PRIMARY_NATIVE", feature_set="S1_ERA5_OPTICAL", target_form="RESIDUAL_VS_ERA5_SKIN", model="CATBOOST")
    spatial_cv = row(scope="SPATIAL_CV_2022_2023_COMBINED", coverage="ALL_5_FOLDS", feature_set="S1_ERA5_OPTICAL", target_form="DIRECT", model="CATBOOST")
    temporal_spatial = row(scope="TEMPORAL_SPATIAL_CV_COMBINED", coverage="ALL_5_FOLDS", feature_set="S1_ERA5_OPTICAL", target_form="DIRECT", model="CATBOOST")
    common = metrics[metrics.coverage.eq("COMMON_A_TO_D")].sort_values("mae")

    final_block = {
        "status": "DEVELOPMENT_ONLY_MODELING_COMPLETED",
        "updated_at_utc": updated,
        "master_reconciliation": {"rows": 8000, "unmatched": 0, "true_original_missing_recovery": 0, "prior_784_claim": "RETRACTED_INCOMPLETE_JOIN"},
        "modeling_scope": {"training_rows_primary": 2050, "historical_benchmark_rows_primary": 973, "heldout_predictor_rows": 0, "heldout_evaluation": "NOT_RUN"},
        "selection": {"model": completion["best_model_selected_by_grouped_temporal_cv"], "grouped_temporal_cv_mae_c": float(tuning.mae.min()), "selected_without_benchmark": True},
        "historical_benchmark": {"candidate": {k: cat[k] for k in ["n", "mae", "rmse", "r2", "median_ae", "mean_bias", "spearman_rho"]}, "best_baseline": {"name": "ERA5_CALIBRATED", **{k: era5cal[k] for k in ["n", "mae", "rmse", "r2", "median_ae", "mean_bias", "spearman_rho"]}}},
        "independent_validation": {"status": validation["status"], "checks": f"{validation['pass_count']}/{validation['total_count']}", "negative_tests": validation["negative_tests_status"]},
        "operational_readiness": False, "full_city_expansion": "NOT_APPROVED", "phase18_started": False,
    }

    project_path = REPORT / "project_readiness_update.json"
    project = load(project_path)
    project.update({
        "status": "DEVELOPMENT_ONLY_MODELING_COMPLETED",
        "modeling_readiness": "DEVELOPMENT_ONLY_EXPERIMENT_COMPLETED_NOT_OPERATIONAL",
        "full_city_expansion": "NOT_APPROVED",
        "phase18_started": False,
        "blocking_issue": "Matching predictors are absent for all 2,000 held-out keys; the selected candidate underperforms the calibrated ERA5 baseline on the historical 2024 benchmark.",
        "updated_at_utc": updated,
        "final_reconciliation_and_controlled_modeling": final_block,
    })
    dump(project_path, project)

    readiness_path = REPORT / "modeling_readiness.json"
    readiness = load(readiness_path)
    readiness.update({
        "status": "DEVELOPMENT_ONLY_MODELING_COMPLETED",
        "model_trained": True,
        "model_scope": "PILOT_CANDIDATE_ONLY_EXISTING_MODEL_A_CHECKPOINTS_UNCHANGED",
        "direct_lst_regression": {"status": "DEVELOPMENT_ONLY_NOT_OPERATIONAL", "selected_model": "CATBOOST", "feature_set": "S1_ERA5_OPTICAL", "train_rows": 2050, "historical_benchmark_rows": 973, "mae_c": cat["mae"], "rmse_c": cat["rmse"], "r2": cat["r2"]},
        "background_plus_local_residual": {"status": "DEVELOPMENT_ONLY_NOT_OPERATIONAL", "train_rows": 2050, "historical_benchmark_rows": 973, "mae_c": residual["mae"], "rmse_c": residual["rmse"], "r2": residual["r2"], "limitation": "ERA5 is a calendar-month coarse background, not scene-aligned or causal."},
        "heldout_predictors": "MISSING_FOR_2000_KEYS",
        "heldout_model_evaluation": "NOT_RUN",
        "true_original_missing_recovery": 0,
        "full_city_expansion": "NOT_APPROVED",
        "updated_at_utc": updated,
        "final_independent_validation": {"status": validation["status"], "pass_count": validation["pass_count"], "total_count": validation["total_count"]},
        "blockers": [
            "Retrieve matching S1, Sentinel-2 and ERA5-Land predictors for the four held-out 2024 months only after separate approval.",
            "Resolve the full-cell predictor versus boundary-clipped target support mismatch before operational claims.",
            "Investigate the 2024 temporal shift: calibrated ERA5 baseline outperforms the selected candidate.",
            "Do not infer prediction coverage from target eligibility and do not treat missing-LST predictions as ground truth.",
        ],
    })
    dump(readiness_path, readiness)

    common_lines = "\n".join(f"| {r.feature_set} | {int(r.n)} | {r.mae:.3f} | {r.rmse:.3f} | {r.r2:.3f} |" for r in common.itertuples())
    report = f"""# Phase 17 final data reconciliation and controlled pilot modeling

Final status: **DEVELOPMENT_ONLY_MODELING_COMPLETED**. This is not a final test result, not an operational Model A approval, and not permission for full-city expansion.

## Corrected master reconciliation

- Complete-master join: 8,000/8,000 unique keys matched; unmatched = 0.
- Development: 5,033 originally observed (3,600 qa_5 accepted, 1,433 rejected); 967 originally missing and none recovered.
- Held-out: 1,458 originally observed (784 qa_5 accepted, 674 rejected); 542 originally missing and none recovered.
- True original-missing recovery: **0**. The previous value 784 resulted from treating absent held-out keys in the 6,000-row development predictor subset as original-missing rows. That claim is retracted.

## Predictor and geometry reconciliation

- Matching Phase-17 predictors join 6,000/6,000 development keys and 0/2,000 held-out keys.
- Existing master optical/ERA5/Dynamic World columns were not silently substituted because aggregation and provenance do not match the Phase-17 feature contract.
- Pilot dynamic predictors use full 500 m cells; qa_5 targets use boundary-clipped geometry. This mismatch remains explicit.
- Among 967 development rows originally missing master LST, predictor-complete counts are 644 for S1_CORE, 625 for S1_ERA5 and 585 for S1_ERA5_OPTICAL. These are availability counts only, not verified prediction coverage or ground truth. All corresponding held-out counts are zero.
- A proposed minimal held-out retrieval contains 12 logical tasks (S1, S2 and ERA5-Land for four months), estimated at {retrieval['estimated_eecu_seconds']['central_from_measured_source_means']:.1f}–{retrieval['estimated_eecu_seconds']['conservative_from_measured_source_maxima']:.1f} EECU-s from measured source tasks. **No task was submitted.**

## Valid-area audit

- Accepted targets: 4,384; range 12.208–58.211°C; no accepted value outside −20 to 70°C.
- Vector polygon ratio maximum: 1.095532; 827 accepted rows exceed 1 because raster footprints can cross narrow vector boundaries. Values were preserved, not clipped.
- Counts below vector-polygon thresholds 1/5/10/20/50/80%: 66/206/303/452/836/1,294.
- The separately named raster-support coverage is bounded [0,1]. The locked development modeling threshold is 10%, selected before model outcomes.

## Locked experiment

- Primary training: 2,050 complete S1+ERA5+S2 rows from 2022–2023.
- Historical benchmark: 973 complete rows from development months Mar/Jun/Sep/Dec 2024.
- Model selection used four-fold grouped temporal CV only. CatBoost was selected with temporal-CV MAE {tuning.mae.min():.3f}°C.
- The four QA held-out months Jan/Apr/Jul/Oct 2024 were not evaluated because matching predictors are absent. They are not described as untouched project-blind targets.

## Actual model results

| Evaluation | Model | n | MAE °C | RMSE °C | R² | Bias °C |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Historical 2024 benchmark | Selected CatBoost direct | {int(cat['n'])} | {cat['mae']:.3f} | {cat['rmse']:.3f} | {cat['r2']:.3f} | {cat['mean_bias']:.3f} |
| Historical 2024 benchmark | Calibrated ERA5 baseline | {int(era5cal['n'])} | {era5cal['mae']:.3f} | {era5cal['rmse']:.3f} | {era5cal['r2']:.3f} | {era5cal['mean_bias']:.3f} |
| Historical 2024 benchmark | CatBoost residual | {int(residual['n'])} | {residual['mae']:.3f} | {residual['rmse']:.3f} | {residual['r2']:.3f} | {residual['mean_bias']:.3f} |
| Spatial CV 2022–2023 | CatBoost direct | {int(spatial_cv['n'])} | {spatial_cv['mae']:.3f} | {spatial_cv['rmse']:.3f} | {spatial_cv['r2']:.3f} | {spatial_cv['mean_bias']:.3f} |
| Temporal-spatial 2024 | CatBoost direct | {int(temporal_spatial['n'])} | {temporal_spatial['mae']:.3f} | {temporal_spatial['rmse']:.3f} | {temporal_spatial['r2']:.3f} | {temporal_spatial['mean_bias']:.3f} |

The candidate fails to beat the calibrated ERA5 baseline on the historical benchmark. Stronger within-era spatial CV does not transfer temporally, so repeated-cell/spatial results must not be interpreted as operational generalization.

### Common-coverage feature comparison

| Feature set | n | MAE °C | RMSE °C | R² |
| --- | ---: | ---: | ---: | ---: |
{common_lines}

On identical support, S1_CORE is best. Adding ERA5, optical or Dynamic World does not improve this locked CatBoost comparison. Native-coverage metrics are retained separately and are not used to claim feature gains across different samples. Dynamic World remains optional covariate-only, never truth.

## Diagnostics

- Training-threshold hotspot precision/recall/F1: {hotspot['precision']:.3f}/{hotspot['recall']:.3f}/{hotspot['f1']:.3f}.
- Nominal 90% OOF residual interval: width {uncertainty['mean_width_c']:.3f}°C, observed historical-benchmark coverage {uncertainty['historical_benchmark_coverage']:.3f}; not calibrated for held-out/operational use.
- Mean residual Moran's I across four benchmark months: {spatial['mean_morans_i']:.3f}; spatial residual structure remains.
- Independent verified land-cover error was not computed because the locked table has no independent land-cover truth. Dynamic World was not used as evaluation truth.
- CPU-only wall time {resource['total_wall_seconds']:.1f}s; observed process peak RAM {resource['observed_process_peak_ram_bytes']/1024**2:.1f} MiB; GPU/VRAM use = 0.

## Independent validation and decision

- Final validator: **{validation['status']}**, {validation['pass_count']}/{validation['total_count']} checks; unmatched-join negative test PASS.
- Master checksum remains `4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4`.
- Existing 72 + 12 GEE registries remain unchanged/QC-complete; no new GEE task, full-city task, 2026 access, Model B training or Phase 18 execution occurred.
- Existing Model A checkpoints were not replaced; pilot candidates are isolated in `pilot_modeling_artifacts/`.

Final decision: **DEVELOPMENT_ONLY_MODELING_COMPLETED**. Held-out evaluation, operational readiness and full-city expansion remain blocked.
"""
    (REPORT / "final_data_reconciliation_and_pilot_modeling_report.md").write_text(report, encoding="utf-8")

    main_report = REPORT / "phase17_data_recovery_report.md"
    text = main_report.read_text(encoding="utf-8")
    marker = "## Final data reconciliation and controlled pilot modeling"
    summary = f"""

## Final data reconciliation and controlled pilot modeling

- Corrected recovery accounting: 8,000/8,000 master keys matched, 0 unmatched, **0 true original-missing recoveries**; the prior 784 claim is retracted as an incomplete-join error.
- Controlled pilot outcome: **DEVELOPMENT_ONLY_MODELING_COMPLETED**. CatBoost was selected using 2022–2023 grouped temporal CV, but on the 973-row historical 2024 benchmark it achieved MAE {cat['mae']:.3f}°C and R² {cat['r2']:.3f}, worse than calibrated ERA5 MAE {era5cal['mae']:.3f}°C.
- Matching predictors remain absent for all 2,000 held-out keys; no held-out model evaluation was run and no supplemental GEE task was submitted.
- Independent validation: {validation['status']} ({validation['pass_count']}/{validation['total_count']}); negative unmatched-join test PASS.
- Model A is not operationally ready; full-city expansion remains **NOT_APPROVED**; Phase 18 was not started.
- Full evidence: `final_data_reconciliation_and_pilot_modeling_report.md` and `pilot_modeling_artifacts/`.
"""
    if marker in text:
        text = text[:text.index(marker)].rstrip() + summary
    else:
        text = text.rstrip() + summary
    main_report.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({"status": final_block["status"], "report": str((REPORT / "final_data_reconciliation_and_pilot_modeling_report.md").relative_to(ROOT)), "project_readiness_updated": True, "modeling_readiness_updated": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
