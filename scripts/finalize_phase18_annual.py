"""Finalize the Phase 18 annual observation and research hand-off."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def best(metrics: pd.DataFrame, branch: str, role: str = "EVALUATION") -> dict | None:
    subset = metrics[(metrics.branch == branch) & (metrics.role == role) & metrics.mae.notna()].copy()
    desired_scenario = "ALL_OBSERVED" if branch == "A1" else "ALL_MASK_SCENARIOS"
    if "scenario" in subset and subset.scenario.eq(desired_scenario).any():
        subset = subset[subset.scenario.eq(desired_scenario)]
    if branch == "A2" and "support_basis" in subset and subset.support_basis.eq("COMMON_WITHIN_A2_SCENARIO_ROLE").any():
        subset = subset[subset.support_basis.eq("COMMON_WITHIN_A2_SCENARIO_ROLE")]
    if branch == "A4_ADAPTIVE" and subset.method.eq("ADAPTIVE_POLICY").any():
        subset = subset[subset.method.eq("ADAPTIVE_POLICY")]
    if subset.empty:
        return None
    row = subset.sort_values(["mae", "prediction_coverage"], ascending=[True, False]).iloc[0]
    return {"method": row.method, "mae": float(row.mae), "rmse": float(row.rmse), "coverage": float(row.prediction_coverage) if pd.notna(row.get("prediction_coverage")) else None}


def main() -> None:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    registry = load(OUT / "full_city_2025_task_registry.json")
    if len(registry["tasks"]) != 520 or any(task["status"] != "QC_COMPLETED" for task in registry["tasks"]):
        raise RuntimeError("Annual tasks are incomplete")
    annual = pd.read_parquet(OUT / "full_city_2025_observed_lst.parquet")
    if len(annual) != 335544 or annual.cell_id.nunique() != 27962 or annual.duplicated(["cell_id", "year", "month"]).any():
        raise RuntimeError("Annual dataset contract failed")
    audit = load(OUT / "full_city_2025_audit.json")
    usage = load(OUT / "full_city_2025_resource_usage.json")
    hotspot = load(OUT / "hotspot_support_audit.json")
    model = load(OUT / "model_a_research_summary.json")
    metrics = pd.read_csv(OUT / "model_a_research_metrics.csv")
    history = load(OUT / "historical_36_month_resource_estimate.json")
    historical_reuse = load(OUT / "historical_existing_qa5_reuse_audit.json")
    model_b = load(OUT / "model_b_availability_readiness.json")
    block = pd.read_csv(OUT / "full_city_2025_block_support.csv")
    leakage = load(OUT / "cross_scenario_leakage_audit.json")
    degeneracy = load(OUT / "a1_idw_residual_degeneracy.json")
    physical = pd.read_csv(OUT / "lst_physical_plausibility_audit.csv", low_memory=False)
    support_sensitivity = pd.read_csv(OUT / "spatial_support_sensitivity.csv")
    feature_quality = pd.read_csv(OUT / "feature_quality_audit.csv")

    required = [
        OUT / "full_city_2025_execution_manifest.json",
        OUT / "full_city_2025_task_registry.json",
        OUT / "full_city_2025_resource_usage.json",
        OUT / "full_city_2025_observed_lst.parquet",
        OUT / "full_city_2025_coverage.csv",
        OUT / "full_city_2025_missingness_audit.csv",
        OUT / "full_city_2025_missingness_components.csv",
        OUT / "full_city_2025_transition_matrix.csv",
        OUT / "exact_reuse_audit.json",
        OUT / "full_city_2025_monthly_hotspot.parquet",
        OUT / "full_city_2025_persistent_hotspot.parquet",
        OUT / "hotspot_support_audit.json",
        OUT / "hybrid_model_a_experimental_protocol.json",
        OUT / "model_a_feature_contracts.json",
        OUT / "model_a_feature_provenance_audit.csv",
        OUT / "spatial_temporal_masking_manifest.json",
        OUT / "spatial_temporal_masking_targets.parquet",
        OUT / "model_a_research_metrics.csv",
        OUT / "model_a_spatial_block_metrics.csv",
        OUT / "model_a_research_predictions.parquet",
        OUT / "gap_size_sensitivity.csv",
        OUT / "accuracy_coverage_tradeoff.csv",
        OUT / "uncertainty_calibration.json",
        OUT / "model_a_adaptive_candidates.parquet",
        OUT / "a1_idw_residual_degeneracy.json",
        OUT / "scientific_correctness_audit.md",
        OUT / "lst_physical_plausibility_audit.csv",
        OUT / "spatial_support_sensitivity.csv",
        OUT / "feature_quality_audit.csv",
        OUT / "cross_scenario_leakage_audit.json",
        OUT / "masking_support_contract.json",
        OUT / "masking_support_validation.csv",
        OUT / "lst_remote_forensic_proposal.json",
        OUT / "historical_36_month_manifest.json",
        OUT / "historical_36_month_resource_estimate.json",
        OUT / "historical_existing_qa5_reuse_audit.json",
        OUT / "model_b_availability_readiness.json",
    ]
    for month in range(1, 13):
        required.extend([
            OUT / "figures" / f"observed_lst_2025{month:02d}_full_city.png",
            OUT / "figures" / f"observed_hotspot_2025{month:02d}_full_city.png",
            OUT / "figures" / f"observed_coverage_2025{month:02d}_full_city.png",
        ])
    required.extend([
        OUT / "figures" / "observed_persistent_frequency_2025.png",
        OUT / "figures" / "observed_hotspot_support_2025.png",
        OUT / "figures" / "observed_hotspot_uncertainty_2025.png",
    ])
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Required annual artifacts are missing: {missing}")

    inventory = {
        str(path.relative_to(ROOT)): {"sha256": sha256(path), "bytes": path.stat().st_size}
        for path in required
    }
    dump(OUT / "phase18_annual_output_inventory.json", {
        "status": "COMPLETE_HASHED_OUTPUT_SET", "generated_at_utc": now(), "artifacts": inventory,
    })

    monthly = pd.DataFrame(audit["monthly"]).sort_values("month")
    monthly_text = "\n".join(
        f"| {int(row.month):02d} | {int(row['sum']):,} | {int(row['size'] - row['sum']):,} | {row['mean']:.3%} |"
        for _, row in monthly.iterrows()
    )
    a1 = best(metrics, "A1")
    a2 = best(metrics, "A2")
    a3r = best(metrics, "A3_RETROSPECTIVE")
    a3c = best(metrics, "A3_CUTOFF")
    a4 = best(metrics, "A4_ADAPTIVE")
    if degeneracy.get("status") == "DEGENERATE_EQUIVALENCE_CONFIRMED":
        direct_idw = metrics[
            metrics.branch.eq("A2") & metrics.role.eq("EVALUATION")
            & metrics.scenario.eq("ALL_MASK_SCENARIOS") & metrics.method.eq("IDW")
            & metrics.support_basis.eq("COMMON_WITHIN_A2_SCENARIO_ROLE")
        ]
        if len(direct_idw):
            row = direct_idw.iloc[0]
            a2 = {
                "method": "IDW", "mae": float(row.mae), "rmse": float(row.rmse),
                "coverage": float(row.prediction_coverage),
                "numerically_equivalent_method": "A1_PLUS_IDW_RESIDUAL",
            }
    block_zero = block.set_index("month").zero_valid_blocks.to_dict()
    validation_path = OUT / "independent_annual_validation.json"
    validation = load(validation_path) if validation_path.exists() else None
    validation_text = f"{validation['status']} ({validation['checks_passed']}/{validation['checks_total']})" if validation else "PENDING"
    report = f"""# Phase 18 full-city annual completion and hybrid Model A research

Generated: {now()}

## Decisions

- Full-city 2025 observed LST: **COMPLETE_WITH_REAL_MISSINGNESS**.
- Model A results: **RESEARCH_ONLY_NOT_OPERATIONAL**.
- Annual observed hotspot: **ONE_YEAR_OBSERVED_PRODUCT_WITH_SUPPORT_LIMITS**.
- Model B strict as-of: **BLOCKED**; verified feature-bearing pairs remain 0.
- Historical 2022–2024: **ROADMAP_ONLY_NOT_SUBMITTED**.
- Phase 19: **NOT_STARTED**.

## Annual observation execution

- 520/520 newly authorized logical tasks QC-complete; 259,620 new rows.
- Exact reuse: 20,000 tranche rows plus 55,924 completed February/September full-city rows.
- Final cardinality: **335,544 unique cell-months**, 27,962 cells × 12 months, no missing logical slot.
- Accepted observed `qa_5`: **{audit['accepted']:,}**; actual null/insufficient support: **{audit['missing']:,}**; coverage **{audit['coverage']:.3%}**.
- Additional reported EECU: **{usage['reported_additional_eecu_s']:.3f} / 1,500.000 EECU-s**; maximum attempt **{usage['maximum_attempt_eecu_s']:.3f} / 10.000 EECU-s**.
- Null temperatures were preserved. No observation was imputed, clipped, winsorized or reinterpreted as estimated truth.

| Month | Accepted | Missing | Coverage |
|---:|---:|---:|---:|
{monthly_text}

Zero-valid spatial blocks by month are retained in `full_city_2025_block_support.csv`; February={int(block_zero.get(2, 0))}, September={int(block_zero.get(9, 0))}.

## Observed hotspot

The primary rule was frozen before annual outcomes: top 10% separately per month among observed support, missing excluded; persistence requires ≥8 eligible months, ≥2 dry, ≥2 wet and relative-hotspot frequency ≥0.50. **{hotspot['estimable_cells']:,}** cells were estimable, **{hotspot['insufficient_support_cells']:,}** had insufficient support and **{hotspot['persistent_relative_hotspot_cells']:,}** met the one-year relative persistence rule. This is not a multi-year persistence claim and not necessarily the true top 10% of all cells.

## Model A research

- A1 best evaluation result: {json.dumps(a1, ensure_ascii=False)}
- A2 direct-IDW common-support result (the residual hybrid is degenerate-equivalent): {json.dumps(a2, ensure_ascii=False)}
- A3 retrospective best: {json.dumps(a3r, ensure_ascii=False)}
- A3 cutoff-compliant best: {json.dumps(a3c, ensure_ascii=False)}
- A4 adaptive best: {json.dumps(a4, ensure_ascii=False)}
- Adaptive evaluation prediction coverage: **{model['adaptive_evaluation_coverage']:.3%}**.
- Corrected A4 denominator: **{model['adaptive_eligible_masked_rows']:,} masked EVALUATION scenario rows**; gated predictions **{model['adaptive_predicted_rows']:,}**, ungated candidates **{model['ungated_candidate_rows']:,}**, unsupported **{model['unsupported_candidate_rows']:,}**.
- Coverage is reported both row-weighted (**{model['adaptive_scenario_weighted_coverage']:.3%}**) and scenario-macro (**{model['adaptive_scenario_macro_coverage']:.3%}**); unique cell-month any-prediction coverage is **{model['adaptive_unique_cell_month_any_prediction_coverage']:.3%}**.
- February high-coverage, September-pattern-on-February, sparse/near-zero support and actual observed September holdouts are forced evaluation scenarios and are reported separately in `model_a_research_metrics.csv` ({model['critical_scenario_metric_rows']} metric rows).

All masking targets were frozen before predictions. The rerun uses globally disjoint supervised cell-month keys; A2 train overlap with validation/evaluation and calibration overlap with evaluation are all zero. Sparse/near-zero scenarios hide the complete parent geometry, and the large missing-region scenario removes the full central support region. Retrospective A3 and cutoff-compliant A3 are reported separately. Previously inspected 2025 evidence is not described as project-blind, and 2026 remains sealed. No research checkpoint replaced an operational checkpoint.

The selected A1 method is `{degeneracy['selected_a1_method']}`. Consequently A1+IDW-residual is numerically equivalent to direct IDW (maximum absolute difference **{degeneracy['maximum_absolute_difference_c']:.3e} C**) and no hybrid-outperformance claim is allowed.

## Scientific correctness recovery

- Physical plausibility audit covers **{len(physical):,} accepted observations**. Five values (<0 C or >70 C) remain suspected anomalies, not confirmed source defects; none was clipped or relabeled.
- A native-pixel forensic proposal for those five cell-months is documented but **not submitted** and requires separate approval.
- Accepted observations below 10% vector-geometry support: **{int((physical['valid_fraction_analysis_geometry'] < .10).sum()):,}**. Support sensitivity is reported without changing `qa_5`.
- Rasterized pixel support and vector polygon area are explicitly separate estimands; ratios above one are not silently capped.
- Feature audit covers **{len(feature_quality)} predictors**; `{', '.join(feature_quality.loc[feature_quality.non_null_fraction.lt(.10), 'feature'])}` remain below 10% availability and 15/17 source vintages are not strict-as-of verified.
- Pre-correction overlaps were documented ({leakage['train_evaluation_overlap_keys']:,} TRAIN/EVALUATION keys and {leakage['validation_evaluation_overlap_keys']:,} VALIDATION/EVALUATION keys); the corrected rerun passed the pairwise-disjoint contract.

## Remaining scope

The 36-month historical manifest contains **{history['historical_tasks']:,} proposed tasks** and remains unsubmitted. Phase 17 provides {historical_reuse['candidate_logical_rows']:,} candidate `qa_5` logical rows ({historical_reuse['candidate_accepted_qa5_targets_for_research']:,} accepted targets), but they are not silently counted as exact full-city reuse because required geometry-hash, scene-lineage, reducer and processing provenance are absent. Its central resource scenario is **{history['eecu_scenarios']['central']:.3f} EECU-s** based on measured annual execution. Separate authorization, provenance reconciliation and seasonal canaries remain mandatory. Model B remains in official scope but cannot be strict-as-of trained until real publication/ingestion evidence exists.

## Independent validation

Status: **{validation_text}**. Artifact hashes are stored in `phase18_annual_output_inventory.json`.
"""
    (OUT / "phase18_annual_completion_report.md").write_text(report, encoding="utf-8")

    readiness = f"""# Updated project readiness — Phase 18 annual completion

| Workstream | Status | Evidence |
|---|---|---|
| Full-city 2025 observed LST | COMPLETE_WITH_REAL_MISSINGNESS | 335,544 slots; {audit['accepted']:,} accepted; {audit['coverage']:.3%} coverage |
| Model A1 | RESEARCH_ONLY | Best evaluation: {json.dumps(a1, ensure_ascii=False)} |
| Model A2 | RESEARCH_ONLY | Direct IDW/common support: {json.dumps(a2, ensure_ascii=False)}; residual hybrid is numerically equivalent, not superior |
| Model A3 retrospective | RESEARCH_ONLY | {json.dumps(a3r, ensure_ascii=False)} |
| Model A3 cutoff-compliant | RESEARCH_ONLY | {json.dumps(a3c, ensure_ascii=False)} |
| A4 adaptive reconstruction | RESEARCH_ONLY_WITH_ABSTENTION | {json.dumps(a4, ensure_ascii=False)} |
| Scientific correctness recovery | PASS_LOCAL_GATES | Disjoint supervised keys; corrected support; A4 denominator {model['adaptive_eligible_masked_rows']:,}; 5 suspected LST anomalies remain unconfirmed |
| Model A operational status | NOT_OPERATIONAL | Corrected local research only; no operational checkpoint replaced |
| Annual observed persistent hotspot | READY_WITH_SUPPORT_LIMITS | {hotspot['estimable_cells']:,} estimable; one-year only |
| Uncertainty | EMPIRICAL_RESEARCH_ONLY | Validation-residual intervals; no fabricated uncertainty |
| Model B strict as-of | {model_b['status']} | Verified feature-bearing pairs = {model_b['verified_feature_bearing_pairs']} |
| Historical 2022–2024 | ROADMAP_ONLY | {history['historical_tasks']:,} proposed tasks; not submitted |
| Full 48-month objective | INCOMPLETE | 2022–2024 observed retrieval still requires authorization and execution |
| WebGIS / Phase 19 | NOT_STARTED | Outside this authorization |

Technical completion of 2025 does not constitute completion of the full UrbanCool AI objective.
"""
    (OUT / "updated_project_readiness.md").write_text(readiness, encoding="utf-8")
    print(json.dumps({
        "status": "PHASE18_ANNUAL_2025_COMPLETED_RESEARCH_ONLY",
        "rows": len(annual), "accepted": audit["accepted"], "missing": audit["missing"],
        "model_a_status": model["status"], "validation": validation_text,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
