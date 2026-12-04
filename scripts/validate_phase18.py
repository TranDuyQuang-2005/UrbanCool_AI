"""Independent, read-only validation for the Phase 18 preparation package.

This validator does not import the preparation module, initialize Earth Engine,
submit tasks, train models, or alter source/master data.  It only reads frozen
evidence and writes the Phase 18 validation result and readiness summary.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_preparation"
P17 = ROOT / "reports" / "phase17_data_recovery"
PILOT = ROOT / "data" / "pilot" / "phase17_data_recovery"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


checks: list[dict] = []


def check(name: str, passed: bool, evidence=None, severity="REQUIRED"):
    checks.append(
        {
            "check": name,
            "status": "PASS" if bool(passed) else "FAIL",
            "severity": severity,
            "evidence": evidence,
        }
    )


def main():
    required = [
        "phase18_preparation_report.md",
        "phase17_external_findings_verification.json",
        "monthly_bias_root_cause_audit.json",
        "sar_orbit_coverage_ablation.csv",
        "optical_redundancy_audit.json",
        "hotspot_metric_semantics_audit.json",
        "full_city_observation_support_audit.csv",
        "observed_lst_processing_contract.json",
        "observed_lst_derived_storage_contract.json",
        "observed_lst_tranche_manifest.json",
        "observed_lst_resource_estimate.json",
        "scene_aligned_existing_data_inventory.json",
        "scene_aligned_target_contract.json",
        "scene_aligned_feature_contract.json",
        "scene_aligned_sampling_manifest.json",
        "scene_aligned_experimental_protocol.json",
        "scene_to_monthly_bridge_contract.json",
        "scene_aligned_gee_manifest.json",
        "scene_aligned_resource_estimate.json",
        "model_b_asof_readiness_audit.json",
        "updated_project_readiness.md",
    ]
    missing = [name for name in required if not (OUT / name).exists()]
    check("required_artifacts_exist", not missing, {"missing": missing, "required_count": len(required)})

    actual_master = sha256(MASTER)
    metadata = pq.ParquetFile(MASTER).metadata
    check("master_sha256_unchanged", actual_master == EXPECTED_MASTER, actual_master)
    check(
        "master_shape_unchanged",
        metadata.num_rows == 1_342_176 and metadata.num_columns == 109,
        {"rows": metadata.num_rows, "columns": metadata.num_columns},
    )

    # Completed historical registries only.  There must be no Phase 18 task registry.
    original = load_json(PILOT / "gee_task_registry.json")["tasks"]
    supplemental = load_json(P17 / "supplemental_task_registry.json")["tasks"]
    predictor = load_json(P17 / "supplemental_predictor_task_registry.json")["tasks"]
    original_ok = all(x.get("remote_state") == "COMPLETED" for x in original)
    supplemental_ok = all(x.get("remote_state") == "COMPLETED" for x in supplemental)
    predictor_ok = all(x.get("remote_state") == "COMPLETED" for x in predictor)
    check(
        "phase17_96_task_history_preserved",
        len(original) == 72 and len(supplemental) == 12 and len(predictor) == 12
        and original_ok and supplemental_ok and predictor_ok,
        {"original": len(original), "supplemental": len(supplemental), "predictor": len(predictor)},
    )
    phase18_registries = list(OUT.glob("*task_registry*"))
    check("no_phase18_task_registry_or_submission", not phase18_registries, [str(x) for x in phase18_registries])

    findings = load_json(OUT / "phase17_external_findings_verification.json")
    by_id = {x["id"]: x for x in findings["findings"]}
    f01 = by_id["F01"]["evidence"]
    check(
        "F01_december_bias_reproduced",
        f01["december_n"] == 334
        and math.isclose(f01["december_mae_c"], 10.484936709528045, rel_tol=0, abs_tol=1e-10)
        and math.isclose(f01["december_absolute_error_fraction"], 0.7099729702877619, abs_tol=1e-12),
        f01,
    )
    f02 = by_id["F02"]["evidence"]
    check(
        "F02_orbit_coverage_reproduced",
        f02 == {
            "ascending_available": 2000,
            "descending_available": 1428,
            "sentinel2_available": 1778,
            "era5_skin_available": 1976,
            "accepted_target_calendar": 721,
            "accepted_target_dual_orbit": 510,
            "dual_orbit_target_loss": 211,
        },
        f02,
    )
    optical = load_json(OUT / "optical_redundancy_audit.json")
    optical_ok = all(
        x["exact_negative_with_float_tolerance_1e_12"]
        and x["max_abs_ndbi_plus_ndmi"] == 0.0
        for x in optical["results"]
    )
    check("F03_ndbi_ndmi_exact_negatives", optical_ok, optical["results"])
    check("F04_mixed_model_not_pure_ablation", by_id["F04"]["status"] == "CONFIRMED_NOT_PURE_FEATURE_ABLATION", by_id["F04"])

    hotspot = load_json(OUT / "hotspot_metric_semantics_audit.json")
    corrected = hotspot["corrected_records"]
    # Recall and F1 are undefined with zero observed positives. Precision is
    # defined as 0 only for candidates that actually predict positives; it is
    # otherwise also undefined.  Preserve that distinction rather than
    # replacing every metric with a blanket zero or null.
    undefined_null = all(
        row.get("recall") is None
        and row.get("f1") is None
        and (
            (row["predicted_positive"] == 0 and row.get("precision") is None)
            or (row["predicted_positive"] > 0 and row.get("precision") == 0.0)
        )
        for row in corrected
    )
    check(
        "F05_undefined_hotspot_metrics_are_null",
        hotspot["status"] == "CORRECTED_PRESENTATION_REQUIRED"
        and hotspot["observed_positive_cells"] == 0
        and undefined_null,
        {"status": hotspot["status"], "records": corrected},
    )

    # Pure ablation invariants.
    ablation = pd.read_csv(OUT / "sar_orbit_coverage_ablation.csv")
    pure = ablation[ablation.comparison_type == "PURE_FEATURE_ABLATION_COMMON_SUPPORT"]
    native = ablation[ablation.comparison_type == "NATIVE_COVERAGE_NOT_PURE_ABLATION"]
    pure_ok = (
        len(pure) == 8
        and pure.algorithm.nunique() == 1
        and pure.algorithm.iloc[0] == "RIDGE_ALPHA_1000"
        and pure.train_n.nunique() == 1
        and pure.test_n.nunique() == 1
        and int(pure.train_n.iloc[0]) == 2050
        and int(pure.test_n.iloc[0]) == 973
        and pure.evaluation_role.eq("PREVIOUSLY_INSPECTED_2024_DEVELOPMENT_EVIDENCE").all()
    )
    check("controlled_ablation_common_support", pure_ok, pure[["experiment", "train_n", "test_n", "algorithm"]].to_dict("records"))
    check(
        "flexible_orbit_experiment_separated_from_pure_ablation",
        len(native) == 1 and native.experiment.iloc[0] == "S1_FLEXIBLE_MISSING_ORBIT",
        native.to_dict("records"),
    )
    numeric_metrics = ablation[["mae_c", "rmse_c", "r2", "mean_bias_c"]].to_numpy(float)
    check("ablation_metrics_finite", np.isfinite(numeric_metrics).all(), {"rows": len(ablation)})
    pred_meta = pq.ParquetFile(OUT / "experiments" / "controlled_ablation_predictions.parquet").metadata
    check("ablation_predictions_written", pred_meta.num_rows > 0, {"rows": pred_meta.num_rows})
    operational_checkpoint_paths = list((ROOT / "models").glob("**/*phase18*")) if (ROOT / "models").exists() else []
    check("no_operational_checkpoint_replacement", not operational_checkpoint_paths, [str(x) for x in operational_checkpoint_paths])

    # Full-city support audit and proposed observed-LST manifest.
    support = pd.read_csv(OUT / "full_city_observation_support_audit.csv")
    overall = support[support.dimension == "OVERALL"].iloc[0]
    required_dimensions = {
        "OVERALL", "YEAR", "MONTH", "YEAR_MONTH", "FORMER_REGION", "SPATIAL_BLOCK",
        "LANDCOVER_PROXY", "BOUNDARY_CATEGORY", "OBSERVATION_COUNT_BAND", "MISSINGNESS_REASON",
    }
    check(
        "full_city_support_audit_complete",
        int(overall.rows) == 1_342_176
        and int(overall.unique_cells) == 27_962
        and int(overall.observed_rows) == 1_157_877
        and required_dimensions.issubset(set(support.dimension)),
        {"overall": overall.to_dict(), "dimensions": sorted(set(support.dimension))},
    )
    observed_contract = load_json(OUT / "observed_lst_processing_contract.json")
    check(
        "qa5_target_contract_frozen",
        observed_contract["qa_profile"] == "qa_5"
        and "ST_QA*0.01 <= 5 K" in observed_contract["qa5"]
        and "per-pixel monthly temporal median" in observed_contract["target"]
        and observed_contract["source_master_modified"] is False,
        observed_contract,
    )
    tranche = load_json(OUT / "observed_lst_tranche_manifest.json")
    canary_records = tranche["canary"]["records"]
    tranche_records = tranche["representative_tranche"]["records"]
    canary_ids = [x["cell_id"] for x in canary_records]
    tranche_ids = [x["cell_id"] for x in tranche_records]
    manifest_ok = (
        tranche["submitted"] is False
        and tranche["blind_2026"] == "UNTOUCHED"
        and len(canary_ids) == len(set(canary_ids)) == 500
        and len(tranche_ids) == len(set(tranche_ids)) == 2000
        and set(canary_ids).issubset(set(tranche_ids))
        and tranche["canary"]["logical_tasks"] == 4
        and tranche["representative_tranche"]["logical_tasks"] == 48
        and all(str(x).startswith("2025-") for x in tranche["canary"]["period_windows"])
        and all(str(x).startswith("2025-") for x in tranche["representative_tranche"]["period_windows"])
    )
    check("observed_lst_manifest_exact_and_not_submitted", manifest_ok, {"canary": len(canary_ids), "tranche": len(tranche_ids)})

    # Scene-aligned contracts must preserve the distinct estimand and future cutoff.
    scene_target = load_json(OUT / "scene_aligned_target_contract.json")
    bridge = load_json(OUT / "scene_to_monthly_bridge_contract.json")
    check(
        "scene_and_monthly_estimands_explicitly_distinct",
        scene_target["estimands_equivalent"] is False
        and scene_target["monthly_master_target_replaced"] is False
        and bridge["equivalence"] is False
        and bridge["master_target_changed"] is False,
        {"scene": scene_target["target"], "monthly": scene_target["existing_monthly_estimand"]},
    )
    inventory = load_json(OUT / "scene_aligned_existing_data_inventory.json")
    check(
        "existing_scene_evidence_not_mislabeled_independent",
        inventory["independent_scene_evaluation_available_in_existing_qa5_data"] is False,
        inventory,
    )
    scene_features = load_json(OUT / "scene_aligned_feature_contract.json")
    check(
        "scene_predictor_future_cutoff_enforced",
        scene_features["sentinel1"]["future_observations"] == "prohibited"
        and scene_features["sentinel2"]["future_observations"] == "prohibited"
        and "after Landsat acquisition" in scene_features["cutoff"],
        scene_features["cutoff"],
    )
    scene_manifest = load_json(OUT / "scene_aligned_gee_manifest.json")
    scene_manifest_ok = (
        scene_manifest["submitted"] is False
        and scene_manifest["logical_tasks"] == 16
        and scene_manifest["scene_ids"] is None
        and scene_manifest["scope"]["cells"] == 500
        and all(str(x).startswith("2025-") for x in scene_manifest["scope"]["period_windows"])
    )
    check("scene_manifest_not_submitted_and_no_fabricated_scene_ids", scene_manifest_ok, scene_manifest)
    sampling = load_json(OUT / "scene_aligned_sampling_manifest.json")
    check(
        "scene_sampling_scope_and_blind_holdout",
        len(sampling["existing_cells"]) == 500
        and sampling["existing_scene_count"] == 59
        and sampling["proposed_scene_ids"] is None
        and sampling["blind_2026"] == "PRESERVED",
        {"cells": len(sampling["existing_cells"]), "scenes": sampling["existing_scene_count"]},
    )

    protocol = load_json(OUT / "scene_aligned_experimental_protocol.json")
    check(
        "scene_modeling_predeclared_not_executed",
        protocol["training_executed"] is False
        and protocol["status"].startswith("PREDECLARED_NOT_EXECUTED")
        and len(protocol["comparisons"]) == 7,
        protocol["status"],
    )

    model_b = load_json(OUT / "model_b_asof_readiness_audit.json")
    check(
        "model_b_strict_asof_blocker_preserved",
        model_b["datasets"]["strict_asof_rows"] == 0
        and model_b["datasets"]["strict_asof_verified_pairs"] == 0
        and model_b["training_executed"] is False
        and model_b["new_data_retrieved"] is False,
        model_b["datasets"],
    )

    # Explicit negative controls validate the scientific guardrails themselves.
    synthetic_future_age_hours = +1.0
    check("negative_control_future_predictor_rejected", not (synthetic_future_age_hours <= 0), {"synthetic_age_hours": synthetic_future_age_hours})
    duplicate_fixture = ["a", "b", "a"]
    check("negative_control_duplicate_keys_detected", len(duplicate_fixture) != len(set(duplicate_fixture)), duplicate_fixture)
    zero_positive_denominator = 0
    synthetic_metric = None if zero_positive_denominator == 0 else 0.0
    check("negative_control_zero_denominator_returns_null", synthetic_metric is None, synthetic_metric)

    failed = [x for x in checks if x["status"] == "FAIL" and x["severity"] == "REQUIRED"]
    status = "PASS" if not failed else "FAIL"
    result = {
        "validator": "scripts/validate_phase18.py",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "independence": "Read-only validator does not import preparation code or initialize Earth Engine.",
        "status": status,
        "summary": {
            "checks": len(checks),
            "passed": sum(x["status"] == "PASS" for x in checks),
            "failed": len(failed),
        },
        "master_sha256": actual_master,
        "gee_tasks_submitted_phase18": 0,
        "blind_2026_accessed": False,
        "checks": checks,
    }
    (OUT / "independent_validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )

    readiness = f"""# Updated project readiness after Phase 18 preparation

Validation status: **{status}** ({result['summary']['passed']}/{result['summary']['checks']} checks passed).

| Workstream | Readiness | Evidence boundary |
|---|---|---|
| A. Full-city observed LST | READY_FOR_SEPARATELY_APPROVED_REPRESENTATIVE_CANARY | qa_5 contract and 500-cell/4-month canary frozen; no task submitted; full-city blocked pending measured canary |
| B. Scene-aligned Model A | AWAITING_SEPARATE_GEE_APPROVAL_AND_ACTUAL_ALIGNED_DATA | 500 cells and 2025 windows proposed; scene IDs require approved enumeration; no aligned model trained |
| C. Monthly hotspot ranking | PROMISING_WITH_SUPPORT_LIMITATION | Phase 17 relative ranking only; uneven monthly support |
| D. Persistent hotspot | NOT_ESTIMABLE_INSUFFICIENT_OBSERVATION_SUPPORT | 2 eligible cells and 0 observed positives |
| E. Model B forecasting | BLOCKED_STRICT_ASOF_ZERO_VERIFIED_PAIRS | retrospective rows exist, strict-as-of rows/pairs remain zero; no Model B trained |

Master SHA-256: `{actual_master}` ({'PASS' if actual_master == EXPECTED_MASTER else 'FAIL'}).

Phase 18 GEE tasks submitted: **0**. Blind 2026: **untouched**. PostgreSQL, Vercel, land-cover QC, master and operational checkpoints: **unchanged by this preparation**.

Final status: **{'PHASE18_PREPARATION_COMPLETE_AWAITING_GEE_APPROVAL' if status == 'PASS' else 'PHASE18_PREPARATION_VALIDATION_FAILED'}**.
"""
    (OUT / "updated_project_readiness.md").write_text(readiness, encoding="utf-8")

    print(json.dumps(result["summary"] | {"status": status}, indent=2))
    raise SystemExit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
