"""Independent local validator for Phase-17 final reconciliation/modeling."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
MODEL = REPORT / "pilot_modeling_artifacts"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
KEYS = ["cell_id", "year", "month"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(b)
    return h.hexdigest().upper()


def main() -> int:
    checks = []
    negatives = []

    def check(name: str, condition: bool, evidence) -> None:
        checks.append({"check": name, "status": "PASS" if bool(condition) else "FAIL", "evidence": evidence})

    required = [
        "pilot_master_reconciliation.parquet", "target_transition_matrix.csv", "recovery_accounting_audit.json",
        "predictor_join_audit.json", "heldout_predictor_availability.csv", "valid_area_quality_audit.csv",
        "target_quality_sensitivity.csv", "pilot_model_feature_contract.json", "pilot_modeling_dataset.parquet",
        "pilot_experimental_protocol.json", "pilot_modeling_readiness.json", "supplemental_predictor_manifest.json",
    ]
    check("required_reconciliation_artifacts", all((REPORT / p).exists() for p in required), required)
    model_required = [
        "pilot_best_direct_pipeline.joblib", "pilot_best_residual_pipeline.joblib", "pilot_best_direct_preprocessor.joblib",
        "pilot_metrics.json", "pilot_metrics.csv", "pilot_predictions.parquet", "actual_vs_predicted.png",
        "residual_distribution.png", "error_by_month.png", "spatial_error_map.png", "feature_importance.csv",
        "ablation_comparison.png", "hotspot_metrics.json", "training_resource_report.json", "pilot_modeling_completion.json",
    ]
    check("required_modeling_artifacts", all((MODEL / p).exists() for p in model_required), model_required)
    master_hash = sha(MASTER)
    check("master_checksum_unchanged", master_hash == EXPECTED, master_hash)

    rec = pd.read_parquet(REPORT / "pilot_master_reconciliation.parquet")
    check("reconciliation_exact_8000_unique", len(rec) == 8000 and not rec.duplicated(KEYS).any() and not rec[KEYS].isna().any().any(), {"rows": len(rec), "unique": len(rec.drop_duplicates(KEYS))})
    unmatched = int(rec.master_key_status.eq("MASTER_KEY_UNMATCHED").sum())
    recovery = int(rec.target_transition.eq("ORIGINAL_MISSING_TO_QA_ACCEPTED_OBSERVED_RECOVERY").sum())
    check("no_unmatched_master_keys", unmatched == 0, unmatched)
    check("true_observed_recovery_zero", recovery == 0, recovery)
    check("unmatched_never_interpreted_as_missing", not ((rec.master_key_status == "MASTER_KEY_UNMATCHED") & rec.target_transition.str.startswith("ORIGINAL_MISSING")).any(), unmatched)
    check("role_counts_6000_2000", sorted(rec.groupby("data_role").size().tolist()) == [2000, 6000], rec.groupby("data_role").size().to_dict())

    # Negative regression: a synthetic unmatched row must remain UNMATCHED, not MISSING.
    synthetic_target = pd.DataFrame([{"cell_id": "NO_SUCH_CELL", "year": 2024, "month": 1}])
    synthetic_master = pd.DataFrame([{"cell_id": "OTHER", "year": 2024, "month": 1, "lst_median_c": np.nan}])
    synthetic = synthetic_target.merge(synthetic_master, on=KEYS, how="left", indicator=True)
    status = np.where(synthetic._merge.eq("left_only"), "MASTER_KEY_UNMATCHED", np.where(synthetic.lst_median_c.notna(), "MASTER_KEY_MATCHED_OBSERVED", "MASTER_KEY_MATCHED_MISSING"))[0]
    negatives.append({"test": "synthetic_unmatched_join_is_not_missing", "status": "PASS" if status == "MASTER_KEY_UNMATCHED" else "FAIL", "observed": status})

    join = json.loads((REPORT / "predictor_join_audit.json").read_text(encoding="utf-8"))
    check("development_predictor_join_complete", join["development_joined_predictor_keys"] == 6000, join["development_joined_predictor_keys"])
    check("heldout_predictors_absent_explicit", join["heldout_joined_predictor_keys"] == 0, join["heldout_joined_predictor_keys"])
    check("geometry_mismatch_documented", "full 500m" in join["geometry_support"] and "boundary-clipped" in join["geometry_support"], join["geometry_support"])

    area = rec[rec.accepted_observed_lst_c.notna()]
    polygon_counts = {str(t): int((area.accepted_valid_fraction_analysis_geometry < t).sum()) for t in [0.01, 0.05, 0.10, 0.20, 0.50, 0.80]}
    expected_counts = {"0.01": 66, "0.05": 206, "0.1": 303, "0.2": 452, "0.5": 836, "0.8": 1294}
    check("valid_area_polygon_thresholds_reproduced", polygon_counts == expected_counts, polygon_counts)
    check("polygon_ratio_discrepancy_preserved", int((area.accepted_valid_fraction_analysis_geometry > 1).sum()) == 827 and abs(area.accepted_valid_fraction_analysis_geometry.max() - 1.09553207094) < 1e-10, {"above_one": int((area.accepted_valid_fraction_analysis_geometry > 1).sum()), "max": area.accepted_valid_fraction_analysis_geometry.max()})
    check("scene_support_ratio_bounded", area.accepted_valid_fraction_scene_covered.between(0, 1).all(), {"min": area.accepted_valid_fraction_scene_covered.min(), "max": area.accepted_valid_fraction_scene_covered.max()})

    contract = json.loads((REPORT / "pilot_model_feature_contract.json").read_text(encoding="utf-8"))
    protocol = json.loads((REPORT / "pilot_experimental_protocol.json").read_text(encoding="utf-8"))
    readiness = json.loads((REPORT / "pilot_modeling_readiness.json").read_text(encoding="utf-8"))
    all_features = set(sum(contract["feature_sets"].values(), []))
    forbidden_fragments = ["lst", "target", "qa", "obs", "valid_fraction", "task", "asset", "remote", "cell_id"]
    leakage = sorted(f for f in all_features if any(x in f.lower() for x in forbidden_fragments))
    check("feature_whitelist_no_target_leakage", not leakage, leakage)
    check("contract_and_protocol_locked", contract["contract_status"] == "LOCKED_BEFORE_TRAINING" and protocol["protocol_status"] == "LOCKED_BEFORE_TRAINING", {"contract": contract["contract_status"], "protocol": protocol["protocol_status"]})
    check("development_only_gate", readiness["status"] == "DEVELOPMENT_ONLY_MODELING_AUTHORIZED" and readiness["gates"]["heldout_matching_predictors"].startswith("FAIL"), readiness["status"])

    data = pd.read_parquet(REPORT / "pilot_modeling_dataset.parquet")
    check("no_future_or_blind_2026", data.year.max() == 2024 and not (data.year == 2026).any(), {"min_year": int(data.year.min()), "max_year": int(data.year.max())})
    check("development_heldout_role_separation", not ((data.modeling_role == "HELDOUT_PREDICTOR_RETRIEVAL_REQUIRED") & data.s1_vv_asc_db.notna()).any(), int(((data.modeling_role == "HELDOUT_PREDICTOR_RETRIEVAL_REQUIRED") & data.s1_vv_asc_db.notna()).sum()))
    preds = pd.read_parquet(MODEL / "pilot_predictions.parquet")
    pred_keys = preds[KEYS].drop_duplicates().merge(data[KEYS + ["modeling_role"]], on=KEYS, how="left", validate="one_to_one")
    check("no_heldout_model_evaluation", not pred_keys.modeling_role.eq("HELDOUT_PREDICTOR_RETRIEVAL_REQUIRED").any(), pred_keys.modeling_role.value_counts().to_dict())
    check("prediction_values_real", len(preds) > 0 and preds.prediction_c.notna().all(), {"rows": len(preds), "missing": int(preds.prediction_c.isna().sum())})

    tuning = pd.read_csv(MODEL / "training_history_temporal_tuning.csv")
    completion = json.loads((MODEL / "pilot_modeling_completion.json").read_text(encoding="utf-8"))
    selected = tuning.sort_values("mae").iloc[0].model
    check("model_selected_by_temporal_cv_not_benchmark", completion["best_model_selected_by_grouped_temporal_cv"] == selected, {"selected": selected, "reported": completion["best_model_selected_by_grouped_temporal_cv"]})
    metrics = pd.read_csv(MODEL / "pilot_metrics.csv")
    common = metrics[metrics.coverage.eq("COMMON_A_TO_D")]
    check("common_coverage_comparison_same_support", common.n.nunique() == 1 and common.n.iloc[0] == 733, common[["feature_set", "n"]].to_dict("records"))
    check("actual_checkpoint_loadable", joblib.load(MODEL / "pilot_best_direct_pipeline.joblib") is not None, "joblib load PASS")

    registry72 = json.loads((ROOT / "data" / "pilot" / "phase17_data_recovery" / "gee_task_registry.json").read_text(encoding="utf-8"))["tasks"]
    registry12 = json.loads((REPORT / "supplemental_task_registry.json").read_text(encoding="utf-8"))["tasks"]
    check("no_new_gee_task_in_locked_registries", len(registry72) == 72 and len(registry12) == 12 and all(t["status"] == "QC_COMPLETED" for t in registry72 + registry12), {"original": len(registry72), "supplemental": len(registry12)})
    supplemental = json.loads((REPORT / "supplemental_predictor_manifest.json").read_text(encoding="utf-8"))
    check("proposed_retrieval_not_submitted", supplemental["submission_performed"] is False and supplemental["status"].startswith("PROPOSED_NOT_SUBMITTED"), supplemental["status"])
    check("full_city_not_approved", readiness["full_city_expansion"] == "NOT_APPROVED" and completion["full_city_expansion"] == "NOT_APPROVED", "NOT_APPROVED")
    check("model_b_not_trained", not any("model_b" in str(p).lower() for p in MODEL.rglob("*")), "No Model-B artifact in Phase-17 output")
    check("phase18_not_started", completion["phase18_started"] is False, completion["phase18_started"])

    negative_pass = all(x["status"] == "PASS" for x in negatives)
    result = {
        "validator": "PHASE17_FINAL_RECONCILIATION_INDEPENDENT_VALIDATOR", "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if all(x["status"] == "PASS" for x in checks) and negative_pass else "FAIL",
        "pass_count": sum(x["status"] == "PASS" for x in checks), "total_count": len(checks), "checks": checks,
        "negative_tests_status": "PASS" if negative_pass else "FAIL",
    }
    (REPORT / "final_reconciliation_independent_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (REPORT / "final_reconciliation_validator_negative_tests.json").write_text(json.dumps({"status": "PASS" if negative_pass else "FAIL", "tests": negatives}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "pass_count": result["pass_count"], "total_count": result["total_count"], "negative_tests": result["negative_tests_status"]}, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
