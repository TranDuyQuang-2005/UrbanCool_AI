"""Independent Phase-17 artifact, safety, and completeness validator."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.phase17_qa_recovery import LOGICAL_KEY, logical_key_audit, logical_key_series


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data/full_city/master/grid_month_features.parquet"
MANIFEST = ROOT / "data/full_city/master/phase14_master_manifest.json"
OUT = ROOT / "reports/phase17_data_recovery"
PILOT = ROOT / "data/pilot/phase17_data_recovery"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    checks = []

    def check(name: str, passed: bool, **evidence) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", **evidence})

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = {item["artifact"]: item for item in manifest["artifacts"]}[MASTER.name]["sha256"].upper()
    actual = sha(MASTER)
    check("master_checksum_unchanged", actual == expected, expected=expected, actual=actual)

    required = [
        OUT / "earth_engine_access_probe.json", OUT / "earth_engine_runtime_status.json",
        OUT / "earth_engine_multisource_smoke.json", OUT / "resource_usage_report.json",
        OUT / "target_forensic_audit.csv", OUT / "target_control_cohort.csv",
        OUT / "forensic_summary.json", OUT / "forensic_extreme_scene_summary.csv",
        OUT / "outlier_evidence_report.md", OUT / "landsat_lst_quality_contract.json",
        OUT / "qa_sensitivity_analysis.csv", OUT / "multisource_inventory.csv",
        OUT / "source_coverage_actual.csv", OUT / "missing_coverage_comparison.csv",
        OUT / "joint_feature_coverage.csv", OUT / "cross_source_consistency.csv",
        OUT / "data_feasibility_evaluation.json", OUT / "full_city_expansion_cost_estimate.json",
        OUT / "phase17_data_recovery_report.md", OUT / "project_readiness_update.json", OUT / "modeling_readiness.json",
        OUT / "validation_results.json", OUT / "run_completion.json",
        OUT / "independent_blind_evaluation_protocol.json",
        OUT / "external_diagnostic_findings.json", OUT / "control_duplicate_audit.csv",
        OUT / "corrected_target_control_cohort.csv", OUT / "corrected_control_sampling_report.json",
        OUT / "geometry_contract_audit.json",
        OUT / "july_2023_geometry_comparison.csv", OUT / "valid_area_denominator_audit.json",
        OUT / "qa_factorial_experiment_contract.json", OUT / "supplemental_gee_manifest.json",
        OUT / "supplemental_resource_estimate.json", OUT / "era5_scene_alignment_contract.json",
        OUT / "qa_recovery_readiness.json",
        PILOT / "pilot_cells_500.csv", PILOT / "pilot_cell_month_manifest.csv",
        PILOT / "forensic_cell_month_manifest.csv", PILOT / "pilot_manifest.json",
        PILOT / "gee_task_manifest.csv", PILOT / "gee_task_registry.json",
        PILOT / "gee_execution_state.json", PILOT / "pilot_output_manifest.json",
        PILOT / "pilot_monthly_level.parquet", PILOT / "pilot_scene_level.parquet",
        PILOT / "forensic_monthly_profiles.parquet", PILOT / "forensic_scene_lineage.parquet",
        PILOT / "forensic_retrieval_manifest.json",
    ]
    for path in required:
        check(f"artifact:{path.relative_to(ROOT)}", path.exists() and path.stat().st_size > 0,
              size_bytes=path.stat().st_size if path.exists() else 0)

    cells = pd.read_csv(PILOT / "pilot_cells_500.csv", dtype={"cell_id": str})
    check("pilot_500_unique_cells", len(cells) == 500 and cells.cell_id.nunique() == 500,
          rows=len(cells), unique_cells=cells.cell_id.nunique())
    check("pilot_geographic_coverage", cells.former_region.nunique(dropna=False) >= 3,
          regions=cells.former_region.nunique(dropna=False))
    check("pilot_preserves_missing_stratum",
          cells.availability_band.eq("MOSTLY_MISSING").any() and cells.quality_band.eq("NO_VALID_LST").any(),
          mostly_missing=int(cells.availability_band.eq("MOSTLY_MISSING").sum()),
          no_valid_lst=int(cells.quality_band.eq("NO_VALID_LST").sum()))

    cell_month = pd.read_csv(PILOT / "pilot_cell_month_manifest.csv", dtype={"cell_id": str})
    check("pilot_6000_unique_cell_months",
          len(cell_month) == 6000 and not cell_month[["cell_id", "year", "month"]].duplicated().any(),
          rows=len(cell_month))
    check("development_pilot_excludes_2025_2026", set(cell_month.year) <= {2022, 2023, 2024},
          years=sorted(cell_month.year.unique().tolist()))

    locked = json.loads((PILOT / "pilot_manifest.json").read_text(encoding="utf-8"))
    hash_ok = (
        locked.get("cell_manifest_sha256") == sha(PILOT / "pilot_cells_500.csv")
        and locked.get("cell_month_manifest_sha256") == sha(PILOT / "pilot_cell_month_manifest.csv")
        and locked.get("forensic_manifest_sha256") == sha(PILOT / "forensic_cell_month_manifest.csv")
    )
    check("locked_input_manifest_hashes", hash_ok)

    planned = pd.read_csv(PILOT / "gee_task_manifest.csv")
    registry = json.loads((PILOT / "gee_task_registry.json").read_text(encoding="utf-8"))
    registry_tasks = registry.get("tasks", [])
    check("locked_task_plan_72", len(planned) == 72, planned=len(planned))
    check("registry_72_qc_completed",
          len(registry_tasks) == 72 and all(task.get("status") == "QC_COMPLETED" for task in registry_tasks),
          registered=len(registry_tasks), qc_completed=sum(task.get("status") == "QC_COMPLETED" for task in registry_tasks))
    check("registry_duplicate_prevention", len({task.get("task_key") for task in registry_tasks}) == 72,
          unique_task_keys=len({task.get("task_key") for task in registry_tasks}))

    runtime = json.loads((OUT / "earth_engine_runtime_status.json").read_text(encoding="utf-8"))
    check("earth_engine_authentication", runtime.get("authentication_probe") == 1 and runtime.get("status") == "PASS")
    check("earth_engine_registration", runtime.get("registration_state") == "REGISTERED_NOT_COMMERCIALLY")
    check("remote_attempt_accounting",
          runtime.get("phase17_remote_attempts") == 74
          and runtime.get("state_counts", {}).get("COMPLETED") == 72
          and runtime.get("state_counts", {}).get("FAILED") == 2
          and runtime.get("active_attempts") == 0,
          attempts=runtime.get("phase17_remote_attempts"), states=runtime.get("state_counts"), active=runtime.get("active_attempts"))
    check("no_credentials_logged", runtime.get("credential_material_logged") is False)

    monthly = pd.read_parquet(PILOT / "pilot_monthly_level.parquet")
    check("real_monthly_output_6000",
          len(monthly) == 6000 and monthly.data_status.eq("REAL_GEE_PILOT_QC_COMPLETED").all()
          and not monthly[["cell_id", "year", "month"]].duplicated().any(), rows=len(monthly))
    check("real_monthly_output_excludes_2026", not monthly.year.eq(2026).any(), years=sorted(monthly.year.unique().tolist()))
    check("all_six_source_groups_present",
          all(column in monthly for column in ("lst_q0_c", "s1_vv_asc_db", "modis_terra_day_c",
                                                "modis_aqua_day_c", "era5_skin_c", "s2_ndvi", "dw_water_prob")))

    scene = pd.read_parquet(PILOT / "pilot_scene_level.parquet")
    check("real_scene_output", len(scene) == 117000 and scene.scene_id.notna().any()
          and scene.acquisition_datetime_utc.notna().any(), rows=len(scene))
    output_manifest = json.loads((PILOT / "pilot_output_manifest.json").read_text(encoding="utf-8"))
    check("pilot_output_checksums",
          output_manifest.get("monthly_sha256") == sha(PILOT / "pilot_monthly_level.parquet")
          and output_manifest.get("scene_sha256") == sha(PILOT / "pilot_scene_level.parquet"))

    forensic_monthly = pd.read_parquet(PILOT / "forensic_monthly_profiles.parquet")
    forensic_scene = pd.read_parquet(PILOT / "forensic_scene_lineage.parquet")
    check("forensic_448_monthly_rows",
          len(forensic_monthly) == 448 and forensic_monthly.cohort.value_counts().to_dict() == {
              "OUTLIER_224": 224, "NORMAL_CONTROL_224": 224},
          rows=len(forensic_monthly), cohorts=forensic_monthly.cohort.value_counts().to_dict())
    legacy_forensic_controls = forensic_monthly[forensic_monthly.cohort.eq("NORMAL_CONTROL_224")]
    legacy_forensic_audit = logical_key_audit(legacy_forensic_controls)
    check("legacy_forensic_controls_known_nonindependent",
          legacy_forensic_audit["row_count"] == 224 and legacy_forensic_audit["unique_key_count"] == 6
          and not legacy_forensic_audit["is_unique"], **legacy_forensic_audit)
    check("forensic_scene_lineage_complete_schema",
          len(forensic_scene) == 4092 and all(column in forensic_scene for column in (
              "scene_id", "acquisition_time_ms", "raw_st_b10_dn_mean", "st_qa_k_mean",
              "st_cdist_km_mean", "st_emsd_mean", "lst_q0_c_mean")), rows=len(forensic_scene))
    check("forensic_excludes_2026", not forensic_monthly.year.eq(2026).any() and not forensic_scene.year.eq(2026).any())

    outlier = pd.read_csv(OUT / "target_forensic_audit.csv", dtype={"cell_id": str})
    control = pd.read_csv(OUT / "target_control_cohort.csv", dtype={"cell_id": str})
    corrected = pd.read_csv(OUT / "corrected_target_control_cohort.csv", dtype={"cell_id": str})
    outlier_audit = logical_key_audit(outlier)
    legacy_control_audit = logical_key_audit(control)
    corrected_audit = logical_key_audit(corrected)
    check("outlier_224_unique", len(outlier) == 224 and outlier_audit["unique_key_count"] == 224
          and outlier_audit["is_unique"], **outlier_audit)
    check("legacy_control_duplication_detected_not_hidden",
          len(control) == 224 and legacy_control_audit["unique_key_count"] == 6
          and not legacy_control_audit["is_unique"], **legacy_control_audit)
    check("corrected_control_224_unique",
          len(corrected) == 224 and corrected_audit["unique_key_count"] == 224
          and corrected_audit["is_unique"], **corrected_audit)
    overlap = set(logical_key_series(outlier)) & set(logical_key_series(corrected))
    check("corrected_control_no_outlier_overlap", len(overlap) == 0, overlap_count=len(overlap))
    check("corrected_control_join_cardinality",
          corrected.matched_outlier_key.nunique() == 224
          and not corrected.matched_outlier_key.duplicated().any(),
          matched_outlier_keys=int(corrected.matched_outlier_key.nunique()))
    check("corrected_control_strata_present",
          corrected.temperature_quintile.nunique() == 5
          and corrected.valid_area_quartile.nunique() >= 2
          and corrected.observation_quartile.nunique() >= 3
          and corrected.former_region.nunique(dropna=False) >= 3,
          temperature_quintiles=int(corrected.temperature_quintile.nunique()),
          valid_area_quartiles=int(corrected.valid_area_quartile.nunique()),
          observation_quartiles=int(corrected.observation_quartile.nunique()),
          regions=int(corrected.former_region.nunique(dropna=False)),
          limitation="Observed lst_valid_pixel is highly collapsed; effective valid-area proxy combines it with boundary intersection ratio and only two empirical quartiles are occupied without inventing variation.")
    check("outlier_lineage_retrieved",
          outlier.retrieved_extreme_q0_scene_rows.gt(0).all() and outlier.scene_id.ne("NOT_RETAINED_REQUIRES_GEE_RETRIEVAL").all(),
          traced=int(outlier.retrieved_extreme_q0_scene_rows.gt(0).sum()))
    check("forensic_classification_accounting",
          outlier.forensic_classification.eq("CONFIRMED_Q0_REPRODUCTION_WITH_LOW_QUALITY_SOURCE_SCENE").sum() == 215
          and outlier.forensic_classification.eq("REQUIRES_MANUAL_FORENSIC_REVIEW").sum() == 9,
          confirmed=int(outlier.forensic_classification.eq("CONFIRMED_Q0_REPRODUCTION_WITH_LOW_QUALITY_SOURCE_SCENE").sum()),
          manual=int(outlier.forensic_classification.eq("REQUIRES_MANUAL_FORENSIC_REVIEW").sum()))
    check("no_processing_error_fabricated",
          (~outlier.confirmed_processing_error.astype(bool)).all() and (~control.confirmed_processing_error.astype(bool)).all())

    duplicate_fixture = pd.DataFrame({
        "cell_id": ["fixture_A", "fixture_A", "fixture_B"],
        "year": [2022, 2022, 2022], "month": [10, 10, 10],
    })
    fixture_audit = logical_key_audit(duplicate_fixture)
    regression = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "negative_duplicate_fixture": {
            "expected": "FAIL_UNIQUENESS", "observed": "FAIL_UNIQUENESS" if not fixture_audit["is_unique"] else "INCORRECT_PASS",
            **fixture_audit,
        },
        "legacy_real_artifact": {"expected": "FAIL_UNIQUENESS", **legacy_control_audit},
        "corrected_real_artifact": {"expected": "PASS_UNIQUENESS", **corrected_audit},
        "status": "PASS" if (not fixture_audit["is_unique"] and not legacy_control_audit["is_unique"] and corrected_audit["is_unique"]) else "FAIL",
    }
    (OUT / "validator_regression_tests.json").write_text(json.dumps(regression, ensure_ascii=False, indent=2), encoding="utf-8")
    check("validator_negative_duplicate_regression", regression["status"] == "PASS", regression=regression)

    qa = pd.read_csv(OUT / "qa_sensitivity_analysis.csv")
    observed = dict(zip(qa.profile, qa.rows_with_monthly_lst))
    check("four_qa_profiles_evaluated", observed == {"Q0": 5127, "Q1": 855, "Q2": 0, "Q3": 0}, observed=observed)
    check("no_qa_profile_false_selection", qa.selection_status.eq("NOT_SELECTED").all())
    check("historical_qa_control_denominator_flagged",
          legacy_control_audit["unique_key_count"] == 6,
          interpretation="Historical Q1-Q3 rejection concerns 224 records representing only six independent control cell-months; supplemental QA evaluation is required.")

    geometry = json.loads((OUT / "geometry_contract_audit.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(OUT / "july_2023_geometry_comparison.csv", dtype={"cell_id": str})
    check("phase13_geometry_contract_verified",
          geometry.get("status") == "ACTUAL_PHASE13_GEOMETRY_CONTRACT_VERIFIED_LOCAL_SOURCE_AND_ARTIFACTS"
          and geometry.get("phase17_forensic_geometry", {}).get("status") == "MISMATCH_CONFIRMED")
    check("nine_geometry_cases_accounted",
          len(comparison) == 9 and set(comparison.cell_id) == {
              "1338_2357", "1335_2364", "1336_2363", "1334_2365", "1334_2366",
              "1338_2363", "1376_2345", "1378_2346", "1376_2346"}
          and comparison.boundary_intersection_ratio.lt(1).all(), rows=len(comparison))

    denominator = json.loads((OUT / "valid_area_denominator_audit.json").read_text(encoding="utf-8"))
    check("valid_area_synthetic_tests", denominator.get("synthetic_test_status") == "PASS",
          assertions=denominator.get("synthetic_assertions"))
    check("valid_area_real_delta_not_fabricated",
          str(denominator.get("difference_from_current_q0_q3", "")).startswith("NOT_MEASURED"))

    supplemental = json.loads((OUT / "supplemental_gee_manifest.json").read_text(encoding="utf-8"))
    check("supplemental_manifest_approval_gate",
          supplemental.get("status") == "APPROVAL_REQUIRED_NOT_SUBMITTED"
          and supplemental.get("submission_authorized") is False
          and supplemental.get("supplemental_logical_task_count") == 12
          and all(task.get("status") == "PLANNED_NOT_SUBMITTED_APPROVAL_REQUIRED" for task in supplemental.get("tasks", [])),
          task_count=supplemental.get("supplemental_logical_task_count"))
    factorial = json.loads((OUT / "qa_factorial_experiment_contract.json").read_text(encoding="utf-8"))
    check("qa_factorial_not_falsely_executed", factorial.get("status") == "NOT_EXECUTED_PENDING_SUPPLEMENTAL_GEE_APPROVAL")
    check("heldout_isolation_contract_frozen",
          "zero scene-id overlap" in str(supplemental.get("tasks", [])[-1].get("scene_selection", "")))

    missing = pd.read_csv(OUT / "missing_coverage_comparison.csv")
    joint = pd.read_csv(OUT / "joint_feature_coverage.csv")
    cross = pd.read_csv(OUT / "cross_source_consistency.csv")
    check("coverage_reports_nonempty", len(missing) > 0 and len(joint) == 6 and len(cross) == 6,
          missing_rows=len(missing), joint_rows=len(joint), cross_source_rows=len(cross))
    check("no_model_accuracy_claim", joint.accuracy_claim.eq("NONE_NO_MODEL_TRAINED").all())

    validation = json.loads((OUT / "validation_results.json").read_text(encoding="utf-8"))
    check("no_model_or_blind_2026", validation.get("models_trained") == 0 and validation.get("blind_2026_targets_accessed") is False)
    check("full_city_not_approved", validation.get("full_city_expansion") == "NOT_APPROVED")
    blind = json.loads((OUT / "independent_blind_evaluation_protocol.json").read_text(encoding="utf-8"))
    check("blind_protocol_remains_sealed",
          blind.get("status") == "LOCKED_PLAN_NO_BLIND_DATA_ACCESSED" and blind.get("phase17_training_or_blind_evaluation") is False)

    overall = "PASS" if all(item["status"] == "PASS" for item in checks) else "FAIL"
    result = {
        "status": overall, "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks_total": len(checks), "checks_passed": sum(item["status"] == "PASS" for item in checks),
        "checks_failed": sum(item["status"] == "FAIL" for item in checks), "checks": checks,
    }
    (OUT / "independent_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if overall == "PASS":
        validation["status"] = "PASS_LOCAL_RECOVERY_SUPPLEMENTAL_GEE_APPROVAL_REQUIRED"
        validation["independent_validator"] = "PASS"
        validation["independent_validation_checks"] = len(checks)
        validation["legacy_control_rows"] = 224
        validation["legacy_control_unique_keys"] = 6
        validation["corrected_control_rows"] = 224
        validation["corrected_control_unique_keys"] = 224
        validation["supplemental_gee_tasks_proposed"] = 12
        validation["supplemental_gee_tasks_submitted"] = 0
        validation["qa_recovery_gate"] = "USER_APPROVAL_REQUIRED"
        validation["validated_at_utc"] = result["validated_at_utc"]
        (OUT / "validation_results.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if overall != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
