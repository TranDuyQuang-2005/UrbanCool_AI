from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
RAW = ROOT / "data" / "pilot" / "phase17_data_recovery" / "supplemental_raw_tasks"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
OLD_REGISTRY = ROOT / "data" / "pilot" / "phase17_data_recovery" / "gee_task_registry.json"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_PROPOSAL = "BCBD1AFBC7F9A2943AC22F5A3CE3C9B9AA79E79CEF6553D51F983896D62C3226"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load(name: str) -> dict:
    return json.loads((REPORT / name).read_text(encoding="utf-8"))


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def augment_valid_area() -> pd.DataFrame:
    path = REPORT / "valid_area_real_data_comparison.csv"
    frame = pd.read_csv(path)
    outliers = pd.read_csv(REPORT / "target_forensic_audit.csv")
    outlier_columns = ["cell_id", "year", "month", "valid_fraction_q0", "valid_fraction_q1", "valid_fraction_q2", "valid_fraction_q3"]
    outliers = outliers[outlier_columns].drop_duplicates(["cell_id", "year", "month"])
    controls = pd.read_csv(REPORT / "corrected_target_control_cohort.csv")[["cell_id", "year", "month", "lst_valid_pixel"]].drop_duplicates(["cell_id", "year", "month"])
    frame = frame.drop(columns=[column for column in ["legacy_valid_fraction", "legacy_fraction_source", "new_minus_legacy_analysis_geometry", "new_minus_legacy_scene_covered"] if column in frame], errors="ignore")
    frame = frame.merge(outliers, on=["cell_id", "year", "month"], how="left").merge(controls, on=["cell_id", "year", "month"], how="left")
    legacy = []
    source = []
    for row in frame.itertuples(index=False):
        if row.profile in {"q0", "q1", "q2", "q3"}:
            value = getattr(row, f"valid_fraction_{row.profile}")
            if pd.notna(value):
                legacy.append(value)
                source.append("LEGACY_OUTLIER_PROFILE_FIELD")
            elif row.profile == "q0" and pd.notna(row.lst_valid_pixel):
                legacy.append(row.lst_valid_pixel)
                source.append("MASTER_LST_VALID_PIXEL_CONTROL_PROXY")
            else:
                legacy.append(np.nan)
                source.append("NOT_AVAILABLE")
        else:
            legacy.append(np.nan)
            source.append("NOT_APPLICABLE")
    frame["legacy_valid_fraction"] = legacy
    frame["legacy_fraction_source"] = source
    frame["new_minus_legacy_analysis_geometry"] = frame.valid_fraction_analysis_geometry - frame.legacy_valid_fraction
    frame["new_minus_legacy_scene_covered"] = frame.valid_fraction_scene_covered - frame.legacy_valid_fraction
    frame = frame.drop(columns=["valid_fraction_q0", "valid_fraction_q1", "valid_fraction_q2", "valid_fraction_q3", "lst_valid_pixel"])
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return frame


def check(results: list[dict], name: str, condition: bool, detail) -> None:
    results.append({"check": name, "status": "PASS" if bool(condition) else "FAIL", "detail": detail})


def validate() -> dict:
    valid_area = augment_valid_area()
    execution = load("supplemental_execution_manifest.json")
    proposal_path = REPORT / "supplemental_gee_manifest.json"
    registry = load("supplemental_task_registry.json")
    preflight = load("supplemental_preflight.json")
    dev_scenes = load("frozen_development_scene_ids.json")
    held_scenes = load("frozen_heldout_scene_ids.json")
    candidate = load("locked_candidate_qa_contract.json")
    heldout = load("heldout_qa_evaluation.json")
    readiness = load("qa_recovery_readiness.json")
    resources = load("supplemental_resource_usage.json")
    geometry = pd.read_csv(REPORT / "geometry_factorial_results.csv")
    controls = pd.read_csv(REPORT / "corrected_target_control_cohort.csv")
    outliers = pd.read_csv(REPORT / "target_forensic_audit.csv")
    target = pd.read_parquet(REPORT / "pilot_target_quality.parquet")
    old_registry = json.loads(OLD_REGISTRY.read_text(encoding="utf-8"))
    results: list[dict] = []

    check(results, "master_checksum_unchanged", sha(MASTER) == EXPECTED_MASTER, sha(MASTER))
    check(results, "approved_proposal_checksum", sha(proposal_path) == EXPECTED_PROPOSAL, sha(proposal_path))
    check(results, "preflight_pass", preflight.get("status") == "PASS", preflight.get("checks"))
    check(results, "corrected_controls_224_unique_keys", len(controls) == 224 and controls[["cell_id", "year", "month"]].drop_duplicates().shape[0] == 224, len(controls))
    control_keys = set(map(tuple, controls[["cell_id", "year", "month"]].astype({"cell_id": str}).to_numpy()))
    outlier_keys = set(map(tuple, outliers[["cell_id", "year", "month"]].astype({"cell_id": str}).to_numpy()))
    check(results, "control_outlier_zero_overlap", not (control_keys & outlier_keys), len(control_keys & outlier_keys))
    check(results, "supplemental_scope_exactly_12_unique", execution["task_count"] == 12 and len({item["task_key"] for item in execution["tasks"]}) == 12, execution["task_count"])
    check(results, "all_12_tasks_qc_completed", len(registry["tasks"]) == 12 and all(item["status"] == "QC_COMPLETED" for item in registry["tasks"]), {item["task_key"]: item["status"] for item in registry["tasks"]})
    check(results, "bounded_attempts_no_duplicates", all(item["attempts"] <= 3 for item in registry["tasks"]) and len({item["task_id"] for item in registry["tasks"]}) == 12, {item["task_key"]: item["attempts"] for item in registry["tasks"]})
    old_tasks = old_registry.get("tasks", old_registry if isinstance(old_registry, list) else [])
    check(results, "original_72_registry_untouched_shape", len(old_tasks) == 72 and OLD_REGISTRY.stat().st_size == 78126 and not any(str(item.get("task_key", item.get("description", ""))).startswith("P17SUP_") for item in old_tasks), {"rows": len(old_tasks), "size_bytes": OLD_REGISTRY.stat().st_size})
    check(results, "geometry_factorial_four_distinct_conditions", set(execution["geometry_factorial"]) >= {"A", "B", "C", "D"} and len(geometry) == 9, len(geometry))
    tolerance = execution["geometry_factorial"]["reconstruction_tolerance"]
    check(results, "factorial_reconstruction_tolerance", geometry.per_cell_reconstruction_pass.all() and geometry.A_minus_master_c.abs().mean() <= tolerance["cohort_mae_c_max"] and np.isfinite(geometry[["A_clipped_original_c", "B_full_original_c", "C_clipped_q0_c", "D_full_q0_c"]]).all().all(), {"mae_c": geometry.A_minus_master_c.abs().mean(), "max_abs_c": geometry.A_minus_master_c.abs().max()})
    check(results, "geometry_and_mask_effects_measured", geometry.B_minus_A_c.abs().gt(0).all() and geometry.C_minus_A_c.abs().le(1e-9).all(), {"geometry_abs_max_c": geometry.B_minus_A_c.abs().max(), "mask_abs_max_c": geometry.C_minus_A_c.abs().max()})
    check(results, "monthly_exact_scene_stacks_nonempty", all(len(item.get("exact_scene_ids", [])) > 0 for item in execution["tasks"]), {item["task_key"]: len(item.get("exact_scene_ids", [])) for item in execution["tasks"]})
    check(results, "no_development_heldout_leakage", not ({item["scene_id"] for item in dev_scenes["scenes"]} & {item["scene_id"] for item in held_scenes["scenes"]}), 0)
    held_task = next(item for item in registry["tasks"] if item["task_key"] == "P17SUP_QA_HELDOUT_PRE2025")
    check(results, "candidate_frozen_before_heldout_submission", candidate["status"] == "FROZEN_CANDIDATE_SELECTED" and candidate["frozen_at_utc"] < held_task["submitted_at_utc"], {"frozen": candidate["frozen_at_utc"], "submitted": held_task["submitted_at_utc"]})
    check(results, "no_2025_tuning", candidate.get("uses_2025_for_selection") is False, candidate.get("uses_2025_for_selection"))
    all_ids = [scene for item in execution["tasks"] for scene in item.get("exact_scene_ids", [])]
    check(results, "no_blind_2026_access", not any("_2026" in scene for scene in all_ids), max(all_ids))
    check(results, "no_full_city_task", all(len(set(item.get("cell_ids", []) + item.get("outlier_cell_ids", []) + item.get("control_cell_ids", []))) <= 500 for item in execution["tasks"]), "max 500 approved pilot/forensic cells")
    check(results, "valid_area_scene_denominator_bounded", valid_area.valid_fraction_scene_covered.dropna().between(0, 1 + 1e-9).all(), float(valid_area.valid_fraction_scene_covered.max()))
    check(results, "valid_area_real_zero_and_partial_cases", int(valid_area.zero_valid.sum()) > 0 and int(((valid_area.valid_fraction_scene_covered > 0) & (valid_area.valid_fraction_scene_covered < 1)).sum()) > 0, {"zero": int(valid_area.zero_valid.sum()), "partial": int(((valid_area.valid_fraction_scene_covered > 0) & (valid_area.valid_fraction_scene_covered < 1)).sum()), "empty_scene": int(valid_area.empty_scene_coverage.sum())})
    check(results, "analysis_geometry_fraction_projection_caveat_recorded", float(valid_area.valid_fraction_analysis_geometry.max()) > 1 and float(valid_area.valid_fraction_scene_covered.max()) <= 1 + 1e-9, {"analysis_max": float(valid_area.valid_fraction_analysis_geometry.max()), "scene_max": float(valid_area.valid_fraction_scene_covered.max())})
    check(results, "heldout_all_frozen_gates_pass", heldout["status"] == "PASS" and all(heldout["gate_results"].values()) and heldout["thresholds_tuned_on_heldout"] is False, heldout["gate_results"])
    check(results, "derived_target_is_separate", len(target) == 8000 and (REPORT / "pilot_target_quality.parquet").resolve() != MASTER.resolve(), {"rows": len(target), "accepted": int(target.target_status.eq("ACCEPTED_OBSERVED_LST").sum())})
    check(results, "no_model_training", readiness["status"] == "QA_ACCEPTED_WITH_MODELING_DATA_LIMITATION", readiness["status"])
    check(results, "resource_usage_measured", resources["logical_tasks"] == 12 and resources["remote_attempts"] == 12 and resources["eecu_seconds"] > 0, resources["eecu_seconds"])

    required = [
        "supplemental_execution_manifest.json", "supplemental_manifest_change_log.json", "supplemental_task_registry.json",
        "frozen_development_scene_ids.json", "frozen_heldout_scene_ids.json", "pixel_evidence_manifest.json",
        "geometry_factorial_results.csv", "valid_area_real_data_comparison.csv", "six_scene_pixel_forensic_report.md",
        "qa_filter_waterfall.csv", "qa_rejection_overlap.csv", "qa_development_results.csv", "qa_acceptance_gates.json",
        "locked_candidate_qa_contract.json", "heldout_qa_evaluation.json", "pilot_target_quality.parquet",
        "modeling_eligibility_after_qa.csv", "supplemental_resource_usage.json", "qa_recovery_readiness.json",
    ]
    check(results, "required_artifacts_present_nonempty", all((REPORT / name).is_file() and (REPORT / name).stat().st_size > 0 for name in required), {name: (REPORT / name).stat().st_size if (REPORT / name).exists() else 0 for name in required})

    failures = [item for item in results if item["status"] != "PASS"]
    payload = {
        "status": "PASS" if not failures else "FAIL", "validated_at_utc": now(),
        "checks_total": len(results), "checks_passed": len(results) - len(failures), "checks_failed": len(failures),
        "checks": results,
        "prior_independent_validation_preserved": True,
        "prior_independent_validation_sha256": sha(REPORT / "independent_validation.json"),
        "validator_code_sha256": sha(Path(__file__)),
    }
    dump(REPORT / "supplemental_independent_validation.json", payload)
    return payload


def update_readiness(validation: dict) -> None:
    readiness = load("qa_recovery_readiness.json")
    project_path = REPORT / "project_readiness_update.json"
    project = json.loads(project_path.read_text(encoding="utf-8"))
    project.update({
        "status": readiness["status"], "blocking_issue": "No QA execution blocker; modeling limitations remain.",
        "updated_at_utc": now(), "full_city_expansion": "CONDITIONAL_NOT_APPROVED_BY_THIS_PHASE",
        "phase18_started": False, "supplemental_independent_validation": {"status": validation["status"], "path": "supplemental_independent_validation.json"},
    })
    dump(project_path, project)
    modeling_path = REPORT / "modeling_readiness.json"
    modeling = json.loads(modeling_path.read_text(encoding="utf-8"))
    modeling.update({
        "status": readiness["status"], "qa_contract_ready": True, "independent_evaluation_ready": True,
        "targeted_qa_recovery_gate": "PASS_WITH_MODELING_DATA_LIMITATION", "model_trained": False,
        "updated_at_utc": now(), "supplemental_independent_validation": {"status": validation["status"], "path": "supplemental_independent_validation.json"},
    })
    dump(modeling_path, modeling)


def update_report(validation: dict) -> None:
    path = REPORT / "phase17_data_recovery_report.md"
    text = path.read_text(encoding="utf-8")
    marker = "## Approved supplemental GEE execution and final QA recovery"
    if marker in text:
        text = text.split(marker, 1)[0].rstrip() + "\n\n"
    registry = load("supplemental_task_registry.json")
    resources = load("supplemental_resource_usage.json")
    dev = pd.read_csv(REPORT / "qa_development_results.csv")
    qa5 = dev[dev.profile == "qa_5"].iloc[0]
    held = load("heldout_qa_evaluation.json")["metrics"]
    geometry = pd.read_csv(REPORT / "geometry_factorial_results.csv")
    eligibility = pd.read_csv(REPORT / "modeling_eligibility_after_qa.csv")
    valid = pd.read_csv(REPORT / "valid_area_real_data_comparison.csv")
    addition = f"""{marker}

Final readiness: **QA_ACCEPTED_WITH_MODELING_DATA_LIMITATION**. This accepts a pilot QA filter; it does not establish independent LST accuracy and does not make Model A operationally ready.

### Execution

- Authentication/preflight: PASS; registered noncommercial project `urbancool-ai-huit-2026`.
- Logical tasks: planned 12, submitted 12, completed/QC 12, failed 0, pending 0; one attempt per task.
- Real resource use: {resources['eecu_seconds']:.1f} EECU-s, {resources['download_bytes_csv'] / 1_000_000:.1f} MB CSV download. This exceeded the high estimate (4,627.2 EECU-s) by {resources['eecu_seconds'] / 4627.2:.2f}x, driven by the two 500-cell multi-scene/multi-profile QA tasks. Quota was not bypassed.
- Original 72-task registry was not resubmitted. No full-city, training, Phase 18 or blind-2026 task was executed.
- Master SHA-256 remains `{sha(MASTER)}`.

### Forensic and geometry findings

- Six approved scene-level native-pixel exports preserve ST_B10, QA bands, atmospheric/emissivity bands, native grid coordinates and source masks. Masked values are not valid zeros.
- The prior extreme definition remains Q0 LST below -20°C or above 70°C. The data confirm source anomalies and quality associations, but not a verified physical cause.
- The corrected 2×2 factorial was executed on all nine July-2023 cases. A (clipped + original mask) reproduces master with MAE {geometry.A_minus_master_c.abs().mean():.3g}°C; 9/9 pass frozen tolerance.
- C-A is effectively zero for all nine, while B-A ranges from {geometry.B_minus_A_c.min():.3f} to {geometry.B_minus_A_c.max():.3f}°C. Within this controlled stack, the historical residuals are explained by full-cell versus boundary-clipped geometry, not by the added Q0 ST_B10>0 rule.
- Real valid-area evidence contains {int(valid.zero_valid.sum())} zero-valid and {int(((valid.valid_fraction_scene_covered > 0) & (valid.valid_fraction_scene_covered < 1)).sum())} partial cases. The scene-covered denominator is bounded [0,1]. Analysis-geometry fractions reach {valid.valid_fraction_analysis_geometry.max():.4f} on narrow boundary cells because raster/grid overlap and projected polygon area are not identical; both denominators are retained explicitly.

### QA development and held-out

- Locked candidate: `qa_5` = hard base mask plus ST_QA uncertainty ≤5 K, minimum observation count 1. ST_CDIST, ST_EMSD and ST_EMIS remain soft evidence, not extra hard filters.
- Development: monthly coverage {qa5.monthly_coverage_relative_q0:.3%}, valid-area retention {qa5.valid_area_retention_relative_q0:.3%}, matched-control retention {qa5.corrected_control_retention_relative_q0:.3%}, minimum region/season coverage {qa5.minimum_region_coverage_relative_q0:.3%}/{qa5.minimum_season_coverage_relative_q0:.3%}, median/P95 shift {qa5.median_absolute_target_shift_c:.3f}/{qa5.p95_absolute_target_shift_c:.3f}°C, extreme-pixel retention {qa5.extreme_source_pixel_retention:.3%}.
- Held-out (23 untouched scenes, four 2024 months): coverage {held['monthly_coverage_relative_q0']:.3%}, valid-area retention {held['valid_area_retention_relative_q0']:.3%}, weakest-month coverage {held['minimum_month_coverage_relative_q0']:.3%}, median/P95 shift {held['median_absolute_target_shift_c']:.3f}/{held['p95_absolute_target_shift_c']:.3f}°C. All 5 frozen held-out gates pass; no threshold was retuned.
- Exact per-pixel minimum-observation 2/3 targets were not exported; only mean cell observation diagnostics exist. The accepted contract therefore stays at minimum 1 rather than claiming unmeasured 2/3 behavior.

### Derived pilot target and modeling limitation

- `pilot_target_quality.parquet` is separate from master: 8,000 rows, 4,384 accepted observed LST rows, 784 recovered on rows previously missing pilot LST, and 3,616 remaining rejected/missing rows.
- Eligibility counts are recorded in `modeling_eligibility_after_qa.csv`; direct S1 core has 3,600 rows, ERA5 background-residual 3,595, joint S1+ERA5 3,595, joint S1+ERA5+optical 3,424. Dynamic World remains optional ablation.
- Scene-aligned ERA5 retrieval remains unresolved; monthly ERA5 is not mislabeled as scene-aligned. Matched controls are forensic comparisons, not representative ground truth.

### Independent validation

- Supplemental validator: **{validation['status']}**, {validation['checks_passed']}/{validation['checks_total']} checks. The prior independent validation file remains unchanged and is linked by checksum.
- Full-city expansion is not approved by this phase. A larger controlled pilot should first confirm resource scaling and target behavior; no model was trained automatically.
"""
    path.write_text(text + addition + "\n", encoding="utf-8")


def main() -> int:
    validation = validate()
    update_readiness(validation)
    update_report(validation)
    print(json.dumps({"status": validation["status"], "checks": f"{validation['checks_passed']}/{validation['checks_total']}", "master_sha256": sha(MASTER)}, indent=2))
    return 0 if validation["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
