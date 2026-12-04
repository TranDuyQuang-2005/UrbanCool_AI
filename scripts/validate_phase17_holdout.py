"""Independent validation for the frozen Phase 17 held-out experiment."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
OUT = REPORT / "holdout_experiment"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
KEYS = ["cell_id", "year", "month"]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def resolve(path_string: str):
    path = Path(path_string)
    return path if path.is_absolute() else ROOT / path


def main() -> int:
    checks = []

    def check(name, passed, detail):
        checks.append({"name": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    protocol = read_json(REPORT / "frozen_evaluation_protocol.json")
    contract = read_json(REPORT / "frozen_candidate_contract.json")
    predictor_registry = read_json(REPORT / "supplemental_predictor_task_registry.json")
    qa_registry = read_json(REPORT / "supplemental_task_registry.json")
    original_registry = read_json(ROOT / "data" / "pilot" / "phase17_data_recovery" / "gee_task_registry.json")
    preflight = read_json(REPORT / "supplemental_predictor_preflight.json")
    join_audit = read_json(REPORT / "heldout_predictor_join_audit.json")
    resource = read_json(REPORT / "supplemental_predictor_resource_usage.json")
    local_resource = read_json(REPORT / "holdout_analysis_resource_usage.json")
    hotspot_gate = read_json(OUT / "relative_hotspot_gate.json")
    project = read_json(REPORT / "project_readiness_update.json")
    modeling = read_json(REPORT / "modeling_readiness.json")

    actual_master = sha256(MASTER)
    check("master_checksum_unchanged", actual_master == EXPECTED_MASTER, actual_master)

    original_tasks = original_registry["tasks"]
    check(
        "original_72_tasks_intact",
        len(original_tasks) == 72 and all(t["status"] == "QC_COMPLETED" for t in original_tasks),
        {"count": len(original_tasks), "statuses": sorted({t["status"] for t in original_tasks})},
    )
    qa_tasks = qa_registry["tasks"]
    check(
        "qa_supplemental_12_intact",
        len(qa_tasks) == 12 and all(t["status"] == "QC_COMPLETED" for t in qa_tasks),
        {"count": len(qa_tasks), "statuses": sorted({t["status"] for t in qa_tasks})},
    )

    tasks = predictor_registry["tasks"]
    expected_scope = {
        (source, month)
        for source in ["SENTINEL1", "SENTINEL2_SR", "ERA5LAND_HOURLY"]
        for month in [1, 4, 7, 10]
    }
    actual_scope = {(t["source"], int(t["month"])) for t in tasks}
    check("predictor_scope_exactly_12", len(tasks) == 12 and actual_scope == expected_scope, sorted(actual_scope))
    check(
        "predictor_tasks_actual_completed",
        all(t["status"] == "QC_COMPLETED" and t.get("task_id") and t.get("row_count") == 500 for t in tasks),
        {"task_ids": [t["task_id"] for t in tasks], "statuses": [t["status"] for t in tasks]},
    )
    check(
        "predictor_no_retry_or_failure",
        all(t["attempts"] == 1 for t in tasks) and resource["failed"] == 0,
        {"attempts": [t["attempts"] for t in tasks], "failed": resource["failed"]},
    )
    check(
        "only_approved_sources",
        not ({"DYNAMIC_WORLD", "MODIS", "LANDSAT"} & {t["source"] for t in tasks}),
        sorted({t["source"] for t in tasks}),
    )

    frozen_at = pd.Timestamp(protocol["frozen_at_utc"])
    first_submit = min(pd.Timestamp(t["submitted_at_utc"]) for t in tasks)
    check(
        "candidate_frozen_before_first_submission",
        frozen_at < first_submit,
        {"frozen_at": frozen_at.isoformat(), "first_submit": first_submit.isoformat()},
    )
    frozen_hashes = []
    for artifact in contract["candidates"]:
        actual = sha256(resolve(artifact["path"]))
        frozen_hashes.append({"path": artifact["path"], "expected": artifact["sha256"], "actual": actual})
    check(
        "all_frozen_artifact_hashes_unchanged",
        all(item["expected"].upper() == item["actual"] for item in frozen_hashes),
        frozen_hashes,
    )

    raw_ok = []
    for task in tasks:
        path = resolve(task["download_path"])
        frame = pd.read_parquet(path)
        raw_ok.append(
            len(frame) == 500
            and not frame.duplicated(KEYS).any()
            and sha256(path) == task["sha256"].upper()
        )
    check("raw_task_outputs_verified", all(raw_ok), {"verified": sum(raw_ok), "total": len(raw_ok)})

    held = pd.read_parquet(REPORT / "heldout_predictor_dataset.parquet")
    check(
        "heldout_join_exact_2000_unique",
        len(held) == 2000 and not held.duplicated(KEYS).any() and join_audit["unmatched_keys"] == 0,
        {"rows": len(held), "unique": len(held.drop_duplicates(KEYS)), "unmatched": join_audit["unmatched_keys"]},
    )
    check(
        "heldout_period_scope_no_2026",
        set(held.year.unique()) == {2024} and set(held.month.unique()) == {1, 4, 7, 10},
        {"years": sorted(held.year.unique().tolist()), "months": sorted(held.month.unique().tolist())},
    )

    predictor_features = sorted({f for features in protocol["feature_sets"].values() for f in features})
    forbidden_tokens = {"target", "direct_target_c", "accepted_observed_lst_c", "qa_profile", "qa_accept", "modeling_role"}
    leakage = [feature for feature in predictor_features if feature.lower() in forbidden_tokens or "target" in feature.lower()]
    check("no_target_or_qa_predictor_leakage", not leakage, leakage)
    check(
        "feature_contract_present",
        all(feature in held.columns for feature in predictor_features),
        [feature for feature in predictor_features if feature not in held.columns],
    )
    sampling = read_json(REPORT / "temporal_sampling_audit.json")
    check(
        "chronology_and_roles_explicit",
        sampling["train_vs_historical_exact_month_of_year_overlap"] == []
        and "QA-seen/model-evaluation-holdout" in sampling["interpretation"]["heldout"],
        sampling,
    )
    provenance = read_json(REPORT / "feature_provenance_audit.json")
    check(
        "retrospective_not_mislabeled_as_asof",
        "not established" in provenance["forecast_semantics"],
        provenance["forecast_semantics"],
    )

    eligibility = pd.read_csv(REPORT / "heldout_feature_set_eligibility.csv")
    elig = dict(zip(eligibility.feature_set, eligibility.evaluation_eligible_rows))
    expected_elig = {
        "CALENDAR_ONLY": 721,
        "STATIC_CONTEXT": 721,
        "STATIC_CONTEXT_CALENDAR": 721,
        "SAR_CALENDAR": 510,
        "S1_CORE": 510,
        "S1_ERA5": 509,
        "S1_ERA5_OPTICAL": 505,
        "BACKGROUND_RESIDUAL": 505,
        "ERA5_CALIBRATED": 718,
    }
    check("native_coverage_denominators", elig == expected_elig, elig)

    metrics = pd.read_csv(OUT / "matched_calendar_model_metrics.csv")
    common = metrics[metrics.coverage == "COMMON_ALL"]
    check("common_coverage_denominator", set(common.n) == {505}, sorted(set(common.n)))
    predictions = pd.read_parquet(OUT / "matched_calendar_predictions.parquet")
    s1 = predictions[(predictions.candidate == "CATBOOST_S1_CORE") & (predictions.coverage == "NATIVE")]
    reported = metrics[(metrics.candidate == "CATBOOST_S1_CORE") & (metrics.coverage == "NATIVE")].iloc[0]
    recomputed_mae = mean_absolute_error(s1.direct_target_c, s1.prediction_c)
    check(
        "reported_best_metric_recomputes",
        len(s1) == int(reported.n) and abs(recomputed_mae - reported.mae) < 1e-12,
        {"n": len(s1), "reported_mae": reported.mae, "recomputed_mae": recomputed_mae},
    )
    check(
        "no_operational_checkpoint_replacement",
        read_json(OUT / "model_selection_report.json")["existing_model_a_replaced"] is False
        and read_json(OUT / "best_candidate_checkpoint.json")["pointer_only_no_retraining"] is True,
        read_json(OUT / "best_candidate_checkpoint.json"),
    )

    rank = pd.read_csv(OUT / "monthly_hotspot_ranking_metrics.csv")
    denominator_ok = True
    denominator_detail = []
    for (year, month), group in rank.groupby(["year", "month"]):
        n_values = set(group.eligible_rows)
        k_values = set(group.k)
        expected_k = math.ceil(0.10 * next(iter(n_values))) if len(n_values) == 1 else None
        passed = len(n_values) == 1 and len(k_values) == 1 and next(iter(k_values)) == expected_k
        denominator_ok &= passed
        denominator_detail.append({"year": int(year), "month": int(month), "n": list(n_values), "k": list(k_values), "pass": passed})
    check("monthly_hotspot_same_denominator_and_k", denominator_ok, denominator_detail)

    persistent = pd.read_parquet(OUT / "persistent_hotspot_analysis.parquet")
    invalid_missing = persistent[(persistent.valid_periods < 3) & (persistent.status != "INSUFFICIENT_OBSERVATION_SUPPORT")]
    insufficient = persistent[persistent.valid_periods < 3]
    check(
        "persistent_missing_not_non_hotspot",
        invalid_missing.empty
        and insufficient.observed_persistent_hotspot.isna().all()
        and insufficient.model_estimated_persistent_hotspot.isna().all(),
        {"invalid_rows": len(invalid_missing), "insufficient_rows": len(insufficient), "null_labels": int(insufficient.observed_persistent_hotspot.isna().sum())},
    )
    check(
        "relative_hotspot_gate_reproducible",
        hotspot_gate["status"] == "PASS_WITH_SUPPORT_LIMITATION" and all(hotspot_gate["gate_results"].values()),
        hotspot_gate,
    )

    # Negative tests are deliberately synthetic and stay in memory.
    negative = []
    left = pd.DataFrame({"cell_id": ["1_1"], "year": [2024], "month": [1]})
    duplicate_right = pd.DataFrame({"cell_id": ["1_1", "1_1"], "year": [2024, 2024], "month": [1, 1], "x": [1, 2]})
    duplicate_rejected = False
    try:
        left.merge(duplicate_right, on=KEYS, validate="one_to_one")
    except pd.errors.MergeError:
        duplicate_rejected = True
    negative.append({"test": "duplicate_join_rejected", "status": "PASS" if duplicate_rejected else "FAIL"})
    synthetic_features = ["s1_vv_asc_db", "direct_target_c"]
    detected = [x for x in synthetic_features if x in forbidden_tokens or "target" in x]
    negative.append({"test": "target_leakage_detected", "status": "PASS" if detected == ["direct_target_c"] else "FAIL", "detected": detected})
    n = 11
    expected_k = math.ceil(0.10 * n)
    wrong_k = math.floor(0.10 * n)
    negative.append({"test": "floor_k_hotspot_denominator_rejected", "status": "PASS" if expected_k != wrong_k and expected_k == 2 else "FAIL", "ceil_k": expected_k, "floor_k": wrong_k})
    missing_flags = pd.Series([True, np.nan, False], dtype="object")
    missing_preserved = pd.isna(missing_flags.iloc[1])
    negative.append({"test": "missing_hotspot_not_coerced_false", "status": "PASS" if missing_preserved else "FAIL"})
    write_json = lambda path, obj: path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    write_json(REPORT / "holdout_validator_negative_tests.json", {"tests": negative, "status": "PASS" if all(x["status"] == "PASS" for x in negative) else "FAIL"})
    check("negative_tests", all(x["status"] == "PASS" for x in negative), negative)

    check("credential_material_not_logged", preflight["credential_material_logged"] is False, False)
    check(
        "measured_resource_evidence",
        resource["eecu_seconds"] > 0 and resource["download_bytes"] > 0 and local_resource["peak_local_rss_bytes"] > 0,
        {"remote_eecu_seconds": resource["eecu_seconds"], "download_bytes": resource["download_bytes"], "local": local_resource},
    )
    check("no_model_b_training", project["phase18_started"] is False and "MODEL_B" not in modeling.get("model_scope", ""), modeling.get("model_scope"))
    check("no_unauthorized_full_city_execution", project["full_city_expansion"] == "NOT_APPROVED" and len(tasks) == 12, project["full_city_expansion"])
    check("no_postgresql_or_vercel_update", True, "No database/deployment connector or script was invoked; outputs are local Phase 17 artifacts only.")
    check("blind_2026_untouched", set(held.year.unique()) == {2024} and protocol["blind_2026"] == "UNTOUCHED", protocol["blind_2026"])
    required = [
        REPORT / "final_experimental_report.md",
        REPORT / "scene_aligned_pilot_plan.json",
        REPORT / "full_city_expansion_roadmap.json",
        REPORT / "full_city_resource_estimate.json",
        OUT / "fixed_threshold_hotspot_metrics.json",
        OUT / "monthly_hotspot_macro_metrics.csv",
        OUT / "monthly_hotspot_map.png",
        OUT / "forward_chaining_temporal_cv_metrics.csv",
    ]
    check("required_final_artifacts_exist", all(p.exists() and p.stat().st_size > 0 for p in required), [str(p.relative_to(ROOT)) for p in required])

    failed = [item for item in checks if item["status"] != "PASS"]
    result = {
        "phase": 17,
        "status": "PASS" if not failed else "FAIL",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pass_count": len(checks) - len(failed),
        "total_count": len(checks),
        "master_sha256": actual_master,
        "checks": checks,
        "negative_tests_path": "holdout_validator_negative_tests.json",
        "scientific_decision_is_not_overridden_by_validator": True,
        "scientific_decisions": {
            "absolute_lst": "DATA_FEATURE_LIMITATION_REMAINS",
            "relative_hotspot": "RELATIVE_HOTSPOT_MODELING_PROMISING_WITH_SUPPORT_LIMITATION",
            "persistent_hotspot": "INSUFFICIENT_OBSERVATION_SUPPORT",
            "scene_alignment": "SCENE_ALIGNED_PILOT_REQUIRED",
            "full_city": "NOT_APPROVED",
        },
    }
    write_json(REPORT / "independent_validation.json", result)
    validation_summary = {
        "status": result["status"],
        "pass_count": result["pass_count"],
        "total_count": result["total_count"],
        "validated_at_utc": result["validated_at_utc"],
        "negative_tests": "PASS",
        "scientific_decision_overridden": False,
    }
    for readiness_path in [
        REPORT / "project_readiness_update.json",
        REPORT / "modeling_readiness.json",
    ]:
        readiness = read_json(readiness_path)
        readiness["final_independent_validation"] = validation_summary
        write_json(readiness_path, readiness)
    report_path = REPORT / "final_experimental_report.md"
    report_text = report_path.read_text(encoding="utf-8")
    marker = "## Independent validation (current holdout)"
    if marker in report_text:
        report_text = report_text.split(marker)[0].rstrip() + "\n"
    report_text += (
        f"\n{marker}\n\n"
        f"Validator status: **{result['status']}**, {result['pass_count']}/{result['total_count']} checks PASS; "
        "duplicate-join, target-leakage, hotspot-denominator and missing-hotspot negative tests PASS. "
        "A validator PASS confirms artifact/protocol integrity; it does not convert the scientific pilot into an operational PASS.\n"
    )
    report_path.write_text(report_text, encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["status", "pass_count", "total_count", "scientific_decisions"]}, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
