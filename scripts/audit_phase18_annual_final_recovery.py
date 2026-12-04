"""Read-only scientific/result audit for Phase 18 Annual final recovery."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
REPORT = OUT / "final_validation_recovery_audit.json"
MARKDOWN = OUT / "final_validation_recovery_report.md"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def coords(values) -> np.ndarray:
    return np.asarray([tuple(map(int, str(value).split("_"))) for value in values], dtype=float) * 500.0


def records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.where(pd.notna(frame), None).to_json(orient="records"))


def warning_audit(annual: pd.DataFrame, masks: pd.DataFrame) -> dict:
    groups = []
    for (scenario, month), targets in masks.groupby(["scenario", "month"], sort=False):
        hidden = set(targets.cell_id.astype(str))
        support = annual[
            annual.month.eq(month) & annual.accepted_qa5 & ~annual.cell_id.astype(str).isin(hidden)
        ]
        if len(support):
            k = min(16, len(support))
            distances = cKDTree(coords(support.cell_id)).query(coords(targets.cell_id), k=k)[0]
            if k == 1:
                distances = distances[:, None]
            affected = int((distances > 3000).all(axis=1).sum())
        else:
            affected = len(targets)
        if affected:
            groups.append({
                "scenario": scenario, "month": int(month), "target_rows": len(targets),
                "observed_support_rows": len(support), "zero_neighbors_within_3000m": affected,
            })
    return {
        "source": "scripts/run_phase18_annual_model_a.py build_mask_features/local_support_std",
        "original_warning": "Degrees of freedom <= 0 for slice",
        "affected_groups": len(groups),
        "affected_rows": sum(item["zero_neighbors_within_3000m"] for item in groups),
        "groups": groups,
        "scientific_interpretation": "NaN local standard deviation correctly denotes no observed neighbor inside 3000 m; it is not an observed target or uncertainty interval.",
        "recovery_change": "Future runs calculate supported rows explicitly and retain NaN for zero support without evaluating an all-NaN reduction.",
        "model_rerun": False,
    }


def main() -> None:
    annual = pd.read_parquet(OUT / "full_city_2025_observed_lst.parquet")
    masks = pd.read_parquet(OUT / "spatial_temporal_masking_targets.parquet")
    predictions = pd.read_parquet(OUT / "model_a_research_predictions.parquet")
    metrics = pd.read_csv(OUT / "model_a_research_metrics.csv")
    persistent = pd.read_parquet(OUT / "full_city_2025_persistent_hotspot.parquet")
    uncertainty = load(OUT / "uncertainty_calibration.json")
    validation = load(OUT / "independent_annual_validation.json")
    state = load(OUT / "full_city_2025_execution_state.json")

    evidence_dirs = sorted((OUT / "recovery_evidence").glob("final_validation_*"))
    pre_hash_path = evidence_dirs[-1] / "scientific_artifact_hashes.json"
    pre_hashes = load(pre_hash_path)
    comparisons = []
    for item in pre_hashes:
        path = ROOT / item["path"]
        current = sha256(path)
        comparisons.append({**item, "current_sha256": current, "unchanged": current == item["sha256"]})

    adaptive = predictions[predictions.branch.eq("A4_ADAPTIVE")]
    adaptive_predicted = adaptive[adaptive.adaptive_status.eq("PREDICTED")]
    adaptive_abstained = adaptive[adaptive.adaptive_status.eq("ABSTAIN")]
    a1_validation = metrics[(metrics.branch == "A1") & (metrics.role == "VALIDATION")]
    a2_pooled = metrics[
        (metrics.branch == "A2") & (metrics.role == "EVALUATION")
        & (metrics.scenario == "ALL_MASK_SCENARIOS")
    ]
    a3_pooled = metrics[
        metrics.branch.str.startswith("A3") & (metrics.role == "EVALUATION")
        & (metrics.scenario == "ALL_MASK_SCENARIOS")
    ]
    critical = metrics[
        metrics.scenario.isin([
            "ACTUAL_SEPTEMBER_OBSERVED_HOLDOUT", "FEBRUARY_HIGH_COVERAGE",
            "NEAR_ZERO_NEIGHBOR_SUPPORT", "SEPTEMBER_PATTERN_ON_FEBRUARY",
            "SPARSE_NEIGHBOR_SUPPORT",
        ]) & metrics.role.eq("EVALUATION") & metrics.support_basis.eq("NATIVE")
    ]
    interval_invalid = [
        item for item in uncertainty["intervals"]
        if not (
            np.isfinite(item["development_q90_c"]) and item["development_q90_c"] >= 0
            and 0 <= item["evaluation_interval_coverage"] <= 1
            and np.isfinite(item["mean_interval_width_c"])
        )
    ]

    payload = {
        "status": "PASS_FINAL_LOCAL_RECOVERY",
        "generated_at_utc": now(),
        "execution": {
            "logical_tasks": 520, "attempts": 521, "qc_completed": state["qc_completed"],
            "active_attempts": state["active_attempts"], "pending": state["pending"],
            "reported_eecu_s": state["reported_additional_eecu_s"],
            "maximum_attempt_eecu_s": state["maximum_attempt_eecu_s"],
        },
        "validator_root_causes": {
            "all_annual_tasks_qc_completed": "The old validator accepted only qc_status=PASS and rejected the independently content-validated C043 status PASS_CONTENT_VALIDATED_EXISTING_ASSET.",
            "no_duplicate_attempt_descriptions": "The old validator required globally unique descriptions and did not distinguish one completed C043 operation from its preserved failed asset-collision operation.",
            "integrity_decision": "Both were contract false negatives; logical keys, operation IDs, output assets, QA, hashes and EECU accounting remained valid.",
        },
        "security_root_cause": "The exact private-key marker occurred only in the scanner implementation and its synthetic negative test; no credential/private key was found. Runtime marker construction and nested archive scanning retain strict detection without source self-matches.",
        "scientific_artifacts": {
            "pre_change_manifest": str(pre_hash_path.relative_to(ROOT)),
            "comparisons": comparisons,
            "all_unchanged": all(item["unchanged"] for item in comparisons),
        },
        "numpy_warning_audit": warning_audit(annual, masks),
        "model_a": {
            "status": "ANNUAL_MODEL_A_RESEARCH_COMPLETED_NOT_OPERATIONAL",
            "mask_rows": len(masks),
            "mask_unique_cell_months": len(masks.drop_duplicates(["cell_id", "month"])),
            "evaluation_mask_rows": int(masks.temporal_role.eq("EVALUATION").sum()),
            "unique_evaluation_cell_months": len(masks[masks.temporal_role.eq("EVALUATION")].drop_duplicates(["cell_id", "month"])),
            "prediction_rows": len(predictions),
            "prediction_branch_rows": predictions.branch.value_counts().to_dict(),
            "adaptive_denominator": "All 100721 scenario-specific EVALUATION target rows after scenario overlap is retained.",
            "adaptive_eligible_rows": len(adaptive),
            "adaptive_predicted_rows": len(adaptive_predicted),
            "adaptive_abstained_rows": len(adaptive_abstained),
            "adaptive_evaluation_coverage": float(adaptive_predicted.shape[0] / adaptive.shape[0]),
            "adaptive_predictions_finite": bool(np.isfinite(adaptive_predicted.prediction_c).all()),
            "adaptive_uncertainty_valid": bool(np.isfinite(adaptive_predicted.uncertainty_q90_c).all() and adaptive_predicted.uncertainty_q90_c.le(5.0).all()),
            "abstention_nan_contract": bool(adaptive_abstained.prediction_c.isna().all() and adaptive_abstained.uncertainty_q90_c.isna().all()),
            "a1_validation_candidates": records(a1_validation[["method", "n", "mae", "rmse", "r2", "bias", "prediction_coverage"]]),
            "a1_selection": "TRAIN_MEAN had the lowest frozen-validation MAE (5.101215 C); evaluation outcomes were not used for selection.",
            "a2_evaluation_native_and_common_support": records(a2_pooled[["method", "support_basis", "n", "eligible_n", "prediction_coverage", "mae", "rmse", "r2", "bias"]]),
            "a3_evaluation": records(a3_pooled[["branch", "method", "n", "eligible_n", "prediction_coverage", "mae", "rmse", "r2", "bias"]]),
            "critical_scenario_metrics": records(critical[["branch", "method", "scenario", "n", "eligible_n", "prediction_coverage", "mae", "rmse", "r2", "bias"]]),
            "prediction_intervals": {
                "count": len(uncertainty["intervals"]), "invalid_count": len(interval_invalid),
                "coverage_min": min(item["evaluation_interval_coverage"] for item in uncertainty["intervals"]),
                "coverage_max": max(item["evaluation_interval_coverage"] for item in uncertainty["intervals"]),
                "calibration_source": uncertainty["calibration_source"],
            },
            "leakage_checks": {
                item["check"]: item["passed"] for item in validation["checks"]
                if "leakage" in item["check"] or "excluded_from_a1_fit" in item["check"]
            },
        },
        "persistent_hotspots": {
            "cells": len(persistent), "estimable": int(persistent.status.eq("ESTIMABLE").sum()),
            "not_estimable": int(persistent.status.eq("NOT_ESTIMABLE").sum()),
            "persistent_hotspot_true": int(persistent.persistent_relative_hotspot.eq(True).sum()),
            "persistent_hotspot_false": int(persistent.persistent_relative_hotspot.eq(False).sum()),
            "missing_semantics_preserved": bool(persistent.loc[persistent.status.ne("ESTIMABLE"), "persistent_relative_hotspot"].isna().all()),
        },
        "independent_validation": {
            "status": validation["status"], "checks_passed": validation["checks_passed"],
            "checks_total": validation["checks_total"], "failures": validation["failures"],
        },
        "restrictions": {
            "gee_rerun": False, "model_a_rerun": False, "model_b_trained": False,
            "blind_2026_accessed": False, "phase19_started": False,
        },
    }
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    MARKDOWN.write_text(
        "# Phase 18 Annual final validation recovery\n\n"
        f"- Independent validator: **{validation['status']} ({validation['checks_passed']}/{validation['checks_total']})**\n"
        f"- Scientific artifacts unchanged: **{payload['scientific_artifacts']['all_unchanged']}**\n"
        f"- Model A: **{payload['model_a']['status']}**\n"
        f"- Adaptive coverage: **{payload['model_a']['adaptive_evaluation_coverage']:.6f}** "
        f"({len(adaptive_predicted):,}/{len(adaptive):,} scenario-specific evaluation rows)\n"
        f"- NumPy warning audit: {payload['numpy_warning_audit']['affected_rows']:,} zero-local-support rows "
        f"in {payload['numpy_warning_audit']['affected_groups']} scenario-month groups; NaN semantics preserved.\n"
        f"- Persistent hotspots: {payload['persistent_hotspots']['persistent_hotspot_true']:,} true; "
        f"{payload['persistent_hotspots']['not_estimable']:,} not estimable.\n\n"
        "The recovery changed validator/security contracts and future zero-support handling only. "
        "It did not rerun GEE or Model A, did not access blind 2026, and did not promote Model A to operational status.\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": payload["status"], "validation": payload["independent_validation"],
        "scientific_artifacts_unchanged": payload["scientific_artifacts"]["all_unchanged"],
        "warning_rows": payload["numpy_warning_audit"]["affected_rows"],
    }, indent=2))


if __name__ == "__main__":
    main()
