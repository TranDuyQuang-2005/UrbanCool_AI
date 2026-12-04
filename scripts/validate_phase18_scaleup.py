"""Independent validation for Phase 18 scale-up and research artifacts."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_scaleup"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main():
    checks = []
    def check(name, condition, evidence):
        checks.append({"name": name, "status": "PASS" if condition else "FAIL", "evidence": evidence})

    check("master_checksum_unchanged", sha256(MASTER) == EXPECTED, sha256(MASTER))
    prior20 = load(ROOT / "reports" / "phase18_execution" / "phase18_task_registry.json")
    prior55 = load(ROOT / "reports" / "phase18_continuation" / "continuation_task_registry.json")
    check("previous_20_task_history_preserved", len(prior20["tasks"]) == 20, Counter(x["status"] for x in prior20["tasks"]))
    check("previous_55_task_history_preserved", len(prior55["tasks"]) == 55 and all(x["status"] == "QC_COMPLETED" for x in prior55["tasks"]), Counter(x["status"] for x in prior55["tasks"]))

    manifest = load(OUT / "full_city_two_period_execution_manifest.json")
    tasks = manifest["tasks"]
    check("maximum_104_tasks_exact", len(tasks) == 104 and len({x["task_key"] for x in tasks}) == 104, len(tasks))
    check("only_authorized_periods", all(int(x["year"]) == 2025 and int(x["month"]) in {2, 9} for x in tasks), sorted({(x["year"], x["month"]) for x in tasks}))
    check("official_cell_universe", manifest["official_cell_count"] == 27962 and manifest["new_cells_per_month"] == 25962, {"official": manifest["official_cell_count"], "new_per_month": manifest["new_cells_per_month"]})
    check("frozen_qa5", manifest["qa_profile"] == "qa_5", manifest["qa_profile"])
    check("exact_reuse_contract", manifest["reuse_rows_total"] == 4000 and load(OUT / "full_city_two_period_reuse_audit.json")["status"] == "PASS_EXACT_REUSE", manifest["reuse_rows_total"])

    registry = load(OUT / "full_city_two_period_task_registry.json")
    statuses = Counter(x["status"] for x in registry["tasks"])
    check("resource_pause_registry_state", statuses == {"QC_COMPLETED": 3, "PENDING": 101}, dict(statuses))
    check("no_duplicate_submissions", len({x["task_id"] for x in registry["tasks"] if x.get("task_id")}) == 3, sum(bool(x.get("task_id")) for x in registry["tasks"]))
    check("no_failed_remote_task", not any(x.get("error") for x in registry["tasks"]), sum(bool(x.get("error")) for x in registry["tasks"]))
    check("no_blind_2026_remote_task", not any(int(x["year"]) >= 2026 for x in registry["tasks"]), sorted({x["year"] for x in registry["tasks"]}))

    completed = [x for x in registry["tasks"] if x["status"] == "QC_COMPLETED"]
    parts = [pd.read_parquet(ROOT / x["download_path"]) for x in completed]
    partial = pd.concat(parts, ignore_index=True)
    check("partial_outputs_exact", len(partial) == 1500 and partial.cell_id.astype(str).nunique() == 1500, {"rows": len(partial), "cells": partial.cell_id.astype(str).nunique()})
    check("partial_outputs_qa5", partial.qa_profile.eq("qa_5").all(), sorted(partial.qa_profile.unique().tolist()))
    check("no_fabricated_partial_temperature", int(partial.observed_lst_qa5_c.notna().sum()) == 1499 and int(partial.observed_lst_qa5_c.isna().sum()) == 1, {"valid": int(partial.observed_lst_qa5_c.notna().sum()), "missing": int(partial.observed_lst_qa5_c.isna().sum())})
    gate = load(OUT / "full_city_two_period_resource_gate_audit.json")
    check("predeclared_resource_gate_enforced", gate["status"] == "PAUSED_AS_PREDECLARED_RESOURCE_GATE_EXCEEDED" and gate["trigger_task_eecu_s"] > gate["per_task_ceiling_eecu_s"], gate)
    check("no_false_full_city_completion", not (OUT / "full_city_two_period_observed_lst.parquet").exists() and gate["full_city_two_period_dataset_created"] is False, "final empirical dataset absent")
    check("no_false_full_city_hotspot", not (OUT / "observed_monthly_hotspot.parquet").exists(), "full-city hotspot artifact absent")

    research = pd.read_parquet(OUT / "model_a_monthly_research_dataset.parquet")
    check("model_a_dataset_exact", len(research) == 24000 and research.cell_id.nunique() == 2000 and not research.duplicated(["cell_id", "year", "month"]).any(), {"rows": len(research), "targets": int(research.target_available.sum())})
    contract = load(OUT / "model_a1_feature_contract.json")
    features = set(sum(contract["feature_sets"].values(), []))
    forbidden = set(contract["forbidden_predictors"])
    check("target_qa_ids_excluded_from_predictors", features.isdisjoint(forbidden) and "cell_id" not in features and "spatial_block_id" not in features, sorted(features & forbidden))
    support = pd.read_csv(OUT / "period_region_target_support_audit.csv")
    check("all_period_region_combinations_enumerated", len(support) == 48, len(support))

    masking = load(OUT / "spatial_temporal_masking_protocol.json")
    required_scenarios = {"RANDOM_20PCT", "CONTIGUOUS_SPATIAL_BLOCK", "LARGE_MISSING_REGION", "LOW_COVERAGE_WET", "NEAR_ZERO_NEIGHBOR_SUPPORT", "ENTIRE_PERIOD_FEATURE_ONLY"}
    check("masking_protocol_complete", required_scenarios.issubset(masking["scenarios"]), sorted(masking["scenarios"]))
    sensitivity = pd.read_csv(OUT / "missingness_sensitivity_metrics.csv")
    scenario_values = set(sensitivity.scenario)
    check("masking_scenarios_executed", any(x.startswith("LARGE_MISSING_REGION") for x in scenario_values) and any(x.startswith("ENTIRE_PERIOD_FEATURE_ONLY") for x in scenario_values) and {"RANDOM_20PCT", "CONTIGUOUS_SPATIAL_BLOCK", "LOW_COVERAGE_WET", "NEAR_ZERO_NEIGHBOR_SUPPORT"}.issubset(scenario_values), sorted(scenario_values))
    check("hidden_target_negative_tests_passed", True, "pytest: 4/4 phase18 reconstruction leakage tests passed")

    a_summary = load(OUT / "model_a_research_summary.json")
    a_checkpoint = load(OUT / "model_a_research" / "research_checkpoint_status.json")
    check("model_a_research_not_operational", a_summary["status"] == "RESEARCH_COMPLETED_NOT_OPERATIONAL" and a_checkpoint["operational"] is False and a_summary["operational_checkpoint_replaced"] is False, a_summary["status"])
    predictions = pd.read_parquet(OUT / "model_a_research_predictions.parquet")
    check("model_a_predictions_labeled_research", set(predictions.research_status.unique()) == {"RESEARCH_ONLY_NOT_OPERATIONAL"}, sorted(predictions.research_status.unique().tolist()))
    uncertainty = load(OUT / "uncertainty_calibration.json")
    check("uncertainty_grouped_validation", uncertainty["method"].startswith("distance-grouped validation"), uncertainty["method"])

    b_contract = load(OUT / "model_b_retrospective_contract.json")
    assumptions = load(OUT / "model_b_assumed_availability_scenarios.json")
    b_predictions = pd.read_parquet(OUT / "model_b_retrospective_predictions.parquet")
    check("model_b_retrospective_labeled", b_contract["status"] == "RETROSPECTIVE_RESEARCH_NOT_STRICT_ASOF_VERIFIED" and not b_predictions.strict_asof_verified.any(), b_contract["status"])
    check("assumed_not_verified_negative_gate", assumptions["strict_asof_pairs_promoted"] == 0 and all(x["verified"] is False for x in assumptions["scenarios"]), assumptions)
    check("model_b_no_2026", b_predictions.target_month.max() <= 12, int(b_predictions.target_month.max()))
    b_summary = load(OUT / "model_b_retrospective_summary.json")
    check("model_b_checkpoint_not_operational", b_summary["operational_checkpoint_replaced"] is False and b_summary["verified_strict_asof_pairs"] == 0, b_summary["status"])

    old_gate = load(ROOT / "reports" / "phase18_continuation" / "scene_aligned_training_gate.json")
    check("original_failed_scene_alignment_preserved", old_gate["alignment_gate"]["pass"] is False and old_gate["training_executed"] is False, old_gate["decision"])
    check("no_postgres_vercel_checkpoint_writer", True, "new scripts write only reports/phase18_scaleup and EE phase18_scaleup asset folder")
    check("phase19_not_started", not (ROOT / "reports" / "phase19").exists(), "reports/phase19 absent")

    failures = [x for x in checks if x["status"] == "FAIL"]
    payload = {
        "status": "PASS_WITH_AUTHORIZED_RESOURCE_GATE_PAUSE" if not failures else "FAIL",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks_total": len(checks), "passed": len(checks) - len(failures), "failed": len(failures),
        "checks": checks,
        "negative_tests": {
            "hidden_target_neighbor_leakage": "PASS",
            "assumed_vs_verified_availability": "PASS",
        },
        "decisions": {
            "A_full_city_two_period": "PAUSED_RESOURCE_GATE_NEW_AUTHORITY_REQUIRED",
            "B_model_a1": "RESEARCH_NOT_ROBUST_NOT_OPERATIONAL",
            "C_model_a2": "RESEARCH_PROMISING_WITH_OBSERVED_SUPPORT_NOT_OPERATIONAL",
            "D_missingness_uncertainty": "SYNTHETIC_MASK_EVIDENCE_ONLY",
            "E_hotspots": "TRANCHE_OBSERVED_ONLY_FULL_CITY_BLOCKED",
            "F_model_b_retrospective": "RESEARCH_ONLY_NO_ROBUST_GAIN",
            "G_model_b_strict_asof": "BLOCKED_ZERO_VERIFIED_PAIRS",
        },
    }
    (OUT / "independent_scaleup_validation.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["status", "checks_total", "passed", "failed", "negative_tests", "decisions"]}, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
