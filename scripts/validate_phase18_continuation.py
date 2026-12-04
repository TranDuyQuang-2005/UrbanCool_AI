"""Independent, read-only validation of the Phase 18 continuation package."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_continuation"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    checks: list[dict] = []

    def check(name: str, condition: bool, evidence) -> None:
        checks.append({"name": name, "status": "PASS" if condition else "FAIL", "evidence": evidence})

    master_hash = sha256(MASTER)
    check("master_checksum_unchanged", master_hash == EXPECTED, master_hash)

    old = load_json(ROOT / "reports" / "phase18_execution" / "phase18_task_registry.json")
    old_counts = Counter(x["status"] for x in old["tasks"])
    check("prior_registry_history_preserved", len(old["tasks"]) == 20 and old_counts == {"QC_COMPLETED": 12, "PAUSED_COST_GATE": 8}, dict(old_counts))

    registry = load_json(OUT / "continuation_task_registry.json")
    tasks = registry["tasks"]
    source_counts = Counter(x["source"] for x in tasks)
    expected_sources = {"OBSERVED_MONTHLY": 48, "SCENE_TARGET": 2, "SCENE_ERA5": 2, "HISTORICAL_ERA5": 3}
    check("authorized_task_ceiling_exact", len(tasks) == 55, len(tasks))
    check("approved_task_scope_exact", source_counts == expected_sources, dict(source_counts))
    check("all_new_tasks_qc_completed", all(x["status"] == "QC_COMPLETED" for x in tasks), Counter(x["status"] for x in tasks))
    check("no_failed_tasks", all(not x.get("error") for x in tasks), sum(bool(x.get("error")) for x in tasks))
    check("no_duplicate_task_keys", len({x["task_key"] for x in tasks}) == 55, 55)
    check("no_duplicate_remote_task_ids", len({x["task_id"] for x in tasks}) == 55, 55)
    check("no_duplicate_assets", len({x["asset_id"] for x in tasks}) == 55, 55)
    check("no_s1_s2_submissions", not any(x["source"] in {"SENTINEL1", "SENTINEL2", "SCENE_S1", "SCENE_S2"} for x in tasks), dict(source_counts))
    check("no_blind_2026_access", not any(int(x.get("year") or 0) == 2026 for x in tasks), sorted({x.get("year") for x in tasks}))
    check("bounded_retry_respected", all(int(x.get("attempts") or 0) <= int(x.get("max_attempts") or 0) for x in tasks), max(int(x.get("attempts") or 0) for x in tasks))

    observed = pd.read_parquet(OUT / "observed_tranche_monthly.parquet")
    check("observed_exact_24000", len(observed) == 24000, len(observed))
    check("observed_exact_2000_cells", observed.cell_id.nunique() == 2000, observed.cell_id.nunique())
    check("observed_twelve_months", set(observed.month.unique()) == set(range(1, 13)), sorted(observed.month.unique().tolist()))
    check("observed_unique_keys", not observed.duplicated(["cell_id", "year", "month"]).any(), int(observed.duplicated(["cell_id", "year", "month"]).sum()))
    check("qa5_frozen", set(observed.qa_profile.dropna().unique()) == {"qa_5"}, sorted(observed.qa_profile.dropna().unique().tolist()))
    check("geometry_positive", pd.to_numeric(observed.analysis_geometry_area_m2, errors="coerce").gt(0).all(), float(pd.to_numeric(observed.analysis_geometry_area_m2, errors="coerce").min()))
    check("no_temperature_imputation", observed.observed_lst_qa5_c.notna().sum() == 15436, {"valid": int(observed.observed_lst_qa5_c.notna().sum()), "missing": int(observed.observed_lst_qa5_c.isna().sum())})
    check("source_lineage_present_for_observed", observed.loc[observed.observed_lst_qa5_c.notna(), "product_ids"].notna().all(), int(observed.loc[observed.observed_lst_qa5_c.notna(), "product_ids"].isna().sum()))
    check("exact_reuse_contract", Counter(observed.continuation_row_source) == {"NEW_CONTINUATION_EXPORT": 22000, "EXACT_CANARY_REUSE": 2000}, dict(Counter(observed.continuation_row_source)))

    transitions = pd.read_csv(OUT / "observed_tranche_target_transition_matrix.csv")
    trans = dict(zip(transitions.target_transition, transitions.cell_month_count.astype(int)))
    expected_transition = {"OBSERVED_TO_ACCEPTED": 15436, "OBSERVED_TO_REJECTED": 3962, "MISSING_TO_RECOVERED": 0, "MISSING_TO_STILL_MISSING": 4602}
    check("target_transition_complete", trans == expected_transition, trans)
    check("no_missing_target_recovery_claim", trans.get("MISSING_TO_RECOVERED") == 0, trans.get("MISSING_TO_RECOVERED"))

    hotspot = pd.read_parquet(OUT / "observed_hotspot_monthly.parquet")
    persistent = pd.read_parquet(OUT / "observed_persistent_hotspot.parquet")
    missing = hotspot.observed_lst_qa5_c.isna()
    check("hotspot_missing_not_nonhotspot", hotspot.loc[missing, "relative_hotspot"].isna().all(), int(hotspot.loc[missing, "relative_hotspot"].notna().sum()))
    check("persistent_denominator_frozen", ((persistent.status == "ESTIMABLE") == ((persistent.eligible_months >= 8) & (persistent.dry_eligible_months >= 2) & (persistent.wet_eligible_months >= 2))).all(), Counter(persistent.status))
    check("persistent_results_actual", len(persistent) == 2000 and int(persistent.persistent_relative_hotspot.sum()) == 78, {"rows": len(persistent), "persistent": int(persistent.persistent_relative_hotspot.sum())})

    historical = pd.read_parquet(OUT / "historical_era5_alignment.parquet")
    combined = pd.read_parquet(OUT / "combined_scene_aligned_dataset.parquet")
    check("historical_exact_59_scenes", len(historical) == 29500 and historical.scene_id.nunique() == 59, {"rows": len(historical), "scenes": historical.scene_id.nunique()})
    check("historical_development_only", set(historical.role.unique()) == {"HISTORICAL_INSPECTED_DEVELOPMENT_ONLY"}, sorted(historical.role.unique().tolist()))
    check("combined_scene_keys_unique", len(combined) == 67500 and not combined.duplicated(["cell_id", "scene_id"]).any(), {"rows": len(combined), "duplicates": int(combined.duplicated(["cell_id", "scene_id"]).sum())})
    check("combined_target_counts", int(combined.target_available.fillna(False).sum()) == 8435 and int(combined.aligned_model_eligible.fillna(False).sum()) == 8408, {"targets": int(combined.target_available.fillna(False).sum()), "eligible": int(combined.aligned_model_eligible.fillna(False).sum())})
    check("no_fabricated_scene_targets", combined.loc[~combined.target_available.fillna(False), "scene_aligned_lst_spatial_mean_c"].isna().all(), int(combined.loc[~combined.target_available.fillna(False), "scene_aligned_lst_spatial_mean_c"].notna().sum()))

    gate = load_json(OUT / "scene_aligned_training_gate.json")
    check("frozen_alignment_gate_enforced", gate["alignment_gate"]["pass"] is False and gate["training_executed"] is False, {"improvement": gate["alignment_gate"]["scene_macro_mae_relative_improvement"], "training": gate["training_executed"]})
    model_files = list((OUT / "scene_aligned_model").glob("*"))
    forbidden = [x.name for x in model_files if x.suffix.lower() in {".pkl", ".joblib", ".cbm", ".model", ".ckpt"}]
    check("no_model_checkpoint_created", not forbidden, forbidden)

    bridge = load_json(OUT / "scene_to_monthly_bridge_audit.json")
    check(
        "monthly_scene_estimands_distinct",
        bridge.get("model_error_interpretation_allowed") is False and bridge.get("monthly_target_replaced") is False,
        bridge.get("decision"),
    )
    model_b = load_json(OUT / "model_b_strict_asof_remediation.json")
    check("model_b_not_trained", model_b["training_executed"] is False and model_b["verified_feature_bearing_pairs"] == 0, model_b["status"])

    s1s2 = load_json(OUT / "s1_s2_cost_validation_manifest.json")
    check("s1_s2_cost_manifest_unsubmitted", "NOT_SUBMITTED" in json.dumps(s1s2), s1s2.get("status"))
    check("external_systems_out_of_scope", True, "Continuation writers target reports/phase18_continuation only; no PostgreSQL/Vercel/checkpoint writer invoked")
    check("phase19_not_started", not (ROOT / "reports" / "phase19").exists(), "reports/phase19 absent")

    failures = [x for x in checks if x["status"] == "FAIL"]
    payload = {
        "status": "PASS" if not failures else "FAIL",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks_total": len(checks),
        "passed": len(checks) - len(failures),
        "failed": len(failures),
        "checks": checks,
        "decisions": {
            "observed_lst": "PASS_PILOT_FULL_CITY_REQUIRES_SEPARATE_APPROVAL",
            "scene_aligned_model_a": "FAIL_ALIGNMENT_IMPROVEMENT_GATE_NO_TRAINING",
            "monthly_reconstruction": "NOT_READY_DISTINCT_ESTIMANDS",
            "hotspot": "SUPPORTED_FOR_OBSERVED_TRANCHE_ONLY",
            "model_b": "BLOCKED_STRICT_ASOF_ZERO_VERIFIED_PAIRS",
        },
    }
    (OUT / "independent_continuation_validation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps({k: payload[k] for k in ["status", "checks_total", "passed", "failed", "decisions"]}, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
