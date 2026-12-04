"""Independent, read-only validation of the completed Phase 18 resume outputs."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_scaleup"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
REVISION_ID = "PHASE18_FULL_CITY_RESUME_2026_11_26"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    results = []

    def check(name: str, passed: bool, evidence) -> None:
        results.append({"check": name, "passed": bool(passed), "evidence": evidence})

    manifest = load(OUT / "full_city_two_period_execution_manifest.json")
    registry = load(OUT / "full_city_two_period_task_registry.json")
    policy = load(OUT / "revised_resource_policy.json")
    revision = load(OUT / "resource_gate_revision_audit.json")
    usage = load(OUT / "staged_execution_resource_usage.json")
    audit = load(OUT / "full_city_two_period_audit.json")
    inventory = load(OUT / "phase18_scaleup_resume_output_inventory.json")
    tasks = registry["tasks"]
    manifest_tasks = manifest["tasks"]

    check("master_checksum_unchanged", sha256(MASTER) == EXPECTED_MASTER, sha256(MASTER))
    old_gate = OUT / "full_city_two_period_resource_gate_audit.json"
    check("historical_gate_audit_preserved", sha256(old_gate) == revision["original_gate_sha256_preserved"], sha256(old_gate))
    check("manifest_exactly_104_tasks", len(manifest_tasks) == 104, len(manifest_tasks))
    check("registry_exactly_104_tasks", len(tasks) == 104, len(tasks))
    check("manifest_authorized_scope", manifest["authorized_year"] == 2025 and set(manifest["authorized_months"]) == {2, 9} and manifest["qa_profile"] == "qa_5", {"year": manifest["authorized_year"], "months": manifest["authorized_months"], "qa": manifest["qa_profile"]})
    check("registry_matches_frozen_task_keys", [x["task_key"] for x in tasks] == [x["task_key"] for x in manifest_tasks], len(tasks))
    check("registry_cell_contracts_match_manifest", all(a["cell_ids_sha256"] == b["cell_ids_sha256"] and a["cell_count_contract"] == b["cell_count_contract"] for a, b in zip(tasks, manifest_tasks)), "all task cell hashes and counts")
    check("all_tasks_qc_completed", all(x["status"] == "QC_COMPLETED" and x.get("qc_status") == "PASS" for x in tasks), {x["status"] for x in tasks})
    check("no_unauthorized_task_source", {x["source"] for x in tasks} == {"OBSERVED_MONTHLY"}, sorted({x["source"] for x in tasks}))
    check("no_blind_2026_in_task_scope", {x["year"] for x in tasks} == {2025}, sorted({x["year"] for x in tasks}))
    check("no_duplicate_descriptions", len({x["description"] for x in tasks}) == 104, len({x["description"] for x in tasks}))
    check("no_duplicate_remote_task_ids", len({x["task_id"] for x in tasks}) == 104, len({x["task_id"] for x in tasks}))
    check("bounded_attempts_per_logical_task", all(1 <= int(x["attempts"]) <= 3 for x in tasks), max(int(x["attempts"]) for x in tasks))

    histories = [attempt for task in tasks for attempt in task.get("revision_attempt_history", []) if attempt.get("revision_id") == REVISION_ID]
    eecu = [attempt.get("batch_eecu_usage_seconds") for attempt in histories]
    check("exact_101_revised_logical_tasks", sum(bool(task.get("revision_attempt_history")) for task in tasks) == 101, sum(bool(task.get("revision_attempt_history")) for task in tasks))
    check("all_revision_attempts_terminal", all(attempt.get("remote_state") in {"COMPLETED", "FAILED", "CANCELLED"} for attempt in histories), len(histories))
    check("all_revision_attempts_have_eecu", all(value is not None for value in eecu), sum(value is None for value in eecu))
    check("attempt_count_reconciled", len(histories) == usage["attempts_submitted"] == usage["terminal_attempts"], {"history": len(histories), "usage": usage["terminal_attempts"]})
    check("no_active_attempts", usage["active_attempts"] == 0, usage["active_attempts"])
    check("per_attempt_gate_respected", max(map(float, eecu)) <= float(policy["per_task_reported_eecu_stop_gate_s"]), max(map(float, eecu)))
    check("stage1_sequential_task_count", usage["stage1_terminal_attempts"] == 10, usage["stage1_terminal_attempts"])
    check("stage1_budget_respected", usage["stage1_reported_eecu_s"] <= float(policy["initial_stage_budget_eecu_s"]), usage["stage1_reported_eecu_s"])
    check("additional_budget_respected", usage["reported_additional_eecu_s"] <= float(policy["total_additional_budget_eecu_s"]), usage["reported_additional_eecu_s"])
    check("attempt_eecu_sum_reconciled", np.isclose(sum(map(float, eecu)), usage["reported_additional_eecu_s"]), {"history_sum": sum(map(float, eecu)), "usage": usage["reported_additional_eecu_s"]})
    check("retry_count_within_policy", all(len(task.get("revision_attempt_history", [])) <= 3 for task in tasks), max(len(task.get("revision_attempt_history", [])) for task in tasks))

    hash_failures = []
    row_failures = []
    for task in tasks:
        path = ROOT / task["download_path"]
        if not path.exists() or sha256(path) != task["sha256"]:
            hash_failures.append(task["task_key"])
            continue
        part = pd.read_parquet(path, columns=["cell_id", "year", "month"])
        actual_keys = set(zip(part.cell_id.astype(str), part.year.astype(int), part.month.astype(int)))
        expected_keys = {(str(cell), 2025, int(task["month"])) for cell in task["cell_ids"]}
        if len(part) != int(task["cell_count_contract"]) or actual_keys != expected_keys:
            row_failures.append(task["task_key"])
    check("all_completed_output_hashes_match", not hash_failures, hash_failures)
    check("all_task_logical_keys_exact", not row_failures, row_failures)

    frame = pd.read_parquet(OUT / "full_city_two_period_observed_lst.parquet")
    check("final_rows_exact_55924", len(frame) == 55924, len(frame))
    check("final_cells_exact_27962", frame.cell_id.nunique() == 27962, frame.cell_id.nunique())
    check("final_two_slots_per_cell", frame.groupby("cell_id").size().eq(2).all(), frame.groupby("cell_id").size().value_counts().to_dict())
    check("final_no_duplicate_logical_keys", not frame.duplicated(["cell_id", "year", "month"]).any(), int(frame.duplicated(["cell_id", "year", "month"]).sum()))
    check("final_only_authorized_periods", set(zip(frame.year.astype(int), frame.month.astype(int))) == {(2025, 2), (2025, 9)}, sorted(set(zip(frame.year.astype(int), frame.month.astype(int)))))
    check("final_only_qa5", set(frame.qa_profile.dropna()) == {"qa_5"}, sorted(set(frame.qa_profile.dropna())))
    source_counts = frame.scaleup_row_source.value_counts().to_dict()
    check("new_and_reuse_counts_exact", source_counts == {"NEW_FULL_CITY_EXPORT": 51924, "EXACT_2000_CELL_REUSE": 4000}, source_counts)
    check("accepted_flag_matches_target", frame.accepted_qa5.equals(frame.observed_lst_qa5_c.notna()), {"accepted": int(frame.accepted_qa5.sum()), "target_nonnull": int(frame.observed_lst_qa5_c.notna().sum())})
    check("nulls_preserved_not_fabricated", int(frame.observed_lst_qa5_c.isna().sum()) == int(audit["missing"]), int(frame.observed_lst_qa5_c.isna().sum()))
    check("missing_hotspot_is_na", frame.loc[~frame.accepted_qa5, "relative_hotspot"].isna().all(), int(frame.loc[~frame.accepted_qa5, "relative_hotspot"].notna().sum()))
    check("observed_hotspot_is_defined", frame.loc[frame.accepted_qa5, "relative_hotspot"].notna().all(), int(frame.loc[frame.accepted_qa5, "relative_hotspot"].isna().sum()))
    check("no_persistent_hotspot_claim", audit["persistent_hotspot_claim_allowed"] is False, audit["persistent_hotspot_claim_allowed"])
    check("geometry_area_positive", pd.to_numeric(frame.analysis_geometry_area_m2, errors="coerce").gt(0).all(), int(pd.to_numeric(frame.analysis_geometry_area_m2, errors="coerce").le(0).sum()))
    check("geometry_hash_present", frame.analysis_geometry_hash.notna().all(), int(frame.analysis_geometry_hash.isna().sum()))
    valid_area = pd.to_numeric(frame.valid_pixel_area_m2, errors="coerce").fillna(0)
    raster_support = pd.to_numeric(frame.rasterized_support_area_m2, errors="coerce").fillna(0)
    analysis_area = pd.to_numeric(frame.analysis_geometry_area_m2, errors="coerce")
    # Pixel footprints can cross a narrow vector boundary, so the physically
    # valid upper bound is the explicitly retained rasterized support area,
    # not the vector polygon area.  Preserve and audit the projection caveat
    # instead of clipping ratios above one.
    check("valid_area_not_above_rasterized_support", (valid_area <= raster_support * 1.000001).all(), int((valid_area > raster_support * 1.000001).sum()))
    raster_overshoot_count = int((raster_support > analysis_area * 1.000001).sum())
    check("raster_vector_boundary_caveat_preserved", audit["ratios_clipped"] is False and audit["raster_support_ratio_above_one"] == raster_overshoot_count, {"reported": audit["raster_support_ratio_above_one"], "measured": raster_overshoot_count})
    check("no_temperature_winsorization", audit["temperatures_winsorized"] is False, audit["temperatures_winsorized"])

    inventory_failures = []
    for relpath, metadata in inventory["artifacts"].items():
        path = ROOT / relpath
        if not path.exists() or sha256(path) != metadata["sha256"]:
            inventory_failures.append(relpath)
    check("final_artifact_inventory_hashes_match", not inventory_failures, inventory_failures)
    check("required_maps_present", all((OUT / "figures" / name).exists() for month in (2, 9) for name in (f"observed_lst_2025{month:02d}_full_city.png", f"observed_missingness_2025{month:02d}_full_city.png", f"observed_relative_hotspot_2025{month:02d}_full_city.png")), "six full-city maps")
    protocol = load(OUT / "model_a_full_city_evaluation_protocol.json")
    check("model_a_protocol_only_no_training", protocol["status"] == "FROZEN_PROTOCOL_ONLY_NO_MODEL_TRAINING_IN_THIS_EXECUTION", protocol["status"])
    check("hidden_target_leakage_prohibited", protocol["hidden_target_excluded_from_all_neighbor_features"] is True, protocol["hidden_target_excluded_from_all_neighbor_features"])
    roadmap = load(OUT / "remaining_46_months_resource_estimate.json")
    check("remaining_46_months_not_submitted", roadmap["status"] == "ROADMAP_ONLY_NOT_AUTHORIZED_FOR_EXECUTION", roadmap["status"])
    model_b = load(ROOT / "reports" / "phase18_continuation" / "model_b_strict_asof_remediation.json")
    check("model_b_strict_asof_blocker_preserved", model_b["verified_feature_bearing_pairs"] == 0 and model_b["training_executed"] is False, {"pairs": model_b["verified_feature_bearing_pairs"], "trained": model_b["training_executed"]})
    qc = load(ROOT / "reports" / "dynamic_world_validation" / "validation_summary.json")
    excluded = pd.read_csv(ROOT / "reports" / "dynamic_world_validation" / "excluded_samples.csv")
    unresolved_count = int(excluded.reason.eq("UNRESOLVED_PRIMARY_LABEL").sum())
    missing_reference_count = int(excluded.reason.eq("NO_REFERENCE_SCENE;MISSING_REFERENCE_IMAGE").sum())
    check("qc_389_8_3_preserved", qc["eligible_qc_samples"] == 389 and unresolved_count == 8 and missing_reference_count == 3, {"eligible": qc["eligible_qc_samples"], "unresolved": unresolved_count, "missing_reference": missing_reference_count})
    check("phase19_not_started_in_outputs", not (ROOT / "reports" / "phase19").exists(), str(ROOT / "reports" / "phase19"))

    failed = [item for item in results if not item["passed"]]
    payload = {
        "status": "PASS" if not failed else "FAIL",
        "decision": "FULL_CITY_TWO_PERIOD_OBSERVATION_COMPLETED" if not failed else "EXECUTION_BLOCKED_VALIDATION_FAILED",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks_passed": len(results) - len(failed),
        "checks_total": len(results),
        "failures": failed,
        "checks": results,
        "scope_attestations": {
            "additional_s1_s2_era5_modis_retrieval": False,
            "blind_2026_access": False,
            "model_a_or_b_training": False,
            "operational_checkpoint_replacement": False,
            "postgresql_or_vercel_update": False,
            "phase19_execution": False,
        },
    }
    (OUT / "independent_resume_validation.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("status", "decision", "checks_passed", "checks_total", "failures")}, ensure_ascii=False, indent=2, default=str))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
