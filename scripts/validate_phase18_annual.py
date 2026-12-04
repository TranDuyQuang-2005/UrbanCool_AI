"""Independent validation for Phase 18 annual observation and Model A research."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_MANIFEST = "4C2D2DF512A1BF2B51E6833ADE12914183E39DBA66192FDBE198507CD2ABE956"
COLLISION_TASK_KEY = "P18AN_OBS_202504_C043"
COLLISION_COMPLETED_OPERATION = "7BDU7IQCIEBXI7S3WFVBOGWF"
COLLISION_FAILED_OPERATION = "4OOD5KFCPWZF2UYLCJRTW2EI"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def coords(cell_ids) -> np.ndarray:
    return np.asarray([tuple(map(int, value.split("_"))) for value in cell_ids], dtype=float) * 500.0


def corrected_support_exclusions(frame: pd.DataFrame, masks: pd.DataFrame) -> dict[tuple[str, int], set[str]]:
    """Independently reconstruct the frozen corrected support contract."""
    result = {
        (str(scenario), int(month)): set(group.cell_id.astype(str))
        for (scenario, month), group in masks.groupby(["scenario", "month"])
    }
    parent = set(masks.loc[masks.scenario.eq("SEPTEMBER_PATTERN_ON_FEBRUARY"), "cell_id"].astype(str))
    for scenario in ("SPARSE_NEIGHBOR_SUPPORT", "NEAR_ZERO_NEIGHBOR_SUPPORT"):
        result[(scenario, 2)] = parent
    unique = frame[["cell_id"]].drop_duplicates()
    xy = coords(unique.cell_id.astype(str)) / 500.0
    col_lo, col_hi = np.quantile(xy[:, 0], [.38, .62])
    row_lo, row_hi = np.quantile(xy[:, 1], [.38, .62])
    central = set(unique.cell_id[(xy[:, 0] >= col_lo) & (xy[:, 0] <= col_hi) & (xy[:, 1] >= row_lo) & (xy[:, 1] <= row_hi)].astype(str))
    for month in range(1, 13):
        result[("LARGE_MISSING_REGION", month)] = central
    return result


def audited_collision_recovery(tasks: list[dict], audit: dict) -> tuple[bool, dict]:
    matches = [task for task in tasks if task.get("task_key") == COLLISION_TASK_KEY]
    task = matches[0] if len(matches) == 1 else {}
    history = task.get("attempt_history", [])
    by_id = {attempt.get("task_id"): attempt for attempt in history}
    forensic = audit.get("collision_forensics", {})
    inventory = audit.get("inventory", {})
    completed = by_id.get(COLLISION_COMPLETED_OPERATION, {})
    failed = by_id.get(COLLISION_FAILED_OPERATION, {})
    conditions = {
        "one_logical_task": len(matches) == 1,
        "exact_two_operations": set(by_id) == {COLLISION_COMPLETED_OPERATION, COLLISION_FAILED_OPERATION},
        "completed_operation_valid": completed.get("remote_state") == "COMPLETED" and completed.get("batch_eecu_usage_seconds") is not None,
        "failed_collision_preserved": failed.get("remote_state") == "FAILED" and failed.get("batch_eecu_usage_seconds") is not None and failed.get("collision_attempt_preserved") is True,
        "failed_error_is_asset_collision": "cannot overwrite asset" in str(failed.get("error") or "").lower(),
        "current_operation_is_completed": task.get("task_id") == COLLISION_COMPLETED_OPERATION and task.get("remote_state") == "COMPLETED",
        "logical_output_qc_valid": task.get("status") == "QC_COMPLETED" and task.get("qc_status") == "PASS_CONTENT_VALIDATED_EXISTING_ASSET",
        "recovery_metadata_exact": task.get("asset_collision_recovery", {}).get("completed_remote_task_id") == COLLISION_COMPLETED_OPERATION and task.get("asset_collision_recovery", {}).get("failed_collision_task_ids") == [COLLISION_FAILED_OPERATION],
        "audit_operations_exact": forensic.get("registry_current_task_id") == COLLISION_COMPLETED_OPERATION and {item.get("id") for item in forensic.get("remote_records", [])} == {COLLISION_COMPLETED_OPERATION, COLLISION_FAILED_OPERATION},
        "single_valid_output": forensic.get("completed_records") == 1 and forensic.get("failed_collision_records") == 1 and forensic.get("reuse_decision") == "VALID_REUSABLE_ASSET",
        "content_contract_passed": forensic.get("content_validation", {}).get("pass") is True and forensic.get("content_validation", {}).get("failures") == [],
        "no_orphan_assets": inventory.get("orphan_assets_outside_frozen_manifest") == [],
    }
    return all(conditions.values()), {
        "task_key": COLLISION_TASK_KEY,
        "completed_operation": COLLISION_COMPLETED_OPERATION,
        "failed_collision_operation": COLLISION_FAILED_OPERATION,
        "conditions": conditions,
    }


def attempt_integrity(tasks: list[dict], collision_recovery_passed: bool) -> dict:
    records = [
        (task.get("task_key"), task.get("asset_id"), attempt)
        for task in tasks for attempt in task.get("attempt_history", [])
    ]
    operation_ids = [attempt.get("task_id") for _, _, attempt in records]
    descriptions: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for task_key, _, attempt in records:
        descriptions[str(attempt.get("description"))].append((str(task_key), attempt))
    duplicate_groups = {description: group for description, group in descriptions.items() if len(group) > 1}
    explained, unexplained = {}, {}
    for description, group in duplicate_groups.items():
        ids = {attempt.get("task_id") for _, attempt in group}
        states = Counter(attempt.get("remote_state") for _, attempt in group)
        task_keys = {task_key for task_key, _ in group}
        if (
            collision_recovery_passed
            and description == COLLISION_TASK_KEY
            and task_keys == {COLLISION_TASK_KEY}
            and ids == {COLLISION_COMPLETED_OPERATION, COLLISION_FAILED_OPERATION}
            and states == Counter({"COMPLETED": 1, "FAILED": 1})
        ):
            explained[description] = {"operation_ids": sorted(ids), "states": dict(states)}
        else:
            unexplained[description] = {"operation_ids": sorted(str(value) for value in ids), "states": dict(states), "task_keys": sorted(task_keys)}
    successful_by_task = Counter(
        task_key for task_key, _, attempt in records if attempt.get("remote_state") == "COMPLETED"
    )
    terminal_states = {"COMPLETED", "FAILED", "CANCELLED"}
    return {
        "attempt_count": len(records),
        "operation_ids_unique": len(operation_ids) == len(set(operation_ids)) and None not in operation_ids,
        "unexplained_duplicate_descriptions": unexplained,
        "explained_duplicate_descriptions": explained,
        "exactly_one_successful_output_per_logical_task": len(successful_by_task) == len(tasks) and all(successful_by_task.get(task.get("task_key"), 0) == 1 for task in tasks),
        "all_attempts_terminal": all(attempt.get("remote_state") in terminal_states for _, _, attempt in records),
        "all_attempts_well_formed": all(
            attempt.get("logical_task_key") == task_key
            and attempt.get("task_id")
            and attempt.get("description")
            and attempt.get("batch_eecu_usage_seconds") is not None
            for task_key, _, attempt in records
        ),
        "attempt_counts_match_tasks": all(int(task.get("attempts", -1)) == len(task.get("attempt_history", [])) for task in tasks),
    }


def logical_task_integrity(
    tasks: list[dict], manifest_tasks: list[dict], collision_recovery_passed: bool
) -> dict:
    registry_keys = [task.get("task_key") for task in tasks]
    manifest_keys = [task.get("task_key") for task in manifest_tasks]
    qc_valid = all(
        task.get("status") == "QC_COMPLETED"
        and (
            task.get("qc_status") == "PASS"
            or (
                task.get("task_key") == COLLISION_TASK_KEY
                and task.get("qc_status") == "PASS_CONTENT_VALIDATED_EXISTING_ASSET"
                and collision_recovery_passed
            )
        )
        for task in tasks
    )
    return {
        "exact_count": len(tasks) == len(manifest_tasks) == 520,
        "unique_keys": len(registry_keys) == len(set(registry_keys)) == 520,
        "ordered_keys_exact": registry_keys == manifest_keys,
        "key_set_exact": set(registry_keys) == set(manifest_keys),
        "missing_keys": sorted(set(manifest_keys) - set(registry_keys)),
        "unexpected_keys": sorted(set(registry_keys) - set(manifest_keys)),
        "qc_valid": qc_valid,
        "unresolved": [
            (task.get("task_key"), task.get("status"))
            for task in tasks if task.get("status") != "QC_COMPLETED"
        ],
    }


def main() -> int:
    results = []

    def check(name: str, passed, evidence) -> None:
        results.append({"check": name, "passed": bool(passed), "evidence": evidence})

    manifest = load(OUT / "full_city_2025_execution_manifest.json")
    registry = load(OUT / "full_city_2025_task_registry.json")
    policy = load(OUT / "annual_resource_policy.json")
    usage = load(OUT / "full_city_2025_resource_usage.json")
    tasks = registry["tasks"]
    manifest_keys = [task["task_key"] for task in manifest["tasks"]]
    registry_keys = [task["task_key"] for task in tasks]
    collision_audit = load(OUT / "full_city_2025_asset_collision_audit.json")
    collision_passed, collision_evidence = audited_collision_recovery(tasks, collision_audit)
    logical_audit = logical_task_integrity(tasks, manifest["tasks"], collision_passed)
    check("master_checksum_unchanged", sha256(MASTER) == EXPECTED_MASTER, sha256(MASTER))
    check("annual_manifest_frozen_hash", sha256(OUT / "full_city_2025_execution_manifest.json") == EXPECTED_MANIFEST == policy["manifest_sha256"], sha256(OUT / "full_city_2025_execution_manifest.json"))
    check("exact_520_authorized_tasks", logical_audit["exact_count"], len(tasks))
    check("authorized_scope_only", {int(task["year"]) for task in tasks} == {2025} and {int(task["month"]) for task in tasks} == {1, 3, 4, 5, 6, 7, 8, 10, 11, 12}, sorted({int(task["month"]) for task in tasks}))
    check("registry_matches_manifest_order", logical_audit["ordered_keys_exact"], len(tasks))
    check("logical_task_keys_unique", logical_audit["unique_keys"], {"total": len(registry_keys), "unique": len(set(registry_keys))})
    check("logical_task_key_set_exact", logical_audit["key_set_exact"], {"missing": logical_audit["missing_keys"], "unexpected": logical_audit["unexpected_keys"]})
    check("registry_cell_contracts_frozen", all(a["cell_ids_sha256"] == b["cell_ids_sha256"] and int(a["cell_count_contract"]) == int(b["cell_count_contract"]) for a, b in zip(tasks, manifest["tasks"])), "all task cell contracts")
    check("audited_c043_collision_recovery", collision_passed, collision_evidence)
    check("all_annual_tasks_qc_completed", logical_audit["qc_valid"], {"logical_statuses": CounterLike(tasks), "qc_statuses": dict(Counter(task.get("qc_status") for task in tasks))})
    check("no_active_or_unresolved_logical_tasks", not logical_audit["unresolved"], logical_audit["unresolved"])
    check("no_duplicate_remote_task_ids", len({task["task_id"] for task in tasks}) == 520, len({task["task_id"] for task in tasks}))
    check("no_duplicate_descriptions", len({task["active_description"] for task in tasks}) == 520, len({task["active_description"] for task in tasks}))
    check("no_duplicate_asset_ids", len({task["asset_id"] for task in tasks}) == 520, len({task["asset_id"] for task in tasks}))
    check("bounded_attempts", all(1 <= int(task["attempts"]) <= 3 for task in tasks), max(int(task["attempts"]) for task in tasks))

    histories = [attempt for task in tasks for attempt in task.get("attempt_history", [])]
    attempt_audit = attempt_integrity(tasks, collision_passed)
    check("no_duplicate_attempt_task_ids", attempt_audit["operation_ids_unique"], attempt_audit["attempt_count"])
    check("no_duplicate_attempt_descriptions", not attempt_audit["unexplained_duplicate_descriptions"], {"contract": "NO_UNEXPLAINED_DUPLICATE_DESCRIPTIONS", "explained": attempt_audit["explained_duplicate_descriptions"], "unexplained": attempt_audit["unexplained_duplicate_descriptions"]})
    check("one_successful_output_per_logical_task", attempt_audit["exactly_one_successful_output_per_logical_task"], {"logical_tasks": len(tasks), "attempts": len(histories)})
    check("attempt_history_well_formed", attempt_audit["all_attempts_terminal"] and attempt_audit["all_attempts_well_formed"] and attempt_audit["attempt_counts_match_tasks"], {key: attempt_audit[key] for key in ("all_attempts_terminal", "all_attempts_well_formed", "attempt_counts_match_tasks")})
    eecu = [attempt.get("batch_eecu_usage_seconds") for attempt in histories]
    canaries = [attempt for attempt in histories if attempt.get("stage") == "CANARY"]
    check("attempt_accounting_complete", len(histories) == usage["attempts_submitted"] == usage["terminal_attempts"], {"history": len(histories), "usage": usage["terminal_attempts"]})
    check("all_attempt_eecu_available", all(value is not None for value in eecu), sum(value is None for value in eecu))
    check("no_active_attempts", usage["active_attempts"] == 0, usage["active_attempts"])
    check("attempt_sum_reconciled", np.isclose(sum(map(float, eecu)), usage["reported_additional_eecu_s"]), {"history": sum(map(float, eecu)), "usage": usage["reported_additional_eecu_s"]})
    check("per_attempt_stop_gate_respected", max(map(float, eecu)) <= 10.0, max(map(float, eecu)))
    check("annual_budget_respected", usage["reported_additional_eecu_s"] <= 1500.0, usage["reported_additional_eecu_s"])
    check("exact_20_sequential_canaries_accounted", len(canaries) == 20 and usage["canary_terminal_attempts"] == 20, len(canaries))
    check("canary_budget_respected", sum(float(item["batch_eecu_usage_seconds"]) for item in canaries) <= 200.0, sum(float(item["batch_eecu_usage_seconds"]) for item in canaries))
    check("runner_policy_max_concurrency_three", policy["maximum_concurrency"] == 3 and policy["canaries_sequential"] is True, {"concurrency": policy["maximum_concurrency"], "canaries_sequential": policy["canaries_sequential"]})

    hash_failures, key_failures = [], []
    for task in tasks:
        path = ROOT / task["download_path"]
        if not path.exists() or sha256(path) != task["sha256"]:
            hash_failures.append(task["task_key"])
            continue
        part = pd.read_parquet(path, columns=["cell_id", "year", "month"])
        expected_keys = {(str(cell), 2025, int(task["month"])) for cell in task["cell_ids"]}
        actual_keys = set(zip(part.cell_id.astype(str), part.year.astype(int), part.month.astype(int)))
        if len(part) != int(task["cell_count_contract"]) or actual_keys != expected_keys:
            key_failures.append(task["task_key"])
    check("all_raw_output_hashes_match", not hash_failures, hash_failures)
    check("all_raw_logical_keys_exact", not key_failures, key_failures)

    reuse = load(OUT / "exact_reuse_audit.json")
    check("exact_reuse_contract_passed", reuse["status"] == "PASS_EXACT_REUSE" and reuse["reuse_rows"] == 20000 and reuse["geometry_hash_match_all"] is True, {"status": reuse["status"], "rows": reuse["reuse_rows"]})
    frame = pd.read_parquet(OUT / "full_city_2025_observed_lst.parquet")
    check("annual_rows_exact_335544", len(frame) == 335544, len(frame))
    check("annual_cells_exact_27962", frame.cell_id.nunique() == 27962, frame.cell_id.nunique())
    check("annual_12_slots_per_cell", frame.groupby("cell_id").size().eq(12).all(), frame.groupby("cell_id").size().value_counts().to_dict())
    check("annual_no_duplicate_keys", not frame.duplicated(["cell_id", "year", "month"]).any(), int(frame.duplicated(["cell_id", "year", "month"]).sum()))
    check("annual_months_exact", set(frame.month.astype(int)) == set(range(1, 13)), sorted(set(frame.month.astype(int))))
    check("annual_qa5_frozen", set(frame.qa_profile.dropna()) == {"qa_5"}, sorted(set(frame.qa_profile.dropna())))
    source_counts = frame.annual_row_source.value_counts().to_dict()
    check("annual_source_counts_exact", source_counts == {"NEW_ANNUAL_EXPORT": 259620, "COMPLETED_FULL_CITY_TWO_PERIOD_REUSE": 55924, "EXACT_2000_CELL_TRANCHE_REUSE": 20000}, source_counts)
    check("accepted_flag_matches_target", frame.accepted_qa5.equals(frame.accepted_observed_lst_c.notna()), {"accepted": int(frame.accepted_qa5.sum()), "target": int(frame.accepted_observed_lst_c.notna().sum())})
    valid = pd.to_numeric(frame.valid_pixel_area_m2, errors="coerce").fillna(0)
    raster = pd.to_numeric(frame.rasterized_support_area_m2, errors="coerce").fillna(0)
    check("valid_area_bounded_by_raster_support", (valid <= raster * 1.000001).all(), int((valid > raster * 1.000001).sum()))
    check("null_targets_preserved", frame.loc[~frame.accepted_qa5, "accepted_observed_lst_c"].isna().all(), int(frame.loc[~frame.accepted_qa5, "accepted_observed_lst_c"].notna().sum()))

    monthly = frame.groupby("month").accepted_qa5.agg(["sum", "size"])
    check("external_february_counts_reproduced", int(monthly.loc[2, "sum"]) == 27058 and int(monthly.loc[2, "size"] - monthly.loc[2, "sum"]) == 904, monthly.loc[2].to_dict())
    check("external_september_counts_reproduced", int(monthly.loc[9, "sum"]) == 4578 and int(monthly.loc[9, "size"] - monthly.loc[9, "sum"]) == 23384, monthly.loc[9].to_dict())
    reasons = frame.groupby(["month", "missingness_reason"]).size().unstack(fill_value=0)
    check("external_missingness_reasons_reproduced", int(reasons.loc[2, "SOURCE_PRESENT_NO_QA5_VALID_PIXEL"]) == 888 and int(reasons.loc[2, "NO_L2SP_SOURCE_FOOTPRINT"]) == 16 and int(reasons.loc[9, "SOURCE_PRESENT_NO_QA5_VALID_PIXEL"]) == 23367 and int(reasons.loc[9, "NO_L2SP_SOURCE_FOOTPRINT"]) == 17, reasons.loc[[2, 9]].to_dict())
    components = pd.read_csv(OUT / "full_city_2025_missingness_components.csv")
    component_summary = components.groupby("month").missing_cell_count.agg(["size", "max"])
    check("external_component_audit_reproduced", int(component_summary.loc[2, "size"]) == 152 and int(component_summary.loc[2, "max"]) == 166 and int(component_summary.loc[9, "size"]) == 76 and int(component_summary.loc[9, "max"]) == 22740, component_summary.loc[[2, 9]].to_dict())
    blocks = pd.read_csv(OUT / "full_city_2025_block_support.csv").set_index("month")
    check("external_block_audit_reproduced", int(blocks.loc[2, "zero_valid_blocks"]) == 7 and int(blocks.loc[9, "zero_valid_blocks"]) == 261 and int(blocks.loc[9, "below_10pct_blocks"]) == 342, blocks.loc[[2, 9]].to_dict())
    region = load(OUT / "unverified_region_assignment_audit.json")
    check("unverified_1393_audited_without_grid_edit", region["unverified_rows"] == 1393 and region["official_grid_modified"] is False, region["unverified_rows"])

    monthly_hotspot = pd.read_parquet(OUT / "full_city_2025_monthly_hotspot.parquet")
    check("missing_hotspot_semantics_negative_test", monthly_hotspot.loc[monthly_hotspot.observed_status != "OBSERVED", "relative_hotspot"].isna().all(), int(monthly_hotspot.loc[monthly_hotspot.observed_status != "OBSERVED", "relative_hotspot"].notna().sum()))
    check("observed_hotspot_defined", monthly_hotspot.loc[monthly_hotspot.observed_status == "OBSERVED", "relative_hotspot"].notna().all(), int(monthly_hotspot.loc[monthly_hotspot.observed_status == "OBSERVED", "relative_hotspot"].isna().sum()))
    persistent = pd.read_parquet(OUT / "full_city_2025_persistent_hotspot.parquet")
    estimable = (persistent.eligible_months >= 8) & (persistent.dry_eligible_months >= 2) & (persistent.wet_eligible_months >= 2)
    check("persistent_support_rule_exact", persistent.status.eq(np.where(estimable, "ESTIMABLE", "NOT_ESTIMABLE")).all(), int((persistent.status != np.where(estimable, "ESTIMABLE", "NOT_ESTIMABLE")).sum()))
    check("insufficient_persistence_is_na", persistent.loc[~estimable, "persistent_relative_hotspot"].isna().all(), int(persistent.loc[~estimable, "persistent_relative_hotspot"].notna().sum()))

    mask_manifest = load(OUT / "spatial_temporal_masking_manifest.json")
    masks = pd.read_parquet(OUT / "spatial_temporal_masking_targets.parquet")
    check("mask_manifest_hash_frozen", sha256(OUT / "spatial_temporal_masking_targets.parquet") == mask_manifest["mask_file_sha256"], sha256(OUT / "spatial_temporal_masking_targets.parquet"))
    forced_scenarios = set(mask_manifest.get("forced_evaluation_scenarios", []))
    forced_rows = masks[masks.scenario.isin(forced_scenarios)]
    check(
        "february_and_september_stress_scenarios_are_evaluation_only",
        len(forced_scenarios) == 5 and len(forced_rows) > 0 and forced_rows.temporal_role.eq("EVALUATION").all(),
        {"scenarios": sorted(forced_scenarios), "rows": len(forced_rows)},
    )
    predictions = pd.read_parquet(OUT / "model_a_research_predictions.parquet")
    support_contract = load(OUT / "masking_support_contract.json")
    check(
        "corrected_support_contract_frozen",
        support_contract.get("status") == "FROZEN_CORRECTED_BEFORE_MODEL_RERUN"
        and support_contract.get("score_target_mask_sha256") == sha256(OUT / "spatial_temporal_masking_targets.parquet"),
        support_contract.get("status"),
    )
    support_validation = pd.read_csv(OUT / "masking_support_validation.csv")
    post_support = support_validation[support_validation.stage.eq("POST_CORRECTION")]
    sparse_support = post_support[post_support.scenario.eq("SPARSE_NEIGHBOR_SUPPORT")]
    near_zero_support = post_support[post_support.scenario.eq("NEAR_ZERO_NEIGHBOR_SUPPORT")]
    check(
        "corrected_sparse_support_band",
        len(sparse_support) == 1
        and float(sparse_support.nearest_distance_min_m.iloc[0]) > 1500
        and float(sparse_support.nearest_distance_max_m.iloc[0]) <= 3000,
        sparse_support.to_dict("records"),
    )
    check(
        "corrected_near_zero_support_band",
        len(near_zero_support) == 1 and float(near_zero_support.nearest_distance_min_m.iloc[0]) > 3000,
        near_zero_support.to_dict("records"),
    )
    leakage = load(OUT / "cross_scenario_leakage_audit.json")
    post_leakage = leakage.get("post_correction", {})
    check(
        "global_supervised_key_sets_disjoint",
        leakage.get("status") == "CORRECTED_AND_RERUN_VERIFIED"
        and post_leakage.get("pairwise_disjoint_contract_pass") is True
        and post_leakage.get("a2_training_overlap_validation_keys") == 0
        and post_leakage.get("a2_training_overlap_evaluation_keys") == 0
        and post_leakage.get("calibration_overlap_evaluation_keys") == 0,
        post_leakage,
    )
    # Negative leakage test 1: independently recompute IDW after removing every
    # frozen scenario target from same-month support.
    idw_failures = []
    support_exclusions = corrected_support_exclusions(frame, masks)
    idw_rows = predictions[(predictions.method == "IDW") & predictions.prediction_c.notna()].head(120)
    for (scenario, month), sample in idw_rows.groupby(["scenario", "month"]):
        hidden = support_exclusions[(str(scenario), int(month))]
        support = frame[(frame.month == month) & frame.accepted_qa5 & ~frame.cell_id.astype(str).isin(hidden)]
        if not len(support):
            continue
        tree = cKDTree(coords(support.cell_id.astype(str)))
        k = min(16, len(support))
        distances, indices = tree.query(coords(sample.cell_id.astype(str)), k=k)
        if k == 1:
            distances, indices = distances[:, None], indices[:, None]
        values = support.accepted_observed_lst_c.to_numpy()[indices]
        weights = 1 / np.square(np.maximum(distances, 1.0))
        recomputed = np.sum(weights * values, axis=1) / np.sum(weights, axis=1)
        if not np.allclose(recomputed, sample.prediction_c.to_numpy(), rtol=0, atol=1e-9):
            idw_failures.append(f"{scenario}|{month}")
    check("hidden_target_neighbor_leakage_negative_test", not idw_failures, idw_failures)

    # Negative leakage test 2: cutoff predictions must equal the last prior
    # observed month after all same-scenario hidden months are removed.
    cutoff_failures = []
    cutoff = predictions[(predictions.method == "PAST_LAST") & predictions.prediction_c.notna()].head(200)
    observed_by_cell = {cell: group.set_index("month").accepted_observed_lst_c.to_dict() for cell, group in frame[frame.accepted_qa5].groupby("cell_id")}
    hidden_by = {(s, c): set(g.month.astype(int)) for (s, c), g in masks.groupby(["scenario", "cell_id"])}
    for row in cutoff.itertuples(index=False):
        available = observed_by_cell.get(row.cell_id, {})
        hidden = hidden_by.get((row.scenario, row.cell_id), set())
        prior = [value for month, value in sorted(available.items()) if month < row.month and month not in hidden]
        expected = prior[-1] if prior else np.nan
        if not np.isclose(expected, row.prediction_c, rtol=0, atol=1e-9, equal_nan=True):
            cutoff_failures.append(f"{row.scenario}|{row.cell_id}|{row.month}")
    check("cutoff_future_leakage_negative_test", not cutoff_failures, cutoff_failures[:20])

    model_summary = load(OUT / "model_a_research_summary.json")
    expected_fit_exclusions = set(
        zip(
            masks.loc[masks.temporal_role.ne("TRAIN"), "cell_id"].astype(str),
            masks.loc[masks.temporal_role.ne("TRAIN"), "month"].astype(int),
        )
    )
    expected_fit_exclusion_sha = hashlib.sha256(
        "\n".join(f"{cell}|{month}" for cell, month in sorted(expected_fit_exclusions)).encode("utf-8")
    ).hexdigest().upper()
    check(
        "forced_evaluation_targets_excluded_from_a1_fit",
        model_summary.get("evaluation_targets_excluded_from_a1_fit") == len(expected_fit_exclusions)
        and model_summary.get("evaluation_target_exclusion_sha256") == expected_fit_exclusion_sha,
        {"expected": len(expected_fit_exclusions), "reported": model_summary.get("evaluation_targets_excluded_from_a1_fit")},
    )
    observed_train = frame[
        frame.accepted_qa5
        & frame.month.le(6)
        & ~pd.Series(list(zip(frame.cell_id.astype(str), frame.month.astype(int))), index=frame.index).isin(expected_fit_exclusions)
    ]
    expected_train_mean = float(observed_train.accepted_observed_lst_c.mean())
    train_mean_predictions = predictions[
        predictions.branch.eq("A1") & predictions.method.eq("TRAIN_MEAN")
    ].prediction_c.dropna()
    check(
        "a1_train_mean_dispatch_consistent",
        len(train_mean_predictions) > 0
        and train_mean_predictions.nunique() == 1
        and np.isclose(float(train_mean_predictions.iloc[0]), expected_train_mean, rtol=0, atol=1e-12),
        {"expected_train_mean": expected_train_mean, "prediction_unique": train_mean_predictions.unique().tolist()[:3]},
    )
    adaptive = predictions[predictions.branch.eq("A4_ADAPTIVE")]
    candidates = pd.read_parquet(OUT / "model_a_adaptive_candidates.parquet")
    candidate_identity = ["scenario", "cell_id", "year", "month"]
    check(
        "a4_masked_evaluation_denominator_exact",
        len(candidates) == len(adaptive) == int(masks.temporal_role.eq("EVALUATION").sum()) == 39044
        and not candidates.duplicated(candidate_identity).any()
        and model_summary.get("adaptive_eligible_masked_rows") == 39044,
        {"candidates": len(candidates), "adaptive": len(adaptive), "summary": model_summary.get("adaptive_eligible_masked_rows")},
    )
    check(
        "a4_abstention_and_candidate_counts_reconciled",
        int(adaptive.prediction_c.notna().sum()) == model_summary.get("adaptive_predicted_rows")
        and int(candidates.prediction_c.notna().sum()) == model_summary.get("ungated_candidate_rows")
        and int(candidates.prediction_c.isna().sum()) == model_summary.get("unsupported_candidate_rows"),
        {"predicted": int(adaptive.prediction_c.notna().sum()), "candidates": int(candidates.prediction_c.notna().sum()), "unsupported": int(candidates.prediction_c.isna().sum())},
    )
    adaptive_valid = adaptive.dropna(subset=["prediction_c"])
    adaptive_mae = float(np.mean(np.abs(adaptive_valid.prediction_c - adaptive_valid.actual_c)))
    adaptive_rmse = float(np.sqrt(np.mean(np.square(adaptive_valid.prediction_c - adaptive_valid.actual_c))))
    check(
        "adaptive_prediction_metrics_recomputed",
        int(model_summary["adaptive_evaluation_metrics"]["n"]) == len(adaptive_valid)
        and np.isclose(model_summary["adaptive_evaluation_metrics"]["mae"], adaptive_mae)
        and np.isclose(model_summary["adaptive_evaluation_metrics"]["rmse"], adaptive_rmse),
        {"n": len(adaptive_valid), "mae": adaptive_mae, "rmse": adaptive_rmse},
    )
    tradeoff = pd.read_csv(OUT / "accuracy_coverage_tradeoff.csv")
    no_gate = tradeoff[tradeoff.uncertainty_threshold_c.astype(str).eq("NO_GATE")]
    check(
        "a4_tradeoff_uses_ungated_frozen_universe",
        len(no_gate) == 1
        and int(no_gate.eligible_masked_evaluation_n.iloc[0]) == len(candidates)
        and int(no_gate.accepted_n.iloc[0]) == int(candidates.prediction_c.notna().sum())
        and no_gate.candidate_universe.iloc[0] == "FROZEN_UNGATED_MASKED_EVALUATION_CANDIDATES",
        no_gate.to_dict("records"),
    )
    degeneracy = load(OUT / "a1_idw_residual_degeneracy.json")
    check(
        "train_mean_idw_residual_degeneracy_disclosed",
        degeneracy.get("selected_a1_method") == "TRAIN_MEAN"
        and degeneracy.get("status") == "DEGENERATE_EQUIVALENCE_CONFIRMED"
        and float(degeneracy.get("maximum_absolute_difference_c")) < 1e-10
        and degeneracy.get("hybrid_outperformance_claim_allowed") is False,
        degeneracy,
    )
    physical = pd.read_csv(OUT / "lst_physical_plausibility_audit.csv", low_memory=False)
    forensic = load(OUT / "lst_remote_forensic_proposal.json")
    check(
        "lst_physical_extremes_audited_without_clipping",
        len(physical) == int(frame.accepted_qa5.sum())
        and int(physical.physical_flag.str.contains("REMOTE_PIXEL_FORENSIC_REQUIRED").sum()) == 5
        and not physical.confirmed_source_defect.astype(bool).any()
        and forensic.get("submitted") is False
        and forensic.get("source_defect_confirmed", False) is False,
        {"rows": len(physical), "suspected": int(physical.physical_flag.str.contains("REMOTE_PIXEL_FORENSIC_REQUIRED").sum()), "proposal_status": forensic.get("status")},
    )
    check(
        "spatial_representativeness_reproduced",
        int(physical.valid_fraction_analysis_geometry.lt(.10).sum()) == 15657
        and int(physical.valid_fraction_analysis_geometry.gt(1.000001).sum()) == 41763
        and physical.valid_fraction_analysis_geometry.max() > 3.26,
        {"below_10pct": int(physical.valid_fraction_analysis_geometry.lt(.10).sum()), "ratios_above_one": int(physical.valid_fraction_analysis_geometry.gt(1.000001).sum()), "maximum_ratio": float(physical.valid_fraction_analysis_geometry.max())},
    )
    feature_quality = pd.read_csv(OUT / "feature_quality_audit.csv")
    check(
        "feature_quality_audit_complete",
        len(feature_quality) == 17
        and set(feature_quality.loc[feature_quality.non_null_fraction.lt(.10), "feature"]) == {"elevation_m_mean", "slope_deg_mean"},
        {"features": len(feature_quality), "below_10pct": feature_quality.loc[feature_quality.non_null_fraction.lt(.10), "feature"].tolist()},
    )
    metric_frame = pd.read_csv(OUT / "model_a_research_metrics.csv")
    corrected_metric_rows = metric_frame[metric_frame.branch.isin(["A2", "A3_RETROSPECTIVE", "A3_CUTOFF", "A4_ADAPTIVE"])]
    check(
        "scenario_aware_metric_aggregation_contract",
        corrected_metric_rows.aggregation_weighting.notna().all()
        and corrected_metric_rows.scenario_macro_mae.notna().any()
        and not candidates.duplicated(["scenario", "cell_id", "month"]).any(),
        sorted(corrected_metric_rows.aggregation_weighting.dropna().unique().tolist()),
    )
    feature_contract = load(OUT / "model_a_feature_contracts.json")
    provenance_path = ROOT / feature_contract["feature_provenance_audit"]
    provenance = pd.read_csv(provenance_path)
    check(
        "model_a_feature_provenance_reconciled",
        sha256(provenance_path) == feature_contract["feature_provenance_audit_sha256"]
        and set(feature_contract["feature_sets"]["A1_COMPACT"]) == set(provenance.feature)
        and provenance.available_in_locked_2025_research_master.all(),
        {"rows": len(provenance), "strict_asof_verified": int(provenance.strict_asof_publication_verified.sum())},
    )
    check("blind_2026_untouched", model_summary["blind_2026_accessed"] is False and not frame.year.eq(2026).any(), model_summary["blind_2026_accessed"])
    check("operational_checkpoint_not_replaced", model_summary["operational_checkpoint_replaced"] is False and all("model_a_research" in str(path) for path in (OUT / "model_a_research").glob("*")), [path.name for path in (OUT / "model_a_research").glob("*")])
    check("legacy_lst_not_qa5_truth", model_summary["legacy_lst_used_as_qa5_truth"] is False, model_summary["legacy_lst_used_as_qa5_truth"])
    uncertainty = load(OUT / "uncertainty_calibration.json")
    check("uncertainty_not_fabricated", uncertainty["fabricated_uncertainty"] is False and uncertainty["calibration_source"] == "validation only", uncertainty["status"])

    historical = load(OUT / "historical_36_month_manifest.json")
    check("historical_2022_2024_not_submitted", historical["status"] == "ROADMAP_ONLY_NOT_AUTHORIZED_NOT_SUBMITTED" and historical["submitted"] is False and len(historical["tasks"]) == 2016, {"status": historical["status"], "tasks": len(historical["tasks"])})
    historical_reuse = load(OUT / "historical_existing_qa5_reuse_audit.json")
    check(
        "historical_candidate_reuse_not_silently_promoted",
        historical_reuse["candidate_logical_rows"] == 8000
        and historical_reuse["candidate_accepted_qa5_targets_for_research"] == 4384
        and historical_reuse["exact_full_city_observation_rows_reused"] == 0,
        historical_reuse["status"],
    )
    model_b = load(OUT / "model_b_availability_readiness.json")
    check("model_b_strict_asof_blocker_preserved", model_b["verified_feature_bearing_pairs"] == 0 and model_b["training_executed"] is False, model_b["verified_feature_bearing_pairs"])
    qc = load(ROOT / "reports" / "dynamic_world_validation" / "validation_summary.json")
    excluded = pd.read_csv(ROOT / "reports" / "dynamic_world_validation" / "excluded_samples.csv")
    check("landcover_qc_389_8_3_preserved", qc["eligible_qc_samples"] == 389 and int(excluded.reason.eq("UNRESOLVED_PRIMARY_LABEL").sum()) == 8 and int(excluded.reason.eq("NO_REFERENCE_SCENE;MISSING_REFERENCE_IMAGE").sum()) == 3, qc["eligible_qc_samples"])
    check("phase19_not_started", not (ROOT / "reports" / "phase19").exists(), str(ROOT / "reports" / "phase19"))

    inventory = load(OUT / "phase18_annual_output_inventory.json")
    inventory_failures = [relpath for relpath, item in inventory["artifacts"].items() if not (ROOT / relpath).exists() or sha256(ROOT / relpath) != item["sha256"]]
    check("artifact_inventory_hashes_match", not inventory_failures, inventory_failures)
    failed = [item for item in results if not item["passed"]]
    payload = {
        "status": "PASS" if not failed else "FAIL",
        "decision": "PHASE18_ANNUAL_2025_COMPLETED_RESEARCH_ONLY" if not failed else "EXECUTION_BLOCKED_VALIDATION_FAILED",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks_passed": len(results) - len(failed),
        "checks_total": len(results),
        "failures": failed,
        "checks": results,
    }
    (OUT / "independent_annual_validation.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("status", "decision", "checks_passed", "checks_total", "failures")}, ensure_ascii=False, indent=2, default=str))
    return 0 if not failed else 1


def CounterLike(tasks) -> dict:
    return pd.Series([task["status"] for task in tasks]).value_counts().to_dict()


if __name__ == "__main__":
    raise SystemExit(main())
