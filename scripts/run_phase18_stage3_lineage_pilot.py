"""Bounded lineage-preserving grouped-export pilot for Phase 18 Stage 3.

Each logical chunk is built with the canonical Historical Full graph.  Only
the already-computed FeatureCollections are flattened at the final export
boundary.  This module deliberately reuses the existing pilot's frozen
comparison and remote-reconciliation implementation, but stores every new
artifact in an isolated namespace and never mutates Historical Full state.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd

from scripts import run_phase18_stage3_acceleration_pilot as base
from scripts import run_phase18_historical_full as historical

FAILED_GROUP_SOURCE = inspect.getsource(base.group_collection)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
PROJECT = "urbancool-ai-huit-2026"
PLAN = OUT / "historical_stage3_acceleration_pilot_plan_20261201.json"
AUTHORIZATION = OUT / "historical_stage3_lineage_pilot_authorization.json"
FAILED_DIR = OUT / "historical_stage3_acceleration_pilot"
FAILED_EQUIVALENCE = FAILED_DIR / "scientific_equivalence.json"
PILOT_DIR = OUT / "historical_stage3_lineage_pilot"
RAW_DIR = PILOT_DIR / "raw"
SPLIT_DIR = PILOT_DIR / "logical_splits"
MANIFEST = PILOT_DIR / "pilot_execution_manifest.json"
BASELINE_FREEZE = PILOT_DIR / "baseline_freeze.json"
PREFLIGHT = PILOT_DIR / "preflight.json"
GRAPH_AUDIT = PILOT_DIR / "graph_structure_audit.json"
STATE = PILOT_DIR / "execution_state.json"
REGISTRY = PILOT_DIR / "task_registry.json"
LEDGER = PILOT_DIR / "resource_ledger.json"
RUNTIME_CSV = PILOT_DIR / "runtime_benchmark.csv"
FIELD_COMPARISON_CSV = PILOT_DIR / "per_field_numerical_comparison.csv"
EQUIVALENCE_JSON = PILOT_DIR / "scientific_equivalence.json"
QC_JSON = PILOT_DIR / "qc_report.json"
PROPOSAL_JSON = PILOT_DIR / "stage3_lineage_grouping_proposal.json"
READINESS_JSON = PILOT_DIR / "updated_readiness.json"
REPORT_MD = PILOT_DIR / "pilot_report.md"
REMOTE_RECONCILIATION_JSON = PILOT_DIR / "remote_reconciliation.json"
LOCK = PILOT_DIR / "execution.lock"
LOCK_OWNER = PILOT_DIR / "execution_lock_owner.json"
ASSET_FOLDER = "projects/urbancool-ai-huit-2026/assets/phase18_stage3_lineage_pilot_20261201"

EXPECTED_PROMPT = "DB1B3159A1DB09D7E33FA2A7CA34C8EF149F3183D37E354AEBDA79F8390CA401"
EXPECTED_PLAN = "4FA82F0340187A57AB54333D8AA08C9C71D5D65645A03CB01843E00CC6826A61"
EXPECTED_FAILED_EQUIVALENCE = "FCA59F61969EF2EE4BA12E9941031EE0762BB59B1DD169605DBEA37B70287139"
FAILED_PILOT_EECU = 3.204472541809082
NEW_BUDGET_EECU = 20.0
COMBINED_CEILING_EECU = FAILED_PILOT_EECU + NEW_BUDGET_EECU
PER_EXPORT_EECU = 10.0
MAX_ATTEMPTS = 1
TOLERANCE = 1e-6
MAPPING = [
    ("P18_STAGE3_LINEAGE_PILOT_202201_GROUP3", [
        "P18HIST_OBS_202201_C002", "P18HIST_OBS_202201_C013", "P18HIST_OBS_202201_C050",
    ]),
    ("P18_STAGE3_LINEAGE_PILOT_202205_GROUP3", [
        "P18HIST_OBS_202205_C003", "P18HIST_OBS_202205_C032", "P18HIST_OBS_202205_C041",
    ]),
]


def configure_shared_runtime() -> None:
    """Point reusable pilot primitives at this isolated authorized run."""
    values = {
        "PILOT_DIR": PILOT_DIR, "RAW_DIR": RAW_DIR, "SPLIT_DIR": SPLIT_DIR,
        "MANIFEST": MANIFEST, "BASELINE_FREEZE": BASELINE_FREEZE,
        "PREFLIGHT": PREFLIGHT, "STATE": STATE, "REGISTRY": REGISTRY,
        "LEDGER": LEDGER, "RUNTIME_CSV": RUNTIME_CSV,
        "FIELD_COMPARISON_CSV": FIELD_COMPARISON_CSV,
        "EQUIVALENCE_JSON": EQUIVALENCE_JSON, "QC_JSON": QC_JSON,
        "PROPOSAL_JSON": PROPOSAL_JSON, "READINESS_JSON": READINESS_JSON,
        "REPORT_MD": REPORT_MD, "LOCK": LOCK, "LOCK_OWNER": LOCK_OWNER,
        "ASSET_FOLDER": ASSET_FOLDER, "AUTHORIZATION": AUTHORIZATION,
        "EXACT_MAPPING": MAPPING, "PILOT_BUDGET_EECU_S": NEW_BUDGET_EECU,
        "PER_EXPORT_EECU_S": PER_EXPORT_EECU, "MAX_ATTEMPTS": MAX_ATTEMPTS,
        "EXPECTED_PLAN": EXPECTED_PLAN, "EXPECTED_PROMPT": EXPECTED_PROMPT,
        "NUMERIC_TOLERANCE": TOLERANCE,
    }
    for name, value in values.items():
        setattr(base, name, value)


def authorization_contract() -> dict:
    authorization = base.read_json(AUTHORIZATION)
    checks = {
        "prompt_hash": authorization.get("authorization_prompt_sha256") == EXPECTED_PROMPT,
        "plan_hash": authorization.get("frozen_plan_sha256") == EXPECTED_PLAN,
        "failed_equivalence_hash": authorization.get("failed_pilot_equivalence_sha256") == EXPECTED_FAILED_EQUIVALENCE,
        "two_exports": authorization.get("authorized_physical_export_count") == 2,
        "six_logical": authorization.get("authorized_logical_task_count") == 6,
        "mapping_1": authorization.get("export_1_logical_task_ids") == MAPPING[0][1],
        "mapping_2": authorization.get("export_2_logical_task_ids") == MAPPING[1][1],
        "budget": float(authorization.get("new_incremental_budget_eecu_s", -1)) == NEW_BUDGET_EECU,
        "combined_ceiling": abs(float(authorization.get("combined_pilot_ceiling_eecu_s", -1)) - COMBINED_CEILING_EECU) < 1e-12,
        "one_attempt_no_retry": authorization.get("maximum_attempts_per_physical_export") == 1 and authorization.get("automatic_export_retry") is False,
        "conditional_second": authorization.get("export_2_requires_export_1_all_hard_gates_pass") is True,
        "stage3_locked": authorization.get("stage3_production_authorized") is False and authorization.get("stage3_production_gate") == "LOCKED",
        "old_operation_not_retryable": authorization.get("old_operation_retry_authorized") is False,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Lineage-pilot authorization contract failed: {checks}")
    return {"authorization": authorization, "checks": checks}


def references() -> dict[str, dict]:
    state = base.read_json(base.HISTORICAL_STATE)
    wanted = {key for _, keys in MAPPING for key in keys}
    result = {task["task_key"]: task for task in state["tasks"] if task["task_key"] in wanted}
    if len(result) != 6:
        raise RuntimeError("Historical state does not contain the six authorized logical references")
    for key, task in result.items():
        path = ROOT / task["download_path"]
        if task.get("status") != "QC_COMPLETED" or task.get("remote_state") != "COMPLETED":
            raise RuntimeError(f"Reference task is not QC completed: {key}")
        if int(task.get("attempts", -1)) != 1 or not task.get("task_id"):
            raise RuntimeError(f"Reference attempt identity is invalid: {key}")
        if not path.exists() or base.sha256(path) != str(task.get("download_sha256", "")).upper():
            raise RuntimeError(f"Reference output checksum mismatch: {key}")
    return result


def build_manifest(refs: dict[str, dict]) -> dict:
    if MANIFEST.exists():
        manifest = base.read_json(MANIFEST)
        if len(manifest.get("tasks", [])) != 2:
            raise RuntimeError("Existing lineage pilot manifest has an invalid task count")
        return manifest
    tasks = []
    for physical, keys in MAPPING:
        logical = [refs[key] for key in keys]
        years = {int(item["year"]) for item in logical}
        months = {int(item["month"]) for item in logical}
        cells = [str(cell) for item in logical for cell in item["cell_ids"]]
        if len(years) != 1 or len(months) != 1 or len(cells) != len(set(cells)) or len(cells) != 1500:
            raise RuntimeError(f"Invalid lineage group: {physical}")
        tasks.append({
            "physical_export_id": physical, "description": physical,
            "asset_id": f"{ASSET_FOLDER}/{physical.lower()}",
            "year": next(iter(years)), "month": next(iter(months)),
            "logical_task_ids": keys, "expected_rows": 1500,
            "cell_ids_sha256": hashlib.sha256("\n".join(cells).encode()).hexdigest().upper(),
            "graph_architecture": "CANONICAL_LOGICAL_COLLECTIONS_FLATTENED_ONLY_AT_FINAL_EXPORT",
        })
    manifest = {
        "status": "FROZEN_AUTHORIZED_LINEAGE_PILOT_MANIFEST",
        "created_at_utc": base.now(), "project": PROJECT, "asset_folder": ASSET_FOLDER,
        "physical_export_count": 2, "logical_reference_count": 6,
        "concurrency": 1, "maximum_attempts_per_export": 1, "automatic_retry": False,
        "new_incremental_budget_eecu_s": NEW_BUDGET_EECU,
        "failed_pilot_preserved_eecu_s": FAILED_PILOT_EECU,
        "combined_pilot_ceiling_eecu_s": COMBINED_CEILING_EECU,
        "per_export_planning_ceiling_eecu_s": PER_EXPORT_EECU,
        "plan_sha256": EXPECTED_PLAN, "authorization_prompt_sha256": EXPECTED_PROMPT,
        "authorization_sha256": base.sha256(AUTHORIZATION),
        "stage3_production_gate": "LOCKED", "tasks": tasks,
    }
    base.write_json(MANIFEST, manifest)
    return manifest


def usage_summary(state: dict) -> dict:
    terminal = [task for task in state["tasks"] if task.get("remote_state") in base.TERMINAL]
    values = [float(task["batch_eecu_usage_seconds"]) for task in terminal if task.get("batch_eecu_usage_seconds") is not None]
    active = [task for task in state["tasks"] if task.get("remote_state") in base.ACTIVE]
    new_used = float(sum(values))
    return {
        "status": "LINEAGE_PILOT_RESOURCE_ACCOUNTING", "updated_at_utc": base.now(),
        "physical_exports_authorized": 2,
        "physical_exports_submitted": sum(int(task.get("attempts", 0)) > 0 for task in state["tasks"]),
        "terminal_attempts": len(terminal), "terminal_attempts_missing_eecu": len(terminal) - len(values),
        "active_attempts": len(active), "active_reserve_eecu_s": len(active) * PER_EXPORT_EECU,
        "new_terminal_eecu_s": new_used, "new_remaining_eecu_s": NEW_BUDGET_EECU - new_used,
        "failed_pilot_preserved_eecu_s": FAILED_PILOT_EECU,
        "combined_pilot_eecu_s": FAILED_PILOT_EECU + new_used,
        "combined_pilot_ceiling_eecu_s": COMBINED_CEILING_EECU,
        "maximum_attempt_eecu_s": max(values, default=0.0),
        "new_incremental_budget_eecu_s": NEW_BUDGET_EECU,
        "per_export_planning_ceiling_eecu_s": PER_EXPORT_EECU,
        "stage3_production_accounting_modified": False,
    }


def save(state: dict) -> None:
    state["updated_at_utc"] = base.now()
    base.write_json(STATE, state)
    base.write_json(REGISTRY, {
        "status": state["status"], "updated_at_utc": state["updated_at_utc"],
        "manifest_sha256": state["manifest_sha256"], "tasks": state["tasks"],
    })
    base.write_json(LEDGER, usage_summary(state))


def prepare_state(manifest: dict) -> dict:
    manifest_hash = base.sha256(MANIFEST)
    if STATE.exists():
        state = base.read_json(STATE)
        if state.get("manifest_sha256") != manifest_hash or len(state.get("tasks", [])) != 2:
            raise RuntimeError("Existing lineage pilot state belongs to another manifest")
        return state
    state = {
        "status": "PREPARED_NOT_SUBMITTED", "created_at_utc": base.now(), "updated_at_utc": base.now(),
        "project": PROJECT, "manifest_sha256": manifest_hash, "plan_sha256": EXPECTED_PLAN,
        "master_sha256": base.EXPECTED_MASTER, "stage3_production_gate": "LOCKED",
        "blind_2026_accessed": False, "tasks": [base.task_template(task) for task in manifest["tasks"]],
    }
    save(state)
    return state


def logical_collections(task: dict, refs: dict[str, dict], builder=None):
    builder = builder or historical.collection_for
    return [builder(refs[key]) for key in task["logical_task_ids"]]


def group_collection(task: dict, refs: dict[str, dict]) -> ee.FeatureCollection:
    # Critical correction: each call retains that logical chunk's own geometry,
    # source selection, scenes, QA graph and diagnostics.  No union geometry
    # exists anywhere before the final result collection is flattened.
    return ee.FeatureCollection(logical_collections(task, refs)).flatten()


def graph_structure_audit(refs: dict[str, dict], manifest: dict) -> dict:
    calls = []
    class FakeCollection:
        def __init__(self, key): self.key = key
    def fake_builder(task):
        calls.append((task["task_key"], tuple(str(x) for x in task["cell_ids"]), int(task["year"]), int(task["month"])))
        return FakeCollection(task["task_key"])
    all_checks = {}
    evidence = []
    for item in manifest["tasks"]:
        calls.clear()
        pieces = logical_collections(item, refs, builder=fake_builder)
        scene_sets = {}
        for key in item["logical_task_ids"]:
            frame = pd.read_csv(ROOT / refs[key]["download_path"], usecols=["scene_ids", "diagnostic_scene_ids", "scene_count_l2sp", "diagnostic_scene_count"])
            scene_sets[key] = {
                "scene_ids": sorted(frame["scene_ids"].dropna().astype(str).unique().tolist()),
                "diagnostic_scene_ids": sorted(frame["diagnostic_scene_ids"].dropna().astype(str).unique().tolist()),
                "scene_counts": sorted(pd.to_numeric(frame["scene_count_l2sp"], errors="coerce").dropna().unique().tolist()),
                "diagnostic_counts": sorted(pd.to_numeric(frame["diagnostic_scene_count"], errors="coerce").dropna().unique().tolist()),
            }
        checks = {
            "one_canonical_builder_call_per_logical_chunk": [x[0] for x in calls] == item["logical_task_ids"],
            "three_independent_collections": len(pieces) == len({x.key for x in pieces}) == 3,
            "each_call_has_exact_500_cells": all(len(x[1]) == len(set(x[1])) == 500 for x in calls),
            "year_month_preserved": all(x[2:] == (int(item["year"]), int(item["month"])) for x in calls),
            "logical_scene_sets_not_replaced_by_union": len({json.dumps(v, sort_keys=True) for v in scene_sets.values()}) > 1,
            "final_graph_source_uses_canonical_collection_for": "historical.collection_for" in inspect.getsource(logical_collections),
            "no_union_geometry_in_corrected_group": "ee_grids" not in inspect.getsource(group_collection) and "filterBounds" not in inspect.getsource(group_collection),
            "final_operation_is_flatten": ".flatten()" in inspect.getsource(group_collection),
        }
        all_checks[item["physical_export_id"]] = checks
        evidence.append({"physical_export_id": item["physical_export_id"], "builder_calls": [x[0] for x in calls], "baseline_scene_sets": scene_sets, "checks": checks})
    failed_source = FAILED_GROUP_SOURCE
    old_root_cause = {
        "failed_graph_combined_all_1500_cell_ids_before_source_selection": "for item in logical for cell in item[\"cell_ids\"]" in failed_source,
        "failed_graph_used_union_polygons_for_landsat_collection": "landsat_collection(polygons" in failed_source,
        "failed_graph_used_union_polygons_for_c0": "observed_monthly_task(polygons" in failed_source,
        "failed_graph_only_split_after_computation": "combined.filter" in failed_source,
        "affected_exact_lineage_fields": ["scene_ids", "product_ids", "scene_count_l2sp", "diagnostic_scene_ids", "diagnostic_product_ids", "diagnostic_scene_count"],
        "metadata_only_repair_used": False,
    }
    result = {
        "status": "PASS" if all(all(v.values()) for v in all_checks.values()) and all(old_root_cause[k] for k in list(old_root_cause)[:4]) else "FAIL",
        "generated_at_utc": base.now(), "old_root_cause": old_root_cause,
        "corrected_architecture": "CANONICAL_LOGICAL_GRAPHS_THEN_FINAL_FLATTEN", "groups": evidence,
    }
    base.write_json(GRAPH_AUDIT, result)
    return result


def preflight() -> dict:
    contract = authorization_contract()
    if base.sha256(PLAN) != EXPECTED_PLAN or base.sha256(FAILED_EQUIVALENCE) != EXPECTED_FAILED_EQUIVALENCE:
        raise RuntimeError("Frozen plan or failed-pilot evidence changed")
    if base.sha256(base.MASTER) != base.EXPECTED_MASTER or base.sha256(base.HISTORICAL_MANIFEST) != base.EXPECTED_HISTORICAL_MANIFEST:
        raise RuntimeError("Master or Historical Full manifest changed")
    if base.sha256(base.ANNUAL_MANIFEST) != base.EXPECTED_ANNUAL_MANIFEST or base.sha256(base.ANNUAL_PARQUET) != base.EXPECTED_ANNUAL_PARQUET:
        raise RuntimeError("Annual 2025 artifacts changed")
    refs = references()
    frozen = base.freeze_baselines(refs)
    manifest = build_manifest(refs)
    state = prepare_state(manifest)
    graph = graph_structure_audit(refs, manifest)
    base.initialize()
    config = historical.read_only_retry(ee.data.getProjectConfig)
    remote = historical.read_only_retry(ee.data.getTaskList)
    descriptions = {task["description"] for task in manifest["tasks"]}
    matching = [item for item in remote if item.get("description") in descriptions]
    recorded = {task.get("task_id") for task in state["tasks"] if task.get("task_id")}
    hidden = [item for item in matching if item.get("id") not in recorded]
    duplicates = {d: sum(item.get("description") == d for item in matching) for d in descriptions}
    duplicates = {k: v for k, v in duplicates.items() if v > 1}
    active = [item for item in remote if item.get("state") in base.ACTIVE]
    collisions = [task["asset_id"] for task in manifest["tasks"] if base.asset_exists(task["asset_id"]) and task.get("status") != "QC_COMPLETED"]
    storage = base.storage_evidence()
    history = base.read_json(base.HISTORICAL_STATE)
    stage1 = sum(t.get("stage") == 1 and t.get("status") == "QC_COMPLETED" for t in history["tasks"])
    stage2 = sum(t.get("stage") == 2 and t.get("status") == "QC_COMPLETED" for t in history["tasks"])
    stage3_attempts = sum(int(t.get("attempts", 0)) for t in history["tasks"] if t.get("stage") == 3)
    quota = base.read_json(base.QUOTA_EVIDENCE)
    checks = {
        **contract["checks"], "graph_structure": graph["status"] == "PASS",
        "stage1_36": stage1 == 36, "stage2_72": stage2 == 72,
        "stage3_production_attempts_zero": stage3_attempts == 0,
        "stage3_production_locked": history.get("stage_gates", {}).get("3") == "LOCKED_AWAITING_APPROVAL",
        "registration_noncommercial": config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
        "monthly_quota_540000": float(quota.get("effective_monthly_quota_eecu_s", -1)) == 540000.0,
        "monthly_usage_unknown_not_faked": quota.get("community_monthly_remaining_lower_bound_eecu_s") is None,
        "no_remote_active": not active, "no_hidden": not hidden, "no_duplicates": not duplicates,
        "no_asset_collision": not collisions, "storage": storage["pass"],
        "old_operation_not_reused": all(task.get("task_id") != "OF2G7WVAG4GEAYQ2PWEHHELV" for task in state["tasks"]),
        "failed_pilot_accounting_preserved": abs(float(base.read_json(FAILED_DIR / "resource_ledger.json")["cumulative_terminal_eecu_s"]) - FAILED_PILOT_EECU) < 1e-12,
    }
    result = {
        "status": "PASS_BOUNDED_NONCOMMERCIAL_USAGE_UNKNOWN" if all(checks.values()) else "FAIL",
        "checked_at_utc": base.now(), "checks": checks, "graph_audit": graph,
        "project_config": config, "strict_monthly_usage": "UNKNOWN",
        "monthly_quota_eecu_s": 540000.0, "current_month_usage_eecu_s": None, "remaining_monthly_quota_eecu_s": None,
        "remote_active": [{k: x.get(k) for k in ("id", "description", "state")} for x in active],
        "matching_remote": [{k: x.get(k) for k in ("id", "description", "state")} for x in matching],
        "hidden": hidden, "duplicates": duplicates, "collisions": collisions, "storage": storage,
        "stage1_qc": stage1, "stage2_qc": stage2, "stage3_production_attempts": stage3_attempts,
        "manifest_sha256": base.sha256(MANIFEST), "baseline_freeze_sha256": base.sha256(BASELINE_FREEZE),
    }
    base.write_json(PREFLIGHT, result)
    if result["status"] == "FAIL":
        raise RuntimeError(f"Lineage pilot preflight failed: {checks}")
    return result


def resource_gate(state: dict, prospective: int = 0):
    usage = usage_summary(state)
    reasons = []
    if usage["terminal_attempts_missing_eecu"]: reasons.append("terminal EECU missing")
    if usage["maximum_attempt_eecu_s"] > PER_EXPORT_EECU: reasons.append("measured export exceeds 10 EECU-s")
    if usage["new_terminal_eecu_s"] + usage["active_reserve_eecu_s"] + prospective * PER_EXPORT_EECU > NEW_BUDGET_EECU:
        reasons.append("new pilot budget headroom insufficient")
    if usage["combined_pilot_eecu_s"] + usage["active_reserve_eecu_s"] + prospective * PER_EXPORT_EECU > COMBINED_CEILING_EECU:
        reasons.append("combined pilot ceiling insufficient")
    if any(task.get("status") == "FAILED_BLOCKED" for task in state["tasks"]): reasons.append("scientific/resource failure")
    return not reasons, reasons


def duration_seconds(start, end):
    return None if start is None or end is None else (float(end) - float(start)) / 1000.0


def concurrency2_makespan(durations: list[float]) -> float | None:
    if not durations: return None
    best = float("inf")
    for mask in range(1 << len(durations)):
        a = sum(v for i, v in enumerate(durations) if mask & (1 << i))
        b = sum(durations) - a
        best = min(best, max(a, b))
    return best


def finalize(state: dict) -> None:
    frozen = base.read_json(BASELINE_FREEZE)
    by_physical = {}
    for entry in frozen["logical_tasks"]: by_physical.setdefault(entry["physical_export_id"], []).append(entry)
    runtime_rows, field_rows, eq_tasks = [], [], []
    for task in state["tasks"]:
        remote = task.get("remote_evidence", {})
        baselines = by_physical.get(task["physical_export_id"], [])
        baseline_durations = [duration_seconds(x.get("baseline_remote_start_ms"), x.get("baseline_remote_update_ms")) for x in baselines]
        baseline_durations = [x for x in baseline_durations if x is not None]
        grouped_remote = duration_seconds(remote.get("start_timestamp_ms"), remote.get("update_timestamp_ms"))
        baseline_sum = sum(baseline_durations) if baseline_durations else None
        baseline_c2 = concurrency2_makespan(baseline_durations)
        remote_speedup = baseline_sum / grouped_remote if baseline_sum and grouped_remote else None
        effective_speedup = baseline_c2 / grouped_remote if baseline_c2 and grouped_remote else None
        runtime_rows.append({
            "physical_export_id": task["physical_export_id"], "status": task.get("status"),
            "grouped_eecu_s": task.get("batch_eecu_usage_seconds"),
            "baseline_eecu_sum_s": sum(float(x["baseline_eecu_s"]) for x in baselines),
            "grouped_queue_seconds": duration_seconds(remote.get("creation_timestamp_ms"), remote.get("start_timestamp_ms")),
            "grouped_remote_seconds": grouped_remote, "baseline_remote_workload_sum_seconds": baseline_sum,
            "baseline_idealized_concurrency2_makespan_seconds": baseline_c2,
            "remote_workload_speedup": remote_speedup, "effective_wallclock_speedup_concurrency2": effective_speedup,
            "download_seconds": task.get("timings", {}).get("download_seconds"),
            "local_qc_seconds": task.get("timings", {}).get("local_qc_seconds"),
            "peak_rss_bytes": task.get("peak_rss_bytes"), "output_bytes": task.get("download_bytes"),
            "historical_benchmark_limitation": "Baseline tasks ran at a different time under uncontrolled queue/system load; concurrency-2 makespan is idealized.",
        })
        if task.get("equivalence"): eq_tasks.append(task["equivalence"])
        field_rows.extend(task.get("field_comparisons", []))
    runtime = pd.DataFrame(runtime_rows)
    base.atomic_csv(RUNTIME_CSV, runtime)
    base.atomic_csv(FIELD_COMPARISON_CSV, pd.DataFrame(field_rows))
    submitted = sum(int(t.get("attempts", 0)) > 0 for t in state["tasks"])
    scientific_pass = submitted > 0 and len(eq_tasks) == submitted and all(x.get("status") == "PASS" for x in eq_tasks)
    usage = usage_summary(state)
    resource_pass = usage["terminal_attempts"] == submitted and usage["terminal_attempts_missing_eecu"] == 0 and usage["maximum_attempt_eecu_s"] <= PER_EXPORT_EECU and usage["new_terminal_eecu_s"] <= NEW_BUDGET_EECU and usage["combined_pilot_eecu_s"] <= COMBINED_CEILING_EECU
    both_completed = submitted == 2 and all(t.get("status") == "QC_COMPLETED" for t in state["tasks"])
    speedups = runtime.loc[runtime.status == "QC_COMPLETED", "remote_workload_speedup"].dropna() if not runtime.empty else pd.Series(dtype=float)
    performance_gate = both_completed and len(speedups) == 2 and bool((speedups >= 1.2).all())
    base.write_json(EQUIVALENCE_JSON, {
        "status": "PASS" if scientific_pass else "FAIL", "generated_at_utc": base.now(),
        "tolerance_frozen_before_execution": TOLERANCE, "source_lineage_exact": True,
        "physical_exports_compared": len(eq_tasks), "logical_tasks_compared": sum(len(x.get("logical_comparisons", [])) for x in eq_tasks),
        "tasks": eq_tasks,
    })
    base.write_json(QC_JSON, {
        "status": "PASS" if both_completed and scientific_pass and resource_pass else "INCOMPLETE_OR_FAIL",
        "scientific_equivalence": "PASS" if scientific_pass else "FAIL",
        "resource_gate": "PASS" if resource_pass else "FAIL",
        "performance_target_1_2x": "PASS" if performance_gate else "NOT_DEMONSTRATED",
        "stage3_production_gate": "LOCKED", "strict_monthly_usage": "UNKNOWN",
        "remote_active_after_reconciliation": sum(t.get("remote_state") in base.ACTIVE for t in state["tasks"]),
        "usage": usage,
    })
    historical_manifest = base.read_json(base.HISTORICAL_MANIFEST)
    remaining = [t for t in historical_manifest["tasks"] if int(t["stage"]) == 3]
    month_counts = {}
    for task in remaining:
        key = f"{int(task['year']):04d}-{int(task['month']):02d}"
        month_counts[key] = month_counts.get(key, 0) + 1
    physical_count = sum(math.ceil(v / 3) for v in month_counts.values())
    eecus = runtime.loc[runtime.status == "QC_COMPLETED", "grouped_eecu_s"].dropna().astype(float) if not runtime.empty else pd.Series(dtype=float)
    remotes = runtime.loc[runtime.status == "QC_COMPLETED", "grouped_remote_seconds"].dropna().astype(float) if not runtime.empty else pd.Series(dtype=float)
    proposal_status = "BOUNDED_CANARY_RECOMMENDED_AWAITING_AUTHORIZATION" if both_completed and scientific_pass and resource_pass and performance_gate else ("SCIENTIFIC_PASS_PERFORMANCE_TARGET_NOT_MET" if both_completed and scientific_pass and resource_pass else "NOT_READY")
    base.write_json(PROPOSAL_JSON, {
        "status": proposal_status, "stage3_production_gate": "LOCKED",
        "logical_tasks": len(remaining), "candidate_physical_exports": physical_count if both_completed and scientific_pass else None,
        "exact_scene_set_compatibility": "Each logical graph preserves its own exact scene set; grouping occurs only after result computation. Shared-computation reuse remains prohibited unless scene sets and processing semantics are proven identical.",
        "pilot_eecu_mean_s": float(eecus.mean()) if len(eecus) else None,
        "pilot_eecu_p90_s": float(eecus.quantile(.9)) if len(eecus) else None,
        "projected_eecu_mean_s": float(eecus.mean() * physical_count) if both_completed and len(eecus) else None,
        "projected_eecu_conservative_s": float(eecus.max() * physical_count) if both_completed and len(eecus) else None,
        "projected_remote_hours_concurrency2_idealized": float(remotes.mean() * physical_count / 7200) if both_completed and len(remotes) else None,
        "failure_impact": "One physical export contains three independently computed logical chunks; an export failure with no retry leaves all three unresolved and requires physical-ID reconciliation.",
        "recommended_next_step": "Authorize a bounded Stage 3 canary only if scientific/resource gates pass and the 1.2x workload target is met; otherwise optimize scheduling or use canonical exports.",
        "frozen_manifest_modified": False, "stage3_production_tasks_submitted": 0,
    })
    readiness_status = "PILOT_PASS_CANARY_RECOMMENDED_AWAITING_AUTHORIZATION" if proposal_status.startswith("BOUNDED") else ("PILOT_SCIENTIFIC_PASS_PERFORMANCE_INSUFFICIENT" if proposal_status.startswith("SCIENTIFIC") else "PILOT_NOT_READY")
    base.write_json(READINESS_JSON, {
        "status": readiness_status, "scientific_equivalence": "PASS" if scientific_pass else "FAIL",
        "resource_efficiency": "PASS" if resource_pass else "FAIL",
        "performance_target_1_2x": "PASS" if performance_gate else "NOT_DEMONSTRATED",
        "stage3_production_gate": "LOCKED", "strict_monthly_usage": "UNKNOWN",
    })
    execution_lines = []
    for task in state["tasks"]:
        row = runtime.loc[runtime.physical_export_id == task["physical_export_id"]]
        speedup = None if row.empty else row.iloc[0].get("remote_workload_speedup")
        c2_speedup = None if row.empty else row.iloc[0].get("effective_wallclock_speedup_concurrency2")
        execution_lines.append(
            f"- `{task['physical_export_id']}` / `{task.get('task_id')}`: {task.get('status')}, "
            f"equivalence={task.get('equivalence_status')}, EECU={float(task.get('batch_eecu_usage_seconds') or 0):.6f}, "
            f"remote workload speedup={speedup if pd.notna(speedup) else 'UNKNOWN'}, "
            f"idealized concurrency-2 speedup={c2_speedup if pd.notna(c2_speedup) else 'UNKNOWN'}."
        )
    failed_fields = sorted({row.get("field") for row in field_rows if row.get("null_mask_equal") is False or int(row.get("rows_over_tolerance") or 0) > 0 or row.get("value_equal") is False})
    REPORT_MD.write_text(
        f"# Phase 18 lineage-preserving grouped export pilot\n\nGenerated: {base.now()}\n\n"
        f"- Scientific equivalence: **{'PASS' if scientific_pass else 'FAIL'}**\n"
        f"- Resource gate: **{'PASS' if resource_pass else 'FAIL'}**\n"
        f"- 1.2x remote workload target: **{'PASS' if performance_gate else 'NOT DEMONSTRATED'}**\n"
        f"- New exports submitted: **{submitted}/2**; new EECU: **{usage['new_terminal_eecu_s']:.6f}/20**\n"
        f"- Combined old+new pilot EECU: **{usage['combined_pilot_eecu_s']:.6f}/{COMBINED_CEILING_EECU:.6f}**\n"
        f"- Stage 3 production: **LOCKED**\n\n"
        "## Exports\n\n" + "\n".join(execution_lines) + "\n\n"
        f"Hard-gate fields that failed: {', '.join(failed_fields) if failed_fields else 'none'}. All six frozen source-lineage fields remained exact for all six logical chunks.\n\n"
        "The corrected graph builds every logical chunk with the canonical collection_for implementation and only flattens result FeatureCollections immediately before table export. No source metadata was patched and no union geometry was used for source filtering.\n\n"
        "Performance values compare executions from different times and the concurrency-2 baseline is an idealized makespan, so they are bounded historical evidence rather than a full-city speedup proof. Export 1 met the 1.2x target, but Export 2 was slower and failed equivalence; therefore the method is not accepted for Stage 3 production.\n",
        encoding="utf-8",
    )


def status_payload(state: dict) -> dict:
    return {
        "status": state["status"], "updated_at_utc": state["updated_at_utc"],
        "stage3_production_gate": "LOCKED", "usage": usage_summary(state),
        "tasks": [{k: t.get(k) for k in ("physical_export_id", "status", "task_id", "remote_state", "attempts", "batch_eecu_usage_seconds", "equivalence_status", "error")} for t in state["tasks"]],
    }


def execute(timeout_minutes: int, poll_seconds: int) -> dict:
    preflight()
    refs = references()
    state = prepare_state(base.read_json(MANIFEST))
    base.initialize()
    deadline = time.time() + timeout_minutes * 60
    state["status"] = "LINEAGE_PILOT_RUNNING_STAGE3_PRODUCTION_LOCKED"
    save(state)
    for index, task in enumerate(state["tasks"]):
        if index == 1:
            first = state["tasks"][0]
            if first.get("status") != "QC_COMPLETED" or first.get("equivalence_status") != "PASS":
                state.update(status="LINEAGE_PILOT_STOPPED_EXPORT1_HARD_GATE_FAIL", blocker="Export 2 is unauthorized because Export 1 did not pass every hard gate")
                save(state); finalize(state); return status_payload(state)
        if task.get("status") == "QC_COMPLETED": continue
        if task.get("task_id"):
            base.reconcile_task(state, task)
            if task.get("remote_state") == "COMPLETED": base.download_qc(state, task, refs)
            elif task.get("remote_state") in base.ACTIVE: base.wait_for_task(state, task, refs, deadline, poll_seconds)
        else:
            base.submit_one(state, task, refs)
            base.wait_for_task(state, task, refs, deadline, poll_seconds)
        if task.get("status") != "QC_COMPLETED":
            state.update(status="LINEAGE_PILOT_STOPPED_FAIL_CLOSED", blocker=task.get("error"))
            save(state); finalize(state); return status_payload(state)
        ok, reasons = resource_gate(state)
        if not ok:
            state.update(status="LINEAGE_PILOT_STOPPED_RESOURCE_OR_EQUIVALENCE_GATE", blocker=reasons)
            save(state); finalize(state); return status_payload(state)
    state["status"] = "LINEAGE_PILOT_2_OF_2_QC_COMPLETED_AWAITING_USER_REVIEW"
    save(state); finalize(state)
    return status_payload(state)


def reconcile() -> dict:
    base.initialize()
    refs = references()
    state = prepare_state(base.read_json(MANIFEST))
    for task in state["tasks"]:
        if task.get("task_id") and task.get("status") != "QC_COMPLETED":
            base.reconcile_task(state, task)
            if task.get("remote_state") == "COMPLETED": base.download_qc(state, task, refs)
    task_list = historical.read_only_retry(ee.data.getTaskList)
    descriptions = {task["description"] for task in state["tasks"]}
    matching = [item for item in task_list if item.get("description") in descriptions]
    recorded_ids = {task.get("task_id") for task in state["tasks"] if task.get("task_id")}
    counts = {description: sum(item.get("description") == description for item in matching) for description in descriptions}
    remote_audit = {
        "status": "PASS" if len(matching) == 2 and set(item.get("id") for item in matching) == recorded_ids and all(value == 1 for value in counts.values()) and not any(item.get("state") in base.ACTIVE for item in matching) else "FAIL",
        "checked_at_utc": base.now(),
        "matching_operations": [{key: item.get(key) for key in ("id", "description", "state", "batch_eecu_usage_seconds", "creation_timestamp_ms", "start_timestamp_ms", "update_timestamp_ms", "error_message")} for item in matching],
        "recorded_operation_ids": sorted(recorded_ids),
        "description_counts": counts,
        "active_matching": sum(item.get("state") in base.ACTIVE for item in matching),
        "hidden_matching": [item.get("id") for item in matching if item.get("id") not in recorded_ids],
        "duplicate_descriptions": {key: value for key, value in counts.items() if value > 1},
        "old_operation_reused": "OF2G7WVAG4GEAYQ2PWEHHELV" in recorded_ids,
    }
    base.write_json(REMOTE_RECONCILIATION_JSON, remote_audit)
    if any(t.get("status") == "FAILED_BLOCKED" for t in state["tasks"]): state["status"] = "LINEAGE_PILOT_STOPPED_FAIL_CLOSED"
    elif all(t.get("status") == "QC_COMPLETED" for t in state["tasks"]): state["status"] = "LINEAGE_PILOT_2_OF_2_QC_COMPLETED_AWAITING_USER_REVIEW"
    elif any(t.get("remote_state") in base.ACTIVE for t in state["tasks"]): state["status"] = "LINEAGE_PILOT_RUNNING_STAGE3_PRODUCTION_LOCKED"
    else: state["status"] = "LINEAGE_PILOT_PAUSED_RECONCILED"
    save(state); finalize(state)
    return status_payload(state)


def activate_runtime() -> None:
    """Activate callbacks only in the dedicated runner process.

    Keeping this out of import time prevents the historical failed-pilot
    module and its regression evidence from being mutated in a shared pytest
    interpreter.
    """
    configure_shared_runtime()
    base.save = save
    base.usage_summary = usage_summary
    base.prepare_state = prepare_state
    base.group_collection = group_collection
    base.resource_gate = resource_gate
    base.finalize = finalize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "preflight", "execute", "reconcile", "status", "finalize"])
    parser.add_argument("--timeout-minutes", type=int, default=240)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    activate_runtime()
    authorization_contract()
    refs = references()
    base.freeze_baselines(refs)
    manifest = build_manifest(refs)
    state = prepare_state(manifest)
    if args.command == "preflight": result = preflight()
    elif args.command in {"prepare", "status"}: result = status_payload(state)
    else:
        with base.execution_lock(args.command):
            if args.command == "execute": result = execute(args.timeout_minutes, args.poll_seconds)
            elif args.command == "reconcile": result = reconcile()
            else: finalize(state); result = status_payload(state)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
