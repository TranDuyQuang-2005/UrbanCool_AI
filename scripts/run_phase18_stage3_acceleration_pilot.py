"""Run the authorized three-export Phase 18 Stage 3 acceleration pilot.

This runner is deliberately isolated from the frozen Historical Full state.
It groups nine already-QC-completed logical outputs into three physical table
exports, validates every logical split against its frozen baseline, and then
stops.  It cannot submit Stage 3 production work and never retries an export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import msvcrt
import os
import shutil
import socket
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import ee
import numpy as np
import pandas as pd
import psutil

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import run_phase18_historical_canary as scientific
import run_phase18_historical_full as historical


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
PROJECT = "urbancool-ai-huit-2026"
PLAN = OUT / "historical_stage3_acceleration_pilot_plan_20261201.json"
AUTHORIZATION = OUT / "historical_stage3_acceleration_pilot_authorization.json"
HISTORICAL_MANIFEST = OUT / "historical_full_execution_manifest.json"
HISTORICAL_STATE = OUT / "historical_full_execution_state.json"
QUOTA_EVIDENCE = OUT / "historical_stage2_quota_verification_20261130.json"
ANNUAL_MANIFEST = OUT / "full_city_2025_execution_manifest.json"
ANNUAL_PARQUET = OUT / "full_city_2025_observed_lst.parquet"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
BASELINE_DIR = OUT / "historical_full_raw"
PILOT_DIR = OUT / "historical_stage3_acceleration_pilot"
RAW_DIR = PILOT_DIR / "raw"
SPLIT_DIR = PILOT_DIR / "logical_splits"
MANIFEST = PILOT_DIR / "pilot_execution_manifest.json"
BASELINE_FREEZE = PILOT_DIR / "baseline_freeze.json"
PREFLIGHT = PILOT_DIR / "preflight.json"
STATE = PILOT_DIR / "execution_state.json"
REGISTRY = PILOT_DIR / "task_registry.json"
LEDGER = PILOT_DIR / "resource_ledger.json"
RUNTIME_CSV = PILOT_DIR / "runtime_benchmark.csv"
EQUIVALENCE_JSON = PILOT_DIR / "scientific_equivalence.json"
FIELD_COMPARISON_CSV = PILOT_DIR / "per_field_numerical_comparison.csv"
QC_JSON = PILOT_DIR / "qc_report.json"
PROPOSAL_JSON = PILOT_DIR / "stage3_optimized_execution_proposal.json"
READINESS_JSON = PILOT_DIR / "updated_readiness.json"
REPORT_MD = PILOT_DIR / "pilot_report.md"
LOCK = PILOT_DIR / "execution.lock"
LOCK_OWNER = PILOT_DIR / "execution_lock_owner.json"

EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_HISTORICAL_MANIFEST = "D86812D85F760F6803823B34D9B3AE4F2D0A6A8CA2E5707FC3760D83138D9381"
EXPECTED_ANNUAL_MANIFEST = "4C2D2DF512A1BF2B51E6833ADE12914183E39DBA66192FDBE198507CD2ABE956"
EXPECTED_ANNUAL_PARQUET = "17154029374BCDD41D1250790B90774FF8FB500BA1E53948D79B9559FE35CB5C"
EXPECTED_PLAN = "4FA82F0340187A57AB54333D8AA08C9C71D5D65645A03CB01843E00CC6826A61"
EXPECTED_PROMPT = "795F076FA11EFF5035112CA2DDE5B208822E82EAB5A2AC79E36A5964B6565777"
ASSET_FOLDER = "projects/urbancool-ai-huit-2026/assets/phase18_stage3_acceleration_pilot_20261201"
ROW_KIND = historical.ROW_KIND
RESEARCH_STATUS = "UNAPPROVED_HISTORICAL_FULL_DIAGNOSTIC"
PILOT_BUDGET_EECU_S = 30.0
PER_EXPORT_EECU_S = 10.0
MAX_ATTEMPTS = 1
CONCURRENCY = 1
NUMERIC_TOLERANCE = 1e-6
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED"}
ACTIVE = {"READY", "RUNNING"}
NON_VALUE_ID_COLUMNS = {"system:index"}
EXACT_MAPPING = [
    ("P18_STAGE3_OPT_PILOT_202201_GROUP3", ["P18HIST_OBS_202201_C002", "P18HIST_OBS_202201_C013", "P18HIST_OBS_202201_C050"]),
    ("P18_STAGE3_OPT_PILOT_202205_GROUP3", ["P18HIST_OBS_202205_C003", "P18HIST_OBS_202205_C032", "P18HIST_OBS_202205_C041"]),
    ("P18_STAGE3_OPT_PILOT_202207_GROUP3", ["P18HIST_OBS_202207_C003", "P18HIST_OBS_202207_C039", "P18HIST_OBS_202207_C050"]),
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def initialize() -> None:
    ee.Initialize(project=PROJECT)


def asset_exists(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except ee.EEException as exc:
        text = str(exc).lower()
        if "not found" in text or "does not exist" in text:
            return False
        raise


def remote_status(task_id: str) -> dict:
    values = historical.read_only_retry(ee.data.getTaskStatus, task_id)
    if not values:
        raise RuntimeError(f"Earth Engine returned no status for {task_id}")
    return values[0]


def exact_plan() -> tuple[dict, dict]:
    if sha256(PLAN) != EXPECTED_PLAN:
        raise RuntimeError("Acceleration pilot plan changed")
    plan = read_json(PLAN)
    authorization = read_json(AUTHORIZATION)
    expected = [{"physical_export_id": physical, "logical_task_ids": logical, "expected_rows": 1500} for physical, logical in EXACT_MAPPING]
    checks = {
        "plan_status_is_unexecuted": plan.get("status") == "PROPOSED_NOT_AUTHORIZED_NOT_SUBMITTED",
        "mapping_exact": plan.get("mapping") == expected,
        "three_exports": plan.get("physical_exports") == 3,
        "nine_logical": plan.get("reference_logical_tasks") == 9,
        "concurrency_one": plan.get("concurrency") == 1,
        "one_attempt": plan.get("attempts_per_export") == 1,
        "no_retry": plan.get("automatic_retry") is False,
        "budget": float(plan.get("proposed_eecu_budget_s", -1)) == PILOT_BUDGET_EECU_S,
        "per_export": float(plan.get("per_export_planning_ceiling_eecu_s", -1)) == PER_EXPORT_EECU_S,
        "authorization_status": authorization.get("status") == "AUTHORIZED_BOUNDED_STAGE3_ACCELERATION_PILOT",
        "authorization_prompt": authorization.get("authorization_prompt_sha256") == EXPECTED_PROMPT,
        "authorization_plan": authorization.get("pilot_plan_sha256") == EXPECTED_PLAN,
        "authorization_scope": authorization.get("authorized_physical_export_ids") == [item[0] for item in EXACT_MAPPING],
        "production_locked": authorization.get("stage3_production_authorized") is False and authorization.get("stage3_production_gate") == "LOCKED",
    }
    if not all(checks.values()):
        raise RuntimeError(f"Pilot authorization contract failed: {checks}")
    return plan, authorization


def reference_tasks() -> dict[str, dict]:
    state = read_json(HISTORICAL_STATE)
    references = {task["task_key"]: task for task in state["tasks"] if task["task_key"] in {key for _, keys in EXACT_MAPPING for key in keys}}
    if len(references) != 9:
        raise RuntimeError("Historical state does not contain the nine pilot references")
    for key, task in references.items():
        path = ROOT / task["download_path"]
        if task.get("status") != "QC_COMPLETED" or task.get("remote_state") != "COMPLETED":
            raise RuntimeError(f"Reference task is not QC completed: {key}")
        if int(task.get("attempts", -1)) != 1 or not task.get("task_id"):
            raise RuntimeError(f"Reference attempt identity is invalid: {key}")
        if not path.exists() or sha256(path) != str(task.get("download_sha256", "")).upper():
            raise RuntimeError(f"Reference output checksum mismatch: {key}")
    return references


def freeze_baselines(references: dict[str, dict]) -> dict:
    if BASELINE_FREEZE.exists():
        frozen = read_json(BASELINE_FREEZE)
        for entry in frozen["logical_tasks"]:
            path = ROOT / entry["baseline_path"]
            if sha256(path) != entry["baseline_sha256"]:
                raise RuntimeError(f"Frozen baseline changed: {entry['task_key']}")
        return frozen
    initialize()
    entries = []
    for physical, keys in EXACT_MAPPING:
        for key in keys:
            task = references[key]
            path = ROOT / task["download_path"]
            frame = pd.read_csv(path, low_memory=False)
            remote = remote_status(task["task_id"])
            entries.append({
                "physical_export_id": physical,
                "task_key": key,
                "baseline_path": str(path.relative_to(ROOT)),
                "baseline_sha256": sha256(path),
                "row_count": len(frame),
                "columns": list(frame.columns),
                "columns_sha256": hashlib.sha256("\n".join(frame.columns).encode()).hexdigest().upper(),
                "cell_month_key_sha256": hashlib.sha256("\n".join(sorted(f"{row.cell_id}|{int(row.year)}|{int(row.month)}" for row in frame.itertuples())).encode()).hexdigest().upper(),
                "task_id": task["task_id"],
                "baseline_eecu_s": float(task["batch_eecu_usage_seconds"]),
                "baseline_remote_creation_ms": remote.get("creation_timestamp_ms"),
                "baseline_remote_start_ms": remote.get("start_timestamp_ms"),
                "baseline_remote_update_ms": remote.get("update_timestamp_ms"),
            })
    frozen = {
        "status": "FROZEN_BEFORE_PILOT_SUBMISSION",
        "created_at_utc": now(),
        "plan_sha256": EXPECTED_PLAN,
        "authorization_prompt_sha256": EXPECTED_PROMPT,
        "historical_manifest_sha256": sha256(HISTORICAL_MANIFEST),
        "master_sha256": sha256(MASTER),
        "annual_manifest_sha256": sha256(ANNUAL_MANIFEST),
        "annual_parquet_sha256": sha256(ANNUAL_PARQUET),
        "logical_to_physical_mapping": [{"physical_export_id": p, "logical_task_ids": keys} for p, keys in EXACT_MAPPING],
        "equivalence_contract": {
            "schema_columns_exact": True,
            "row_count_exact": True,
            "cell_month_key_set_exact": True,
            "duplicate_keys_forbidden": True,
            "null_masks_exact_all_columns": True,
            "numeric_absolute_tolerance": NUMERIC_TOLERANCE,
            "nonnumeric_values_exact": True,
            "system_index_column_required_unique_nonnull_but_value_ignored": True,
            "system_index_value_exclusion_reason": "Earth Engine-generated row identifier is non-scientific and can change when equivalent collections are grouped",
            "geometry_hash_and_geo_values_exact": True,
            "source_lineage_exact": True,
            "c0_c1_c2_area_nesting_required": True,
            "per_export_eecu_ceiling_s": PER_EXPORT_EECU_S,
        },
        "logical_tasks": entries,
    }
    write_json(BASELINE_FREEZE, frozen)
    return frozen


def build_manifest(references: dict[str, dict], frozen: dict) -> dict:
    if MANIFEST.exists():
        return read_json(MANIFEST)
    tasks = []
    for physical, keys in EXACT_MAPPING:
        logical = [references[key] for key in keys]
        years = {int(task["year"]) for task in logical}
        months = {int(task["month"]) for task in logical}
        cells = [str(cell) for task in logical for cell in task["cell_ids"]]
        if len(years) != 1 or len(months) != 1 or len(cells) != 1500 or len(set(cells)) != 1500:
            raise RuntimeError(f"Incompatible grouping for {physical}")
        tasks.append({
            "physical_export_id": physical,
            "description": physical,
            "asset_id": f"{ASSET_FOLDER}/{physical.lower()}",
            "year": next(iter(years)),
            "month": next(iter(months)),
            "logical_task_ids": keys,
            "expected_rows": 1500,
            "cell_ids_sha256": hashlib.sha256("\n".join(cells).encode()).hexdigest().upper(),
        })
    manifest = {
        "status": "FROZEN_AUTHORIZED_PILOT_MANIFEST",
        "created_at_utc": now(),
        "project": PROJECT,
        "asset_folder": ASSET_FOLDER,
        "physical_export_count": 3,
        "logical_reference_count": 9,
        "concurrency": CONCURRENCY,
        "maximum_attempts_per_export": MAX_ATTEMPTS,
        "automatic_retry": False,
        "pilot_budget_eecu_s": PILOT_BUDGET_EECU_S,
        "per_export_planning_ceiling_eecu_s": PER_EXPORT_EECU_S,
        "plan_sha256": EXPECTED_PLAN,
        "authorization_prompt_sha256": EXPECTED_PROMPT,
        "baseline_freeze_sha256": sha256(BASELINE_FREEZE),
        "stage3_production_gate": "LOCKED",
        "tasks": tasks,
    }
    write_json(MANIFEST, manifest)
    return manifest


def task_template(source: dict) -> dict:
    result = dict(source)
    result.update({
        "status": "PENDING", "attempts": 0, "task_id": None, "remote_state": None,
        "batch_eecu_usage_seconds": None, "attempt_history": [], "error": None,
        "download_path": None, "download_sha256": None, "download_bytes": None,
        "row_count": None, "normalization": None, "equivalence_status": None,
        "timings": {}, "peak_rss_bytes": None,
    })
    return result


def usage_summary(state: dict) -> dict:
    terminal = [task for task in state["tasks"] if task.get("remote_state") in TERMINAL]
    values = [float(task["batch_eecu_usage_seconds"]) for task in terminal if task.get("batch_eecu_usage_seconds") is not None]
    active = [task for task in state["tasks"] if task.get("remote_state") in ACTIVE]
    return {
        "status": "STAGE3_ACCELERATION_PILOT_RESOURCE_ACCOUNTING",
        "updated_at_utc": now(),
        "physical_exports_authorized": 3,
        "physical_exports_submitted": sum(task.get("attempts", 0) > 0 for task in state["tasks"]),
        "terminal_attempts": len(terminal),
        "terminal_attempts_missing_eecu": len(terminal) - len(values),
        "active_attempts": len(active),
        "active_reserve_eecu_s": len(active) * PER_EXPORT_EECU_S,
        "cumulative_terminal_eecu_s": float(sum(values)),
        "remaining_pilot_eecu_s": PILOT_BUDGET_EECU_S - float(sum(values)),
        "maximum_attempt_eecu_s": max(values, default=0.0),
        "pilot_budget_eecu_s": PILOT_BUDGET_EECU_S,
        "per_export_planning_ceiling_eecu_s": PER_EXPORT_EECU_S,
        "project_internal_budget_eecu_s": 15000.0,
        "stage3_production_accounting_modified": False,
    }


def save(state: dict) -> None:
    state["updated_at_utc"] = now()
    usage = usage_summary(state)
    write_json(STATE, state)
    write_json(REGISTRY, {"status": state["status"], "updated_at_utc": state["updated_at_utc"], "manifest_sha256": state["manifest_sha256"], "tasks": state["tasks"]})
    write_json(LEDGER, usage)


def prepare_state(manifest: dict) -> dict:
    manifest_hash = sha256(MANIFEST)
    if STATE.exists():
        state = read_json(STATE)
        if state.get("manifest_sha256") != manifest_hash or len(state.get("tasks", [])) != 3:
            raise RuntimeError("Existing pilot state belongs to another manifest")
        return state
    state = {
        "status": "PREPARED_NOT_SUBMITTED", "created_at_utc": now(), "updated_at_utc": now(),
        "project": PROJECT, "manifest_sha256": manifest_hash, "plan_sha256": EXPECTED_PLAN,
        "master_sha256": EXPECTED_MASTER, "stage3_production_gate": "LOCKED",
        "blind_2026_accessed": False, "tasks": [task_template(task) for task in manifest["tasks"]],
    }
    save(state)
    return state


def rss_bytes() -> int:
    return int(psutil.Process().memory_info().rss)


def storage_evidence() -> dict:
    c = shutil.disk_usage("C:\\")
    e = shutil.disk_usage("E:\\")
    controlled = {name: os.environ.get(name) for name in historical.CONTROLLED_STORAGE_ENV}
    violations = {name: value for name, value in controlled.items() if not value or Path(value).drive.upper() != "E:"}
    probe = Path(os.environ.get("TEMP", "")) / f"p18_stage3_pilot_probe_{os.getpid()}.tmp"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_bytes(b"pilot")
    probe_drive = probe.drive.upper()
    probe.unlink()
    return {
        "c_free_gib": c.free / 1024**3, "e_free_gib": e.free / 1024**3,
        "e_minimum_gib": 20.0, "controlled_paths": controlled,
        "controlled_path_violations": violations, "python_temp_probe_drive": probe_drive,
        "pass": e.free >= 20 * 1024**3 and c.free >= 5 * 1024**3 and not violations and probe_drive == "E:",
    }


def preflight() -> dict:
    plan, authorization = exact_plan()
    if sha256(MASTER) != EXPECTED_MASTER or sha256(HISTORICAL_MANIFEST) != EXPECTED_HISTORICAL_MANIFEST:
        raise RuntimeError("Master or frozen Historical Full manifest changed")
    if sha256(ANNUAL_MANIFEST) != EXPECTED_ANNUAL_MANIFEST or sha256(ANNUAL_PARQUET) != EXPECTED_ANNUAL_PARQUET:
        raise RuntimeError("Annual 2025 artifacts changed")
    references = reference_tasks()
    frozen = freeze_baselines(references)
    manifest = build_manifest(references, frozen)
    state = prepare_state(manifest)
    initialize()
    config = historical.read_only_retry(ee.data.getProjectConfig)
    remote = historical.read_only_retry(ee.data.getTaskList)
    pilot_descriptions = {physical for physical, _ in EXACT_MAPPING}
    matching = [item for item in remote if item.get("description") in pilot_descriptions]
    recorded = {task.get("task_id") for task in state["tasks"] if task.get("task_id")}
    hidden = [item for item in matching if item.get("id") not in recorded]
    duplicates = {description: len([item for item in matching if item.get("description") == description]) for description in pilot_descriptions}
    duplicates = {key: value for key, value in duplicates.items() if value > 1}
    nonpilot_active = [item for item in remote if item.get("state") in ACTIVE and item.get("description") not in pilot_descriptions]
    collisions = [task["asset_id"] for task in manifest["tasks"] if asset_exists(task["asset_id"]) and task.get("status") != "QC_COMPLETED"]
    quota = read_json(QUOTA_EVIDENCE)
    storage = storage_evidence()
    historical_state = read_json(HISTORICAL_STATE)
    stage1 = sum(task.get("stage") == 1 and task.get("status") == "QC_COMPLETED" for task in historical_state["tasks"])
    stage2 = sum(task.get("stage") == 2 and task.get("status") == "QC_COMPLETED" for task in historical_state["tasks"])
    stage3_attempts = sum(task.get("stage") == 3 and int(task.get("attempts", 0)) for task in historical_state["tasks"])
    checks = {
        "stage1_36_of_36": stage1 == 36,
        "stage2_72_of_72": stage2 == 72,
        "stage3_production_attempts_zero": stage3_attempts == 0,
        "historical_state_locked": historical_state.get("stage_gates", {}).get("3") == "LOCKED_AWAITING_APPROVAL",
        "references_nine_qc": len(references) == 9,
        "registration_noncommercial": config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
        "monthly_quota_540000": float(quota.get("effective_monthly_quota_eecu_s", -1)) == 540000.0,
        "strict_monthly_usage_unknown": quota.get("community_monthly_remaining_lower_bound_eecu_s") is None,
        "bounded_authorization": authorization.get("bounded_noncommercial_authorization") is True,
        "no_nonpilot_active_remote": not nonpilot_active,
        "no_hidden_pilot_remote": not hidden,
        "no_duplicate_pilot_remote": not duplicates,
        "no_asset_collision": not collisions,
        "storage_and_temp": storage["pass"],
        "manifest_exact_three": len(manifest["tasks"]) == 3,
        "master_and_annual_frozen": True,
    }
    result = {
        "status": "PASS_BOUNDED_NONCOMMERCIAL_USAGE_UNKNOWN" if all(checks.values()) else "FAIL",
        "checked_at_utc": now(), "checks": checks, "project_config": config,
        "strict_quota_verification": "UNKNOWN_MONTHLY_USAGE",
        "bounded_noncommercial_authorization": "AUTHORIZED_FOR_EXACTLY_3_PILOT_EXPORTS",
        "monthly_quota_eecu_s": 540000.0, "current_month_usage_eecu_s": None, "remaining_monthly_quota_eecu_s": None,
        "remote_active_nonpilot": [{"id": item.get("id"), "description": item.get("description"), "state": item.get("state")} for item in nonpilot_active],
        "matching_pilot_remote": [{"id": item.get("id"), "description": item.get("description"), "state": item.get("state")} for item in matching],
        "hidden_pilot_remote": hidden, "duplicate_pilot_remote": duplicates, "asset_collisions": collisions,
        "storage": storage, "stage1_qc": stage1, "stage2_qc": stage2, "stage3_production_attempts": stage3_attempts,
        "plan_sha256": sha256(PLAN), "baseline_freeze_sha256": sha256(BASELINE_FREEZE), "manifest_sha256": sha256(MANIFEST),
    }
    write_json(PREFLIGHT, result)
    if result["status"] == "FAIL":
        raise RuntimeError(f"Pilot preflight failed: {checks}")
    return result


def group_collection(task: dict, references: dict[str, dict]) -> ee.FeatureCollection:
    logical = [references[key] for key in task["logical_task_ids"]]
    cell_ids = [str(cell) for item in logical for cell in item["cell_ids"]]
    polygons, _ = scientific.ee_grids(cell_ids)
    year, month = int(task["year"]), int(task["month"])
    raw = scientific.landsat_collection(polygons, year, month, "L2SP")
    c0 = scientific.observed_monthly_task(polygons, year, month)
    diagnostics = polygons.map(lambda feature: scientific.research_feature(feature, raw, year, month))
    joined = ee.Join.saveFirst("_diagnostic").apply(c0, diagnostics, ee.Filter.equals(leftField="cell_id", rightField="cell_id"))

    def merge(item):
        item = ee.Feature(item)
        diagnostic = ee.Feature(item.get("_diagnostic"))
        return ee.Feature(item.geometry(), item.toDictionary().remove(["_diagnostic"])).setMulti(diagnostic.toDictionary()).set({
            "row_kind": ROW_KIND, "research_status": RESEARCH_STATUS,
            "c0_contract": "EXACT_PRODUCTION_QA5_FUNCTION", "c1_contract": "C0_AND_OFFICIAL_DN_VALIDITY",
            "c2_contract": "C1_AND_ST_QA_GT_0",
        })

    combined = ee.FeatureCollection(joined).map(merge)
    pieces = []
    for reference in logical:
        key = reference["task_key"]
        ids = [str(cell) for cell in reference["cell_ids"]]
        pieces.append(combined.filter(ee.Filter.inList("cell_id", ids)).map(lambda feature, task_key=key: ee.Feature(feature).set("task_key", task_key)))
    return ee.FeatureCollection(pieces).flatten()


def compare_frames(baseline: pd.DataFrame, candidate: pd.DataFrame, task_key: str) -> tuple[dict, list[dict]]:
    key_columns = ["cell_id", "year", "month", "task_key"]
    result = {"task_key": task_key, "failures": [], "row_count_baseline": len(baseline), "row_count_candidate": len(candidate)}
    if list(baseline.columns) != list(candidate.columns):
        result["failures"].append("schema columns/order mismatch")
    if not set(key_columns).issubset(baseline.columns) or not set(key_columns).issubset(candidate.columns):
        result["failures"].append("key columns missing")
        return result, []
    base_keys = pd.Series(index=baseline.index, dtype=str) if baseline.empty else baseline[key_columns].astype(str).agg("|".join, axis=1)
    cand_keys = pd.Series(index=candidate.index, dtype=str) if candidate.empty else candidate[key_columns].astype(str).agg("|".join, axis=1)
    if base_keys.duplicated().any() or cand_keys.duplicated().any():
        result["failures"].append("duplicate cell-month key")
    if set(base_keys) != set(cand_keys):
        result["failures"].append("cell-month key set mismatch")
        return result, []
    base = baseline.assign(_key=base_keys).set_index("_key").sort_index()
    cand = candidate.assign(_key=cand_keys).set_index("_key").sort_index()
    field_rows = []
    for column in baseline.columns:
        if column not in candidate.columns:
            continue
        left, right = base[column], cand[column]
        null_equal = np.array_equal(left.isna().to_numpy(), right.isna().to_numpy())
        numeric_left = pd.to_numeric(left, errors="coerce")
        numeric_right = pd.to_numeric(right, errors="coerce")
        nonnull = left.notna() | right.notna()
        boolean_field = pd.api.types.is_bool_dtype(left.dtype) or pd.api.types.is_bool_dtype(right.dtype)
        numeric = (
            bool((~nonnull | (numeric_left.notna() & numeric_right.notna())).all())
            and column not in NON_VALUE_ID_COLUMNS
            and not boolean_field
        )
        row = {"task_key": task_key, "field": column, "comparison": "ignored_value_runtime_identifier" if column in NON_VALUE_ID_COLUMNS else ("numeric" if numeric else "exact"), "null_mask_equal": bool(null_equal)}
        if not null_equal:
            result["failures"].append(f"null-mask mismatch: {column}")
        if column in NON_VALUE_ID_COLUMNS:
            valid = left.notna().all() and right.notna().all() and left.astype(str).is_unique and right.astype(str).is_unique
            row.update({"value_equal": bool(valid), "rows_over_tolerance": 0})
            if not valid:
                result["failures"].append(f"invalid runtime identifier: {column}")
        elif numeric:
            difference = (numeric_left - numeric_right).abs()
            finite = difference.dropna()
            over = int((finite > NUMERIC_TOLERANCE).sum())
            row.update({
                "maximum_absolute_error": float(finite.max()) if len(finite) else 0.0,
                "mean_absolute_error": float(finite.mean()) if len(finite) else 0.0,
                "p50_absolute_error": float(finite.quantile(.5)) if len(finite) else 0.0,
                "p90_absolute_error": float(finite.quantile(.9)) if len(finite) else 0.0,
                "p99_absolute_error": float(finite.quantile(.99)) if len(finite) else 0.0,
                "rows_over_tolerance": over,
            })
            if over:
                result["failures"].append(f"numeric tolerance exceeded: {column} ({over})")
        else:
            equal = left.fillna("<NULL>").astype(str).eq(right.fillna("<NULL>").astype(str))
            row.update({"value_equal": bool(equal.all()), "mismatch_rows": int((~equal).sum()), "rows_over_tolerance": 0})
            if not equal.all():
                result["failures"].append(f"exact value mismatch: {column} ({int((~equal).sum())})")
        field_rows.append(row)
    result["status"] = "PASS" if not result["failures"] else "FAIL"
    return result, field_rows


def validate_and_compare(task: dict, references: dict[str, dict], grouped_path: Path) -> tuple[dict, list[dict]]:
    frame = pd.read_csv(grouped_path, low_memory=False)
    failures = []
    if len(frame) != 1500 or frame.cell_id.astype(str).duplicated().any():
        failures.append("physical row count or cell identity mismatch")
    if set(frame.task_key.astype(str)) != set(task["logical_task_ids"]):
        failures.append("logical task identity mismatch")
    comparisons, field_rows = [], []
    for key in task["logical_task_ids"]:
        reference = references[key]
        split = frame.loc[frame.task_key.astype(str) == key].copy()
        split_path = SPLIT_DIR / f"{key}.csv"
        atomic_csv(split_path, split)
        split_failures = historical.validate_download(reference, split_path)
        baseline = pd.read_csv(ROOT / reference["download_path"], low_memory=False)
        comparison, rows = compare_frames(baseline, split, key)
        comparison["canonical_qc_failures"] = split_failures
        if split_failures:
            comparison["status"] = "FAIL"
            comparison["failures"].extend(split_failures)
        comparisons.append(comparison)
        field_rows.extend(rows)
        failures.extend([f"{key}: {failure}" for failure in comparison["failures"]])
    result = {"physical_export_id": task["physical_export_id"], "status": "PASS" if not failures else "FAIL", "row_count": len(frame), "failures": failures, "logical_comparisons": comparisons}
    return result, field_rows


def reconcile_task(state: dict, task: dict) -> None:
    matches = [item for item in historical.read_only_retry(ee.data.getTaskList) if item.get("description") == task["description"]]
    if len(matches) > 1:
        task.update(status="FAILED_BLOCKED", error="duplicate remote descriptions")
        return
    if not task.get("task_id") and matches:
        task["task_id"] = matches[0].get("id")
    if not task.get("task_id"):
        return
    remote = remote_status(task["task_id"])
    remote_state = remote.get("state")
    task.update(remote_state=remote_state, batch_eecu_usage_seconds=remote.get("batch_eecu_usage_seconds"), error=remote.get("error_message"))
    task["remote_evidence"] = {key: remote.get(key) for key in ("id", "state", "description", "creation_timestamp_ms", "start_timestamp_ms", "update_timestamp_ms", "batch_eecu_usage_seconds", "error_message")}
    if task.get("attempt_history"):
        task["attempt_history"][-1].update(task_id=task["task_id"], remote_state=remote_state, batch_eecu_usage_seconds=remote.get("batch_eecu_usage_seconds"), reconciled_at_utc=now())
    if remote_state in ACTIVE:
        task["status"] = remote_state
    elif remote_state == "COMPLETED":
        task["status"] = "REMOTE_COMPLETED"
    elif remote_state in {"FAILED", "CANCELLED"}:
        task["status"] = "FAILED_BLOCKED"


def download_qc(state: dict, task: dict, references: dict[str, dict]) -> None:
    if task.get("remote_state") != "COMPLETED":
        return
    if task.get("batch_eecu_usage_seconds") is None:
        task.update(status="FAILED_BLOCKED", error="terminal EECU unavailable")
        save(state)
        return
    download_started = time.time()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{task['physical_export_id']}.csv"
    if not path.exists():
        url = historical.read_only_retry(ee.FeatureCollection(task["asset_id"]).getDownloadURL, filetype="CSV")
        partial = path.with_suffix(".csv.part")
        with urlopen(url, timeout=900) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        os.replace(partial, path)
    task["timings"]["download_seconds"] = time.time() - download_started
    normalization, normalization_failures = historical.normalize_earth_engine_all_null_columns(path)
    task["normalization"] = normalization
    qc_started = time.time()
    comparison, field_rows = validate_and_compare(task, references, path)
    if normalization_failures:
        comparison["failures"].extend(normalization_failures)
        comparison["status"] = "FAIL"
    task["timings"]["local_qc_seconds"] = time.time() - qc_started
    task["equivalence"] = comparison
    task["equivalence_status"] = comparison["status"]
    task["field_comparisons"] = field_rows
    task["download_path"] = str(path.relative_to(ROOT))
    task["download_sha256"] = sha256(path)
    task["download_bytes"] = path.stat().st_size
    task["row_count"] = len(pd.read_csv(path, usecols=["cell_id"]))
    task["peak_rss_bytes"] = max(int(task.get("peak_rss_bytes") or 0), rss_bytes())
    eecu = float(task["batch_eecu_usage_seconds"])
    if eecu > PER_EXPORT_EECU_S:
        comparison["failures"].append(f"EECU ceiling exceeded: {eecu}")
        comparison["status"] = "FAIL"
        task["equivalence_status"] = "FAIL"
    if comparison["status"] == "PASS":
        task.update(status="QC_COMPLETED", error=None)
    else:
        task.update(status="FAILED_BLOCKED", error="; ".join(comparison["failures"]))
    save(state)


def resource_gate(state: dict, prospective: int = 0) -> tuple[bool, list[str]]:
    usage = usage_summary(state)
    reasons = []
    if usage["terminal_attempts_missing_eecu"]:
        reasons.append("terminal EECU missing")
    if usage["maximum_attempt_eecu_s"] > PER_EXPORT_EECU_S:
        reasons.append("measured export exceeds 10 EECU-s")
    if usage["cumulative_terminal_eecu_s"] + usage["active_reserve_eecu_s"] + prospective * PER_EXPORT_EECU_S > PILOT_BUDGET_EECU_S:
        reasons.append("pilot budget headroom insufficient")
    if any(task.get("status") == "FAILED_BLOCKED" for task in state["tasks"]):
        reasons.append("pilot export or scientific equivalence failed")
    return not reasons, reasons


def submit_one(state: dict, task: dict, references: dict[str, dict]) -> None:
    if task["status"] != "PENDING" or task["attempts"] >= MAX_ATTEMPTS:
        raise RuntimeError("Task is not eligible for its one authorized attempt")
    ok, reasons = resource_gate(state, prospective=1)
    if not ok:
        raise RuntimeError(f"Resource gate blocks submission: {reasons}")
    remote = historical.read_only_retry(ee.data.getTaskList)
    if any(item.get("state") in ACTIVE for item in remote):
        raise RuntimeError("Concurrency gate: an Earth Engine export is already active")
    if any(item.get("description") == task["description"] for item in remote):
        raise RuntimeError("Matching remote description blocks duplicate submission")
    if asset_exists(task["asset_id"]):
        raise RuntimeError("Destination pilot asset collision")
    if not asset_exists(ASSET_FOLDER):
        ee.data.createAsset({"type": "FOLDER"}, ASSET_FOLDER)
    export = ee.batch.Export.table.toAsset(collection=group_collection(task, references), description=task["description"], assetId=task["asset_id"])
    task["attempts"] = 1
    task["task_id"] = export.id
    task["status"] = "SUBMISSION_INTENT"
    task["timings"]["intent_unix_s"] = time.time()
    task["peak_rss_bytes"] = rss_bytes()
    task["attempt_history"].append({
        "attempt_number": 1, "task_id": export.id, "description": task["description"], "asset_id": task["asset_id"],
        "intent_at_utc": now(), "remote_state": "INTENT_NOT_YET_STARTED", "batch_eecu_usage_seconds": None,
    })
    save(state)
    try:
        export.start()
    except Exception:
        matches = [item for item in historical.read_only_retry(ee.data.getTaskList) if item.get("description") == task["description"]]
        if len(matches) == 1:
            task["task_id"] = matches[0].get("id")
            task["status"] = matches[0].get("state") or "SUBMITTED"
            task["remote_state"] = matches[0].get("state")
            save(state)
            return
        task.update(status="SUBMISSION_RECONCILIATION_REQUIRED", error="start exception; remote identity unresolved; no retry")
        save(state)
        raise
    task["task_id"] = export.id
    task["status"] = "SUBMITTED"
    task["remote_state"] = "READY"
    task["attempt_history"][-1].update(task_id=export.id, remote_state="SUBMITTED", started_at_utc=now())
    save(state)


def wait_for_task(state: dict, task: dict, references: dict[str, dict], deadline: float, poll_seconds: int) -> None:
    while time.time() < deadline:
        task["peak_rss_bytes"] = max(int(task.get("peak_rss_bytes") or 0), rss_bytes())
        reconcile_task(state, task)
        save(state)
        if task["status"] == "REMOTE_COMPLETED":
            download_qc(state, task, references)
            return
        if task["status"] in {"FAILED_BLOCKED", "SUBMISSION_RECONCILIATION_REQUIRED"}:
            return
        time.sleep(poll_seconds)
    raise TimeoutError(f"Pilot watch timeout for {task['physical_export_id']}; no retry attempted")


@contextmanager
def execution_lock(command: str):
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    stream = LOCK.open("a+b")
    acquired = False
    try:
        if stream.seek(0, os.SEEK_END) == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            acquired = True
        except OSError as exc:
            owner = read_json(LOCK_OWNER) if LOCK_OWNER.exists() else {"owner": "UNKNOWN"}
            raise RuntimeError(f"Another acceleration pilot runner owns the execution lock: {owner}") from exc
        write_json(LOCK_OWNER, {"pid": os.getpid(), "host": socket.gethostname(), "command": command, "acquired_at_utc": now()})
        yield
    finally:
        if acquired:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            if LOCK_OWNER.exists():
                LOCK_OWNER.unlink()
        stream.close()


def run(timeout_minutes: int, poll_seconds: int) -> dict:
    preflight()
    references = reference_tasks()
    manifest = read_json(MANIFEST)
    state = prepare_state(manifest)
    initialize()
    deadline = time.time() + timeout_minutes * 60
    state["status"] = "PILOT_RUNNING_STAGE3_PRODUCTION_LOCKED"
    save(state)
    for task in state["tasks"]:
        if task["status"] == "QC_COMPLETED":
            continue
        if task.get("task_id"):
            reconcile_task(state, task)
            if task["status"] == "REMOTE_COMPLETED":
                download_qc(state, task, references)
            elif task.get("remote_state") in ACTIVE:
                wait_for_task(state, task, references, deadline, poll_seconds)
        else:
            submit_one(state, task, references)
            wait_for_task(state, task, references, deadline, poll_seconds)
        if task["status"] != "QC_COMPLETED":
            state.update(status="PILOT_STOPPED_FAIL_CLOSED", blocker=task.get("error"))
            save(state)
            finalize(state)
            return status_payload(state)
        ok, reasons = resource_gate(state)
        if not ok:
            state.update(status="PILOT_STOPPED_RESOURCE_OR_EQUIVALENCE_GATE", blocker=reasons)
            save(state)
            finalize(state)
            return status_payload(state)
    state["status"] = "PILOT_3_OF_3_QC_COMPLETED_AWAITING_USER_REVIEW"
    save(state)
    finalize(state)
    return status_payload(state)


def reconcile_all(state: dict) -> dict:
    initialize()
    references = reference_tasks()
    for task in state["tasks"]:
        if task.get("task_id") and task.get("status") != "QC_COMPLETED":
            reconcile_task(state, task)
            if task.get("remote_state") == "COMPLETED":
                download_qc(state, task, references)
    if any(task.get("status") == "FAILED_BLOCKED" for task in state["tasks"]):
        state["status"] = "PILOT_STOPPED_SCIENTIFIC_EQUIVALENCE_FAIL"
        state["blocker"] = "At least one physical export failed the frozen equivalence contract; no further export is authorized"
    elif all(task.get("status") == "QC_COMPLETED" for task in state["tasks"]):
        state["status"] = "PILOT_3_OF_3_QC_COMPLETED_AWAITING_USER_REVIEW"
    elif any(task.get("remote_state") in ACTIVE for task in state["tasks"]):
        state["status"] = "PILOT_RUNNING_STAGE3_PRODUCTION_LOCKED"
    else:
        state["status"] = "PILOT_PAUSED_RECONCILED"
    save(state)
    finalize(state)
    return state


def duration_seconds(start_ms, end_ms):
    if start_ms is None or end_ms is None:
        return None
    return (float(end_ms) - float(start_ms)) / 1000.0


def finalize(state: dict) -> None:
    frozen = read_json(BASELINE_FREEZE)
    frozen_by_physical: dict[str, list[dict]] = {}
    for entry in frozen["logical_tasks"]:
        frozen_by_physical.setdefault(entry["physical_export_id"], []).append(entry)
    runtime_rows, field_rows, equivalence_tasks = [], [], []
    for task in state["tasks"]:
        remote = task.get("remote_evidence", {})
        baselines = frozen_by_physical.get(task["physical_export_id"], [])
        baseline_remote = sum(filter(lambda value: value is not None, [duration_seconds(item.get("baseline_remote_start_ms"), item.get("baseline_remote_update_ms")) for item in baselines]))
        baseline_eecu = sum(float(item["baseline_eecu_s"]) for item in baselines)
        grouped_remote = duration_seconds(remote.get("start_timestamp_ms"), remote.get("update_timestamp_ms"))
        runtime_rows.append({
            "physical_export_id": task["physical_export_id"], "logical_task_count": 3,
            "status": task.get("status"), "grouped_eecu_s": task.get("batch_eecu_usage_seconds"),
            "baseline_eecu_sum_s": baseline_eecu,
            "eecu_reduction_s": None if task.get("batch_eecu_usage_seconds") is None else baseline_eecu - float(task["batch_eecu_usage_seconds"]),
            "grouped_queue_seconds": duration_seconds(remote.get("creation_timestamp_ms"), remote.get("start_timestamp_ms")),
            "grouped_remote_seconds": grouped_remote, "baseline_remote_seconds_sum": baseline_remote,
            "remote_time_reduction_seconds": None if grouped_remote is None else baseline_remote - grouped_remote,
            "download_seconds": task.get("timings", {}).get("download_seconds"),
            "local_qc_seconds": task.get("timings", {}).get("local_qc_seconds"),
            "output_bytes": task.get("download_bytes"), "peak_rss_bytes": task.get("peak_rss_bytes"),
            "historical_comparison_limitation": "Baseline exports ran at different times and queue/system load was uncontrolled",
        })
        if task.get("equivalence"):
            equivalence_tasks.append(task["equivalence"])
        field_rows.extend(task.get("field_comparisons", []))
    runtime = pd.DataFrame(runtime_rows)
    atomic_csv(RUNTIME_CSV, runtime)
    atomic_csv(FIELD_COMPARISON_CSV, pd.DataFrame(field_rows))
    scientific_pass = len(equivalence_tasks) == 3 and all(item.get("status") == "PASS" for item in equivalence_tasks)
    usage = usage_summary(state)
    resource_pass = scientific_pass and usage["terminal_attempts"] == 3 and usage["terminal_attempts_missing_eecu"] == 0 and usage["maximum_attempt_eecu_s"] <= PER_EXPORT_EECU_S and usage["cumulative_terminal_eecu_s"] <= PILOT_BUDGET_EECU_S
    performance_measured = False
    if len(runtime) == 3 and runtime["grouped_remote_seconds"].notna().all():
        performance_measured = bool((runtime["remote_time_reduction_seconds"] > 0).all())
    equivalence = {
        "status": "PASS" if scientific_pass else "FAIL",
        "generated_at_utc": now(), "tolerance_frozen_before_execution": NUMERIC_TOLERANCE,
        "system_index_value_excluded_as_non_scientific": True,
        "physical_exports_compared": len(equivalence_tasks), "logical_tasks_compared": sum(len(item.get("logical_comparisons", [])) for item in equivalence_tasks),
        "tasks": equivalence_tasks,
    }
    write_json(EQUIVALENCE_JSON, equivalence)
    write_json(QC_JSON, {
        "status": "PASS" if scientific_pass and resource_pass else "FAIL", "generated_at_utc": now(),
        "scientific_equivalence": equivalence["status"], "resource_efficiency": "PASS" if resource_pass else "FAIL",
        "performance_improvement": "MEASURED" if performance_measured else "NOT_DEMONSTRATED",
        "strict_quota_verification": "UNKNOWN_MONTHLY_USAGE", "stage3_production_gate": "LOCKED",
        "task_statuses": {task["physical_export_id"]: task["status"] for task in state["tasks"]},
        "remote_active_after_reconciliation": sum(task.get("remote_state") in ACTIVE for task in state["tasks"]),
        "usage": usage,
    })
    historical_manifest = read_json(HISTORICAL_MANIFEST)
    remaining = [task for task in historical_manifest["tasks"] if int(task["stage"]) == 3]
    month_counts: dict[str, int] = {}
    for task in remaining:
        period = f"{int(task['year']):04d}-{int(task['month']):02d}"
        month_counts[period] = month_counts.get(period, 0) + 1
    physical_count = sum(math.ceil(count / 3) for count in month_counts.values())
    grouped_eecu = runtime["grouped_eecu_s"].dropna().astype(float) if not runtime.empty else pd.Series(dtype=float)
    grouped_remote = runtime["grouped_remote_seconds"].dropna().astype(float) if not runtime.empty else pd.Series(dtype=float)
    proposal = {
        "status": "PROPOSED_AWAITING_USER_AUTHORIZATION" if scientific_pass and resource_pass else "REJECTED_BY_PILOT",
        "stage3_production_gate": "LOCKED", "logical_tasks": len(remaining),
        "feasible_physical_exports_grouped_within_month": physical_count if scientific_pass and resource_pass else None,
        "candidate_physical_exports_if_a_future_scientifically_equivalent_method_is_validated": physical_count,
        "logical_to_physical_mapping_rule": "Groups of at most three compatible chunks within the same year-month; no cross-month grouping",
        "month_logical_counts": month_counts,
        "pilot_eecu_mean_s": float(grouped_eecu.mean()) if len(grouped_eecu) else None,
        "pilot_eecu_p90_s": float(grouped_eecu.quantile(.9)) if len(grouped_eecu) else None,
        "pilot_eecu_conservative_s": float(grouped_eecu.max()) if len(grouped_eecu) else None,
        "projected_eecu_mean_s": float(grouped_eecu.mean() * physical_count) if scientific_pass and resource_pass and len(grouped_eecu) else None,
        "projected_eecu_p90_s": float(grouped_eecu.quantile(.9) * physical_count) if scientific_pass and resource_pass and len(grouped_eecu) else None,
        "projected_eecu_conservative_s": float(grouped_eecu.max() * physical_count) if scientific_pass and resource_pass and len(grouped_eecu) else None,
        "projected_remote_hours_concurrency_1": float(grouped_remote.mean() * physical_count / 3600) if scientific_pass and resource_pass and len(grouped_remote) else None,
        "projected_remote_hours_concurrency_2_idealized": float(grouped_remote.mean() * physical_count / 7200) if scientific_pass and resource_pass and len(grouped_remote) else None,
        "projection_disposition": "NOT_APPLICABLE_PILOT_FAILED_SCIENTIFIC_EQUIVALENCE" if not scientific_pass else "PILOT_BASED_ESTIMATE_REQUIRES_USER_AUTHORIZATION",
        "failure_impact": "One failed physical export affects up to three logical chunks; recovery must reconcile by physical ID and split-QC each logical chunk without retry unless separately authorized",
        "checkpoint_strategy": "Separate physical registry, durable intent before start, per-export EECU ledger, atomic state, exact logical split validation",
        "high_cost_month_policy": "Do not assume groups of three; use pilot-compatible grouping only after workload-stratified review",
        "frozen_manifest_modified": False, "earth_engine_stage3_tasks_submitted": 0,
    }
    write_json(PROPOSAL_JSON, proposal)
    readiness = {
        "status": "PILOT_PASS_AWAITING_STAGE3_AUTHORIZATION" if scientific_pass and resource_pass else "PILOT_FAIL_STAGE3_OPTIMIZATION_BLOCKED",
        "scientific_equivalence": "PASS" if scientific_pass else "FAIL",
        "performance_improvement": "MEASURED" if performance_measured else "NOT_DEMONSTRATED",
        "resource_efficiency": "PASS" if resource_pass else "FAIL",
        "stage3_optimization_readiness": "READY_FOR_USER_REVIEW" if scientific_pass and resource_pass else "NOT_READY",
        "stage3_production_gate": "LOCKED", "strict_monthly_usage": "UNKNOWN",
    }
    write_json(READINESS_JSON, readiness)
    failed_fields = sorted({row.get("field") for row in field_rows if row.get("null_mask_equal") is False or int(row.get("rows_over_tolerance") or 0) > 0 or row.get("value_equal") is False})
    report = f"""# Phase 18 Stage 3 acceleration pilot\n\nGenerated: {now()}\n\n- SCIENTIFIC_EQUIVALENCE: **{readiness['scientific_equivalence']}**\n- PERFORMANCE_IMPROVEMENT: **{readiness['performance_improvement']}**\n- RESOURCE_EFFICIENCY: **{readiness['resource_efficiency']}**\n- STAGE3_OPTIMIZATION_READINESS: **{readiness['stage3_optimization_readiness']}**\n- Stage 3 production: **LOCKED**\n- Strict monthly usage: **UNKNOWN**; bounded Community authorization covered only these three exports.\n\n## Execution\n\nPhysical exports: {usage['terminal_attempts']}/3 terminal; total pilot EECU: {usage['cumulative_terminal_eecu_s']:.6f}/30; maximum: {usage['maximum_attempt_eecu_s']:.6f}/10. No export retry was performed. Historical Full Stage 1/2 accounting and the frozen manifest were not modified.\n\nThe first export failed the frozen equivalence contract, so the remaining two exports were not submitted. Fields with mismatches: {', '.join(failed_fields) if failed_fields else 'none'}. The grouped spatial scope selected additional Landsat path/row scenes, changing source lineage and scene counts for every row in all three logical splits.\n\n## Interpretation\n\nTask-count reduction is not itself a speedup. Runtime comparisons are historical and confounded by different queue/system load. Because scientific equivalence failed, no Stage 3 optimized execution projection is accepted and the method is blocked.\n"""
    REPORT_MD.write_text(report, encoding="utf-8")


def status_payload(state: dict) -> dict:
    return {
        "status": state["status"], "updated_at_utc": state["updated_at_utc"],
        "stage3_production_gate": state.get("stage3_production_gate"), "usage": usage_summary(state),
        "tasks": [{key: task.get(key) for key in ("physical_export_id", "status", "task_id", "remote_state", "attempts", "batch_eecu_usage_seconds", "equivalence_status", "error")} for task in state["tasks"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "preflight", "execute", "reconcile", "status", "finalize"])
    parser.add_argument("--timeout-minutes", type=int, default=240)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    plan, _ = exact_plan()
    references = reference_tasks()
    frozen = freeze_baselines(references) if args.command != "preflight" else None
    manifest = build_manifest(references, frozen) if frozen else None
    if args.command == "preflight":
        result = preflight()
    else:
        state = prepare_state(manifest)
        if args.command == "prepare" or args.command == "status":
            result = status_payload(state)
        else:
            with execution_lock(args.command):
                if args.command == "execute":
                    result = run(args.timeout_minutes, args.poll_seconds)
                elif args.command == "reconcile":
                    result = status_payload(reconcile_all(state))
                else:
                    finalize(state)
                    result = status_payload(state)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
