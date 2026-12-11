"""Durable staged runner for the authorized Phase 18 historical expansion.

The runner owns only the 2,004 tasks frozen in
``historical_full_execution_manifest.json``.  It cannot submit the twelve
completed canaries, uses one attempt per logical task, and stops submission on
ambiguous identity, scientific QC failure, missing EECU accounting, or a
resource projection outside the current conditional authorization.  The
frozen manifest retains its original 4,000 EECU-s field; the user-approved
15,000 EECU-s effective ceiling is applied only through pinned Stage 2
authorization overlays.
"""
from __future__ import annotations

import argparse
import hashlib
from http.client import IncompleteRead
import json
import math
import msvcrt
import os
import shutil
import socket
import statistics
import sys
import tempfile
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import ee
import numpy as np
import pandas as pd
try:
    import psutil
except ImportError:  # optional telemetry only
    psutil = None

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import run_phase18_historical_canary as scientific
import refresh_phase18_stage3_noncommercial_quota as stage3_quota_refresh


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
PROJECT = "urbancool-ai-huit-2026"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
MANIFEST = OUT / "historical_full_execution_manifest.json"
PROTOCOL = OUT / "historical_full_execution_protocol.json"
STATE = OUT / "historical_full_execution_state.json"
REGISTRY = OUT / "historical_full_task_registry.json"
USAGE = OUT / "historical_full_resource_usage.json"
PREFLIGHT = OUT / "historical_full_remote_preflight.json"
STORAGE_DECISION = OUT / "historical_full_storage_gate_decision.json"
BOUNDED_STAGE1_AUTHORIZATION = OUT / "historical_full_bounded_stage1_authorization.json"
STAGE2_AUTHORIZATION = OUT / "historical_full_stage2_authorization.json"
STAGE2_NONCOMMERCIAL_AUTHORIZATION = OUT / "historical_stage2_noncommercial_bounded_authorization.json"
STAGE2_RESOURCE_RECOVERY_AUTHORIZATION = OUT / "historical_stage2_resource_recovery_authorization.json"
STAGE2_QUOTA_VERIFICATION = OUT / "historical_stage2_quota_verification_20261130.json"
STAGE3_TRANCHE1_AUTHORIZATION = OUT / "historical_stage3_tranche3_authorization.json"
STAGE3_TRANCHE2_RESOURCE_RECOVERY_AUTHORIZATION = STAGE3_TRANCHE1_AUTHORIZATION
STAGE3_RUNTIME_RECOVERY_AUTHORIZATION = OUT / "historical_stage3_runtime_limit_recovery_authorization.json"
STAGE3_RESOURCE_GATE_RECOVERY_AUTHORIZATION = OUT / "historical_stage3_resource_gate_recovery_authorization.json"
STAGE3_QUOTA_VERIFICATION = OUT / "historical_stage3_quota_verification_20261201.json"
STAGE3_QUOTA_RUNTIME_REFRESH = OUT / "historical_stage3_noncommercial_runtime_quota_refresh.json"
STAGE3_RUNTIME_SESSION = OUT / "historical_stage3_tranche3_runtime_session.json"
EMERGENCY_PAUSE = OUT / "HISTORICAL_FULL_EMERGENCY_PAUSE.json"
STORAGE_STOP = OUT / "HISTORICAL_FULL_STORAGE_STOP.json"
STORAGE_WATCHDOG = OUT / "historical_full_storage_watchdog.json"
RUNNER_STORAGE_GATE = OUT / "historical_full_runner_storage_gate.json"
STORAGE_POLICY_PATH = ROOT / "configs" / "phase18_historical_storage_policy.json"
BATCH_VALIDATION = OUT / "historical_full_batch_validation.csv"
RAW_DIR = OUT / "historical_full_raw"
RUNTIME_DIR = OUT / "historical_full_runtime_logs"
LOCK = OUT / "historical_full_execution.lock"
LOCK_OWNER = OUT / "historical_full_execution_lock_owner.json"
CANARY_STATE = OUT / "historical_canary_execution_state.json"
CANARY_MANIFEST = OUT / "historical_canary_manifest.json"
CANARY_USAGE = OUT / "historical_canary_resource_usage.json"
ANNUAL_STATE = OUT / "full_city_2025_execution_state.json"
ANNUAL_REGISTRY = OUT / "full_city_2025_task_registry.json"
ORIGINAL_PILOT_STATE = OUT / "historical_stage3_acceleration_pilot" / "execution_state.json"
ORIGINAL_PILOT_LEDGER = OUT / "historical_stage3_acceleration_pilot" / "resource_ledger.json"
LINEAGE_PILOT_STATE = OUT / "historical_stage3_lineage_pilot" / "execution_state.json"
LINEAGE_PILOT_LEDGER = OUT / "historical_stage3_lineage_pilot" / "resource_ledger.json"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_MANIFEST = "D86812D85F760F6803823B34D9B3AE4F2D0A6A8CA2E5707FC3760D83138D9381"
EXPECTED_BOUNDED_STAGE1_AUTHORIZATION = "1D857945D45CD30D360DF0EAC95CA696A1DF62B57F180F883028D1D9B3B32D0B"
EXPECTED_STAGE2_AUTHORIZATION = "CAEAD871CA77BE793FFCC5384394693217D87AC6244BEBFCDCADD0D5B715813F"
EXPECTED_STAGE2_NONCOMMERCIAL_AUTHORIZATION = "70BCDBAC9D258B9B98613F6A326A676C8AAA598EDF9BA5B6C598362BF081CC45"
EXPECTED_STAGE2_RESOURCE_RECOVERY_AUTHORIZATION = "78F048F83C675F598D8BD2F1405045CDA790D0D8AD743A1639A39CF2AEDE6D6C"
EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION = "0926E21E09B2E6FFE8B42061980A4840F9B4139A70A6E063C2B6423DA45725C5"
EXPECTED_STAGE3_TRANCHE2_RESOURCE_RECOVERY_AUTHORIZATION = EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION
EXPECTED_STAGE3_RUNTIME_RECOVERY_AUTHORIZATION = "BF62E9967AE9BE19550EB2C3CB9B944A2D2FA9B42F9C615B54E735555C68690E"
EXPECTED_STAGE3_RESOURCE_GATE_RECOVERY_AUTHORIZATION = "38D8F1C2F8BF75351AA727DCAFBDBDA352D1B3018F63E7C603220AB95E24C69F"
EXPECTED_STAGE3_QUOTA_BASE_EVIDENCE = "001D6987C78F121CA965F5E9173C618F079666AD5EF7F3D059EF42A6CD79D56D"
EXPECTED_ANNUAL_STATE = "8D79A7DBEEF36C7CF395629B63C49DE22AD300686C26B996894E8F91F2454C4B"
EXPECTED_ANNUAL_REGISTRY = "E4F97791B36B55BA131261FFCD2926AAF5F3595125085D4681E30F244CC2A3DE"
TOTAL_TASKS = 2004
TOTAL_ROWS = 1_000_632
FROZEN_MANIFEST_EECU = 4000.0
BASE_STAGE2_TOTAL_EECU = 10000.0
PREVIOUS_STAGE3_TOTAL_EECU = 15000.0
TOTAL_EECU = 22000.0
PER_ATTEMPT_EECU = 10.0
STAGE3_TRANCHE2_PER_ATTEMPT_RESERVE_EECU = 15.0
MAX_ATTEMPTS = 1
BOUNDED_STAGE1_INCREMENTAL_BUDGET = 150.0
BOUNDED_STAGE1_CUMULATIVE_CEILING = 154.458382
BOUNDED_STAGE1_TARGET_QC = 36
BASE_STAGE2_INCREMENTAL_BUDGET = 325.0
STAGE2_INCREMENTAL_BUDGET = 500.0
STAGE2_CHECKPOINT_EECU = 44.773121774196625
STAGE2_CUMULATIVE_CEILING = STAGE2_CHECKPOINT_EECU + STAGE2_INCREMENTAL_BUDGET
STAGE2_TARGET_QC = 108
STAGE3_TRANCHE1_TASKS = 500
BASE_STAGE3_TRANCHE1_INCREMENTAL_BUDGET = 6000.0
STAGE3_TRANCHE1_INCREMENTAL_BUDGET = 6000.0
STAGE3_TRANCHE1_CHECKPOINT_EECU = 719.5345944613218
BASE_STAGE3_TRANCHE1_CUMULATIVE_CEILING = STAGE3_TRANCHE1_CHECKPOINT_EECU + BASE_STAGE3_TRANCHE1_INCREMENTAL_BUDGET
STAGE3_TRANCHE1_CUMULATIVE_CEILING = STAGE3_TRANCHE1_CHECKPOINT_EECU + STAGE3_TRANCHE1_INCREMENTAL_BUDGET
STAGE3_TRANCHE1_TARGET_QC = 1008
STAGE3_TRANCHE1_MILESTONES = (50, 100, 200, 300, 400, 500)
DEFAULT_MAX_RUNTIME_MINUTES = 720
RECOVERY_MAX_RUNTIME_MINUTES = 10080
STAGE2_QUOTA_MAX_AGE_SECONDS = 24 * 60 * 60
STAGE3_QUOTA_PROACTIVE_REFRESH_SECONDS = 20 * 60 * 60
COMMUNITY_MONTHLY_EECU_S = 540000.0
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED"}
ACTIVE = {"READY", "RUNNING"}
REQUIRED_BANDS = scientific.REQUIRED_BANDS
ROW_KIND = "HISTORICAL_FULL_MONTHLY_QA"
ALL_NULL_VALUE_SUPPORT_COLUMNS = {
    "observed_lst_qa5_c": "valid_pixel_area_m2",
    "research_c0_lst_c": "research_c0_valid_area_m2",
    "research_c1_lst_c": "research_c1_valid_area_m2",
    "research_c2_lst_c": "research_c2_valid_area_m2",
}
TRANSIENT_TOKENS = (
    "timed out", "timeout", "temporarily unavailable", "connection", "dns",
    "failed to resolve", "name resolution", "getaddrinfo", "429", "502",
    "503", "504", "reset by peer",
)
READ_ONLY_MAXIMUM_CALLS = 12
QUOTA_STOP_TOKENS = (
    "quota", "restricted mode", "resource exhausted", "resource_exhausted",
    "too many requests", "http 403", "http 429", "status 403", "status 429",
)
CONTROLLED_STORAGE_ENV = (
    "TEMP", "TMP", "TMPDIR", "ARROW_TMPDIR", "JOBLIB_TEMP_FOLDER",
    "DASK_TEMPORARY_DIRECTORY", "RAY_TMPDIR", "POLARS_TEMP_DIR", "CPL_TMPDIR",
    "SQLITE_TMPDIR", "PIP_CACHE_DIR", "NPM_CONFIG_CACHE", "YARN_CACHE_FOLDER",
    "PNPM_HOME", "COREPACK_HOME", "MPLCONFIGDIR", "NUMBA_CACHE_DIR",
    "XDG_CACHE_HOME", "PYTHONPYCACHEPREFIX", "HF_HOME", "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE", "TORCH_HOME", "CUDA_CACHE_PATH", "KERAS_HOME",
    "UV_CACHE_DIR", "POETRY_CACHE_DIR", "PLAYWRIGHT_BROWSERS_PATH", "WANDB_DIR",
)
STORAGE_POLICY = json.loads(STORAGE_POLICY_PATH.read_text(encoding="utf-8"))
if STORAGE_POLICY.get("status") != "ACTIVE_CANONICAL_POLICY":
    raise RuntimeError(f"Invalid canonical storage policy: {STORAGE_POLICY_PATH}")
C_RESUME_MINIMUM_BYTES = int(float(STORAGE_POLICY["c_safe_pause_gib"]) * 1024**3)
C_WARNING_BYTES = int(float(STORAGE_POLICY["c_warning_gib"]) * 1024**3)
C_SAFE_PAUSE_BYTES = C_RESUME_MINIMUM_BYTES
C_EMERGENCY_PAUSE_BYTES = int(float(STORAGE_POLICY["c_emergency_pause_gib"]) * 1024**3)
E_MINIMUM_BYTES = int(float(STORAGE_POLICY["e_safe_pause_gib"]) * 1024**3)
C_ABNORMAL_DROP_BYTES = int(float(STORAGE_POLICY["abnormal_interval_drop_mib"]) * 1024**2)
C_ROLLING_WINDOW_SECONDS = int(STORAGE_POLICY["rolling_window_seconds"])
C_SUSTAINED_MINIMUM_SECONDS = int(STORAGE_POLICY["sustained_minimum_seconds"])
C_MEANINGFUL_INTERVAL_BYTES = int(float(STORAGE_POLICY["meaningful_interval_mib"]) * 1024**2)
C_MINIMUM_DECLINE_INTERVALS = int(STORAGE_POLICY["minimum_decline_intervals"])
C_MINIMUM_DECLINE_FRACTION = float(STORAGE_POLICY["minimum_decline_fraction"])
C_DEPLETION_RISK_HORIZON_SECONDS = int(STORAGE_POLICY["depletion_risk_horizon_seconds"])
C_DEPLETION_PROJECTION_PAUSE_BELOW_BYTES = int(float(STORAGE_POLICY["c_depletion_projection_pause_below_gib"]) * 1024**3)
WATCHDOG_STALE_MAX_AGE_SECONDS = float(STORAGE_POLICY["watchdog_stale_max_age_seconds"])
WATCHDOG_FUTURE_TOLERANCE_SECONDS = float(STORAGE_POLICY["watchdog_future_tolerance_seconds"])


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


_IMMUTABLE_HASH_CACHE: dict[Path, tuple[int, int, str]] = {}


def cached_sha256(path: Path) -> str:
    """Cache hashes only while immutable file size/mtime remain unchanged."""
    stat = path.stat()
    signature = (stat.st_size, stat.st_mtime_ns)
    cached = _IMMUTABLE_HASH_CACHE.get(path)
    if cached is not None and cached[:2] == signature:
        return cached[2]
    value = sha256(path)
    _IMMUTABLE_HASH_CACHE[path] = (signature[0], signature[1], value)
    return value


def hash_values(values) -> str:
    return hashlib.sha256("\n".join(str(value) for value in values).encode("utf-8")).hexdigest().upper()


def read_json(path: Path):
    # PowerShell 5.1 launcher/session artifacts contain a UTF-8 BOM;
    # utf-8-sig also accepts the runner's BOM-free atomic JSON.
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_json_local_retry(path: Path, attempts: int = 8):
    """Read a frequently atomically-replaced local JSON file with bounded retry."""
    last = None
    for attempt in range(attempts):
        try:
            # Windows PowerShell 5.1 Set-Content -Encoding UTF8 writes a BOM.
            # utf-8-sig accepts both BOM and non-BOM heartbeat files.
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, TypeError) as exc:
            last = exc
            if attempt == attempts - 1:
                raise
            time.sleep(min(0.025 * 2**attempt, 0.4))
    raise RuntimeError(f"Local JSON read exhausted without result: {path}: {last}")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(.05 * 2**attempt, 1.0))


def evaluate_storage_trend(history: list[dict], c_free_bytes: int, checked_unix_s: float) -> dict:
    """Classify C-drive change without treating one transient spike as fatal."""
    samples = [
        {"checked_unix_s": float(row["checked_unix_s"]), "c_free_bytes": int(row["c_free_bytes"])}
        for row in history
        if checked_unix_s - C_ROLLING_WINDOW_SECONDS <= float(row.get("checked_unix_s", -1)) <= checked_unix_s
    ]
    previous = samples[-1] if samples else None
    interval_drop = max(0, int(previous["c_free_bytes"]) - c_free_bytes) if previous else 0
    transient = previous is not None and interval_drop >= C_ABNORMAL_DROP_BYTES
    samples.append({"checked_unix_s": checked_unix_s, "c_free_bytes": c_free_bytes})
    duration = max(0.0, checked_unix_s - samples[0]["checked_unix_s"]) if len(samples) > 1 else 0.0
    net_drop = max(0, int(samples[0]["c_free_bytes"]) - c_free_bytes) if len(samples) > 1 else 0
    deltas = [int(samples[index - 1]["c_free_bytes"]) - int(samples[index]["c_free_bytes"]) for index in range(1, len(samples))]
    meaningful = [delta for delta in deltas if abs(delta) >= C_MEANINGFUL_INTERVAL_BYTES]
    decline_intervals = sum(delta >= C_MEANINGFUL_INTERVAL_BYTES for delta in deltas)
    decline_fraction = decline_intervals / len(meaningful) if meaningful else 0.0
    drop_rate = net_drop / duration if duration > 0 else 0.0
    seconds_to_safe = (
        (c_free_bytes - C_SAFE_PAUSE_BYTES) / drop_rate
        if drop_rate > 0 and c_free_bytes > C_SAFE_PAUSE_BYTES
        else None
    )
    sustained = bool(
        duration >= C_SUSTAINED_MINIMUM_SECONDS
        and net_drop >= C_ABNORMAL_DROP_BYTES
        and decline_intervals >= C_MINIMUM_DECLINE_INTERVALS
        and decline_fraction >= C_MINIMUM_DECLINE_FRACTION
    )
    depletion_risk = bool(
        sustained and seconds_to_safe is not None and seconds_to_safe <= C_DEPLETION_RISK_HORIZON_SECONDS
    )
    return {
        "history": samples,
        "c_interval_drop_bytes": interval_drop,
        "abnormal_interval_drop_observed": transient,
        "rolling_window_seconds": C_ROLLING_WINDOW_SECONDS,
        "rolling_duration_seconds": duration,
        "rolling_net_drop_bytes": net_drop,
        "rolling_decline_intervals": decline_intervals,
        "rolling_meaningful_intervals": len(meaningful),
        "rolling_decline_fraction": decline_fraction,
        "rolling_drop_rate_bytes_per_second": drop_rate,
        "projected_seconds_to_5_gib": seconds_to_safe,
        "sustained_drop": sustained,
        "depletion_risk": depletion_risk,
        "depletion_projection_blocks_submission": depletion_risk and c_free_bytes < C_DEPLETION_PROJECTION_PAUSE_BELOW_BYTES,
        "depletion_projection_warning": depletion_risk and c_free_bytes >= C_DEPLETION_PROJECTION_PAUSE_BELOW_BYTES,
    }


def controlled_path_violations(configured_paths: dict[str, str | None]) -> dict[str, str | None]:
    return {
        name: value for name, value in configured_paths.items()
        if not value or Path(value).drive.upper() != "E:"
    }


def watchdog_health_reasons(evidence: dict, checked_unix_s: float, expected_owner: str | None) -> tuple[list[str], float]:
    """Validate heartbeat freshness with bounded clock/race tolerance."""
    reasons: list[str] = []
    age_s = checked_unix_s - float(evidence.get("checked_unix_s", 0.0))
    if age_s < -WATCHDOG_FUTURE_TOLERANCE_SECONDS or age_s > WATCHDOG_STALE_MAX_AGE_SECONDS:
        reasons.append("DEDICATED_STORAGE_WATCHDOG_STALE")
    if evidence.get("status") not in {"PASS", "WARNING"}:
        reasons.append("DEDICATED_STORAGE_WATCHDOG_NOT_HEALTHY")
    if expected_owner and str(evidence.get("owner_pid")) != expected_owner:
        reasons.append("DEDICATED_STORAGE_WATCHDOG_OWNER_MISMATCH")
    return reasons, age_s


def controlled_storage_snapshot() -> dict:
    """Measure storage and prove every supported mutable path is on E:.

    This check is deliberately independent of the PowerShell watchdog.  A
    failed gate prevents new submissions but never cancels an existing remote
    Earth Engine operation.
    """
    checked_unix_s = time.time()
    c_disk = shutil.disk_usage("C:\\")
    e_disk = shutil.disk_usage("E:\\")
    previous = None
    if RUNNER_STORAGE_GATE.exists():
        try:
            previous = read_json(RUNNER_STORAGE_GATE)
        except (OSError, ValueError, TypeError):
            previous = None
    previous_age_s = None
    if previous is not None:
        previous_age_s = checked_unix_s - float(previous.get("checked_unix_s", 0.0))
    previous_history = list(previous.get("c_samples", [])) if previous else []
    if previous and not previous_history and previous_age_s is not None and 0 <= previous_age_s <= C_ROLLING_WINDOW_SECONDS:
        previous_history = [{"checked_unix_s": previous.get("checked_unix_s"), "c_free_bytes": previous.get("c_free_bytes", c_disk.free)}]
    trend = evaluate_storage_trend(previous_history, int(c_disk.free), checked_unix_s)

    configured_paths = {name: os.environ.get(name) for name in CONTROLLED_STORAGE_ENV}
    configured_paths["PYTHON_TEMPFILE"] = tempfile.gettempdir()
    configured_paths["URBANCOOL_RUNTIME_ROOT"] = os.environ.get("URBANCOOL_RUNTIME_ROOT")
    invalid_paths = controlled_path_violations(configured_paths)
    stop_reasons = []
    if c_disk.free < C_EMERGENCY_PAUSE_BYTES:
        stop_reasons.append("C_FREE_BELOW_3_GIB_EMERGENCY_PAUSE")
    elif c_disk.free < C_SAFE_PAUSE_BYTES:
        stop_reasons.append("C_FREE_BELOW_5_GIB_SAFE_PAUSE")
    if e_disk.free < E_MINIMUM_BYTES:
        stop_reasons.append("E_FREE_BELOW_20_GIB_SAFE_PAUSE")
    if trend["depletion_projection_blocks_submission"]:
        stop_reasons.append("C_DEPLETION_PROJECTED_TO_SAFE_THRESHOLD")
    if invalid_paths:
        stop_reasons.append("CONTROLLED_TEMP_OR_CACHE_NOT_ON_E")
    if STORAGE_STOP.exists():
        stop_reasons.append("PERSISTENT_STORAGE_STOP_ACTIVE")
    watchdog_evidence = None
    watchdog_age_s = None
    if os.environ.get("URBANCOOL_STORAGE_WATCHDOG_REQUIRED") == "1":
        if STORAGE_WATCHDOG.exists():
            try:
                watchdog_evidence = read_json_local_retry(STORAGE_WATCHDOG)
                expected_owner = os.environ.get("URBANCOOL_STORAGE_WATCHDOG_OWNER_PID")
                heartbeat_reasons, watchdog_age_s = watchdog_health_reasons(
                    watchdog_evidence, checked_unix_s, expected_owner
                )
                stop_reasons.extend(heartbeat_reasons)
            except (OSError, ValueError, TypeError):
                stop_reasons.append("DEDICATED_STORAGE_WATCHDOG_UNREADABLE")
        else:
            stop_reasons.append("DEDICATED_STORAGE_WATCHDOG_MISSING")
    warning = c_disk.free < C_WARNING_BYTES
    snapshot = {
        "status": "STOP_SUBMISSION" if stop_reasons else ("WARNING" if warning or trend["abnormal_interval_drop_observed"] or trend["depletion_projection_warning"] else "PASS"),
        "checked_at_utc": now(), "checked_unix_s": checked_unix_s,
        "c_free_bytes": int(c_disk.free), "c_free_gib": c_disk.free / 1024**3,
        "e_free_bytes": int(e_disk.free), "e_free_gib": e_disk.free / 1024**3,
        "c_interval_drop_bytes": trend["c_interval_drop_bytes"], "previous_age_s": previous_age_s,
        "abnormal_interval_drop_observed": trend["abnormal_interval_drop_observed"],
        "rolling_window_seconds": trend["rolling_window_seconds"],
        "rolling_duration_seconds": trend["rolling_duration_seconds"],
        "rolling_net_drop_bytes": trend["rolling_net_drop_bytes"],
        "rolling_decline_intervals": trend["rolling_decline_intervals"],
        "rolling_meaningful_intervals": trend["rolling_meaningful_intervals"],
        "rolling_decline_fraction": trend["rolling_decline_fraction"],
        "rolling_drop_rate_bytes_per_second": trend["rolling_drop_rate_bytes_per_second"],
        "projected_seconds_to_5_gib": trend["projected_seconds_to_5_gib"],
        "sustained_drop": trend["sustained_drop"],
        "depletion_risk": trend["depletion_risk"],
        "depletion_projection_blocks_submission": trend["depletion_projection_blocks_submission"],
        "depletion_projection_warning": trend["depletion_projection_warning"],
        "c_depletion_projection_pause_below_gib": STORAGE_POLICY["c_depletion_projection_pause_below_gib"],
        "c_samples": trend["history"],
        "c_warning": warning, "stop_reasons": stop_reasons,
        "configured_paths": configured_paths, "invalid_paths": invalid_paths,
        "dedicated_watchdog_required": os.environ.get("URBANCOOL_STORAGE_WATCHDOG_REQUIRED") == "1",
        "dedicated_watchdog": watchdog_evidence,
        "dedicated_watchdog_age_s": watchdog_age_s if watchdog_evidence is not None else None,
        "canonical_policy_path": str(STORAGE_POLICY_PATH),
        "project_c_write_detected": False,
        "project_c_write_evidence": "Controlled UrbanCool runtime paths are on E:; no process attribution is inferred from free-space change alone.",
        "automatic_delete_performed": False, "pagefile_changed": False,
    }
    write_json(RUNNER_STORAGE_GATE, snapshot)
    return snapshot


def frozen_manifest() -> tuple[dict, str]:
    manifest = read_json(MANIFEST)
    protocol = read_json(PROTOCOL)
    manifest_hash = sha256(MANIFEST)
    canary = read_json(CANARY_MANIFEST)
    checks = {
        "manifest_protocol_hash": protocol.get("manifest_sha256") == manifest_hash == EXPECTED_MANIFEST,
        "master_hash": sha256(MASTER) == manifest.get("master_sha256") == EXPECTED_MASTER,
        "frozen": manifest.get("status") == "FROZEN_BEFORE_SUBMISSION",
        "task_count": len(manifest.get("tasks", [])) == manifest.get("authorized_remaining_tasks") == TOTAL_TASKS,
        "task_unique": len({task["task_key"] for task in manifest["tasks"]}) == TOTAL_TASKS,
        "row_count": sum(int(task["cell_count_contract"]) for task in manifest["tasks"]) == TOTAL_ROWS,
        "stage_counts": Counter(int(task["stage"]) for task in manifest["tasks"]) == Counter({1: 36, 2: 72, 3: 1896}),
        "batch_limit": max(Counter(int(task["batch_index"]) for task in manifest["tasks"]).values()) <= 100,
        "one_attempt": manifest.get("maximum_attempts_per_logical_task") == 1,
        "budget": float(manifest.get("additional_budget_eecu_s")) == FROZEN_MANIFEST_EECU,
        "attempt_ceiling": float(manifest.get("per_attempt_planning_ceiling_eecu_s")) == PER_ATTEMPT_EECU,
        "qa5": manifest.get("qa_profile") == "qa_5",
        "canary_hash": manifest.get("canary_manifest_sha256") == sha256(CANARY_MANIFEST),
        "canary_excluded": not ({task["task_key"] for task in manifest["tasks"]} & {task["task_key"] for task in canary["tasks"]}),
        "period": {int(task["year"]) for task in manifest["tasks"]} == {2022, 2023, 2024},
        "no_blind": all(int(task["year"]) < 2026 for task in manifest["tasks"]),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Frozen full-historical contract failed: {checks}")
    return manifest, manifest_hash


def stage3_attempt_scope_respected(state: dict) -> bool:
    """Allow only attempts owned by the pinned canonical Stage-3 overlay.

    Earlier Stage-1/2 authorization artifacts intentionally prohibit an
    automatic Stage-3 transition. Once the separately pinned active Stage-3
    tranche authorization exists, completed earlier tranche tasks are allowed
    as immutable terminal evidence while new attempts remain restricted to
    the exact active tranche scope.
    """
    stage3_tasks = [task for task in state["tasks"] if int(task["stage"]) == 3]
    if not STAGE3_TRANCHE1_AUTHORIZATION.exists():
        return all(int(task.get("attempts") or 0) == 0 for task in stage3_tasks)
    if sha256(STAGE3_TRANCHE1_AUTHORIZATION) != EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION:
        return False
    authorization = read_json(STAGE3_TRANCHE1_AUTHORIZATION)
    authorized_keys = set(authorization.get("authorized_task_keys", []))
    completed_prior_keys = set(authorization.get("checkpoint_completed_stage3_task_keys", []))
    if len(authorized_keys) != STAGE3_TRANCHE1_TASKS:
        return False
    earlier_complete = all(
        task.get("status") == "QC_COMPLETED"
        for task in state["tasks"] if int(task["stage"]) <= 2
    )
    if not earlier_complete:
        return all(int(task.get("attempts") or 0) == 0 for task in stage3_tasks)
    return all(
        (
            int(task.get("attempts") or 0) <= 1
            if task["task_key"] in authorized_keys
            else (
                task["task_key"] in completed_prior_keys
                and task.get("status") == "QC_COMPLETED"
                and int(task.get("attempts") or 0) == 1
            ) or (
                task["task_key"] not in completed_prior_keys
                and int(task.get("attempts") or 0) == 0
                and task.get("status") == "PENDING"
            )
        )
        for task in stage3_tasks
    )


def bounded_stage1_authorization(state: dict | None = None) -> dict | None:
    """Load and strictly validate the one-time Stage 1 evidence authority.

    The artifact is pinned by SHA-256 so changing a task key, budget, or gate
    term invalidates the authority.  The frozen 2,004-task manifest remains
    untouched; this artifact only narrows what the runner may submit.
    """
    if not BOUNDED_STAGE1_AUTHORIZATION.exists():
        return None
    authorization_hash = sha256(BOUNDED_STAGE1_AUTHORIZATION)
    authorization = read_json(BOUNDED_STAGE1_AUTHORIZATION)
    manifest, manifest_hash = frozen_manifest()
    authorized_keys = list(authorization.get("authorized_task_keys", []))
    completed_keys = list(authorization.get("checkpoint_completed_task_keys", []))
    stage1_keys = [task["task_key"] for task in manifest["tasks"] if int(task["stage"]) == 1]
    expected_authorized = [key for key in stage1_keys if key not in set(completed_keys)]
    checks = {
        "authorization_hash": authorization_hash == EXPECTED_BOUNDED_STAGE1_AUTHORIZATION,
        "status": authorization.get("status") == "APPROVED_BOUNDED_STAGE1",
        "manifest": authorization.get("manifest_sha256") == manifest_hash == EXPECTED_MANIFEST,
        "master": authorization.get("master_sha256") == EXPECTED_MASTER,
        "scope_count": authorization.get("authorized_task_count") == len(authorized_keys) == 33,
        "scope_unique": len(set(authorized_keys)) == 33,
        "scope_hash": authorization.get("authorized_task_keys_sha256") == hash_values(authorized_keys),
        "scope_exact": authorized_keys == expected_authorized,
        "checkpoint_completed": len(completed_keys) == 3 and set(completed_keys).isdisjoint(authorized_keys),
        "concurrency": authorization.get("concurrency") == 1,
        "one_attempt": authorization.get("maximum_attempts_per_task") == MAX_ATTEMPTS,
        "no_export_retry": authorization.get("automatic_export_retry") is False,
        "attempt_ceiling": float(authorization.get("per_attempt_planning_ceiling_eecu_s")) == PER_ATTEMPT_EECU,
        "incremental_budget": float(authorization.get("incremental_budget_eecu_s")) == BOUNDED_STAGE1_INCREMENTAL_BUDGET,
        "cumulative_ceiling": float(authorization.get("stage1_cumulative_ceiling_eecu_s")) == BOUNDED_STAGE1_CUMULATIVE_CEILING,
        "global_budget": float(authorization.get("global_budget_eecu_s")) == FROZEN_MANIFEST_EECU,
        "projection_formula_preserved": authorization.get("preserve_conservative_projection_formula") is True,
        "exception_narrow": authorization.get("allowed_gate_exception") == "FULL_RUN_CONSERVATIVE_PROJECTION_ONLY_DURING_BOUNDED_STAGE1",
        "stop_target": authorization.get("stop_at_stage1_qc_completed") == BOUNDED_STAGE1_TARGET_QC,
        "no_stage2": authorization.get("automatic_stage2_transition") is False and authorization.get("stage2_and_stage3_submission_authorized") is False,
        "other_gates_preserved": authorization.get("all_other_resource_qc_identity_storage_and_safety_gates_preserved") is True,
    }
    if state is not None:
        tasks = {task["task_key"]: task for task in state["tasks"]}
        stage1_complete = all(tasks[key]["status"] == "QC_COMPLETED" for key in stage1_keys)
        stage2_keys = {task["task_key"] for task in manifest["tasks"] if int(task["stage"]) == 2}
        checkpoint_eecu = sum(
            float(tasks[key].get("batch_eecu_usage_seconds") or 0.0) for key in completed_keys
            if tasks[key].get("remote_state") in TERMINAL
        )
        checks.update({
            "checkpoint_tasks_immutable": all(tasks[key]["status"] == "QC_COMPLETED" and tasks[key].get("attempts") == 1 for key in completed_keys),
            "checkpoint_eecu": math.isclose(checkpoint_eecu, float(authorization.get("checkpoint_terminal_eecu_s")), rel_tol=0.0, abs_tol=1e-9),
            "authorized_attempt_limit": all(int(tasks[key].get("attempts", 0)) <= 1 for key in authorized_keys),
            # Before Stage 1 passes, its narrow authority must remain the only
            # possible submission scope.  After 36/36 passes, later pinned
            # authorization overlays may own their exact scopes.  This keeps
            # the completed Stage 1 evidence validator usable in resource
            # summaries without letting its obsolete scope veto an explicitly
            # approved Stage 2 or canonical Stage-3 tranche.
            "post_stage1_scope_respected": (
                all(
                    int(task.get("attempts", 0)) == 0
                    for key, task in tasks.items() if key not in set(authorized_keys) | set(completed_keys)
                )
                if not stage1_complete
                else (
                    STAGE2_AUTHORIZATION.exists()
                    and all(int(tasks[key].get("attempts", 0)) <= 1 for key in stage2_keys)
                    and stage3_attempt_scope_respected(state)
                )
            ),
        })
    if not all(checks.values()):
        raise RuntimeError(f"Bounded Stage 1 authorization contract failed: {checks}")
    authorization["authorization_sha256"] = authorization_hash
    return authorization


def stage2_authorization(state: dict | None = None) -> dict:
    """Validate the immutable user-approved conditional Stage 2 overlay."""
    if not STAGE2_AUTHORIZATION.exists():
        raise RuntimeError("Stage 2 authorization artifact is missing")
    authorization_hash = sha256(STAGE2_AUTHORIZATION)
    authorization = read_json(STAGE2_AUTHORIZATION)
    manifest, manifest_hash = frozen_manifest()
    stage1_keys = [task["task_key"] for task in manifest["tasks"] if int(task["stage"]) == 1]
    stage2_keys = [task["task_key"] for task in manifest["tasks"] if int(task["stage"]) == 2]
    authorized_keys = list(authorization.get("authorized_task_keys", []))
    checks = {
        "authorization_hash": authorization_hash == EXPECTED_STAGE2_AUTHORIZATION,
        "status": authorization.get("status") == "APPROVED_CONDITIONAL_STAGE2",
        "manifest": authorization.get("manifest_sha256") == manifest_hash == EXPECTED_MANIFEST,
        "master": authorization.get("master_sha256") == EXPECTED_MASTER,
        "frozen_budget_preserved": float(authorization.get("frozen_manifest_original_budget_eecu_s")) == FROZEN_MANIFEST_EECU,
        "internal_budget": float(authorization.get("authorized_internal_total_budget_eecu_s")) == BASE_STAGE2_TOTAL_EECU,
        "checkpoint_count": authorization.get("checkpoint_qc_completed") == BOUNDED_STAGE1_TARGET_QC,
        "checkpoint_scope_hash": authorization.get("checkpoint_stage1_task_keys_sha256") == hash_values(stage1_keys),
        "checkpoint_eecu": math.isclose(float(authorization.get("checkpoint_terminal_eecu_s")), STAGE2_CHECKPOINT_EECU, rel_tol=0.0, abs_tol=1e-9),
        "scope_count": authorization.get("authorized_task_count") == len(authorized_keys) == 72,
        "scope_unique": len(set(authorized_keys)) == 72,
        "scope_hash": authorization.get("authorized_task_keys_sha256") == hash_values(authorized_keys),
        "scope_exact": authorized_keys == stage2_keys,
        "incremental_budget": float(authorization.get("incremental_stage2_budget_eecu_s")) == BASE_STAGE2_INCREMENTAL_BUDGET,
        "cumulative_ceiling": math.isclose(float(authorization.get("stage2_cumulative_ceiling_eecu_s")), STAGE2_CHECKPOINT_EECU + BASE_STAGE2_INCREMENTAL_BUDGET, rel_tol=0.0, abs_tol=1e-9),
        "attempt_ceiling": float(authorization.get("per_attempt_planning_ceiling_eecu_s")) == PER_ATTEMPT_EECU,
        "one_attempt": authorization.get("maximum_attempts_per_task") == MAX_ATTEMPTS,
        "no_export_retry": authorization.get("automatic_export_retry") is False,
        "concurrency": authorization.get("remote_concurrency") == 2,
        "sequential_local": authorization.get("local_download_pyarrow_qc_mode") == "SEQUENTIAL",
        "projection_preserved": authorization.get("preserve_conservative_projection_formula") is True,
        "quota_required": authorization.get("quota_verification_required_before_submission") is True,
        "stop_target": authorization.get("stop_at_total_qc_completed") == STAGE2_TARGET_QC,
        "stage3_locked": authorization.get("automatic_stage3_transition") is False and authorization.get("stage3_submission_authorized") is False,
        "science": authorization.get("c0_qa5_contract_preserved") is True,
        "no_blind": authorization.get("blind_2026_forbidden") is True,
    }
    if state is not None:
        tasks = {task["task_key"]: task for task in state["tasks"]}
        stage1_eecu = sum(float(tasks[key].get("batch_eecu_usage_seconds") or 0.0) for key in stage1_keys)
        checks.update({
            "stage1_immutable": all(tasks[key]["status"] == "QC_COMPLETED" and int(tasks[key].get("attempts", 0)) == 1 for key in stage1_keys),
            "stage1_eecu": math.isclose(stage1_eecu, STAGE2_CHECKPOINT_EECU, rel_tol=0.0, abs_tol=1e-9),
            "authorized_attempt_limit": all(int(tasks[key].get("attempts", 0)) <= 1 for key in authorized_keys),
            "stage3_scope_respected": stage3_attempt_scope_respected(state),
        })
    if not all(checks.values()):
        raise RuntimeError(f"Conditional Stage 2 authorization contract failed: {checks}")
    authorization["authorization_sha256"] = authorization_hash
    return authorization


def stage2_noncommercial_authorization() -> dict:
    """Validate the pinned user authorization for monitoring-unavailable Community Tier."""
    if not STAGE2_NONCOMMERCIAL_AUTHORIZATION.exists():
        raise RuntimeError("Stage 2 noncommercial bounded authorization artifact is missing")
    authorization_hash = sha256(STAGE2_NONCOMMERCIAL_AUTHORIZATION)
    authorization = read_json(STAGE2_NONCOMMERCIAL_AUTHORIZATION)
    manifest, manifest_hash = frozen_manifest()
    stage2_keys = [task["task_key"] for task in manifest["tasks"] if int(task["stage"]) == 2]
    initial_keys = list(authorization.get("initial_validation_task_keys", []))
    checks = {
        "authorization_hash": authorization_hash == EXPECTED_STAGE2_NONCOMMERCIAL_AUTHORIZATION,
        "status": authorization.get("status") == "APPROVED_NONCOMMERCIAL_MONITORING_UNAVAILABLE_STAGE2",
        "project": authorization.get("project") == PROJECT,
        "manifest": authorization.get("manifest_sha256") == manifest_hash == EXPECTED_MANIFEST,
        "master": authorization.get("master_sha256") == EXPECTED_MASTER,
        "existing_stage2_authorization": authorization.get("existing_stage2_authorization_sha256") == EXPECTED_STAGE2_AUTHORIZATION,
        "registration": authorization.get("required_registration_state") == "REGISTERED_NOT_COMMERCIALLY",
        "monthly_quota": float(authorization.get("required_monthly_quota_eecu_s", -1)) == COMMUNITY_MONTHLY_EECU_S,
        "usage_unknown": authorization.get("current_month_usage_eecu_s") is None and authorization.get("remaining_monthly_quota_eecu_s") is None,
        "billing_disabled": authorization.get("billing_must_remain_disabled") is True,
        "lower_bound_not_total": authorization.get("visible_batch_eecu_is_total_usage") is False,
        "initial_count": authorization.get("initial_validation_task_count") == len(initial_keys) == 2,
        "initial_exact": initial_keys == stage2_keys[:2],
        "initial_hash": authorization.get("initial_validation_task_keys_sha256") == hash_values(initial_keys),
        "barrier": authorization.get("no_additional_submission_until_initial_tasks_reconciled_and_qc_completed") is True,
        "serial_fallback": authorization.get("reduce_scheduler_concurrency_to_one_if_server_serializes_initial_tasks") is True,
        "stop_on_quota": authorization.get("stop_on_quota_http_403_429_or_restricted_mode_evidence") is True,
        "no_quota_retry": authorization.get("retry_export_on_quota_signal") is False,
        "scope": authorization.get("authorized_stage2_task_count") == len(stage2_keys) == 72,
        "concurrency_ceiling": authorization.get("remote_concurrency_ceiling") == 2,
        "sequential_local": authorization.get("local_download_pyarrow_qc_mode") == "SEQUENTIAL",
        "one_attempt": authorization.get("maximum_attempts_per_task") == MAX_ATTEMPTS,
        "no_export_retry": authorization.get("automatic_export_retry") is False,
        "attempt_ceiling": float(authorization.get("per_attempt_planning_ceiling_eecu_s", -1)) == PER_ATTEMPT_EECU,
        "total_budget": float(authorization.get("internal_total_budget_eecu_s", -1)) == BASE_STAGE2_TOTAL_EECU,
        "incremental_budget": float(authorization.get("incremental_stage2_budget_eecu_s", -1)) == BASE_STAGE2_INCREMENTAL_BUDGET,
        "cumulative_ceiling": math.isclose(float(authorization.get("stage2_cumulative_ceiling_eecu_s", -1)), STAGE2_CHECKPOINT_EECU + BASE_STAGE2_INCREMENTAL_BUDGET, rel_tol=0.0, abs_tol=1e-9),
        "stop_target": authorization.get("stop_at_total_qc_completed") == STAGE2_TARGET_QC,
        "stage3_locked": authorization.get("automatic_stage3_transition") is False and authorization.get("stage3_submission_authorized") is False,
        "no_blind": authorization.get("blind_2026_forbidden") is True,
        "limitation_accepted": authorization.get("user_authorized_monitoring_limitation") is True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Stage 2 noncommercial authorization contract failed: {checks}")
    authorization["authorization_sha256"] = authorization_hash
    return authorization


def stage2_resource_recovery_authorization(state: dict | None = None) -> dict:
    """Validate the pinned 15,000/500 EECU Stage 2 recovery overlay.

    The original Stage 2 and Community Tier authorization artifacts remain
    immutable.  This overlay raises only the effective internal resource
    ceilings after the 46-task reconciliation checkpoint; it does not widen
    task scope, attempts, concurrency, science, or quota claims.
    """
    if not STAGE2_RESOURCE_RECOVERY_AUTHORIZATION.exists():
        raise RuntimeError("Stage 2 resource recovery authorization artifact is missing")
    authorization_hash = sha256(STAGE2_RESOURCE_RECOVERY_AUTHORIZATION)
    authorization = read_json(STAGE2_RESOURCE_RECOVERY_AUTHORIZATION)
    manifest, manifest_hash = frozen_manifest()
    checks = {
        "authorization_hash": authorization_hash == EXPECTED_STAGE2_RESOURCE_RECOVERY_AUTHORIZATION,
        "status": authorization.get("status") == "APPROVED_STAGE2_RESOURCE_RECOVERY",
        "project": authorization.get("project") == PROJECT,
        "manifest": authorization.get("manifest_sha256") == manifest_hash == EXPECTED_MANIFEST,
        "master": authorization.get("master_sha256") == EXPECTED_MASTER,
        "base_stage2": authorization.get("base_stage2_authorization_sha256") == EXPECTED_STAGE2_AUTHORIZATION,
        "base_noncommercial": authorization.get("base_noncommercial_authorization_sha256") == EXPECTED_STAGE2_NONCOMMERCIAL_AUTHORIZATION,
        "strict_unknown": (
            authorization.get("strict_quota_status_at_recovery") == "LOCKED_QUOTA_NOT_FULLY_VERIFIED"
            and authorization.get("strict_monthly_usage_eecu_s") is None
            and authorization.get("strict_remaining_monthly_quota_eecu_s") is None
        ),
        "bounded_reverified": authorization.get("bounded_noncommercial_authorization_reverified") is True,
        "no_quota_error": authorization.get("quota_or_restricted_mode_error_count") == 0,
        "no_identity_error": (
            authorization.get("duplicate_operation_count") == 0
            and authorization.get("ambiguous_submission_count") == 0
        ),
        "no_science_error": authorization.get("failed_scientific_qc_count") == 0,
        "measured_max_accepted": authorization.get("projection_measurement_accepted") is True,
        "projection_preserved": authorization.get("preserve_conservative_projection_formula") is True,
        "base_total": float(authorization.get("previous_internal_total_budget_eecu_s", -1)) == BASE_STAGE2_TOTAL_EECU,
        "effective_total": float(authorization.get("effective_internal_total_budget_eecu_s", -1)) == PREVIOUS_STAGE3_TOTAL_EECU,
        "base_incremental": float(authorization.get("previous_incremental_stage2_budget_eecu_s", -1)) == BASE_STAGE2_INCREMENTAL_BUDGET,
        "effective_incremental": float(authorization.get("effective_incremental_stage2_budget_eecu_s", -1)) == STAGE2_INCREMENTAL_BUDGET,
        "checkpoint": math.isclose(float(authorization.get("original_stage2_checkpoint_eecu_s", -1)), STAGE2_CHECKPOINT_EECU, rel_tol=0.0, abs_tol=1e-9),
        "cumulative_ceiling": math.isclose(float(authorization.get("effective_stage2_cumulative_ceiling_eecu_s", -1)), STAGE2_CUMULATIVE_CEILING, rel_tol=0.0, abs_tol=1e-9),
        "concurrency": authorization.get("remote_concurrency_ceiling") == 2,
        "sequential_local": authorization.get("local_download_pyarrow_qc_mode") == "SEQUENTIAL",
        "one_attempt": authorization.get("maximum_attempts_per_task") == MAX_ATTEMPTS,
        "no_export_retry": authorization.get("automatic_export_retry") is False,
        "attempt_ceiling": float(authorization.get("per_attempt_planning_ceiling_eecu_s", -1)) == PER_ATTEMPT_EECU,
        "stop_target": authorization.get("stop_at_total_qc_completed") == STAGE2_TARGET_QC,
        "stage3_locked": authorization.get("automatic_stage3_transition") is False and authorization.get("stage3_submission_authorized") is False,
        "billing_disabled": authorization.get("billing_must_remain_disabled") is True,
        "no_blind": authorization.get("blind_2026_forbidden") is True,
        "no_reset": authorization.get("no_registry_manifest_or_accounting_reset") is True,
    }
    if state is not None:
        recovery_count = int(authorization.get("recovery_qc_completed_total", -1))
        recovery_tasks = sorted(state["tasks"], key=lambda task: int(task["execution_order"]))[:recovery_count]
        recovery_values = [float(task.get("batch_eecu_usage_seconds") or 0.0) for task in recovery_tasks]
        # This immutable overlay certifies the 46-task Stage-2 recovery
        # checkpoint.  Later Stage-3 attempts are governed by their own
        # pinned tranche authorization and resource gate; re-validating them
        # against the historical Stage-2 per-attempt ceiling couples the
        # stages and can abort an otherwise valid Stage-3 checkpoint save.
        recovery_attempted = [
            task for task in recovery_tasks
            if int(task.get("attempts") or 0) > 0
        ]
        checks.update({
            "recovery_count": recovery_count == 46 and len(recovery_tasks) == 46,
            "recovery_stage_counts": (
                sum(int(task["stage"]) == 1 for task in recovery_tasks) == 36
                and sum(int(task["stage"]) == 2 for task in recovery_tasks) == 10
            ),
            "recovery_all_qc": all(task.get("status") == "QC_COMPLETED" for task in recovery_tasks),
            "recovery_one_attempt": all(int(task.get("attempts") or 0) == 1 for task in recovery_tasks),
            "recovery_scope_hash": authorization.get("recovery_completed_task_keys_sha256") == hash_values(task["task_key"] for task in recovery_tasks),
            "recovery_eecu": math.isclose(sum(recovery_values), float(authorization.get("recovery_terminal_eecu_s", -1)), rel_tol=0.0, abs_tol=1e-9),
            "recovery_max": math.isclose(max(recovery_values), float(authorization.get("recovery_maximum_attempt_eecu_s", -1)), rel_tol=0.0, abs_tol=1e-9),
            "no_attempt_over_ceiling": all(float(task.get("batch_eecu_usage_seconds") or 0.0) <= PER_ATTEMPT_EECU for task in recovery_attempted),
            "no_duplicate_remote_ids": len([task.get("task_id") for task in recovery_attempted if task.get("task_id")]) == len({task.get("task_id") for task in recovery_attempted if task.get("task_id")}),
            "no_blocked_or_ambiguous": not any(task.get("status") in {"FAILED_BLOCKED", "SUBMISSION_AMBIGUOUS", "ASSET_RECONCILIATION_REQUIRED"} for task in state["tasks"]),
            "stage3_scope_respected": stage3_attempt_scope_respected(state),
        })
    if not all(checks.values()):
        raise RuntimeError(f"Stage 2 resource recovery authorization contract failed: {checks}")
    authorization["authorization_sha256"] = authorization_hash
    return authorization


def stage3_tranche1_authorization(state: dict | None = None) -> dict:
    """Validate the exact active 500-task canonical Stage-3 tranche-3 scope.

    The historical function name is retained so tranche 3 continues through
    the same reconciler, scheduler, QC and atomic checkpoint implementation.
    """
    if not STAGE3_TRANCHE1_AUTHORIZATION.exists():
        raise RuntimeError("Canonical Stage 3 tranche-3 authorization artifact is missing")
    authorization_hash = sha256(STAGE3_TRANCHE1_AUTHORIZATION)
    authorization = read_json(STAGE3_TRANCHE1_AUTHORIZATION)
    manifest, manifest_hash = frozen_manifest()
    manifest_stage3 = [task for task in manifest["tasks"] if int(task["stage"]) == 3]
    expected_prior_keys = [task["task_key"] for task in manifest_stage3[:400]]
    expected_keys = [task["task_key"] for task in manifest_stage3[400:400 + STAGE3_TRANCHE1_TASKS]]
    authorized_keys = list(authorization.get("authorized_task_keys", []))
    checks = {
        "authorization_hash": authorization_hash == EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION,
        "status": authorization.get("status") == "APPROVED_CANONICAL_STAGE3_TRANCHE3",
        "scope": authorization.get("scope") == "CURRENT_CANONICAL_STAGE3_TRANCHE3_ONLY",
        "project": authorization.get("project") == PROJECT,
        "architecture": authorization.get("execution_architecture") == "CANONICAL_ONE_LOGICAL_TASK_PER_PHYSICAL_EXPORT",
        "grouped_forbidden": authorization.get("grouped_export_production_forbidden") is True,
        "manifest": authorization.get("manifest_sha256") == manifest_hash == EXPECTED_MANIFEST,
        "master": authorization.get("master_sha256") == EXPECTED_MASTER == cached_sha256(MASTER),
        "scope_count": authorization.get("authorized_task_count") == len(authorized_keys) == STAGE3_TRANCHE1_TASKS,
        "scope_order": authorized_keys == expected_keys,
        "scope_hash": authorization.get("authorized_task_keys_sha256") == hash_values(authorized_keys),
        "prior_scope": (
            authorization.get("checkpoint_completed_stage3_task_keys") == expected_prior_keys
            and authorization.get("checkpoint_completed_stage3_task_keys_sha256") == hash_values(expected_prior_keys)
        ),
        "batch": authorization.get("authorized_batch_indices") == [7, 8, 9, 10, 11],
        "concurrency": authorization.get("remote_concurrency_ceiling") == 2,
        "sequential_local": authorization.get("local_download_pyarrow_qc_mode") == "SEQUENTIAL",
        "one_attempt": authorization.get("maximum_attempts_per_task") == MAX_ATTEMPTS,
        "no_export_retry": authorization.get("automatic_export_retry") is False and authorization.get("resubmission_forbidden") is True,
        "attempt_reserve": float(authorization.get("per_attempt_planning_reserve_eecu_s", -1)) == STAGE3_TRANCHE2_PER_ATTEMPT_RESERVE_EECU,
        "reserve_not_hard": authorization.get("planning_reserve_is_hard_attempt_limit") is False,
        "incremental_budget": float(authorization.get("incremental_stage3_tranche_budget_eecu_s", -1)) == STAGE3_TRANCHE1_INCREMENTAL_BUDGET,
        "historical_checkpoint": math.isclose(float(authorization.get("checkpoint_historical_terminal_eecu_s", -1)), STAGE3_TRANCHE1_CHECKPOINT_EECU, rel_tol=0.0, abs_tol=1e-9),
        "historical_ceiling": math.isclose(float(authorization.get("stage3_tranche_historical_cumulative_ceiling_eecu_s", -1)), STAGE3_TRANCHE1_CUMULATIVE_CEILING, rel_tol=0.0, abs_tol=1e-9),
        "total_budget": float(authorization.get("effective_internal_total_budget_eecu_s", -1)) == TOTAL_EECU,
        "projection_preserved": authorization.get("conservative_projection_formula_unchanged") is True,
        "registration": authorization.get("required_registration_state") == "REGISTERED_NOT_COMMERCIALLY",
        "monthly_quota": float(authorization.get("required_monthly_quota_eecu_s", -1)) == COMMUNITY_MONTHLY_EECU_S,
        "usage_unknown": authorization.get("strict_current_month_usage_eecu_s") is None and authorization.get("strict_remaining_monthly_quota_eecu_s") is None,
        "bounded_noncommercial": authorization.get("user_authorized_noncommercial_monitoring_unavailable") is True,
        "billing_disabled": authorization.get("billing_must_remain_disabled") is True,
        "stop_on_quota": authorization.get("stop_on_quota_http_403_429_or_restricted_mode_evidence") is True,
        "stop_target": authorization.get("stop_at_historical_qc_completed") == STAGE3_TRANCHE1_TARGET_QC and authorization.get("stop_at_tranche_qc_completed") == STAGE3_TRANCHE1_TASKS,
        "no_next_tranche": authorization.get("automatic_next_tranche_transition") is False and authorization.get("remaining_stage3_tasks_authorized") == 0,
        "milestones": tuple(authorization.get("checkpoint_report_milestones", [])) == STAGE3_TRANCHE1_MILESTONES,
        "runtime": authorization.get("maximum_runtime_minutes") == RECOVERY_MAX_RUNTIME_MINUTES and authorization.get("runtime_deadline_policy") == "FIRST_TRANCHE3_LAUNCH_PLUS_168_HOURS_NO_RESET_ON_RESUME" and authorization.get("runtime_safety_gate_disabled") is False,
        "restrictions": (
            authorization.get("frozen_manifest_mutation_forbidden") is True
            and authorization.get("scientific_graph_mutation_forbidden") is True
            and authorization.get("master_dataset_mutation_forbidden") is True
            and authorization.get("annual_2025_mutation_forbidden") is True
            and authorization.get("blind_2026_forbidden") is True
            and authorization.get("model_training_forbidden") is True
            and authorization.get("phase19_forbidden") is True
        ),
    }
    if state is not None:
        by_key = {task["task_key"]: task for task in state["tasks"]}
        stage1 = [task for task in state["tasks"] if int(task["stage"]) == 1]
        stage2 = [task for task in state["tasks"] if int(task["stage"]) == 2]
        prior_stage3 = [by_key[key] for key in expected_prior_keys]
        stage3_after = [task for task in state["tasks"] if int(task["stage"]) == 3 and task["task_key"] not in set(authorized_keys) | set(expected_prior_keys)]
        checkpoint_values = [terminal_eecu(task) for task in stage1 + stage2 + prior_stage3]
        checks.update({
            "stage12_count": len(stage1) == 36 and len(stage2) == 72,
            "stage12_complete": all(task["status"] == "QC_COMPLETED" and int(task.get("attempts") or 0) == 1 for task in stage1 + stage2),
            "checkpoint_completed": all(task["status"] == "QC_COMPLETED" and int(task.get("attempts") or 0) == 1 for task in stage1 + stage2 + prior_stage3),
            "checkpoint_accounting": all(value is not None for value in checkpoint_values) and math.isclose(sum(float(value) for value in checkpoint_values), STAGE3_TRANCHE1_CHECKPOINT_EECU, rel_tol=0.0, abs_tol=1e-9),
            "scope_identity": all(key in by_key and int(by_key[key]["stage"]) == 3 and int(by_key[key]["batch_index"]) in {7, 8, 9, 10, 11} for key in authorized_keys),
            "outside_scope_pristine": all(task["status"] == "PENDING" and int(task.get("attempts") or 0) == 0 for task in stage3_after),
        })
    if not all(checks.values()):
        raise RuntimeError(f"Canonical Stage 3 tranche-3 authorization contract failed: {checks}")
    authorization["authorization_sha256"] = authorization_hash
    return authorization


def stage3_tranche2_resource_recovery_authorization(state: dict | None = None) -> dict:
    """Return the pinned tranche-3 resource contract (compatibility name)."""
    base = stage3_tranche1_authorization(state)
    checks = {
        "authorization_hash": base["authorization_sha256"] == EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION,
        "effective_budget": float(base.get("incremental_stage3_tranche_budget_eecu_s", -1)) == STAGE3_TRANCHE1_INCREMENTAL_BUDGET,
        "effective_total": float(base.get("effective_internal_total_budget_eecu_s", -1)) == TOTAL_EECU,
        "effective_ceiling": math.isclose(float(base.get("stage3_tranche_historical_cumulative_ceiling_eecu_s", -1)), STAGE3_TRANCHE1_CUMULATIVE_CEILING, rel_tol=0.0, abs_tol=1e-9),
        "planning_reserve": float(base.get("per_attempt_planning_reserve_eecu_s", -1)) == STAGE3_TRANCHE2_PER_ATTEMPT_RESERVE_EECU,
        "reserve_not_hard_limit": base.get("planning_reserve_is_hard_attempt_limit") is False,
        "projection_preserved": base.get("conservative_projection_formula_unchanged") is True,
        "concurrency": base.get("remote_concurrency_ceiling") == 2,
        "one_attempt": base.get("maximum_attempts_per_task") == MAX_ATTEMPTS,
        "no_retry": base.get("automatic_export_retry") is False and base.get("resubmission_forbidden") is True,
        "runtime_safety": base.get("runtime_safety_gate_disabled") is False,
        "stop_target": base.get("stop_at_tranche_qc_completed") == STAGE3_TRANCHE1_TASKS and base.get("stop_at_historical_qc_completed") == STAGE3_TRANCHE1_TARGET_QC,
        "next_tranche_locked": base.get("automatic_next_tranche_transition") is False and base.get("remaining_stage3_tasks_authorized") == 0,
        "billing_disabled": base.get("billing_must_remain_disabled") is True,
    }
    launcher_hash = os.environ.get("URBANCOOL_STAGE3_TRANCHE3_AUTHORIZATION_SHA256")
    if launcher_hash is not None:
        checks["launcher_authorization_hash"] = launcher_hash == base["authorization_sha256"]
    if not all(checks.values()):
        raise RuntimeError(f"Stage 3 tranche-3 resource authorization contract failed: {checks}")
    effective = dict(base)
    effective.update({
        "base_authorization_sha256": base["authorization_sha256"],
        "resource_recovery_authorization_sha256": base["authorization_sha256"],
        "incremental_stage3_tranche_budget_eecu_s": STAGE3_TRANCHE1_INCREMENTAL_BUDGET,
        "stage3_tranche_historical_cumulative_ceiling_eecu_s": STAGE3_TRANCHE1_CUMULATIVE_CEILING,
        "effective_internal_total_budget_eecu_s": TOTAL_EECU,
        "per_attempt_planning_ceiling_eecu_s": STAGE3_TRANCHE2_PER_ATTEMPT_RESERVE_EECU,
    })
    return effective


def stage3_runtime_recovery_authorization(max_runtime_minutes: int, state: dict | None = None) -> dict | None:
    """Validate the user-approved 168-hour envelope for active tranche 3.

    The normal 720-minute safety limit remains the default.  A larger value
    requires both a pinned overlay and a launcher-provided hash, so invoking
    the Python worker directly cannot silently bypass the wrapper guard.
    """
    if max_runtime_minutes < 1 or max_runtime_minutes > RECOVERY_MAX_RUNTIME_MINUTES:
        raise RuntimeError(
            f"Runtime envelope must be between 1 and {RECOVERY_MAX_RUNTIME_MINUTES} minutes"
        )
    if max_runtime_minutes <= DEFAULT_MAX_RUNTIME_MINUTES:
        return None
    authorization = stage3_tranche1_authorization(state)
    effective_authorization = stage3_tranche2_resource_recovery_authorization(state)
    authorization_hash = authorization["authorization_sha256"]
    launcher_hash = os.environ.get("URBANCOOL_RUNTIME_RECOVERY_AUTHORIZATION_SHA256")
    checks = {
        "authorization_hash": authorization_hash == EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION,
        "launcher_hash": launcher_hash == EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION,
        "status": authorization.get("status") == "APPROVED_CANONICAL_STAGE3_TRANCHE3",
        "project": authorization.get("project") == PROJECT,
        "task_count": authorization.get("authorized_task_count") == STAGE3_TRANCHE1_TASKS,
        "batches": authorization.get("authorized_batch_indices") == [7, 8, 9, 10, 11],
        "recovery_limit": authorization.get("maximum_runtime_minutes") == RECOVERY_MAX_RUNTIME_MINUTES,
        "requested_limit": max_runtime_minutes <= int(authorization.get("maximum_runtime_minutes", 0)),
        "safety_preserved": authorization.get("runtime_safety_gate_disabled") is False,
        "concurrency": authorization.get("remote_concurrency_ceiling") == 2,
        "one_attempt": authorization.get("maximum_attempts_per_task") == MAX_ATTEMPTS,
        "no_retry": authorization.get("automatic_export_retry") is False,
        "tranche_budget": float(effective_authorization.get("incremental_stage3_tranche_budget_eecu_s", -1)) == STAGE3_TRANCHE1_INCREMENTAL_BUDGET,
        "total_budget": float(effective_authorization.get("effective_internal_total_budget_eecu_s", -1)) == TOTAL_EECU,
        "stop_target": authorization.get("stop_at_tranche_qc_completed") == STAGE3_TRANCHE1_TASKS and authorization.get("stop_at_historical_qc_completed") == STAGE3_TRANCHE1_TARGET_QC,
        "no_next_tranche": authorization.get("automatic_next_tranche_transition") is False and authorization.get("remaining_stage3_tasks_authorized") == 0,
        "restrictions": (
            authorization.get("frozen_manifest_mutation_forbidden") is True
            and authorization.get("scientific_graph_mutation_forbidden") is True
            and authorization.get("blind_2026_forbidden") is True
            and authorization.get("model_training_forbidden") is True
            and authorization.get("phase19_forbidden") is True
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Stage 3 tranche-3 runtime authorization contract failed: {checks}")
    return authorization


def stage3_resource_gate_recovery_authorization(state: dict | None = None) -> dict:
    if not STAGE3_RESOURCE_GATE_RECOVERY_AUTHORIZATION.exists():
        raise RuntimeError("Stage 3 resource-gate recovery authorization is missing")
    authorization_hash = sha256(STAGE3_RESOURCE_GATE_RECOVERY_AUTHORIZATION)
    authorization = read_json(STAGE3_RESOURCE_GATE_RECOVERY_AUTHORIZATION)
    prior_session = OUT / "historical_stage3_runtime_limit_recovery_session.json"
    checks = {
        "authorization_hash": authorization_hash == EXPECTED_STAGE3_RESOURCE_GATE_RECOVERY_AUTHORIZATION,
        "status": authorization.get("status") == "APPROVED_STAGE3_TRANCHE1_RESOURCE_GATE_RECOVERY",
        "project": authorization.get("project") == PROJECT,
        "scope": authorization.get("scope") == "CURRENT_CANONICAL_STAGE3_TRANCHE1_ONLY",
        "base_stage3": authorization.get("base_stage3_tranche1_authorization_sha256") == EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION,
        "base_runtime": authorization.get("base_runtime_recovery_authorization_sha256") == EXPECTED_STAGE3_RUNTIME_RECOVERY_AUTHORIZATION,
        "prior_session": (
            prior_session.exists()
            and authorization.get("prior_runtime_session_sha256") == sha256(prior_session)
            and authorization.get("prior_runtime_session_status") == "CONSUMED"
        ),
        "root_cause": (
            authorization.get("root_cause", {}).get("actual_failed_gate") == "STAGE3_QUOTA_EVIDENCE_FRESHNESS"
            and authorization.get("root_cause", {}).get("resource_budget_violation") is False
            and authorization.get("root_cause", {}).get("pause_state_misclassified") is True
        ),
        "quota_refresh": (
            STAGE3_QUOTA_RUNTIME_REFRESH.exists()
            and authorization.get("runtime_quota_refresh_sha256_at_authorization") == sha256(STAGE3_QUOTA_RUNTIME_REFRESH)
            and authorization.get("cloud_monitoring_query_authorized") is False
        ),
        "runtime": (
            authorization.get("maximum_runtime_minutes") == RECOVERY_MAX_RUNTIME_MINUTES
            and authorization.get("runtime_safety_gate_disabled") is False
            and authorization.get("runtime_continuation_sessions_authorized") == 1
        ),
        "scope_count": authorization.get("authorized_task_count") == STAGE3_TRANCHE1_TASKS,
        "batch": authorization.get("authorized_batch_index") == 3,
        "budget": (
            float(authorization.get("incremental_stage3_tranche_budget_eecu_s", -1)) == STAGE3_TRANCHE1_INCREMENTAL_BUDGET
            and float(authorization.get("effective_internal_total_budget_eecu_s", -1)) == TOTAL_EECU
            and float(authorization.get("per_attempt_planning_ceiling_eecu_s", -1)) == PER_ATTEMPT_EECU
        ),
        "execution": (
            authorization.get("remote_concurrency_ceiling") == 2
            and authorization.get("maximum_attempts_per_task") == MAX_ATTEMPTS
            and authorization.get("automatic_export_retry") is False
            and authorization.get("preserve_conservative_projection_formula") is True
        ),
        "stop": (
            authorization.get("stop_at_tranche_qc_completed") == STAGE3_TRANCHE1_TASKS
            and authorization.get("stop_at_historical_qc_completed") == STAGE3_TRANCHE1_TARGET_QC
            and authorization.get("automatic_next_tranche_transition") is False
            and authorization.get("remaining_stage3_tasks_authorized") == 0
        ),
        "restrictions": (
            authorization.get("frozen_manifest_mutation_forbidden") is True
            and authorization.get("scientific_graph_mutation_forbidden") is True
            and authorization.get("billing_enablement_forbidden") is True
            and authorization.get("blind_2026_forbidden") is True
            and authorization.get("model_training_forbidden") is True
            and authorization.get("phase19_forbidden") is True
        ),
    }
    if state is not None:
        snapshot = stage3_tranche1_snapshot(state)
        checks.update({
            "checkpoint_progress": snapshot["qc_completed_authorized_tasks"] == authorization.get("checkpoint_tranche_qc_completed"),
            "checkpoint_active": snapshot["active_authorized_tasks"] == authorization.get("active_operation_count_after_reconciliation") == 0,
            "checkpoint_accounting": math.isclose(
                float(snapshot["current_historical_terminal_eecu_s"]),
                float(authorization.get("checkpoint_historical_terminal_eecu_s", -1)),
                rel_tol=0.0, abs_tol=1e-9,
            ),
            "no_missing_eecu": snapshot["terminal_attempts_missing_eecu"] == authorization.get("terminal_attempts_missing_eecu") == 0,
        })
    if not all(checks.values()):
        raise RuntimeError(f"Stage 3 resource-gate recovery authorization contract failed: {checks}")
    authorization["authorization_sha256"] = authorization_hash
    return authorization


def stage2_quota_verification(require_fresh: bool = True) -> dict:
    """Validate strict quota evidence or the separately authorized Community path.

    The Community path never relabels unknown Monitoring usage as verified and
    never changes the strict ``quota_gate_pass`` result.
    """
    if not STAGE2_QUOTA_VERIFICATION.exists():
        raise RuntimeError("Stage 2 quota verification artifact is missing")
    evidence = read_json(STAGE2_QUOTA_VERIFICATION)
    checked = datetime.fromisoformat(str(evidence.get("checked_at_utc", "")).replace("Z", "+00:00"))
    age_s = (datetime.now(timezone.utc) - checked).total_seconds()
    strict_checks = {
        "status": evidence.get("status") == "PASS_QUOTA_VERIFIED",
        "project": evidence.get("project") == PROJECT,
        "registration": evidence.get("registration_pass") is True,
        "monitoring": evidence.get("completed_usage", {}).get("access", {}).get("ok") is True,
        "monthly_headroom": evidence.get("monthly_headroom_pass") is True,
        "quota_api": evidence.get("quota_api_pass") is True,
        "gate": evidence.get("quota_gate_pass") is True,
        "stage2_budget": float(evidence.get("stage2_incremental_budget_eecu_s", -1)) == BASE_STAGE2_INCREMENTAL_BUDGET,
        "fresh": (not require_fresh) or (0 <= age_s <= STAGE2_QUOTA_MAX_AGE_SECONDS),
        "read_only": evidence.get("earth_engine_task_submitted") is False,
    }
    evidence["verification_age_s"] = age_s
    if all(strict_checks.values()):
        evidence["runner_checks"] = strict_checks
        evidence["runner_authorization_mode"] = "STRICT_QUOTA_VERIFIED"
        return evidence

    authorization = stage2_noncommercial_authorization()
    bounded = evidence.get("noncommercial_bounded_authorization_evidence", {})
    operations = evidence.get("visible_batch_operation_usage_lower_bound", {})
    daily_cap = evidence.get("effective_daily_eecu_cap_s")
    noncommercial_checks = {
        "strict_status_preserved": evidence.get("status") == "LOCKED_QUOTA_NOT_FULLY_VERIFIED" and evidence.get("quota_gate_pass") is False,
        "project": evidence.get("project") == PROJECT,
        "registration": evidence.get("project_config", {}).get("registrationState") == "REGISTERED_NOT_COMMERCIALLY" and evidence.get("registration_pass") is True,
        "community_quota": float(evidence.get("effective_monthly_quota_eecu_s", -1)) == COMMUNITY_MONTHLY_EECU_S,
        "tier": evidence.get("selected_noncommercial_tier") == "COMMUNITY_INFERRED_FROM_EFFECTIVE_MONTHLY_QUOTA",
        "quota_api": evidence.get("quota_api_pass") is True,
        "monitoring_unknown": bounded.get("monitoring_usage_unknown") is True and bounded.get("current_month_usage_eecu_s") is None and bounded.get("remaining_monthly_quota_eecu_s") is None,
        "monitoring_billing_limitation": bounded.get("monitoring_unavailable_because_billing") is True,
        "lower_bound_not_total": bounded.get("visible_batch_eecu_is_lower_bound_only") is True and operations.get("authoritative_current_month_total") is False,
        "daily_cap": bounded.get("daily_cap_allows_bounded_stage2") is True and daily_cap is not None,
        "no_exhaustion_signal": bounded.get("quota_exhaustion_evidence_detected") is False and operations.get("quota_or_restricted_mode_failure_count") == 0,
        "no_remote_active": operations.get("active_or_queued_tasks") == 0,
        "bounded_gate": bounded.get("status") == "ELIGIBLE_NONCOMMERCIAL_MONITORING_UNAVAILABLE" and bounded.get("gate_pass") is True,
        "concurrency_contract": (
            evidence.get("project_specific_concurrency_status") == "PROJECT_SPECIFIC_CONCURRENCY_UNKNOWN"
            and bounded.get("project_specific_concurrency_unknown") is True
            and bounded.get("documented_scheduling_reference") == 2
        ),
        "stage2_budget": float(evidence.get("stage2_incremental_budget_eecu_s", -1)) == BASE_STAGE2_INCREMENTAL_BUDGET,
        "fresh": (not require_fresh) or (0 <= age_s <= STAGE2_QUOTA_MAX_AGE_SECONDS),
        "read_only": evidence.get("earth_engine_task_submitted") is False,
        "authorization": authorization.get("authorization_sha256") == EXPECTED_STAGE2_NONCOMMERCIAL_AUTHORIZATION,
    }
    evidence["strict_runner_checks"] = strict_checks
    evidence["runner_checks"] = noncommercial_checks
    if not all(noncommercial_checks.values()):
        raise RuntimeError(
            "Stage 2 quota verification is locked or stale under both strict and "
            f"noncommercial contracts: strict={strict_checks}; noncommercial={noncommercial_checks}; "
            f"blockers={evidence.get('blockers')}"
        )
    evidence["runner_authorization_mode"] = "AUTHORIZED_NONCOMMERCIAL_MONITORING_UNAVAILABLE"
    return evidence


class Stage3QuotaGateError(RuntimeError):
    """Typed fail-closed quota gate used by the runner and supervisor evidence."""

    def __init__(self, code: str, message: str, operands: dict):
        super().__init__(message)
        self.code = code
        self.operands = operands


def _stage3_quota_failure_code(
    noncommercial: dict, refresh_checks: dict
) -> str:
    if (
        noncommercial.get("no_exhaustion_signal") is False
        or refresh_checks.get("no_quota_signal") is False
    ):
        return "QUOTA_EXHAUSTION_OR_RESTRICTED"
    authorization_keys = {
        "scope", "required_budget", "project", "registration", "quota_api",
        "read_only", "authorization", "community_quota", "tier",
        "monitoring_unknown", "monitoring_billing_limitation", "daily_cap",
        "bounded_gate", "concurrency_contract",
    }
    refresh_authorization_keys = {
        "available", "project", "scope", "authorization", "base_evidence",
        "registration", "monthly_quota", "daily_cap_present",
        "monitoring_not_requeried", "strict_usage_unknown", "read_only",
    }
    if any(noncommercial.get(key) is False for key in authorization_keys):
        return "QUOTA_AUTHORIZATION_FAILURE"
    if any(refresh_checks.get(key) is False for key in refresh_authorization_keys):
        return "QUOTA_AUTHORIZATION_FAILURE"
    non_fresh = {key: value for key, value in noncommercial.items() if key != "fresh"}
    refresh_non_fresh = {key: value for key, value in refresh_checks.items() if key != "fresh"}
    if (
        noncommercial.get("fresh") is False
        and refresh_checks.get("fresh") is False
        and all(non_fresh.values())
        and all(refresh_non_fresh.values())
    ):
        return "QUOTA_EVIDENCE_STALE"
    return "QUOTA_GATE_UNKNOWN"


def stage3_quota_verification(require_fresh: bool = True) -> dict:
    """Validate Stage-3 tranche quota evidence without claiming unknown usage."""
    authorization = stage3_tranche2_resource_recovery_authorization()
    if not STAGE3_QUOTA_VERIFICATION.exists():
        raise RuntimeError("Stage 3 quota verification artifact is missing")
    evidence = read_json(STAGE3_QUOTA_VERIFICATION)
    checked = datetime.fromisoformat(str(evidence.get("checked_at_utc", "")).replace("Z", "+00:00"))
    age_s = (datetime.now(timezone.utc) - checked).total_seconds()
    refresh = None
    refresh_checks = {"available": False}
    if STAGE3_QUOTA_RUNTIME_REFRESH.exists():
        refresh = read_json(STAGE3_QUOTA_RUNTIME_REFRESH)
        try:
            refresh_checked = datetime.fromisoformat(
                str(refresh.get("checked_at_utc", "")).replace("Z", "+00:00")
            )
            refresh_age_s = (datetime.now(timezone.utc) - refresh_checked).total_seconds()
        except (TypeError, ValueError):
            refresh_age_s = float("inf")
        refresh_checks = {
            "available": True,
            "status": refresh.get("status") == "PASS_STAGE3_NONCOMMERCIAL_RUNTIME_REFRESH",
            "project": refresh.get("project") == PROJECT,
            "scope": refresh.get("authorization_scope") == "STAGE3_TRANCHE3",
            "authorization": refresh.get("stage3_authorization_sha256") == EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION,
            "base_evidence": (
                refresh.get("base_quota_evidence_sha256") == EXPECTED_STAGE3_QUOTA_BASE_EVIDENCE
                and sha256(STAGE3_QUOTA_VERIFICATION) == EXPECTED_STAGE3_QUOTA_BASE_EVIDENCE
            ),
            "registration": refresh.get("registration_state") == "REGISTERED_NOT_COMMERCIALLY",
            "monthly_quota": float(refresh.get("effective_monthly_quota_eecu_s", -1)) == COMMUNITY_MONTHLY_EECU_S,
            "daily_cap_present": refresh.get("effective_daily_eecu_cap_s") is not None,
            "monitoring_not_requeried": refresh.get("cloud_monitoring_query_performed") is False,
            "strict_usage_unknown": (
                refresh.get("strict_current_month_usage_eecu_s") is None
                and refresh.get("strict_remaining_monthly_quota_eecu_s") is None
            ),
            "no_quota_signal": refresh.get("quota_or_restricted_mode_failure_count") == 0,
            "remote_identity": (
                refresh.get("hidden_operation_count") == 0
                and refresh.get("duplicate_operation_count") == 0
                and refresh.get("ambiguous_operation_count") == 0
            ),
            "active_within_concurrency": int(refresh.get("active_or_queued_operation_count", 99)) <= 2,
            "active_all_known": refresh.get("all_active_operations_known") is True,
            "read_only": refresh.get("earth_engine_task_submitted") is False,
            "fresh": (not require_fresh) or (0 <= refresh_age_s <= STAGE2_QUOTA_MAX_AGE_SECONDS),
        }
        refresh["verification_age_s"] = refresh_age_s
    effective_fresh = (0 <= age_s <= STAGE2_QUOTA_MAX_AGE_SECONDS) or all(refresh_checks.values())
    bounded = evidence.get("noncommercial_bounded_authorization_evidence", {})
    operations = evidence.get("visible_batch_operation_usage_lower_bound", {})
    common = {
        "scope": refresh is not None and refresh.get("authorization_scope") == "STAGE3_TRANCHE3",
        "required_budget": float(authorization.get("incremental_stage3_tranche_budget_eecu_s", -1)) == STAGE3_TRANCHE1_INCREMENTAL_BUDGET,
        "project": evidence.get("project") == PROJECT,
        "registration": evidence.get("project_config", {}).get("registrationState") == "REGISTERED_NOT_COMMERCIALLY" and evidence.get("registration_pass") is True,
        "quota_api": evidence.get("quota_api_pass") is True,
        "fresh": (not require_fresh) or effective_fresh,
        "read_only": evidence.get("earth_engine_task_submitted") is False,
        "authorization": authorization.get("authorization_sha256") == EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION,
    }
    strict = {
        **common,
        "status": evidence.get("status") == "PASS_QUOTA_VERIFIED",
        "monitoring": evidence.get("completed_usage", {}).get("access", {}).get("ok") is True,
        "monthly_headroom": evidence.get("monthly_headroom_pass") is True,
        "gate": evidence.get("quota_gate_pass") is True,
    }
    evidence["verification_age_s"] = age_s
    evidence["runtime_refresh"] = refresh
    evidence["runtime_refresh_checks"] = refresh_checks
    if all(strict.values()):
        evidence["runner_checks"] = strict
        evidence["runner_authorization_mode"] = "STRICT_QUOTA_VERIFIED"
        return evidence
    noncommercial = {
        **common,
        "strict_status_preserved": evidence.get("status") == "LOCKED_QUOTA_NOT_FULLY_VERIFIED" and evidence.get("quota_gate_pass") is False,
        "community_quota": float(evidence.get("effective_monthly_quota_eecu_s", -1)) == COMMUNITY_MONTHLY_EECU_S,
        "tier": evidence.get("selected_noncommercial_tier") == "COMMUNITY_INFERRED_FROM_EFFECTIVE_MONTHLY_QUOTA",
        "monitoring_unknown": bounded.get("monitoring_usage_unknown") is True and bounded.get("current_month_usage_eecu_s") is None and bounded.get("remaining_monthly_quota_eecu_s") is None,
        "monitoring_billing_limitation": bounded.get("monitoring_unavailable_because_billing") is True,
        "lower_bound_not_total": bounded.get("visible_batch_eecu_is_lower_bound_only") is True and operations.get("authoritative_current_month_total") is False,
        "daily_cap": bounded.get("daily_cap_allows_bounded_stage2") is True and evidence.get("effective_daily_eecu_cap_s") is not None,
        "no_exhaustion_signal": bounded.get("quota_exhaustion_evidence_detected") is False and operations.get("quota_or_restricted_mode_failure_count") == 0,
        "bounded_gate": bounded.get("status") == "ELIGIBLE_NONCOMMERCIAL_MONITORING_UNAVAILABLE" and bounded.get("gate_pass") is True,
        "concurrency_contract": (
            evidence.get("project_specific_concurrency_status") == "PROJECT_SPECIFIC_CONCURRENCY_UNKNOWN"
            and bounded.get("project_specific_concurrency_unknown") is True
            and bounded.get("documented_scheduling_reference") == 2
        ),
    }
    evidence["strict_runner_checks"] = strict
    evidence["runner_checks"] = noncommercial
    if not all(noncommercial.values()):
        code = _stage3_quota_failure_code(noncommercial, refresh_checks)
        raise Stage3QuotaGateError(
            code,
            "Stage 3 quota verification failed its bounded Community contract "
            f"({code})",
            {
                "strict": strict,
                "noncommercial": noncommercial,
                "runtime_refresh": refresh_checks,
                "base_evidence_age_s": age_s,
                "runtime_refresh_age_s": (
                    refresh.get("verification_age_s") if refresh is not None else None
                ),
            },
        )
    evidence["runner_authorization_mode"] = "AUTHORIZED_NONCOMMERCIAL_MONITORING_UNAVAILABLE"
    return evidence


def maybe_refresh_stage3_quota_evidence(state: dict, force_if_stale: bool = False) -> dict:
    """Refresh at 20h using the canonical live probe, without restarting."""
    try:
        current = read_json(STAGE3_QUOTA_RUNTIME_REFRESH)
        checked = datetime.fromisoformat(
            str(current.get("checked_at_utc", "")).replace("Z", "+00:00")
        )
        age_s = (datetime.now(timezone.utc) - checked).total_seconds()
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        age_s = float("inf")
    checked_now = now()
    if not force_if_stale and age_s < STAGE3_QUOTA_PROACTIVE_REFRESH_SECONDS:
        result = {
            "status": "ACTIVE_NOT_DUE",
            "checked_at_utc": checked_now,
            "evidence_age_s": age_s,
            "threshold_seconds": STAGE3_QUOTA_PROACTIVE_REFRESH_SECONDS,
            "seconds_until_due": max(
                0.0, STAGE3_QUOTA_PROACTIVE_REFRESH_SECONDS - age_s
            ),
            "canonical_live_refresh_performed": False,
        }
        state["stage3_proactive_quota_refresh"] = result
        return result

    # Validate every non-fresh operand before making the live read-only probe.
    # This makes stale evidence recoverable while auth/quota/unknown failures
    # remain hard stops.
    stage3_quota_verification(require_fresh=False)
    report = stage3_quota_refresh.refresh_runtime_quota()
    if report.get("status") != "PASS_STAGE3_NONCOMMERCIAL_RUNTIME_REFRESH":
        # Re-read the persisted report so the typed error includes the exact
        # live failure category and operands.
        stage3_quota_verification(require_fresh=True)
        raise Stage3QuotaGateError(
            "QUOTA_GATE_UNKNOWN", "Canonical quota refresh returned a non-PASS status", report
        )
    verified = stage3_quota_verification(require_fresh=True)
    state["last_proactive_quota_refresh"] = {
        "status": report["status"],
        "checked_at_utc": report["checked_at_utc"],
        "trigger_age_s": age_s,
        "threshold_seconds": STAGE3_QUOTA_PROACTIVE_REFRESH_SECONDS,
        "cloud_monitoring_query_performed": False,
    }
    state["stage3_proactive_quota_refresh"] = {
        "status": "REFRESHED_PASS",
        "checked_at_utc": checked_now,
        "evidence_age_s_before_refresh": age_s,
        "threshold_seconds": STAGE3_QUOTA_PROACTIVE_REFRESH_SECONDS,
        "seconds_until_due": STAGE3_QUOTA_PROACTIVE_REFRESH_SECONDS,
        "canonical_live_refresh_performed": True,
        "refreshed_evidence_checked_at_utc": report["checked_at_utc"],
    }
    save(state)
    return {"status": "REFRESHED", "age_s": age_s, "evidence": verified}


def quota_stop_signal(value: object) -> bool:
    """Identify a server-side quota/restricted-mode stop without retrying export."""
    message = str(value or "").lower()
    return any(token in message for token in QUOTA_STOP_TOKENS)


def stage2_initial_validation(state: dict, update: bool = False) -> dict:
    """Enforce and record the two-task Community Tier scheduling barrier."""
    authorization = stage2_noncommercial_authorization()
    initial_keys = list(authorization["initial_validation_task_keys"])
    by_key = {task["task_key"]: task for task in state["tasks"]}
    tasks = [by_key[key] for key in initial_keys]
    previous = dict(state.get("stage2_noncommercial_initial_validation") or {})
    running = sum(task.get("remote_state") == "RUNNING" for task in tasks)
    ready = sum(task.get("remote_state") == "READY" for task in tasks)
    observed_max_running = max(int(previous.get("observed_max_running", 0)), running)
    saw_running_with_ready = bool(previous.get("saw_running_with_ready") or (running >= 1 and ready >= 1))
    both_qc = all(
        task.get("status") == "QC_COMPLETED"
        and task.get("remote_state") == "COMPLETED"
        and int(task.get("attempts") or 0) == 1
        for task in tasks
    )
    quota_failures = [
        {"task_key": task["task_key"], "error": task.get("error")}
        for task in tasks if quota_stop_signal(task.get("error"))
    ]
    if quota_failures:
        status = "FAILED_QUOTA_OR_RESTRICTED_MODE"
    elif both_qc:
        status = "PASS"
    elif any(int(task.get("attempts") or 0) > 0 for task in tasks):
        status = "IN_PROGRESS"
    else:
        status = "NOT_STARTED"
    effective_concurrency = 1 if both_qc and observed_max_running < 2 and saw_running_with_ready else 2
    snapshot = {
        "status": status,
        "updated_at_utc": now(),
        "authorization_sha256": authorization["authorization_sha256"],
        "task_keys": initial_keys,
        "tasks": [
            {
                "task_key": task["task_key"], "status": task.get("status"),
                "remote_state": task.get("remote_state"), "attempts": task.get("attempts"),
                "task_id": task.get("task_id"), "error": task.get("error"),
            }
            for task in tasks
        ],
        "observed_max_running": observed_max_running,
        "saw_running_with_ready": saw_running_with_ready,
        "project_specific_concurrency": None,
        "project_specific_concurrency_status": "PROJECT_SPECIFIC_CONCURRENCY_UNKNOWN",
        "documented_scheduling_reference": 2,
        "effective_scheduler_concurrency": effective_concurrency,
        "quota_failures": quota_failures,
        "additional_stage2_submission_unlocked": both_qc and not quota_failures,
    }
    if update:
        history = list(previous.get("observation_history", []))
        signature = (status, running, ready, observed_max_running, saw_running_with_ready)
        if list(signature) != previous.get("last_observation_signature"):
            history.append({
                "observed_at_utc": now(), "status": status,
                "running": running, "ready": ready,
                "observed_max_running": observed_max_running,
                "saw_running_with_ready": saw_running_with_ready,
            })
        snapshot["observation_history"] = history
        snapshot["last_observation_signature"] = list(signature)
        state["stage2_noncommercial_initial_validation"] = snapshot
    else:
        snapshot["observation_history"] = list(previous.get("observation_history", []))
        snapshot["last_observation_signature"] = previous.get("last_observation_signature")
    return snapshot


def initialize() -> None:
    ee.Initialize(project=PROJECT)


def asset_exists(asset_id: str) -> bool:
    try:
        # This is a read-only collision guard. Use the bounded transport
        # retry policy so DNS/network loss is classified before any export
        # submission intent can be created.
        read_only_retry(ee.data.getAsset, asset_id)
        return True
    except ee.EEException as exc:
        message = str(exc).lower()
        if "not found" in message or "does not exist" in message:
            return False
        raise


def task_template(source: dict) -> dict:
    keep = (
        "task_key", "year", "month", "chunk_index", "cell_count_contract", "cell_ids", "cell_ids_sha256",
        "analysis_geometry_hashes_sha256", "analysis_geometry_areas_sha256", "stage", "stage_name", "batch_index",
        "execution_order", "destination_asset_id", "description", "qa_contracts", "selection_profile",
    )
    task = {key: source[key] for key in keep}
    task.update({
        "asset_id": source["destination_asset_id"], "status": "PENDING", "attempts": 0, "task_id": None,
        "remote_state": None, "batch_eecu_usage_seconds": None, "attempt_history": [], "error": None,
        "download_path": None, "download_sha256": None, "download_bytes": None, "row_count": None,
    })
    return task


def prepare_state() -> dict:
    manifest, manifest_hash = frozen_manifest()
    if STATE.exists():
        state = read_json(STATE)
        if state.get("manifest_sha256") != manifest_hash or len(state.get("tasks", [])) != TOTAL_TASKS:
            raise RuntimeError("Existing full-historical state belongs to another manifest")
        return state
    state = {
        "status": "PREPARED_NOT_SUBMITTED", "created_at_utc": now(), "updated_at_utc": now(),
        "project": PROJECT, "manifest_sha256": manifest_hash, "master_sha256": EXPECTED_MASTER,
        "tasks": [task_template(source) for source in manifest["tasks"]],
        "stage_gates": {"1": "NOT_RUN", "2": "LOCKED", "3": "LOCKED"},
        "blind_2026_accessed": False, "completed_canary_tasks_reused": 12,
    }
    save(state)
    return state


def terminal_eecu(task: dict) -> float | None:
    if task.get("remote_state") not in TERMINAL:
        return None
    value = task.get("batch_eecu_usage_seconds")
    return None if value is None else float(value)


def baseline_eecu() -> list[float]:
    state = read_json(CANARY_STATE)
    values = [terminal_eecu(task) for task in state["tasks"]]
    if len(values) != 12 or any(value is None for value in values):
        raise RuntimeError("Historical canary EECU evidence is incomplete")
    return [float(value) for value in values]


def projection(state: dict) -> dict:
    new_terminal = [task for task in state["tasks"] if task.get("remote_state") in TERMINAL]
    new_values = [terminal_eecu(task) for task in new_terminal if terminal_eecu(task) is not None]
    sample = baseline_eecu() + new_values
    used = float(sum(new_values))
    remaining = sum(task["status"] != "QC_COMPLETED" for task in state["tasks"])
    mean = statistics.mean(sample)
    deviation = statistics.stdev(sample) if len(sample) > 1 else 0.0
    low = float(np.quantile(sample, .10))
    central = float(np.quantile(sample, .50))
    high = float(np.quantile(sample, .90))
    conservative = max(max(sample), high, mean + 2 * deviation)
    return {
        "sample_tasks": len(sample), "new_terminal_tasks": len(new_values), "remaining_tasks": remaining,
        "used_additional_eecu_s": used, "remaining_authorized_eecu_s": TOTAL_EECU - used,
        "unit_low_eecu_s": low, "unit_central_eecu_s": central, "unit_high_eecu_s": high,
        "unit_conservative_eecu_s": conservative,
        "projected_low_total_eecu_s": used + remaining * low,
        "projected_central_total_eecu_s": used + remaining * central,
        "projected_high_total_eecu_s": used + remaining * high,
        "projected_conservative_total_eecu_s": used + remaining * conservative,
    }


def bounded_stage1_snapshot(state: dict, prospective: int = 0) -> dict | None:
    authorization = bounded_stage1_authorization(state)
    if authorization is None:
        return None
    authorized_keys = set(authorization["authorized_task_keys"])
    tasks = [task for task in state["tasks"] if task["task_key"] in authorized_keys]
    terminal = [task for task in tasks if task.get("remote_state") in TERMINAL]
    terminal_values = [terminal_eecu(task) for task in terminal if terminal_eecu(task) is not None]
    active = [task for task in tasks if task.get("remote_state") in ACTIVE]
    remaining = sum(task["status"] != "QC_COMPLETED" for task in tasks)
    full_projection = projection(state)
    additional_used = float(sum(terminal_values))
    active_reserve = (len(active) + prospective) * PER_ATTEMPT_EECU
    projected_additional = additional_used + remaining * float(full_projection["unit_conservative_eecu_s"])
    checkpoint_eecu = float(authorization["checkpoint_terminal_eecu_s"])
    return {
        "status": "ACTIVE_BOUNDED_STAGE1" if remaining else "COMPLETE_AWAITING_APPROVAL",
        "authorization_sha256": authorization["authorization_sha256"],
        "authorized_tasks": len(tasks),
        "qc_completed_authorized_tasks": sum(task["status"] == "QC_COMPLETED" for task in tasks),
        "remaining_authorized_tasks": remaining,
        "active_authorized_tasks": len(active),
        "terminal_attempts_missing_eecu": len(terminal) - len(terminal_values),
        "additional_eecu_used_s": additional_used,
        "incremental_budget_eecu_s": BOUNDED_STAGE1_INCREMENTAL_BUDGET,
        "incremental_remaining_eecu_s": BOUNDED_STAGE1_INCREMENTAL_BUDGET - additional_used,
        "prospective_active_reserve_eecu_s": active_reserve,
        "headroom_after_reserve_eecu_s": BOUNDED_STAGE1_INCREMENTAL_BUDGET - additional_used - active_reserve,
        "projected_additional_eecu_s": projected_additional,
        "unit_conservative_eecu_s": full_projection["unit_conservative_eecu_s"],
        "checkpoint_eecu_s": checkpoint_eecu,
        "projected_stage1_cumulative_eecu_s": checkpoint_eecu + projected_additional,
        "stage1_cumulative_ceiling_eecu_s": BOUNDED_STAGE1_CUMULATIVE_CEILING,
        "full_run_conservative_projection_eecu_s": full_projection["projected_conservative_total_eecu_s"],
        "full_run_projection_exception_active": full_projection["projected_conservative_total_eecu_s"] > TOTAL_EECU and remaining > 0,
    }


def stage2_snapshot(state: dict, prospective: int = 0) -> dict:
    authorization = stage2_authorization(state)
    recovery_authorization = stage2_resource_recovery_authorization(state)
    authorized_keys = set(authorization["authorized_task_keys"])
    tasks = [task for task in state["tasks"] if task["task_key"] in authorized_keys]
    terminal = [task for task in tasks if task.get("remote_state") in TERMINAL]
    terminal_values = [terminal_eecu(task) for task in terminal if terminal_eecu(task) is not None]
    active = [task for task in tasks if task.get("remote_state") in ACTIVE]
    remaining = sum(task["status"] != "QC_COMPLETED" for task in tasks)
    full_projection = projection(state)
    stage2_used = float(sum(terminal_values))
    active_reserve = (len(active) + prospective) * PER_ATTEMPT_EECU
    projected_stage2 = stage2_used + remaining * float(full_projection["unit_conservative_eecu_s"])
    return {
        "status": "ACTIVE_CONDITIONAL_STAGE2" if remaining else "COMPLETE_AWAITING_APPROVAL",
        "authorization_sha256": authorization["authorization_sha256"],
        "resource_recovery_authorization_sha256": recovery_authorization["authorization_sha256"],
        "authorized_tasks": len(tasks),
        "qc_completed_authorized_tasks": sum(task["status"] == "QC_COMPLETED" for task in tasks),
        "remaining_authorized_tasks": remaining,
        "active_authorized_tasks": len(active),
        "terminal_attempts_missing_eecu": len(terminal) - len(terminal_values),
        "stage2_eecu_used_s": stage2_used,
        "incremental_budget_eecu_s": STAGE2_INCREMENTAL_BUDGET,
        "incremental_remaining_eecu_s": STAGE2_INCREMENTAL_BUDGET - stage2_used,
        "prospective_active_reserve_eecu_s": active_reserve,
        "headroom_after_reserve_eecu_s": STAGE2_INCREMENTAL_BUDGET - stage2_used - active_reserve,
        "projected_stage2_eecu_s": projected_stage2,
        "unit_conservative_eecu_s": full_projection["unit_conservative_eecu_s"],
        "checkpoint_eecu_s": STAGE2_CHECKPOINT_EECU,
        "projected_cumulative_eecu_s": STAGE2_CHECKPOINT_EECU + projected_stage2,
        "cumulative_ceiling_eecu_s": STAGE2_CUMULATIVE_CEILING,
        "internal_total_budget_eecu_s": PREVIOUS_STAGE3_TOTAL_EECU,
        "full_run_conservative_projection_eecu_s": full_projection["projected_conservative_total_eecu_s"],
    }


def non_historical_evidence_eecu() -> dict:
    """Return canary/pilot accounting exactly once, separate from Historical Full."""
    canary = read_json(CANARY_USAGE)
    original = read_json(ORIGINAL_PILOT_LEDGER)
    lineage = read_json(LINEAGE_PILOT_LEDGER)
    canary_eecu = float(canary["cumulative_terminal_eecu_s"])
    original_eecu = float(original["cumulative_terminal_eecu_s"])
    lineage_new_eecu = float(lineage["new_terminal_eecu_s"])
    if not math.isclose(float(lineage["failed_pilot_preserved_eecu_s"]), original_eecu, rel_tol=0.0, abs_tol=1e-9):
        raise RuntimeError("Pilot accounting would double-count or lose the preserved original pilot")
    return {
        "historical_canary_eecu_s": canary_eecu,
        "original_optimization_pilot_eecu_s": original_eecu,
        "corrected_lineage_pilot_new_eecu_s": lineage_new_eecu,
        "total_non_historical_evidence_eecu_s": canary_eecu + original_eecu + lineage_new_eecu,
    }


def stage3_tranche1_snapshot(state: dict, prospective: int = 0) -> dict:
    authorization = stage3_tranche2_resource_recovery_authorization(state)
    authorized_keys = set(authorization["authorized_task_keys"])
    tasks = [task for task in state["tasks"] if task["task_key"] in authorized_keys]
    terminal = [task for task in tasks if task.get("remote_state") in TERMINAL]
    terminal_values = [terminal_eecu(task) for task in terminal if terminal_eecu(task) is not None]
    active = [task for task in tasks if task.get("remote_state") in ACTIVE]
    remaining = sum(task["status"] != "QC_COMPLETED" for task in tasks)
    full_projection = projection(state)
    tranche_used = float(sum(terminal_values))
    active_reserve = (len(active) + prospective) * STAGE3_TRANCHE2_PER_ATTEMPT_RESERVE_EECU
    projected_tranche = tranche_used + remaining * float(full_projection["unit_conservative_eecu_s"])
    other = non_historical_evidence_eecu()
    historical_terminal = float(full_projection["used_additional_eecu_s"])
    prior_global = STAGE3_TRANCHE1_CHECKPOINT_EECU + other["total_non_historical_evidence_eecu_s"]
    return {
        "status": "ACTIVE_CANONICAL_STAGE3_TRANCHE3" if remaining else "COMPLETE_AWAITING_APPROVAL",
        "authorization_sha256": authorization["authorization_sha256"],
        "base_authorization_sha256": authorization["base_authorization_sha256"],
        "resource_recovery_authorization_sha256": authorization["resource_recovery_authorization_sha256"],
        "authorized_tasks": len(tasks),
        "qc_completed_authorized_tasks": sum(task["status"] == "QC_COMPLETED" for task in tasks),
        "remaining_authorized_tasks": remaining,
        "active_authorized_tasks": len(active),
        "terminal_attempts_missing_eecu": len(terminal) - len(terminal_values),
        "tranche_eecu_used_s": tranche_used,
        "incremental_budget_eecu_s": STAGE3_TRANCHE1_INCREMENTAL_BUDGET,
        "incremental_remaining_eecu_s": STAGE3_TRANCHE1_INCREMENTAL_BUDGET - tranche_used,
        "prospective_active_reserve_eecu_s": active_reserve,
        "headroom_after_reserve_eecu_s": STAGE3_TRANCHE1_INCREMENTAL_BUDGET - tranche_used - active_reserve,
        "projected_tranche_eecu_s": projected_tranche,
        "unit_conservative_eecu_s": full_projection["unit_conservative_eecu_s"],
        "checkpoint_historical_eecu_s": STAGE3_TRANCHE1_CHECKPOINT_EECU,
        "current_historical_terminal_eecu_s": historical_terminal,
        "projected_historical_cumulative_eecu_s": STAGE3_TRANCHE1_CHECKPOINT_EECU + projected_tranche,
        "historical_cumulative_ceiling_eecu_s": STAGE3_TRANCHE1_CUMULATIVE_CEILING,
        "non_historical_evidence": other,
        "checkpoint_all_prior_evidence_eecu_s": prior_global,
        "projected_all_evidence_cumulative_eecu_s": prior_global + projected_tranche,
        "effective_internal_total_budget_eecu_s": TOTAL_EECU,
        "per_attempt_planning_reserve_eecu_s": STAGE3_TRANCHE2_PER_ATTEMPT_RESERVE_EECU,
        "planning_reserve_is_hard_attempt_limit": False,
        "full_run_conservative_projection_historical_only_eecu_s": full_projection["projected_conservative_total_eecu_s"],
        "full_run_conservative_projection_all_evidence_eecu_s": full_projection["projected_conservative_total_eecu_s"] + other["total_non_historical_evidence_eecu_s"],
        "checkpoint_milestones": list(STAGE3_TRANCHE1_MILESTONES),
    }


def usage_summary(state: dict, include_authorization_snapshots: bool = True) -> dict:
    terminal = [task for task in state["tasks"] if task.get("remote_state") in TERMINAL]
    active = [task for task in state["tasks"] if task.get("remote_state") in ACTIVE]
    values = [terminal_eecu(task) for task in terminal if terminal_eecu(task) is not None]
    result = {
        "status": "HISTORICAL_FULL_RESOURCE_ACCOUNTING", "updated_at_utc": now(),
        "logical_tasks_authorized": TOTAL_TASKS, "attempt_limit_per_task": 1,
        "attempts_submitted": sum(len(task.get("attempt_history", [])) for task in state["tasks"]),
        "logical_tasks_submitted": sum(task.get("attempts", 0) > 0 for task in state["tasks"]),
        "terminal_attempts": len(terminal), "active_attempts": len(active),
        "terminal_attempts_missing_eecu": sum(terminal_eecu(task) is None for task in terminal),
        "cumulative_terminal_eecu_s": float(sum(values)), "remaining_eecu_s": TOTAL_EECU - float(sum(values)),
        "maximum_attempt_eecu_s": float(max(values, default=0.0)), "total_authorized_eecu_s": TOTAL_EECU,
        "per_attempt_planning_ceiling_eecu_s": STAGE3_TRANCHE2_PER_ATTEMPT_RESERVE_EECU,
        "frozen_manifest_per_attempt_planning_ceiling_eecu_s": PER_ATTEMPT_EECU,
        "planning_reserve_is_hard_attempt_limit": False,
        "projection": projection(state),
        "logical_statuses": dict(Counter(task["status"] for task in state["tasks"])),
        "hard_runtime_cutoff_available": False,
    }
    if include_authorization_snapshots and BOUNDED_STAGE1_AUTHORIZATION.exists():
        result["bounded_stage1"] = bounded_stage1_snapshot(state)
    if include_authorization_snapshots and STAGE2_AUTHORIZATION.exists():
        result["conditional_stage2"] = stage2_snapshot(state)
    if include_authorization_snapshots and STAGE3_TRANCHE1_AUTHORIZATION.exists() and all(
        task["status"] == "QC_COMPLETED" for task in state["tasks"] if int(task["stage"]) <= 2
    ):
        snapshot = stage3_tranche1_snapshot(state)
        result["canonical_stage3_tranche1"] = snapshot  # compatibility alias
        result["canonical_stage3_tranche2"] = snapshot  # compatibility alias
        result["canonical_stage3_tranche3"] = snapshot
    return result


def save(state: dict) -> None:
    state["updated_at_utc"] = now()
    # Evaluate every authorization/accounting contract before replacing any
    # checkpoint.  Previously STATE and REGISTRY were replaced first; an
    # exception while constructing USAGE could therefore leave a mixed-age
    # snapshot that looked active after the process had already stopped.
    usage = usage_summary(state)
    registry = {
        "status": state["status"], "updated_at_utc": state["updated_at_utc"],
        "manifest_sha256": state["manifest_sha256"], "tasks": state["tasks"],
    }
    write_json(STATE, state)
    write_json(REGISTRY, registry)
    write_json(USAGE, usage)


@contextmanager
def execution_lock(command: str):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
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
            raise RuntimeError(f"Another full-historical runner owns the execution lock: {owner}") from exc
        write_json(LOCK_OWNER, {"pid": os.getpid(), "host": socket.gethostname(), "command": command, "acquired_at_utc": now()})
        yield
    finally:
        if acquired:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            if LOCK_OWNER.exists():
                LOCK_OWNER.unlink()
        stream.close()


def retryable(exc: Exception) -> bool:
    # ``http.client.IncompleteRead`` is the concrete failure raised when a
    # chunked Earth Engine download closes early.  Its message contains only
    # byte counts (not one of the generic connection tokens), so classifying
    # by text alone turns a transient read interruption into a runner crash.
    return isinstance(exc, IncompleteRead) or any(
        token in str(exc).lower() for token in TRANSIENT_TOKENS
    )


def read_only_retry(function, *args, maximum_calls: int = READ_ONLY_MAXIMUM_CALLS, **kwargs):
    last = None
    for attempt in range(maximum_calls):
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            last = exc
            if not retryable(exc) or attempt + 1 == maximum_calls:
                raise
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(last)


def pause_for_exhausted_transient_read(state: dict, exc: Exception, phase: str) -> bool:
    """Checkpoint a safe pause after bounded read-only API retries are exhausted.

    This never retries, starts, or otherwise mutates an Earth Engine export. It
    only prevents a temporary DNS/network outage from becoming an unclassified
    runner crash after ``read_only_retry`` has exhausted its bounded attempts.
    """
    if not retryable(exc):
        return False
    state.update(
        status="PAUSED_TRANSIENT_API_UNAVAILABLE",
        blocker={
            "reason": "READ_ONLY_EARTH_ENGINE_API_TRANSIENT_RETRIES_EXHAUSTED",
            "phase": phase,
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "read_only_calls_attempted": READ_ONLY_MAXIMUM_CALLS,
            "export_retry_performed": False,
            "safe_resume_requires_remote_reconciliation": True,
        },
    )
    save(state)
    return True


def matching_remote(description: str, task_list: list[dict] | None = None) -> list[dict]:
    records = task_list if task_list is not None else read_only_retry(ee.data.getTaskList)
    return [record for record in records if str(record.get("description") or "") == description]


def collection_for(task: dict) -> ee.FeatureCollection:
    return scientific.collection_for_task(
        task, row_kind=ROW_KIND, research_status="UNAPPROVED_HISTORICAL_FULL_DIAGNOSTIC"
    )


def normalize_earth_engine_all_null_columns(path: Path) -> tuple[dict, list[str]]:
    """Materialize value columns EE omits when every property is null.

    Earth Engine table downloads omit a property from the CSV schema when it
    is null for every feature.  A missing temperature column is scientifically
    equivalent to an all-null column only when its independently exported
    valid-area support is present, numeric, and exactly zero for every row.
    The original download is retained beside the normalized CSV.
    """
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
    added: list[str] = []
    failures: list[str] = []
    for value_column, support_column in ALL_NULL_VALUE_SUPPORT_COLUMNS.items():
        if value_column in frame.columns:
            continue
        if support_column not in frame.columns:
            failures.append(
                f"cannot materialize omitted {value_column}: missing support column {support_column}"
            )
            continue
        support_text = frame[support_column].astype(str).str.strip()
        support = pd.to_numeric(support_text, errors="coerce")
        invalid_numeric = support_text.ne("") & support.isna()
        if invalid_numeric.any():
            failures.append(
                f"cannot materialize omitted {value_column}: non-numeric {support_column}"
            )
            continue
        if support.fillna(0).abs().gt(1e-9).any():
            failures.append(
                f"cannot materialize omitted {value_column}: {support_column} is not uniformly zero"
            )
            continue
        added.append(value_column)

    backup = path.with_name(f"{path.stem}.earthengine-original{path.suffix}")
    evidence = {
        "applied": False,
        "reason": None,
        "added_columns": [],
        "source_sha256": sha256(path),
        "source_bytes": path.stat().st_size,
        "source_backup_path": None,
    }
    if failures:
        return evidence, failures
    if not added:
        if backup.exists():
            original_columns = set(pd.read_csv(backup, nrows=0).columns)
            previously_added = [
                column for column in ALL_NULL_VALUE_SUPPORT_COLUMNS
                if column in frame.columns and column not in original_columns
            ]
            if previously_added:
                evidence.update({
                    "applied": True,
                    "reason": "EARTH_ENGINE_OMITTED_ALL_NULL_PROPERTIES_WITH_ZERO_VALID_AREA",
                    "added_columns": previously_added,
                    "source_sha256": sha256(backup),
                    "source_bytes": backup.stat().st_size,
                    "source_backup_path": str(backup.relative_to(ROOT)) if backup.is_relative_to(ROOT) else str(backup),
                    "normalized_sha256": sha256(path),
                    "normalized_bytes": path.stat().st_size,
                })
        return evidence, []

    if backup.exists() and sha256(backup) != evidence["source_sha256"]:
        return evidence, [f"Earth Engine source backup conflicts with current download: {backup}"]
    if not backup.exists():
        shutil.copy2(path, backup)
    for column in added:
        frame[column] = ""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)
    try:
        backup_reference = str(backup.relative_to(ROOT))
    except ValueError:
        backup_reference = str(backup)
    evidence.update({
        "applied": True,
        "reason": "EARTH_ENGINE_OMITTED_ALL_NULL_PROPERTIES_WITH_ZERO_VALID_AREA",
        "added_columns": added,
        "source_backup_path": backup_reference,
        "normalized_sha256": sha256(path),
        "normalized_bytes": path.stat().st_size,
    })
    return evidence, []


def validate_download(task: dict, path: Path) -> list[str]:
    failures = scientific.validate_download(task, path, expected_row_kind=ROW_KIND)
    if failures:
        return failures
    frame = pd.read_csv(path, low_memory=False)
    order = {cell_id: index for index, cell_id in enumerate(task["cell_ids"])}
    frame["_order"] = frame.cell_id.astype(str).map(order)
    frame = frame.sort_values("_order")
    if hash_values(frame.analysis_geometry_hash.astype(str)) != task["analysis_geometry_hashes_sha256"]:
        failures.append("analysis geometry hash aggregate mismatch")
    return failures


def terminal_qc_evidence_failures(task: dict, *, verify_checksum: bool = False) -> list[str]:
    """Validate durable terminal evidence without rerunning scientific QC.

    The scheduler calls this lightweight contract check for already terminal
    tasks.  Full file hashing is deliberately opt-in so an independent audit
    can revalidate bytes without making every scheduler loop hash every prior
    artifact.  New Earth Engine outputs still pass through
    :func:`download_and_qc` and the complete scientific validator exactly once.
    """
    failures: list[str] = []
    if task.get("status") != "QC_COMPLETED":
        return failures
    task_key = str(task.get("task_key") or "UNKNOWN")
    task_id = task.get("task_id")
    if task.get("remote_state") != "COMPLETED":
        failures.append(f"{task_key}: terminal remote_state is not COMPLETED")
    if int(task.get("attempts") or 0) != 1 or not task_id:
        failures.append(f"{task_key}: terminal attempt identity is incomplete")
    history = task.get("attempt_history") or []
    if len(history) != 1 or history[0].get("task_id") != task_id:
        failures.append(f"{task_key}: terminal attempt history is inconsistent")
    try:
        eecu = float(task.get("batch_eecu_usage_seconds"))
        if not math.isfinite(eecu) or eecu < 0:
            raise ValueError
    except (TypeError, ValueError):
        failures.append(f"{task_key}: terminal EECU accounting is invalid")
    if not task.get("qc_completed_at_utc"):
        failures.append(f"{task_key}: QC completion timestamp is missing")
    try:
        if int(task.get("row_count")) != int(task.get("cell_count_contract")):
            failures.append(f"{task_key}: terminal row-count evidence is inconsistent")
    except (TypeError, ValueError):
        failures.append(f"{task_key}: terminal row-count evidence is invalid")

    relative = task.get("download_path")
    recorded_hash = str(task.get("download_sha256") or "").upper()
    if not relative:
        failures.append(f"{task_key}: terminal download path is missing")
        return failures
    path = (ROOT / str(relative)).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError:
        failures.append(f"{task_key}: terminal download path escapes the project root")
        return failures
    if not path.is_file():
        failures.append(f"{task_key}: terminal artifact is missing")
        return failures
    try:
        if path.stat().st_size != int(task.get("download_bytes")):
            failures.append(f"{task_key}: terminal artifact byte count is inconsistent")
    except (TypeError, ValueError):
        failures.append(f"{task_key}: terminal artifact byte count is invalid")
    if len(recorded_hash) != 64 or any(character not in "0123456789ABCDEF" for character in recorded_hash):
        failures.append(f"{task_key}: terminal checksum evidence is invalid")
    elif verify_checksum and sha256(path) != recorded_hash:
        failures.append(f"{task_key}: terminal artifact checksum mismatch")
    return failures


def revalidate_terminal_artifact(task: dict) -> list[str]:
    """Explicit full artifact revalidation for audits, never scheduler polling."""
    failures = terminal_qc_evidence_failures(task, verify_checksum=True)
    if failures:
        return failures
    path = ROOT / str(task["download_path"])
    return validate_download(task, path)


def status_with_retry(task_id: str) -> dict:
    values = read_only_retry(ee.data.getTaskStatus, task_id)
    if not values:
        raise RuntimeError(f"Earth Engine returned no status for {task_id}")
    return values[0]


def attach_remote_attempt(state: dict, task: dict, record: dict) -> None:
    if task.get("attempt_history") and task["attempt_history"][0].get("task_id") not in (None, record.get("id")):
        task.update(status="FAILED_BLOCKED", error="Remote identity conflicts with recorded attempt")
        return
    entry = task.get("attempt_history", [{}])[0] if task.get("attempt_history") else {}
    entry.update({
        "attempt_number": 1, "task_id": record.get("id"), "description": task["description"],
        "asset_id": task["asset_id"], "remote_state": record.get("state"),
        "batch_eecu_usage_seconds": record.get("batch_eecu_usage_seconds"), "reconciled_at_utc": now(),
        "remote_creation_timestamp_ms": record.get("creation_timestamp_ms"),
        "remote_start_timestamp_ms": record.get("start_timestamp_ms"),
        "remote_update_timestamp_ms": record.get("update_timestamp_ms"),
    })
    task["attempt_history"] = [entry]
    task.update(attempts=1, task_id=record.get("id"), remote_state=record.get("state"),
                batch_eecu_usage_seconds=record.get("batch_eecu_usage_seconds"), error=record.get("error_message"))


def reconcile_task(state: dict, task: dict, task_list: list[dict] | None = None) -> None:
    if task["status"] == "QC_COMPLETED":
        return
    if not task.get("task_id"):
        matches = matching_remote(task["description"], task_list)
        if len(matches) > 1:
            task.update(status="FAILED_BLOCKED", error="Duplicate remote descriptions")
            return
        if matches:
            attach_remote_attempt(state, task, matches[0])
        elif task.get("status") in {"SUBMISSION_INTENT", "SUBMISSION_AMBIGUOUS"}:
            task.update(status="SUBMISSION_AMBIGUOUS", error="Submission intent has no uniquely visible remote operation")
            return
    if not task.get("task_id"):
        return
    remote = status_with_retry(task["task_id"])
    remote_state = remote.get("state")
    task.update(remote_state=remote_state, batch_eecu_usage_seconds=remote.get("batch_eecu_usage_seconds"), error=remote.get("error_message"))
    start_ms = remote.get("start_timestamp_ms")
    update_ms = remote.get("update_timestamp_ms")
    creation_ms = remote.get("creation_timestamp_ms")
    task["attempt_history"][0].update(
        remote_state=remote_state,
        batch_eecu_usage_seconds=remote.get("batch_eecu_usage_seconds"),
        error=remote.get("error_message"),
        reconciled_at_utc=now(),
        remote_creation_timestamp_ms=creation_ms,
        remote_start_timestamp_ms=start_ms,
        remote_update_timestamp_ms=update_ms,
        remote_runtime_s=((update_ms - start_ms) / 1000.0 if start_ms and update_ms else None),
        remote_queue_s=((start_ms - creation_ms) / 1000.0 if creation_ms and start_ms else None),
    )
    if remote_state in ACTIVE:
        task["status"] = remote_state
    elif remote_state == "COMPLETED":
        task["status"] = "REMOTE_COMPLETED"
    elif remote_state in {"FAILED", "CANCELLED"}:
        task["status"] = "FAILED_BLOCKED"


def download_and_qc(state: dict, task: dict) -> None:
    if task.get("remote_state") != "COMPLETED":
        return
    if task.get("batch_eecu_usage_seconds") is None:
        task.update(status="FAILED_BLOCKED", error="Terminal EECU accounting unavailable")
        save(state)
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{task['task_key']}.csv"
    processing_started = time.perf_counter()
    download_seconds = 0.0
    if not path.exists():
        download_started = time.perf_counter()
        last = None
        for attempt in range(6):
            try:
                url = read_only_retry(ee.FeatureCollection(task["asset_id"]).getDownloadURL, filetype="CSV")
                partial = path.with_name(f".{path.name}.{os.getpid()}.part")
                with urlopen(url, timeout=900) as response, partial.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                os.replace(partial, path)
                break
            except Exception as exc:
                last = exc
                if not retryable(exc) or attempt == 5:
                    raise
                time.sleep(min(2**attempt, 30))
        if not path.exists():
            raise RuntimeError(f"Download did not materialize for {task['task_key']}: {last}")
        download_seconds = time.perf_counter() - download_started
    qc_started = time.perf_counter()
    normalization, normalization_failures = normalize_earth_engine_all_null_columns(path)
    failures = normalization_failures or validate_download(task, path)
    qc_seconds = time.perf_counter() - qc_started
    peak_rss = psutil.Process(os.getpid()).memory_info().peak_wset if psutil is not None else None
    if failures:
        task.update(status="FAILED_BLOCKED", error="; ".join(failures), schema_normalization=normalization)
    else:
        task.update(status="QC_COMPLETED", error=None, download_path=str(path.relative_to(ROOT)),
                    download_sha256=sha256(path), download_bytes=path.stat().st_size,
                    row_count=len(pd.read_csv(path, usecols=["cell_id"])), qc_completed_at_utc=now(),
                    schema_normalization=normalization,
                    local_download_seconds=download_seconds, local_qc_seconds=qc_seconds,
                    local_processing_seconds=time.perf_counter() - processing_started,
                    runner_peak_rss_bytes=peak_rss)
    save(state)


def batch_rows(state: dict) -> list[dict]:
    rows = []
    for batch in sorted({int(task["batch_index"]) for task in state["tasks"]}):
        tasks = [task for task in state["tasks"] if int(task["batch_index"]) == batch]
        rows.append({
            "batch_index": batch, "stage": int(tasks[0]["stage"]), "logical_tasks": len(tasks),
            "qc_completed": sum(task["status"] == "QC_COMPLETED" for task in tasks),
            "failed_blocked": sum(task["status"] == "FAILED_BLOCKED" for task in tasks),
            "active": sum(task.get("remote_state") in ACTIVE for task in tasks),
            "pending": sum(task["status"] == "PENDING" for task in tasks),
            "expected_rows": sum(int(task["cell_count_contract"]) for task in tasks),
            "validated_rows": sum(int(task.get("row_count") or 0) for task in tasks),
            "terminal_eecu_s": sum(float(task.get("batch_eecu_usage_seconds") or 0) for task in tasks if task.get("remote_state") in TERMINAL),
            "status": "PASS" if all(task["status"] == "QC_COMPLETED" for task in tasks) else ("FAIL" if any(task["status"] == "FAILED_BLOCKED" for task in tasks) else "IN_PROGRESS"),
            "updated_at_utc": now(),
        })
    return rows


def write_batch_validation(state: dict) -> None:
    temporary = BATCH_VALIDATION.with_name(f".{BATCH_VALIDATION.name}.{os.getpid()}.tmp")
    pd.DataFrame(batch_rows(state)).to_csv(temporary, index=False)
    os.replace(temporary, BATCH_VALIDATION)


def _merged_interval_seconds(intervals: list[tuple[float, float]]) -> float:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return float(sum(end - start for start, end in merged))


def write_stage3_checkpoint_reports(state: dict) -> None:
    """Emit immutable 50/100/200/300/400/500 tranche-3 reports."""
    if not STAGE3_TRANCHE1_AUTHORIZATION.exists():
        return
    authorization = stage3_tranche1_authorization(state)
    by_key = {task["task_key"]: task for task in state["tasks"]}
    tasks = [by_key[key] for key in authorization["authorized_task_keys"]]
    completed = [task for task in tasks if task["status"] == "QC_COMPLETED"]
    completed_count = len(completed)
    for milestone in STAGE3_TRANCHE1_MILESTONES:
        path = OUT / f"historical_stage3_tranche3_checkpoint_{milestone:03d}.json"
        if completed_count < milestone or path.exists():
            continue
        selected = completed[:milestone]
        queue_s, runtime_s, intervals = [], [], []
        for task in selected:
            attempt = task.get("attempt_history", [{}])[0]
            if attempt.get("remote_queue_s") is not None:
                queue_s.append(float(attempt["remote_queue_s"]))
            if attempt.get("remote_runtime_s") is not None:
                runtime_s.append(float(attempt["remote_runtime_s"]))
            start_ms, end_ms = attempt.get("remote_start_timestamp_ms"), attempt.get("remote_update_timestamp_ms")
            if start_ms and end_ms:
                intervals.append((float(start_ms) / 1000.0, float(end_ms) / 1000.0))
        wall_start = min((start for start, _ in intervals), default=None)
        wall_end = max((end for _, end in intervals), default=None)
        wall_s = (wall_end - wall_start) if wall_start is not None and wall_end is not None else None
        active_union_s = _merged_interval_seconds(intervals)
        remaining = STAGE3_TRANCHE1_TASKS - milestone
        wall_rate = milestone / wall_s if wall_s and wall_s > 0 else None
        active_rate = milestone / sum(runtime_s) if runtime_s and sum(runtime_s) > 0 else None
        anomaly = {
            "rows_checked": 0, "observed_lst_over_60c_rows": 0,
            "official_invalid_area_positive_rows": 0, "stqa_zero_area_positive_rows": 0,
            "low_valid_area_support_rows_lt_0_1": 0, "zero_raster_support_rows": 0,
            "all_null_schema_normalized_tasks": 0, "c0_c1_difference_rows": 0,
            "c0_c2_difference_rows": 0, "raster_vector_area_ratio_min": None,
            "raster_vector_area_ratio_max": None,
        }
        ratios: list[float] = []
        desired = {
            "observed_lst_qa5_c", "c0_official_invalid_observation_area_m2",
            "c0_stqa_zero_observation_area_m2", "valid_fraction_analysis_geometry",
            "rasterized_support_area_m2", "analysis_geometry_area_m2",
            "research_c0_lst_c", "research_c1_lst_c", "research_c2_lst_c",
        }
        for task in selected:
            if task.get("schema_normalization", {}).get("applied"):
                anomaly["all_null_schema_normalized_tasks"] += 1
            raw = ROOT / task["download_path"]
            columns = set(pd.read_csv(raw, nrows=0).columns)
            frame = pd.read_csv(raw, usecols=sorted(desired & columns), low_memory=False)
            anomaly["rows_checked"] += len(frame)
            if "observed_lst_qa5_c" in frame:
                anomaly["observed_lst_over_60c_rows"] += int((pd.to_numeric(frame["observed_lst_qa5_c"], errors="coerce") > 60).sum())
            if "c0_official_invalid_observation_area_m2" in frame:
                anomaly["official_invalid_area_positive_rows"] += int((pd.to_numeric(frame["c0_official_invalid_observation_area_m2"], errors="coerce") > 0).sum())
            if "c0_stqa_zero_observation_area_m2" in frame:
                anomaly["stqa_zero_area_positive_rows"] += int((pd.to_numeric(frame["c0_stqa_zero_observation_area_m2"], errors="coerce") > 0).sum())
            if "valid_fraction_analysis_geometry" in frame:
                anomaly["low_valid_area_support_rows_lt_0_1"] += int((pd.to_numeric(frame["valid_fraction_analysis_geometry"], errors="coerce") < 0.1).sum())
            if "rasterized_support_area_m2" in frame:
                raster = pd.to_numeric(frame["rasterized_support_area_m2"], errors="coerce")
                anomaly["zero_raster_support_rows"] += int((raster.fillna(0) <= 0).sum())
                if "analysis_geometry_area_m2" in frame:
                    vector = pd.to_numeric(frame["analysis_geometry_area_m2"], errors="coerce")
                    ratio = (raster / vector).replace([np.inf, -np.inf], np.nan).dropna()
                    ratios.extend(float(value) for value in ratio)
            for suffix in ("c1", "c2"):
                left, right = "research_c0_lst_c", f"research_{suffix}_lst_c"
                if left in frame and right in frame:
                    difference = (pd.to_numeric(frame[left], errors="coerce") - pd.to_numeric(frame[right], errors="coerce")).abs()
                    anomaly[f"c0_{suffix}_difference_rows"] += int((difference > 1e-9).sum())
        if ratios:
            anomaly["raster_vector_area_ratio_min"] = min(ratios)
            anomaly["raster_vector_area_ratio_max"] = max(ratios)
        snapshot = stage3_tranche1_snapshot(state)
        report = {
            "status": "AUTOMATIC_CANONICAL_STAGE3_TRANCHE3_CHECKPOINT",
            "generated_at_utc": now(), "milestone_qc_completed": milestone,
            "observed_tranche_qc_completed_when_written": completed_count,
            "authorization_sha256": authorization["authorization_sha256"],
            "resource": snapshot,
            "runtime": {
                "remote_queue_seconds_mean": statistics.mean(queue_s) if queue_s else None,
                "remote_queue_seconds_median": statistics.median(queue_s) if queue_s else None,
                "remote_runtime_seconds_mean": statistics.mean(runtime_s) if runtime_s else None,
                "remote_runtime_seconds_median": statistics.median(runtime_s) if runtime_s else None,
                "remote_runtime_seconds_sum": sum(runtime_s),
                "active_execution_union_seconds": active_union_s,
                "wall_clock_seconds": wall_s,
                "downtime_seconds": max(0.0, wall_s - active_union_s) if wall_s is not None else None,
                "concurrency_utilization": (sum(runtime_s) / (wall_s * 2.0)) if wall_s and runtime_s else None,
                "actual_active_throughput_tasks_per_hour": active_rate * 3600 if active_rate else None,
                "wall_clock_throughput_tasks_per_hour": wall_rate * 3600 if wall_rate else None,
                "eta_remaining_tranche_hours": (remaining / wall_rate / 3600) if wall_rate else None,
                "eta_remaining_full_stage3_hours": ((1896 - 400 - milestone) / wall_rate / 3600) if wall_rate else None,
            },
            "local_processing": {
                "download_seconds_sum": sum(float(task.get("local_download_seconds") or 0) for task in selected),
                "qc_seconds_sum": sum(float(task.get("local_qc_seconds") or 0) for task in selected),
                "peak_rss_bytes_max": max((int(task.get("runner_peak_rss_bytes") or 0) for task in selected), default=0),
            },
            "scientific_anomalies_tracked_not_silently_modified": anomaly,
            "storage": controlled_storage_snapshot(),
            "execution_continues_if_all_safety_gates_pass": milestone < STAGE3_TRANCHE1_TASKS,
        }
        write_json(path, report)


def reconcile_all(state: dict, task_list: list[dict] | None = None) -> dict:
    initialize()
    task_list = task_list if task_list is not None else read_only_retry(ee.data.getTaskList)
    # Fail closed on missing durable terminal evidence, but never repeat a
    # terminal task's download/scientific QC merely because Earth Engine still
    # reports its immutable operation as COMPLETED.  The old ``or task_id``
    # condition did exactly that for every QC_COMPLETED task on every loop.
    terminal_evidence_blocked: set[str] = set()
    for task in state["tasks"]:
        failures = terminal_qc_evidence_failures(task)
        if failures:
            task.update(status="FAILED_BLOCKED", error="; ".join(failures))
            terminal_evidence_blocked.add(str(task.get("task_key")))

    # Reconcile only nonterminal work.  Active/interrupted attempts are handled
    # before the scheduler evaluates free slots, and a newly completed output
    # enters full download/scientific QC exactly once via REMOTE_COMPLETED.
    candidates = [
        task for task in state["tasks"]
        if str(task.get("task_key")) not in terminal_evidence_blocked
        and (
            task.get("status") not in {"PENDING", "QC_COMPLETED"}
            or (task.get("status") == "PENDING" and task.get("task_id"))
        )
    ]
    for task in candidates:
        reconcile_task(state, task, task_list)
        if task.get("status") == "REMOTE_COMPLETED":
            download_and_qc(state, task)
    if STAGE2_NONCOMMERCIAL_AUTHORIZATION.exists():
        stage2_initial_validation(state, update=True)
    state["status"] = "RECONCILED"
    write_batch_validation(state)
    save(state)
    return state


def resource_gate(state: dict, prospective: int = 0, submission_task: dict | None = None) -> tuple[bool, list[str], dict]:
    # Gate evaluation needs the common ledger/projection only.  Stage-specific
    # authorization snapshots are constructed below for the requested task.
    # Loading every historical snapshot here made later stages depend on
    # obsolete Stage 1/2 scope validators even though those gates no longer
    # owned the submission.
    usage = usage_summary(state, include_authorization_snapshots=False)
    details = usage["projection"]
    reasons: list[str] = []
    if EMERGENCY_PAUSE.exists():
        reasons.append("emergency disk pause is active; no submission is authorized")
    storage = controlled_storage_snapshot()
    if storage["stop_reasons"]:
        reasons.extend(f"storage gate: {reason}" for reason in storage["stop_reasons"])
    requested_task_stage = int(submission_task["stage"]) if submission_task is not None else None
    # Only construct and apply the authorization for the stage of the task
    # about to be submitted.  Earlier code calculated Stage 1/2 snapshots on
    # the Stage 3 path; their checks were conditional, but this polluted gate
    # diagnostics and made a later generic pause-state branch misclassify a
    # Stage 3 quota failure as a Stage 1 resource pause.
    bounded = (
        bounded_stage1_snapshot(state, prospective=prospective)
        if BOUNDED_STAGE1_AUTHORIZATION.exists() and requested_task_stage == 1 else None
    )
    stage2 = (
        stage2_snapshot(state, prospective=prospective)
        if STAGE2_AUTHORIZATION.exists() and requested_task_stage == 2 else None
    )
    stage3 = stage3_tranche1_snapshot(state, prospective=prospective) if STAGE3_TRANCHE1_AUTHORIZATION.exists() and requested_task_stage == 3 else None
    if usage["terminal_attempts_missing_eecu"]:
        reasons.append("terminal EECU accounting is missing")
    effective_planning_reserve = (
        STAGE3_TRANCHE2_PER_ATTEMPT_RESERVE_EECU
        if requested_task_stage == 3 else PER_ATTEMPT_EECU
    )
    if usage["maximum_attempt_eecu_s"] > effective_planning_reserve:
        reasons.append(
            "an observed attempt exceeds the active planning reserve; actual "
            "EECU remains accounted and the submission is fail-closed"
        )
    active_reserve = (usage["active_attempts"] + prospective) * effective_planning_reserve
    other_evidence_total = non_historical_evidence_eecu()["total_non_historical_evidence_eecu_s"]
    if usage["cumulative_terminal_eecu_s"] + other_evidence_total + active_reserve > TOTAL_EECU:
        reasons.append("insufficient authorized headroom for active and prospective attempts")
    if details["projected_conservative_total_eecu_s"] + other_evidence_total > TOTAL_EECU:
        reasons.append(f"conservative total projection exceeds the {TOTAL_EECU:,.0f} EECU-s internal budget")
    if any(task["status"] in {"FAILED_BLOCKED", "SUBMISSION_AMBIGUOUS", "ASSET_RECONCILIATION_REQUIRED"} for task in state["tasks"]):
        reasons.append("a logical task is blocked or ambiguous")
    if bounded is not None and submission_task is not None and requested_task_stage == 1:
        authorized_keys = set(read_json(BOUNDED_STAGE1_AUTHORIZATION)["authorized_task_keys"])
        bounded_scope_task = submission_task["task_key"] in authorized_keys
        bounded_task_eligible = bool(
            bounded_scope_task and submission_task.get("status") == "PENDING"
            and int(submission_task.get("attempts") or 0) == 0
            and bounded["remaining_authorized_tasks"] > 0
        )
        if not bounded_scope_task:
            reasons.append("task is outside the approved bounded Stage 1 scope")
        elif not bounded_task_eligible:
            reasons.append("bounded Stage 1 task is no longer eligible for submission")
        if bounded["terminal_attempts_missing_eecu"]:
            reasons.append("bounded Stage 1 terminal EECU accounting is missing")
        if bounded["active_authorized_tasks"] + prospective > 1:
            reasons.append("bounded Stage 1 concurrency would exceed one")
        if bounded["headroom_after_reserve_eecu_s"] < -1e-9:
            reasons.append("bounded Stage 1 lacks 10 EECU-s prospective headroom")
        if bounded["projected_additional_eecu_s"] > BOUNDED_STAGE1_INCREMENTAL_BUDGET + 1e-9:
            reasons.append("bounded Stage 1 projection exceeds the 150 EECU-s incremental budget")
        if bounded["projected_stage1_cumulative_eecu_s"] > BOUNDED_STAGE1_CUMULATIVE_CEILING + 1e-6:
            reasons.append("bounded Stage 1 projection exceeds the cumulative ceiling")
        if bounded["remaining_authorized_tasks"] <= 0:
            reasons.append("bounded Stage 1 has no authorized task remaining")
    if stage2 is not None and submission_task is not None and requested_task_stage == 2:
        authorized_keys = set(read_json(STAGE2_AUTHORIZATION)["authorized_task_keys"])
        stage2_scope_task = submission_task["task_key"] in authorized_keys
        stage2_task_eligible = bool(
            stage2_scope_task and submission_task.get("status") == "PENDING"
            and int(submission_task.get("attempts") or 0) == 0
            and stage2["remaining_authorized_tasks"] > 0
        )
        if not stage2_scope_task:
            reasons.append("task is outside the approved Stage 2 scope")
        elif not stage2_task_eligible:
            reasons.append("Stage 2 task is no longer eligible for submission")
        try:
            stage2_quota_verification(require_fresh=True)
        except RuntimeError as exc:
            reasons.append(f"Stage 2 quota gate: {exc}")
        if stage2["terminal_attempts_missing_eecu"]:
            reasons.append("Stage 2 terminal EECU accounting is missing")
        initial_validation = stage2_initial_validation(state)
        initial_keys = set(initial_validation["task_keys"])
        if initial_validation["status"] == "FAILED_QUOTA_OR_RESTRICTED_MODE":
            reasons.append("Stage 2 initial validation detected quota or restricted-mode evidence")
        if not initial_validation["additional_stage2_submission_unlocked"] and submission_task["task_key"] not in initial_keys:
            reasons.append("Stage 2 two-task validation barrier blocks additional submissions")
        effective_concurrency = int(initial_validation["effective_scheduler_concurrency"])
        if stage2["active_authorized_tasks"] + prospective > effective_concurrency:
            reasons.append(f"Stage 2 concurrency would exceed {effective_concurrency}")
        if stage2["headroom_after_reserve_eecu_s"] < -1e-9:
            reasons.append("Stage 2 lacks 10 EECU-s prospective headroom")
        if stage2["projected_stage2_eecu_s"] > STAGE2_INCREMENTAL_BUDGET + 1e-9:
            reasons.append(f"Stage 2 projection exceeds the {STAGE2_INCREMENTAL_BUDGET:,.0f} EECU-s incremental budget")
        if stage2["projected_cumulative_eecu_s"] > STAGE2_CUMULATIVE_CEILING + 1e-9:
            reasons.append("Stage 2 projection exceeds the cumulative ceiling")
        if stage2["remaining_authorized_tasks"] <= 0:
            reasons.append("Stage 2 has no authorized task remaining")
    if stage3 is not None and submission_task is not None and requested_task_stage == 3:
        authorized_keys = set(read_json(STAGE3_TRANCHE1_AUTHORIZATION)["authorized_task_keys"])
        in_scope = submission_task["task_key"] in authorized_keys
        eligible = bool(
            in_scope and submission_task.get("status") == "PENDING"
            and int(submission_task.get("attempts") or 0) == 0
            and stage3["remaining_authorized_tasks"] > 0
        )
        if not in_scope:
            reasons.append("task is outside the approved canonical Stage 3 tranche-1 scope")
        elif not eligible:
            reasons.append("canonical Stage 3 tranche-1 task is no longer eligible for submission")
        try:
            stage3_quota_verification(require_fresh=True)
        except Stage3QuotaGateError as exc:
            reasons.append(f"Stage 3 quota gate: {exc.code}: {exc}")
            details = dict(details)
            details["stage3_quota_gate"] = {
                "code": exc.code, "message": str(exc), "operands": exc.operands,
            }
        except RuntimeError as exc:
            reasons.append(f"Stage 3 quota gate: {exc}")
            details = dict(details)
            details["stage3_quota_gate"] = {
                "code": "QUOTA_GATE_UNKNOWN", "message": str(exc), "operands": {},
            }
        if stage3["terminal_attempts_missing_eecu"]:
            reasons.append("Stage 3 tranche terminal EECU accounting is missing")
        if stage3["active_authorized_tasks"] + prospective > 2:
            reasons.append("Stage 3 tranche concurrency would exceed two")
        if stage3["headroom_after_reserve_eecu_s"] < -1e-9:
            reasons.append("Stage 3 tranche lacks 15 EECU-s prospective planning headroom")
        if stage3["projected_tranche_eecu_s"] > STAGE3_TRANCHE1_INCREMENTAL_BUDGET + 1e-9:
            reasons.append(
                "Stage 3 tranche projection exceeds the active "
                f"{STAGE3_TRANCHE1_INCREMENTAL_BUDGET:.0f} EECU-s incremental envelope"
            )
        if stage3["projected_historical_cumulative_eecu_s"] > STAGE3_TRANCHE1_CUMULATIVE_CEILING + 1e-9:
            reasons.append("Stage 3 tranche projection exceeds the historical cumulative ceiling")
        if stage3["projected_all_evidence_cumulative_eecu_s"] > TOTAL_EECU + 1e-9:
            reasons.append("Stage 3 tranche all-evidence projection exceeds the 22,000 EECU-s internal budget")
        if stage3["remaining_authorized_tasks"] <= 0:
            reasons.append("Stage 3 tranche has no authorized task remaining")
    elif submission_task is not None and requested_task_stage == 3:
        reasons.append("Stage 3 submission remains locked because no tranche authorization exists")
    details = dict(details)
    details["bounded_stage1"] = bounded
    details["conditional_stage2"] = stage2
    details["canonical_stage3_tranche1"] = stage3  # compatibility alias
    details["canonical_stage3_tranche2"] = stage3
    details["non_historical_evidence_eecu_s"] = other_evidence_total
    details["effective_per_attempt_planning_reserve_eecu_s"] = effective_planning_reserve
    details["planning_reserve_is_hard_attempt_limit"] = False
    if STAGE2_NONCOMMERCIAL_AUTHORIZATION.exists():
        details["stage2_noncommercial_initial_validation"] = stage2_initial_validation(state)
    details["storage"] = storage
    details["full_run_projection_exception_applied"] = False
    return not reasons, reasons, details


def resource_pause_state(stage: int, reasons: list[str]) -> str:
    """Classify a failed pre-submit gate without changing gate semantics."""
    if stage == 1:
        return "PAUSED_BOUNDED_STAGE1_RESOURCE_GATE"
    if stage == 2:
        return "PAUSED_STAGE2_RESOURCE_OR_QUOTA_GATE"
    if stage == 3:
        if any(reason.startswith("Stage 3 quota gate:") for reason in reasons):
            return "PAUSED_STAGE3_QUOTA_GATE"
        return "PAUSED_STAGE3_RESOURCE_GATE"
    raise ValueError(f"Unsupported execution stage for resource pause: {stage}")


def completed_batch_gate(state: dict, batch: int) -> tuple[bool, str]:
    if batch <= 1:
        return True, "PASS"
    previous = [task for task in state["tasks"] if int(task["batch_index"]) == batch - 1]
    if not previous or any(task["status"] != "QC_COMPLETED" for task in previous):
        return False, f"batch {batch - 1} is not fully QC_COMPLETED"
    return True, "PASS"


def submit_one(state: dict, task: dict, task_list: list[dict] | None = None) -> None:
    manifest, _ = frozen_manifest()
    if task["status"] != "PENDING" or int(task["attempts"]) >= MAX_ATTEMPTS:
        raise RuntimeError(f"Task is not eligible for its sole attempt: {task['task_key']}")
    if task["task_key"] in set(manifest["completed_canary_task_keys"]):
        raise RuntimeError("Canary task resubmission is forbidden")
    ok, reasons, _ = resource_gate(state, prospective=1, submission_task=task)
    if not ok:
        raise RuntimeError(f"Resource/science gate blocks submission: {reasons}")
    # The runner obtains one task-list snapshot per orchestration loop and
    # reuses it for duplicate checks. A fresh query is reserved for ambiguous
    # start() recovery, avoiding thousands of redundant full-list requests.
    matches = matching_remote(task["description"], task_list)
    if matches:
        if len(matches) == 1:
            attach_remote_attempt(state, task, matches[0])
            save(state)
            return
        raise RuntimeError(f"Duplicate remote identity: {task['task_key']}")
    if asset_exists(task["asset_id"]):
        task.update(status="ASSET_RECONCILIATION_REQUIRED", error="Destination asset exists without validated recorded attempt")
        save(state)
        return
    if not asset_exists(manifest["asset_folder"]):
        ee.data.createAsset({"type": "FOLDER"}, manifest["asset_folder"])
    export = ee.batch.Export.table.toAsset(collection=collection_for(task), description=task["description"], assetId=task["asset_id"])
    intent = {
        "attempt_number": 1, "task_id": export.id, "description": task["description"], "asset_id": task["asset_id"],
        "intent_at_utc": now(), "remote_state": "INTENT_NOT_YET_STARTED", "batch_eecu_usage_seconds": None,
    }
    task.update(attempts=1, task_id=export.id, status="SUBMISSION_INTENT", attempt_history=[intent])
    save(state)
    try:
        export.start()
    except Exception as exc:
        try:
            matches = matching_remote(task["description"])
        except Exception as reconciliation_error:
            task.update(status="SUBMISSION_AMBIGUOUS", error=f"start failed: {exc}; reconciliation failed: {reconciliation_error}")
            save(state)
            return
        if len(matches) == 1:
            attach_remote_attempt(state, task, matches[0])
        elif quota_stop_signal(exc):
            task.update(status="FAILED_BLOCKED", remote_state="FAILED", error=f"quota/restricted-mode submission stop: {exc}")
            task["attempt_history"][0].update(remote_state="FAILED", error=task["error"], reconciled_at_utc=now())
        else:
            task.update(status="SUBMISSION_AMBIGUOUS", error=f"start failed and remote identity count is {len(matches)}: {exc}")
        save(state)
        return
    task.update(status="SUBMITTED", remote_state="READY")
    task["attempt_history"][0].update(remote_state="SUBMITTED", started_at_utc=now())
    save(state)


def submit_one_or_pause_on_transient(
    state: dict, task: dict, task_list: list[dict] | None = None
) -> bool:
    """Submit once, or checkpoint an exhausted read-only transport outage.

    This helper never retries ``export.start()``. It only turns transient
    failures from pre-submission read guards into an explicit safe pause.
    """
    try:
        submit_one(state, task, task_list)
    except Exception as exc:
        if pause_for_exhausted_transient_read(
            state, exc, "PRE_SUBMISSION_READ_ONLY_VALIDATION"
        ):
            return False
        raise
    return True


def stage_concurrency(stage: int, state: dict | None = None) -> int:
    if stage == 2 and state is not None and STAGE2_NONCOMMERCIAL_AUTHORIZATION.exists():
        return int(stage2_initial_validation(state)["effective_scheduler_concurrency"])
    return {1: 1, 2: 2, 3: 2}[stage]


def next_eligible_batch(state: dict, requested_stage: int) -> int | None:
    authorized_stage3 = None
    if requested_stage == 3 and STAGE3_TRANCHE1_AUTHORIZATION.exists():
        authorized_stage3 = set(stage3_tranche1_authorization(state)["authorized_task_keys"])
    batches = sorted({
        int(task["batch_index"])
        for task in state["tasks"]
        if int(task["stage"]) <= requested_stage
        and task["status"] != "QC_COMPLETED"
        and (int(task["stage"]) < 3 or authorized_stage3 is None or task["task_key"] in authorized_stage3)
    })
    return batches[0] if batches else None


def execute(requested_stage: int, max_runtime_minutes: int, poll_seconds: int) -> dict:
    state = prepare_state()
    runtime_recovery = None
    stage1_authorization = bounded_stage1_authorization(state)
    stage2_authority = None
    if requested_stage == 2:
        stage2_authority = stage2_authorization(state)
        stage2_quota_verification(require_fresh=True)
    elif requested_stage == 3:
        stage3_tranche1_authorization(state)
        runtime_recovery = stage3_runtime_recovery_authorization(max_runtime_minutes, state)
        # Freshness alone is recoverable by the canonical live read-only probe.
        # All non-fresh operands must already pass before that probe is allowed.
        stage3_quota_verification(require_fresh=False)
    initialize()
    session_started_epoch = time.time()
    deadline = session_started_epoch + max_runtime_minutes * 60
    if requested_stage == 3:
        runtime_session = read_json(STAGE3_RUNTIME_SESSION)
        if runtime_session.get("authorization_sha256") != EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION:
            raise RuntimeError("Stage 3 runtime session authorization does not match")
        fixed_deadline = datetime.fromisoformat(
            str(runtime_session.get("deadline_utc", "")).replace("Z", "+00:00")
        ).timestamp()
        # The PowerShell launcher passes whole minutes. Clamp again to the
        # immutable first-launch deadline so rounding can never extend it.
        deadline = min(deadline, fixed_deadline)
    # Recover any remotely accepted operation before the duplicate/collision
    # preflight. This is essential after a lost start() response.
    try:
        reconcile_all(state)
        if requested_stage == 3:
            maybe_refresh_stage3_quota_evidence(state)
        preflight(require_no_active=False)
    except Stage3QuotaGateError as exc:
        state.update(
            status="PAUSED_STAGE3_QUOTA_GATE",
            blocker={"code": exc.code, "message": str(exc), "operands": exc.operands},
        )
        save(state)
        return status_payload(state)
    except Exception as exc:
        if pause_for_exhausted_transient_read(state, exc, "INITIAL_RECONCILIATION_OR_PREFLIGHT"):
            return status_payload(state)
        raise
    if requested_stage == 3:
        state.update(
            status="CANONICAL_STAGE3_TRANCHE3_RUNNING",
            blocker=None,
            current_execution_stage=3,
            active_stage3_authorization_sha256=EXPECTED_STAGE3_TRANCHE1_AUTHORIZATION,
            runner_session={
                "session_id": os.environ.get("URBANCOOL_RUNTIME_RECOVERY_SESSION_TOKEN") or uuid.uuid4().hex,
                "started_at_utc": datetime.fromtimestamp(session_started_epoch, timezone.utc).isoformat(),
                "deadline_utc": datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
                "max_runtime_minutes": max_runtime_minutes,
                "runtime_authorization_sha256": (
                    runtime_recovery.get("authorization_sha256") if runtime_recovery else None
                ),
                "scope": "CURRENT_CANONICAL_STAGE3_TRANCHE3_ONLY",
                "last_heartbeat_utc": now(),
                "ended_at_utc": None,
                "exit_reason": None,
            },
        )
        state["stage_gates"]["3"] = "AUTHORIZED_TRANCHE3_RUNNING"
        save(state)
    while time.time() < deadline:
        try:
            task_list = read_only_retry(ee.data.getTaskList)
            reconcile_all(state, task_list)
            if requested_stage == 3:
                maybe_refresh_stage3_quota_evidence(state)
        except Stage3QuotaGateError as exc:
            state.update(
                status="PAUSED_STAGE3_QUOTA_GATE",
                blocker={"code": exc.code, "message": str(exc), "operands": exc.operands},
            )
            save(state)
            return status_payload(state)
        except Exception as exc:
            if pause_for_exhausted_transient_read(state, exc, "POLL_RECONCILIATION"):
                return status_payload(state)
            raise
        if requested_stage == 3:
            write_stage3_checkpoint_reports(state)
            state.update(status="CANONICAL_STAGE3_TRANCHE3_RUNNING", blocker=None, current_execution_stage=3)
            state["runner_session"].update(
                last_heartbeat_utc=now(),
                elapsed_seconds=max(0.0, time.time() - session_started_epoch),
                remaining_seconds=max(0.0, deadline - time.time()),
            )
            state["stage_gates"]["3"] = "AUTHORIZED_TRANCHE3_RUNNING"
            save(state)
        if requested_stage == 2:
            initial_validation = stage2_initial_validation(state, update=True)
            if initial_validation["status"] == "FAILED_QUOTA_OR_RESTRICTED_MODE":
                state.update(
                    status="PAUSED_QUOTA_OR_RESTRICTED_MODE",
                    blocker=initial_validation["quota_failures"],
                )
                save(state)
                break
        storage = controlled_storage_snapshot()
        if storage["stop_reasons"]:
            state.update(status="PAUSED_STORAGE_GATE", blocker=storage["stop_reasons"], latest_storage_gate=storage)
            save(state)
            break
        blocked = [task for task in state["tasks"] if task["status"] in {"FAILED_BLOCKED", "SUBMISSION_AMBIGUOUS", "ASSET_RECONCILIATION_REQUIRED"}]
        if blocked:
            quota_blocked = [task for task in blocked if quota_stop_signal(task.get("error"))]
            state.update(
                status="PAUSED_QUOTA_OR_RESTRICTED_MODE" if quota_blocked else "PAUSED_BLOCKED",
                blocker=[{"task_key": task["task_key"], "error": task.get("error")} for task in blocked],
            )
            save(state)
            break
        batch = next_eligible_batch(state, requested_stage)
        if batch is None:
            stage3_tranche_completed = bool(
                requested_stage == 3
                and stage3_tranche1_snapshot(state)["qc_completed_authorized_tasks"] == STAGE3_TRANCHE1_TASKS
            )
            completed_stage = stage3_tranche_completed or all(task["status"] == "QC_COMPLETED" for task in state["tasks"] if int(task["stage"]) <= requested_stage)
            state["stage_gates"][str(requested_stage)] = "PASS" if completed_stage else "PARTIAL"
            if requested_stage == 1 and completed_stage:
                if stage1_authorization is not None:
                    state["stage_gates"]["2"] = "LOCKED_AWAITING_APPROVAL"
                else:
                    state["stage_gates"]["2"] = "UNLOCKED"
            if requested_stage == 2 and completed_stage:
                state["stage_gates"]["3"] = "LOCKED_AWAITING_APPROVAL"
            if requested_stage == 3 and stage3_tranche_completed:
                state["stage_gates"]["3"] = "TRANCHE3_PASS_AWAITING_APPROVAL"
            if requested_stage == 1 and completed_stage and stage1_authorization is not None:
                state["status"] = "BOUNDED_STAGE1_COMPLETE_AWAITING_APPROVAL"
                state["blocker"] = "Stage 2/3 are not authorized; recompute evidence and await explicit approval"
            elif requested_stage == 2 and completed_stage and stage2_authority is not None:
                state["status"] = "BOUNDED_STAGE2_COMPLETE_AWAITING_APPROVAL"
                state["blocker"] = "Stage 3 is locked; reconcile and complete the post-Stage-2 audit"
            elif requested_stage == 3 and stage3_tranche_completed:
                state["status"] = "CANONICAL_STAGE3_TRANCHE3_COMPLETE_AWAITING_APPROVAL"
                state["blocker"] = "The authorized 500-task tranche is complete; remaining Stage-3 tasks are not authorized"
            else:
                state["status"] = f"STAGE_{requested_stage}_PASS" if completed_stage else "PARTIAL"
            save(state)
            break
        gate_ok, gate_reason = completed_batch_gate(state, batch)
        if not gate_ok:
            state.update(status="PAUSED_BATCH_GATE", blocker=gate_reason)
            save(state)
            break
        if requested_stage >= 2 and state["stage_gates"].get("1") != "PASS":
            state.update(status="PAUSED_STAGE_GATE", blocker="Stage 1 has not passed")
            save(state)
            break
        if requested_stage >= 3 and state["stage_gates"].get("2") != "PASS":
            state.update(status="PAUSED_STAGE_GATE", blocker="Stage 2 has not passed")
            save(state)
            break
        batch_tasks = [task for task in state["tasks"] if int(task["batch_index"]) == batch]
        stage = int(batch_tasks[0]["stage"])
        active = [task for task in state["tasks"] if task.get("remote_state") in ACTIVE]
        slots = max(0, stage_concurrency(stage, state) - len(active))
        pending = [task for task in batch_tasks if task["status"] == "PENDING"]
        if stage == 2:
            initial_validation = stage2_initial_validation(state)
            if not initial_validation["additional_stage2_submission_unlocked"]:
                initial_keys = set(initial_validation["task_keys"])
                pending = [task for task in pending if task["task_key"] in initial_keys]
        submitted = 0
        for task in pending[:slots]:
            ok, reasons, details = resource_gate(state, prospective=1, submission_task=task)
            state["latest_resource_projection"] = details
            if not ok:
                gate_name = resource_pause_state(stage, reasons)
                quota_gate = details.get("stage3_quota_gate") if stage == 3 else None
                state.update(status=gate_name, blocker=quota_gate or reasons)
                save(state)
                return status_payload(state)
            if not submit_one_or_pause_on_transient(state, task, task_list):
                return status_payload(state)
            submitted += 1
            if stage == 1:
                break
        write_batch_validation(state)
        save(state)
        if submitted == 0 and not active and pending:
            state.update(status="PAUSED_NO_PROGRESS", blocker="No task submitted despite pending work and no active attempts")
            save(state)
            break
        time.sleep(poll_seconds)
    else:
        state.update(status="PAUSED_RUNTIME_LIMIT", blocker=f"Reached {max_runtime_minutes} minute runner limit")
        if requested_stage == 3 and state.get("runner_session"):
            state["runner_session"].update(
                last_heartbeat_utc=now(),
                elapsed_seconds=max(0.0, time.time() - session_started_epoch),
                remaining_seconds=0.0,
                ended_at_utc=now(),
                exit_reason="PAUSED_RUNTIME_LIMIT",
            )
        save(state)
    return status_payload(state)


def preflight(require_no_active: bool = True) -> dict:
    manifest, manifest_hash = frozen_manifest()
    state = prepare_state()
    authorization = bounded_stage1_authorization(state)
    bounded = bounded_stage1_snapshot(state)
    conditional_stage2 = stage2_authorization(state)
    stage2_budget = stage2_snapshot(state)
    stage3_authority = stage3_tranche2_resource_recovery_authorization(state) if STAGE3_TRANCHE1_AUTHORIZATION.exists() else None
    stage3_budget = stage3_tranche1_snapshot(state) if stage3_authority is not None else None
    quota = None
    quota_error = None
    try:
        quota = stage3_quota_verification(require_fresh=True) if stage3_authority is not None else stage2_quota_verification(require_fresh=True)
    except RuntimeError as exc:
        quota_error = str(exc)
    disk = shutil.disk_usage(ROOT)
    controlled_storage = controlled_storage_snapshot()
    initialize()
    task_list = read_only_retry(ee.data.getTaskList)
    active_all = [record for record in task_list if record.get("state") in ACTIVE]
    descriptions = {task["description"] for task in state["tasks"]}
    matching = [record for record in task_list if record.get("description") in descriptions]
    known_ids = {attempt.get("task_id") for task in state["tasks"] for attempt in task.get("attempt_history", []) if attempt.get("task_id")}
    hidden = [record for record in matching if record.get("id") not in known_ids]
    first = manifest["tasks"][0]
    polygons, _ = scientific.ee_grids([str(cell) for cell in first["cell_ids"]])
    image = ee.Image(scientific.landsat_collection(polygons, int(first["year"]), int(first["month"]), "L2SP").first())
    available = read_only_retry(image.bandNames().getInfo)
    project_config = read_only_retry(ee.data.getProjectConfig)
    folder_exists = asset_exists(manifest["asset_folder"])
    collisions = []
    if folder_exists:
        assets = read_only_retry(ee.data.listAssets, {"parent": manifest["asset_folder"], "pageSize": 5000}).get("assets", [])
        expected_assets = {task["asset_id"]: task for task in state["tasks"]}
        for asset in assets:
            if asset.get("name") in expected_assets and expected_assets[asset["name"]]["status"] != "QC_COMPLETED":
                collisions.append(asset.get("name"))
    storage = read_json(STORAGE_DECISION)
    measured_minimum = int(storage["minimum_free_bytes"])
    default_minimum = 20 * 1024**3
    effective_minimum = default_minimum if disk.free >= default_minimum else measured_minimum
    storage_gate_basis = "DEFAULT_20_GIB" if effective_minimum == default_minimum else "DOCUMENTED_CANARY_MEASUREMENT_OVERRIDE"
    if storage.get("status") != "MEASURED_OVERRIDE_OF_DEFAULT_20_GIB_GATE" or storage.get("decision") != "PASS_MEASURED_STORAGE_GATE_WITH_RUNTIME_RECHECK":
        raise RuntimeError("Measured storage-gate decision is absent or invalid")
    checks = {
        "manifest_hash": manifest_hash == state["manifest_sha256"],
        "auth_project": PROJECT == manifest["project"],
        "registration": project_config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
        "required_bands": set(REQUIRED_BANDS).issubset(available),
        "disk_meets_effective_threshold": disk.free >= effective_minimum,
        "e_drive_has_20_gib": controlled_storage["e_free_bytes"] >= E_MINIMUM_BYTES,
        "c_drive_has_resume_headroom": controlled_storage["c_free_bytes"] >= C_RESUME_MINIMUM_BYTES,
        "controlled_temp_and_cache_on_e": not controlled_storage["invalid_paths"],
        "no_persistent_storage_stop": not STORAGE_STOP.exists(),
        "storage_gate_has_no_stop_reason": not controlled_storage["stop_reasons"],
        "emergency_pause_cleared": not EMERGENCY_PAUSE.exists(),
        "no_hidden_remote": not hidden, "no_asset_collision": not collisions,
        "active_slot": (not active_all) if require_no_active else len(active_all) <= 2,
        "task_scope": len(state["tasks"]) == TOTAL_TASKS and all(task["attempts"] <= 1 for task in state["tasks"]),
        "no_blind_2026": not state.get("blind_2026_accessed") and all(int(task["year"]) < 2026 for task in state["tasks"]),
        "bounded_stage1_authorization": authorization is not None,
        "bounded_stage1_exact_scope": bounded is not None and bounded["authorized_tasks"] == 33,
        "bounded_stage1_forecast_within_budget": bounded is not None and bounded["projected_additional_eecu_s"] <= BOUNDED_STAGE1_INCREMENTAL_BUDGET,
        "bounded_stage1_headroom": bounded is not None and bounded["headroom_after_reserve_eecu_s"] >= 0,
        "stage2_conditional_authorization": conditional_stage2 is not None,
        "stage2_exact_scope": stage2_budget["authorized_tasks"] == 72,
        "stage2_checkpoint": (
            0 <= stage2_budget["qc_completed_authorized_tasks"] <= 72
            and math.isclose(stage2_budget["checkpoint_eecu_s"], STAGE2_CHECKPOINT_EECU, rel_tol=0.0, abs_tol=1e-9)
        ),
        "stage2_projection_within_incremental_budget": stage2_budget["projected_stage2_eecu_s"] <= STAGE2_INCREMENTAL_BUDGET,
        "stage2_projection_within_cumulative_ceiling": stage2_budget["projected_cumulative_eecu_s"] <= STAGE2_CUMULATIVE_CEILING,
        "stage2_quota_contract_authorized": quota is not None,
        "historical_108_qc_completed": sum(task["status"] == "QC_COMPLETED" and int(task["stage"]) <= 2 for task in state["tasks"]) == 108,
        "canary_12_qc_completed": len(read_json(CANARY_STATE).get("tasks", [])) == 12 and all(task["status"] == "QC_COMPLETED" for task in read_json(CANARY_STATE)["tasks"]),
        "stage3_tranche_authorization": stage3_authority is not None,
        "stage3_tranche_exact_scope": stage3_budget is not None and stage3_budget["authorized_tasks"] == STAGE3_TRANCHE1_TASKS,
        "stage3_tranche_no_missing_eecu": stage3_budget is not None and stage3_budget["terminal_attempts_missing_eecu"] == 0,
        "stage3_tranche_projection_within_incremental_budget": stage3_budget is not None and stage3_budget["projected_tranche_eecu_s"] <= STAGE3_TRANCHE1_INCREMENTAL_BUDGET,
        "stage3_tranche_projection_within_historical_ceiling": stage3_budget is not None and stage3_budget["projected_historical_cumulative_eecu_s"] <= STAGE3_TRANCHE1_CUMULATIVE_CEILING,
        "stage3_full_projection_within_total_budget": stage3_budget is not None and stage3_budget["full_run_conservative_projection_all_evidence_eecu_s"] <= TOTAL_EECU,
        "stage3_outside_scope_pristine": stage3_authority is not None and all(
            (
                task["task_key"] in set(stage3_authority.get("checkpoint_completed_stage3_task_keys", []))
                and task["status"] == "QC_COMPLETED" and int(task.get("attempts") or 0) == 1
            ) or (
                task["task_key"] not in set(stage3_authority.get("checkpoint_completed_stage3_task_keys", []))
                and task["status"] == "PENDING" and int(task.get("attempts") or 0) == 0
            )
            for task in state["tasks"]
            if int(task["stage"]) == 3 and task["task_key"] not in set(stage3_authority["authorized_task_keys"])
        ),
        "stage3_no_blocked_or_ambiguous": not any(task["status"] in {"FAILED_BLOCKED", "SUBMISSION_AMBIGUOUS", "ASSET_RECONCILIATION_REQUIRED"} for task in state["tasks"]),
    }
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL", "checked_at_utc": now(), "checks": checks,
        "project_config": project_config,
        "quota_status": {
            "authorized_for_bounded_stage2": quota is not None and stage3_authority is None,
            "authorized_for_bounded_stage3_tranche1": quota is not None and stage3_authority is not None,
            "runner_authorization_mode": quota.get("runner_authorization_mode") if quota else None,
            "strict_quota_verified": bool(quota and quota.get("status") == "PASS_QUOTA_VERIFIED" and quota.get("quota_gate_pass") is True),
            "current_month_usage_eecu_s": None if quota is None else quota.get("noncommercial_bounded_authorization_evidence", {}).get("current_month_usage_eecu_s"),
            "remaining_monthly_quota_eecu_s": None if quota is None else quota.get("noncommercial_bounded_authorization_evidence", {}).get("remaining_monthly_quota_eecu_s"),
            "verification_error": quota_error,
            "active_ready_or_running_tasks": len(active_all),
            "verification_artifact": str((STAGE3_QUOTA_VERIFICATION if stage3_authority is not None else STAGE2_QUOTA_VERIFICATION).relative_to(ROOT)),
        },
        "disk": {"free_bytes": disk.free, "total_bytes": disk.total, "minimum_free_bytes": effective_minimum,
                 "gate_basis": storage_gate_basis,
                 "documented_override_available_at": str(STORAGE_DECISION.relative_to(ROOT)),
                 "measurement_safety_factor": storage["safety_factor"]},
        "controlled_storage": controlled_storage,
        "matching_remote_tasks": len(matching), "hidden_remote_tasks": hidden, "asset_collisions": collisions,
        "available_bands_first_scene": available, "required_bands": REQUIRED_BANDS,
        "bounded_stage1": bounded,
        "conditional_stage2": stage2_budget,
        "stage2_authorization_sha256": conditional_stage2["authorization_sha256"],
        "stage2_resource_recovery_authorization_sha256": stage2_budget["resource_recovery_authorization_sha256"],
        "canonical_stage3_tranche1": stage3_budget,
        "canonical_stage3_tranche2": stage3_budget,
        "stage3_tranche2_authorization_sha256": None if stage3_authority is None else stage3_authority["authorization_sha256"],
        "stage3_tranche2_resource_recovery_authorization_sha256": None if stage3_authority is None else stage3_authority.get("resource_recovery_authorization_sha256"),
    }
    write_json(PREFLIGHT, result)
    if result["status"] != "PASS":
        storage_checks = (
            "e_drive_has_20_gib", "c_drive_has_resume_headroom",
            "controlled_temp_and_cache_on_e", "no_persistent_storage_stop",
            "storage_gate_has_no_stop_reason", "emergency_pause_cleared",
        )
        failed_storage_checks = [name for name in storage_checks if not checks[name]]
        stage3_resource_checks = (
            "stage3_tranche_projection_within_incremental_budget",
            "stage3_tranche_projection_within_historical_ceiling",
            "stage3_full_projection_within_total_budget",
        )
        failed_stage3_resource_checks = [
            name for name in stage3_resource_checks
            if not checks.get(name, True)
        ]
        if failed_storage_checks:
            state.update(
                status="PAUSED_STORAGE_GATE",
                blocker={"failed_checks": failed_storage_checks, "storage": controlled_storage},
                latest_storage_gate=controlled_storage,
            )
            save(state)
        elif stage3_authority is not None and failed_stage3_resource_checks:
            state.update(
                status="PAUSED_STAGE3_RESOURCE_GATE",
                blocker={
                    "reason": "Canonical Stage 3 resource projection exceeds the pinned authorization",
                    "failed_checks": failed_stage3_resource_checks,
                    "canonical_stage3_tranche2": stage3_budget,
                },
                latest_storage_gate=controlled_storage,
                latest_resource_projection={
                    **projection(state),
                    "canonical_stage3_tranche2": stage3_budget,
                    "storage": controlled_storage,
                },
            )
            save(state)
        elif not checks["stage2_quota_contract_authorized"]:
            # A successful canonical storage preflight must not leave a stale
            # PAUSED_STORAGE_GATE status created by an invocation that omitted
            # the E-drive environment.  Preserve every task/accounting field
            # and express the real current blocker instead.
            state.update(
                status="STAGE2_LOCKED_QUOTA_NOT_VERIFIED",
                blocker={
                    "reason": "Cloud quota/usage evidence is not readable; Stage 2 submission remains locked",
                    "quota_error": quota_error,
                    "quota_artifact": str(STAGE2_QUOTA_VERIFICATION.relative_to(ROOT)),
                },
                latest_storage_gate=controlled_storage,
                latest_resource_projection={
                    **projection(state),
                    "conditional_stage2": stage2_budget,
                    "storage": controlled_storage,
                },
            )
            save(state)
        raise RuntimeError(f"Full historical preflight failed: {result}")
    return result


def status_payload(state: dict) -> dict:
    result = {
        "status": state["status"], "updated_at_utc": state["updated_at_utc"], "stage_gates": state.get("stage_gates"),
        "counts": dict(Counter(task["status"] for task in state["tasks"])), "usage": usage_summary(state),
        "current_batch": next_eligible_batch(state, 3),
    }
    if BOUNDED_STAGE1_AUTHORIZATION.exists():
        result["bounded_stage1"] = bounded_stage1_snapshot(state)
    if STAGE2_AUTHORIZATION.exists():
        result["conditional_stage2"] = stage2_snapshot(state)
        try:
            quota = stage2_quota_verification(require_fresh=True)
            result["stage2_quota"] = {
                "status": quota["status"],
                "strict_quota_verified": quota.get("status") == "PASS_QUOTA_VERIFIED" and quota.get("quota_gate_pass") is True,
                "runner_authorization_mode": quota.get("runner_authorization_mode"),
                "current_month_usage_eecu_s": quota.get("noncommercial_bounded_authorization_evidence", {}).get("current_month_usage_eecu_s"),
                "remaining_monthly_quota_eecu_s": quota.get("noncommercial_bounded_authorization_evidence", {}).get("remaining_monthly_quota_eecu_s"),
            }
        except RuntimeError as exc:
            result["stage2_quota"] = {"status": "LOCKED", "verified": False, "reason": str(exc)}
    if STAGE3_TRANCHE1_AUTHORIZATION.exists():
        snapshot = stage3_tranche1_snapshot(state)
        result["canonical_stage3_tranche1"] = snapshot
        result["canonical_stage3_tranche2"] = snapshot
        try:
            quota = stage3_quota_verification(require_fresh=True)
            result["stage3_quota"] = {
                "status": quota["status"],
                "strict_quota_verified": quota.get("status") == "PASS_QUOTA_VERIFIED" and quota.get("quota_gate_pass") is True,
                "runner_authorization_mode": quota.get("runner_authorization_mode"),
                "current_month_usage_eecu_s": quota.get("noncommercial_bounded_authorization_evidence", {}).get("current_month_usage_eecu_s"),
                "remaining_monthly_quota_eecu_s": quota.get("noncommercial_bounded_authorization_evidence", {}).get("remaining_monthly_quota_eecu_s"),
            }
        except RuntimeError as exc:
            result["stage3_quota"] = {"status": "LOCKED", "verified": False, "reason": str(exc)}
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "storage-check", "preflight", "reconcile", "status", "run-stage1", "run-stage2", "run-stage3"])
    parser.add_argument("--max-runtime-minutes", type=int, default=720)
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--allow-existing-active", action="store_true", help="Permit a recorded active task during resume preflight; never permits duplicate submission.")
    args = parser.parse_args()
    if not 1 <= args.max_runtime_minutes <= RECOVERY_MAX_RUNTIME_MINUTES:
        parser.error(
            f"--max-runtime-minutes must be between 1 and {RECOVERY_MAX_RUNTIME_MINUTES}"
        )
    if args.command == "prepare":
        result = status_payload(prepare_state())
    elif args.command == "storage-check":
        result = controlled_storage_snapshot()
    elif args.command == "preflight":
        result = preflight(require_no_active=not args.allow_existing_active)
    elif args.command == "status":
        result = status_payload(prepare_state())
    else:
        with execution_lock(args.command):
            if args.command == "reconcile":
                result = status_payload(reconcile_all(prepare_state()))
            else:
                stage = int(args.command[-1])
                result = execute(stage, args.max_runtime_minutes, args.poll_seconds)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
