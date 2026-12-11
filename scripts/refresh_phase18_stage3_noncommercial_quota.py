"""Refresh Stage 3 Community runtime evidence without Cloud Monitoring.

This read-only recovery probe revalidates Earth Engine registration, visible
operations, identity, and quota/restricted-mode failure signals.  It preserves
the pinned quota/API evidence and the explicit UNKNOWN monthly usage from the
original Stage 3 quota report.  It never calls Cloud Monitoring and never
creates, retries, or cancels an Earth Engine operation.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import ee


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
PROJECT = "urbancool-ai-huit-2026"
STATE = OUT / "historical_full_execution_state.json"
MANIFEST = OUT / "historical_full_execution_manifest.json"
BASE = OUT / "historical_stage3_quota_verification_20261201.json"
OUTPUT = OUT / "historical_stage3_noncommercial_runtime_quota_refresh.json"
EXPECTED_BASE = "001D6987C78F121CA965F5E9173C618F079666AD5EF7F3D059EF42A6CD79D56D"
EXPECTED_AUTH = "0926E21E09B2E6FFE8B42061980A4840F9B4139A70A6E063C2B6423DA45725C5"
ACTIVE = {"READY", "RUNNING"}
QUOTA_TOKENS = (
    "quota", "restricted mode", "resource exhausted", "resource_exhausted",
    "too many requests", "http 403", "http 429", "status 403", "status 429",
)
TRANSIENT_TOKENS = (
    "timed out", "timeout", "temporarily unavailable", "connection", "dns",
    "failed to resolve", "name resolution", "getaddrinfo", "429", "502",
    "503", "504", "reset by peer",
)
READ_ONLY_MAXIMUM_CALLS = 12


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _read_only_retry(callable_, *args):
    """Bound retries for read-only probes; never retry an export operation."""
    for call_number in range(1, READ_ONLY_MAXIMUM_CALLS + 1):
        try:
            return callable_(*args)
        except Exception as exc:
            retryable = any(token in str(exc).lower() for token in TRANSIENT_TOKENS)
            if not retryable or call_number == READ_ONLY_MAXIMUM_CALLS:
                raise
            time.sleep(min(30, 2 ** min(call_number - 1, 5)))
    raise AssertionError("unreachable")


def refresh_runtime_quota() -> dict:
    """Perform the canonical live read-only refresh and atomically persist it."""
    base_hash = sha256(BASE)
    base = read(BASE)
    state = read(STATE)
    manifest = read(MANIFEST)
    if base_hash != EXPECTED_BASE:
        raise RuntimeError(f"Stage 3 base quota evidence hash changed: {base_hash}")

    ee.Initialize(project=PROJECT)
    config = _read_only_retry(ee.data.getProjectConfig)
    remote = _read_only_retry(ee.data.getTaskList)
    descriptions = {task["description"] for task in manifest["tasks"]}
    known_ids = {
        attempt.get("task_id")
        for task in state["tasks"]
        for attempt in task.get("attempt_history", [])
        if attempt.get("task_id")
    }
    matching = [row for row in remote if row.get("description") in descriptions]
    active = [row for row in remote if row.get("state") in ACTIVE]
    active_matching = [row for row in active if row.get("description") in descriptions]
    active_unknown = [row for row in active if row.get("id") not in known_ids]
    hidden = [row for row in matching if row.get("id") not in known_ids]
    by_description: dict[str, list[dict]] = defaultdict(list)
    for row in matching:
        by_description[str(row.get("description"))].append(row)
    duplicates = {
        description: [row.get("id") for row in rows]
        for description, rows in by_description.items() if len(rows) > 1
    }
    ambiguous = [
        task["task_key"] for task in state["tasks"]
        if task.get("status") in {
            "SUBMISSION_AMBIGUOUS", "ASSET_RECONCILIATION_REQUIRED", "FAILED_BLOCKED"
        }
    ]
    quota_failures = []
    for row in remote:
        if row.get("state") != "FAILED":
            continue
        message = str(row.get("error_message") or row.get("error") or "")
        if any(token in message.lower() for token in QUOTA_TOKENS):
            quota_failures.append({
                "id": row.get("id"), "description": row.get("description"),
                "error": message[:2000],
            })

    checks = {
        "registration": config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
        "base_scope": base.get("authorization_scope") == "STAGE3_TRANCHE1",
        "base_budget": float(base.get("required_incremental_budget_eecu_s", -1)) == 750.0,
        "base_monthly_quota": float(base.get("effective_monthly_quota_eecu_s", -1)) == 540000.0,
        "base_daily_cap": base.get("effective_daily_eecu_cap_s") is not None,
        "base_monitoring_unknown": (
            base.get("completed_usage", {}).get("access", {}).get("ok") is False
            and base.get("noncommercial_bounded_authorization_evidence", {}).get("monitoring_usage_unknown") is True
        ),
        "base_bounded_gate": base.get("noncommercial_bounded_authorization_evidence", {}).get("gate_pass") is True,
        "active_within_concurrency": len(active_matching) <= 2,
        "all_active_known": len(active_unknown) == 0,
        "hidden": len(hidden) == 0,
        "duplicates": len(duplicates) == 0,
        "ambiguous": len(ambiguous) == 0,
        "quota_signal": len(quota_failures) == 0,
    }
    report = {
        "status": "PASS_STAGE3_NONCOMMERCIAL_RUNTIME_REFRESH" if all(checks.values()) else "FAIL_STAGE3_NONCOMMERCIAL_RUNTIME_REFRESH",
        "checked_at_utc": now(),
        "mode": "READ_ONLY_EARTH_ENGINE_NO_CLOUD_MONITORING",
        "project": PROJECT,
        "authorization_scope": "STAGE3_TRANCHE3",
        "stage3_authorization_sha256": EXPECTED_AUTH,
        "base_quota_evidence_sha256": base_hash,
        "registration_state": config.get("registrationState"),
        "effective_monthly_quota_eecu_s": base.get("effective_monthly_quota_eecu_s"),
        "effective_daily_eecu_cap_s": base.get("effective_daily_eecu_cap_s"),
        "strict_current_month_usage_eecu_s": None,
        "strict_remaining_monthly_quota_eecu_s": None,
        "cloud_monitoring_query_performed": False,
        "cloud_monitoring_limitation_inherited": "BILLING_REQUIRED",
        "visible_matching_operation_count": len(matching),
        "visible_state_counts": dict(Counter(str(row.get("state") or "UNKNOWN") for row in matching)),
        "active_or_queued_operation_count": len(active_matching),
        "all_project_active_operation_count": len(active),
        "all_active_operations_known": len(active_unknown) == 0,
        "hidden_operation_count": len(hidden),
        "duplicate_operation_count": len(duplicates),
        "ambiguous_operation_count": len(ambiguous),
        "quota_or_restricted_mode_failure_count": len(quota_failures),
        "quota_or_restricted_mode_failure_samples": quota_failures[:20],
        "checks": checks,
        "earth_engine_task_submitted": False,
        "earth_engine_task_retried": False,
        "earth_engine_task_cancelled": False,
        "credentials_logged": False,
    }
    write(OUTPUT, report)
    return report


def main() -> int:
    report = refresh_runtime_quota()
    print(json.dumps({
        "status": report["status"],
        "registration": report["registration_state"],
        "active": report["active_or_queued_operation_count"],
        "quota_failures": report["quota_or_restricted_mode_failure_count"],
        "cloud_monitoring_query_performed": False,
        "output": str(OUTPUT),
    }, indent=2))
    return 0 if report["status"] == "PASS_STAGE3_NONCOMMERCIAL_RUNTIME_REFRESH" else 2


if __name__ == "__main__":
    raise SystemExit(main())
