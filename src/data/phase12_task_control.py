"""Deterministic controls for Phase-12 Earth Engine task lifecycles.

The helpers in this module are deliberately independent of the Earth Engine
client so retry, recovery and duplicate-prevention behaviour can be tested
without remote credentials.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Iterable, Mapping


TRANSIENT_PATTERNS = {
    "NETWORK_CLIENT_TIMEOUT": (r"network", r"client.*timeout", r"connection.*reset"),
    "RATE_LIMIT_QUOTA": (r"rate limit", r"too many requests", r"quota.*temporar", r"429"),
    "EARTH_ENGINE_TIMEOUT": (r"timed? out", r"deadline exceeded", r"internal error"),
}
LOGIC_PATTERNS = {
    "NULL_GEOMETRY": (r"null geometry",),
    "NULL_SOURCE_COVERAGE": (r"source-coverage flag", r"number\.gt received null"),
    "INVALID_SCHEMA": (r"invalid schema", r"missing.*column", r"property.*not found"),
    "MISSING_BANDS": (r"band.*not found", r"no band named", r"missing bands?"),
    "EMPTY_COLLECTION": (r"empty collection", r"collection.*contains no images"),
    "EXPORT_DESTINATION": (r"asset.*already exists", r"permission.*asset", r"export destination"),
}
RESOURCE_PATTERNS = {
    "USER_MEMORY_LIMIT": (r"user memory limit exceeded",),
    "COMPUTATION_MEMORY": (r"computation.*memory", r"memory capacity exceeded"),
}


def classify_failure(message: str | None) -> dict[str, object]:
    """Classify a remote error and state whether unchanged retry is safe."""
    text = (message or "").strip().lower()
    for category, patterns in TRANSIENT_PATTERNS.items():
        if any(re.search(pattern, text) for pattern in patterns):
            return {"category": category, "retryable": True, "requires_code_change": False}
    for category, patterns in RESOURCE_PATTERNS.items():
        if any(re.search(pattern, text) for pattern in patterns):
            return {"category": category, "retryable": False, "requires_code_change": True}
    for category, patterns in LOGIC_PATTERNS.items():
        if any(re.search(pattern, text) for pattern in patterns):
            return {"category": category, "retryable": False, "requires_code_change": True}
    return {"category": "UNKNOWN", "retryable": False, "requires_code_change": True}


def retry_delay_seconds(attempt: int, base_seconds: int = 60, cap_seconds: int = 3600) -> int:
    """Return deterministic capped exponential backoff for a 1-based attempt."""
    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    return min(cap_seconds, base_seconds * (2 ** (attempt - 1)))


def retry_not_before(failed_at: str, attempt: int) -> str:
    stamp = datetime.fromisoformat(failed_at.replace("Z", "+00:00"))
    return (stamp + timedelta(seconds=retry_delay_seconds(attempt))).astimezone(timezone.utc).isoformat()


def canonical_output_key(task: Mapping[str, object]) -> str:
    """Stable logical output key used for idempotent submission."""
    required = ("export_tile_id", "year", "month")
    missing = [name for name in required if task.get(name) is None]
    if missing:
        raise ValueError(f"Missing output-key fields: {missing}")
    return f"{task['export_tile_id']}:{int(task['year']):04d}-{int(task['month']):02d}"


def submission_fingerprint(task: Mapping[str, object]) -> str:
    material = "|".join((canonical_output_key(task), str(task.get("asset_id", "")), str(task.get("schema_version", ""))))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def assert_unique_outputs(tasks: Iterable[Mapping[str, object]]) -> None:
    seen: dict[str, str] = {}
    for task in tasks:
        key = canonical_output_key(task)
        batch = str(task.get("batch_id", "<unknown>"))
        if key in seen:
            raise ValueError(f"Duplicate remote output {key}: {seen[key]} and {batch}")
        seen[key] = batch


def recover_task_id(task: Mapping[str, object], remote_tasks: Iterable[Mapping[str, object]]) -> str | None:
    """Recover one unambiguous task id by description and destination asset."""
    matches = []
    for remote in remote_tasks:
        description = remote.get("description") or remote.get("config", {}).get("description")
        destination = remote.get("destination_uris") or remote.get("config", {}).get("assetExportOptions", {}).get("earthEngineDestination", {}).get("name")
        description_match = description == task.get("batch_id")
        destination_match = bool(destination and str(task.get("asset_id")) in str(destination))
        if description_match or destination_match:
            task_id = remote.get("id") or remote.get("name")
            if task_id:
                matches.append(str(task_id).split("/")[-1])
    unique = sorted(set(matches))
    if len(unique) > 1:
        raise ValueError(f"Ambiguous task recovery for {task.get('batch_id')}: {unique}")
    return unique[0] if unique else None


def may_submit(task: Mapping[str, object], *, asset_exists: bool, now_utc: datetime | None = None) -> tuple[bool, str]:
    """Return an idempotent submission decision and an auditable reason."""
    if asset_exists:
        return False, "DESTINATION_ASSET_EXISTS"
    if task.get("task_id") and task.get("remote_state") in {"READY", "RUNNING", "COMPLETED"}:
        return False, "REMOTE_TASK_ALREADY_ACTIVE_OR_COMPLETE"
    if task.get("local_status") in {"COMPLETED", "VALIDATED", "DOWNLOADED"}:
        return False, "LOCAL_TASK_TERMINAL"
    attempts = int(task.get("attempts", 0))
    if attempts >= int(task.get("max_attempts", 3)):
        return False, "MAX_ATTEMPTS_REACHED"
    if task.get("local_status") == "FAILED":
        classification = task.get("failure_classification") or classify_failure(str(task.get("error_message", "")))
        if not classification.get("retryable"):
            return False, "NON_RETRYABLE_FAILURE_REQUIRES_REMEDIATION"
        not_before = task.get("retry_not_before_utc")
        if not_before:
            now_utc = now_utc or datetime.now(timezone.utc)
            threshold = datetime.fromisoformat(str(not_before).replace("Z", "+00:00"))
            if now_utc < threshold:
                return False, "BACKOFF_ACTIVE"
    return True, "SUBMIT"
