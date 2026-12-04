"""Read-only Google Cloud / Earth Engine quota evidence for Historical Stage 2.

This script never creates or mutates an Earth Engine operation.  It reuses the
credential accepted by ``ee.Initialize`` and records only non-secret project,
quota, and usage metadata.  Tokens and credential objects are never serialized.
"""
from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import ee
from google.auth.transport.requests import AuthorizedSession


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
OUTPUT = OUT / "historical_stage2_quota_verification_20261130.json"
PROJECT = "urbancool-ai-huit-2026"
STAGE2_INCREMENTAL_EECU_S = 325.0
COMMUNITY_MONTHLY_EECU_S = 150.0 * 3600.0
DOCUMENTED_DEFAULT_AVERAGE_BATCH_CONCURRENCY = 2
MONITORING_BASE = f"https://monitoring.googleapis.com/v3/projects/{PROJECT}/timeSeries"
SERVICE_USAGE_URL = (
    f"https://serviceusage.googleapis.com/v1beta1/projects/{PROJECT}/services/"
    "earthengine.googleapis.com/consumerQuotaMetrics"
)
CLOUD_QUOTAS_URL = (
    f"https://cloudquotas.googleapis.com/v1/projects/{PROJECT}/locations/global/"
    "services/earthengine.googleapis.com/quotaInfos"
)
RESOURCE_MANAGER_PERMISSIONS_URL = (
    f"https://cloudresourcemanager.googleapis.com/v1/projects/{PROJECT}:testIamPermissions"
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def response_summary(response) -> dict:
    summary = {"http_status": response.status_code, "ok": bool(response.ok)}
    try:
        payload = response.json()
    except Exception:
        payload = None
    if not response.ok:
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        summary.update(
            {
                "error_status": error.get("status"),
                "error_message": error.get("message") or response.text[:1000],
            }
        )
    return summary


def get_all(session: AuthorizedSession, url: str, params: dict, item_key: str) -> tuple[list, dict]:
    items: list = []
    page_token = None
    pages = 0
    last_summary: dict = {}
    while True:
        request_params = dict(params)
        if page_token:
            request_params["pageToken"] = page_token
        response = session.get(url, params=request_params, timeout=60)
        last_summary = response_summary(response)
        pages += 1
        if not response.ok:
            return items, {**last_summary, "pages": pages}
        payload = response.json()
        items.extend(payload.get(item_key, []))
        page_token = payload.get("nextPageToken")
        if not page_token:
            return items, {**last_summary, "pages": pages}


def metric_value(point: dict) -> float:
    value = point.get("value", {})
    for key in ("doubleValue", "int64Value"):
        if key in value:
            return float(value[key])
    return 0.0


def current_month_batch_operation_lower_bound(month_start: datetime, checked: datetime) -> dict:
    """Summarize visible batch operations without claiming total quota usage.

    Earth Engine task metadata does not account for interactive computation and
    task-list retention is not a billing/monitoring contract.  This is useful
    corroborating evidence only when Cloud Monitoring is unavailable.
    """
    start_ms = int(month_start.timestamp() * 1000)
    end_ms = int(checked.timestamp() * 1000)
    records = ee.data.getTaskList()
    selected: list[dict] = []
    state_counts: dict[str, int] = {}
    for row in records:
        operation_ms = row.get("start_timestamp_ms") or row.get("creation_timestamp_ms")
        try:
            operation_ms = int(operation_ms)
        except (TypeError, ValueError):
            continue
        if not (start_ms <= operation_ms <= end_ms):
            continue
        state = str(row.get("state") or "UNKNOWN")
        state_counts[state] = state_counts.get(state, 0) + 1
        selected.append(row)
    terminal = [row for row in selected if row.get("state") in {"COMPLETED", "FAILED", "CANCELLED"}]
    reported = [
        float(row["batch_eecu_usage_seconds"])
        for row in terminal
        if row.get("batch_eecu_usage_seconds") is not None
    ]
    quota_tokens = (
        "quota", "restricted mode", "resource exhausted", "resource_exhausted",
        "too many requests", "http 429", "http 403",
    )
    quota_failures = []
    for row in selected:
        if row.get("state") != "FAILED":
            continue
        message = str(row.get("error_message") or row.get("error") or "")
        if any(token in message.lower() for token in quota_tokens):
            quota_failures.append(
                {
                    "id": row.get("id"),
                    "description": row.get("description"),
                    "error_message": message[:2000],
                }
            )
    return {
        "source": "EARTH_ENGINE_VISIBLE_BATCH_TASK_METADATA",
        "visible_task_count": len(selected),
        "state_counts": state_counts,
        "terminal_tasks_with_reported_eecu": len(reported),
        "terminal_tasks_missing_eecu": len(terminal) - len(reported),
        "reported_batch_eecu_s_lower_bound": float(sum(reported)),
        "active_or_queued_tasks": sum(
            state_counts.get(state, 0) for state in ("READY", "RUNNING")
        ),
        "quota_or_restricted_mode_failure_count": len(quota_failures),
        "quota_or_restricted_mode_failure_samples": quota_failures[:20],
        "authoritative_current_month_total": False,
        "limitations": [
            "EXCLUDES_INTERACTIVE_COMPUTATION",
            "TASK_LIST_RETENTION_IS_NOT_A_USAGE_ACCOUNTING_CONTRACT",
            "CANNOT_REPLACE_CLOUD_MONITORING_USAGE_METRIC",
        ],
    }


def query_metric(session: AuthorizedSession, metric_type: str, start: str, end: str) -> dict:
    series, access = get_all(
        session,
        MONITORING_BASE,
        {
            "filter": f'metric.type = "{metric_type}"',
            "interval.startTime": start,
            "interval.endTime": end,
            "view": "FULL",
            "pageSize": 100000,
        },
        "timeSeries",
    )
    totals: dict[str, float] = {}
    points = 0
    for row in series:
        labels = row.get("metric", {}).get("labels", {})
        compute_type = labels.get("compute_type") or labels.get("computeType") or "UNLABELED"
        value = sum(metric_value(point) for point in row.get("points", []))
        points += len(row.get("points", []))
        totals[compute_type] = totals.get(compute_type, 0.0) + value
    return {
        "metric_type": metric_type,
        "access": access,
        "time_series": len(series),
        "points": points,
        "by_compute_type_eecu_s": totals,
        "total_eecu_s": float(sum(totals.values())),
    }


def quota_limits(metrics: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for metric in metrics:
        name = metric.get("metric", "")
        if not any(
            token in name.lower()
            for token in ("eecu", "cpu", "concurrent", "batch", "export")
        ):
            continue
        for limit in metric.get("consumerQuotaLimits", []):
            row = {
                "metric": name,
                "unit": metric.get("unit"),
                "limit_name": limit.get("name"),
                "display_name": limit.get("displayName"),
                "quota_buckets": [],
            }
            for bucket in limit.get("quotaBuckets", []):
                row["quota_buckets"].append(
                    {
                        "effective_limit": bucket.get("effectiveLimit"),
                        "default_limit": bucket.get("defaultLimit"),
                        "dimensions": bucket.get("dimensions", {}),
                    }
                )
            rows.append(row)
    return rows


def batch_concurrency_evidence(service_limits: list[dict], cloud_quotas: list[dict]) -> dict:
    """Return only explicit, project-effective batch/concurrency quota values.

    The public Earth Engine project config does not expose this limit.  Do not
    substitute the documented default when the user requested project-specific
    quota verification.
    """
    candidates: list[dict] = []
    for row in service_limits:
        searchable = " ".join(
            str(row.get(key) or "")
            for key in ("metric", "limit_name", "display_name")
        ).lower()
        if not any(token in searchable for token in ("concurrent", "batch")):
            continue
        for bucket in row.get("quota_buckets", []):
            value = bucket.get("effective_limit")
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if numeric >= 0:
                candidates.append(
                    {
                        "source": "SERVICE_USAGE_EFFECTIVE_LIMIT",
                        "metric": row.get("metric"),
                        "limit_name": row.get("limit_name"),
                        "dimensions": bucket.get("dimensions", {}),
                        "effective_limit": numeric,
                    }
                )

    # Cloud Quotas response shapes can vary by service.  Preserve matching raw
    # records for audit, but only accept values explicitly named quotaValue or
    # effectiveLimit; never guess from unrelated numeric metadata.
    def visit(value, context: str = "") -> None:
        if isinstance(value, dict):
            searchable = " ".join(
                str(value.get(key) or "")
                for key in (
                    "name", "quotaId", "metric", "quotaDisplayName",
                    "metricDisplayName", "displayName",
                )
            ).lower()
            next_context = f"{context} {searchable}".strip()
            if any(token in next_context for token in ("concurrent", "batch")):
                for key in ("quotaValue", "effectiveLimit"):
                    if key in value:
                        try:
                            numeric = float(value[key])
                        except (TypeError, ValueError):
                            continue
                        if numeric >= 0:
                            candidates.append(
                                {
                                    "source": "CLOUD_QUOTAS_EFFECTIVE_LIMIT",
                                    "field": key,
                                    "context": next_context[:1000],
                                    "effective_limit": numeric,
                                }
                            )
            for child in value.values():
                visit(child, next_context)
        elif isinstance(value, list):
            for child in value:
                visit(child, context)

    visit(cloud_quotas)
    effective = min(
        (row["effective_limit"] for row in candidates if row["effective_limit"] > 0),
        default=None,
    )
    return {
        "required_for_stage2": 2,
        "effective_limit": effective,
        "verified_from_project_quota_api": effective is not None,
        "pass": effective is not None and effective >= 2,
        "candidates": candidates,
        "documented_default_not_used_as_project_evidence": 2,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--required-incremental-eecu-s", type=float,
        default=STAGE2_INCREMENTAL_EECU_S,
        help="Bounded internal envelope that the read-only quota evidence must support.",
    )
    parser.add_argument("--authorization-scope", default="STAGE2")
    args = parser.parse_args()
    required_incremental_eecu_s = float(args.required_incremental_eecu_s)
    if required_incremental_eecu_s <= 0:
        raise ValueError("--required-incremental-eecu-s must be positive")

    checked = datetime.now(timezone.utc)
    pacific = checked.astimezone(ZoneInfo("America/Los_Angeles"))
    month_start_pacific = pacific.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    start = month_start_pacific.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    end = checked.isoformat().replace("+00:00", "Z")

    ee.Initialize(project=PROJECT)
    project_config = ee.data.getProjectConfig()
    credentials = ee._state.get_state().credentials
    if credentials is None:
        raise RuntimeError("Earth Engine initialized without reusable Google credentials")
    session = AuthorizedSession(credentials)
    # The Earth Engine OAuth credential may not carry a quota_project_id even
    # though the target project is explicit in each resource URL.  Pin the
    # standard consumer-project header so Service Usage / Monitoring do not
    # accidentally evaluate API enablement against an OAuth client project.
    session.headers.update({"x-goog-user-project": PROJECT})

    requested_permissions = [
        "monitoring.timeSeries.list",
        "serviceusage.services.get",
        "serviceusage.quotas.get",
        "cloudquotas.quotas.get",
        "cloudquotas.quotaPreferences.get",
        "cloudquotas.quotaPreferences.list",
    ]
    permission_response = session.post(
        RESOURCE_MANAGER_PERMISSIONS_URL,
        json={"permissions": requested_permissions},
        timeout=60,
    )
    permission_access = response_summary(permission_response)
    granted_permissions = (
        permission_response.json().get("permissions", []) if permission_response.ok else []
    )
    service_enablement = {}
    for service_name in (
        "monitoring.googleapis.com",
        "serviceusage.googleapis.com",
        "cloudquotas.googleapis.com",
    ):
        response = session.get(
            f"https://serviceusage.googleapis.com/v1/projects/{PROJECT}/services/{service_name}",
            timeout=60,
        )
        entry = response_summary(response)
        if response.ok:
            payload = response.json()
            entry.update({"name": payload.get("name"), "state": payload.get("state")})
        service_enablement[service_name] = entry

    completed = query_metric(
        session, "earthengine.googleapis.com/project/cpu/usage_time", start, end
    )
    in_progress = query_metric(
        session, "earthengine.googleapis.com/project/cpu/in_progress_usage_time", start, end
    )

    service_metrics, service_access = get_all(
        session, SERVICE_USAGE_URL, {"pageSize": 200}, "metrics"
    )
    service_limits = quota_limits(service_metrics)
    cloud_quotas, cloud_quotas_access = get_all(
        session, CLOUD_QUOTAS_URL, {"pageSize": 1000}, "quotaInfos"
    )
    batch_concurrency = batch_concurrency_evidence(
        service_limits, cloud_quotas
    )
    monthly_limit_candidates = [
        float(bucket["effective_limit"])
        for row in service_limits
        if "monthly_eecu_usage_time" in str(row.get("metric") or "")
        for bucket in row.get("quota_buckets", [])
        if bucket.get("effective_limit") is not None
    ]
    daily_limit_candidates = [
        float(bucket["effective_limit"])
        for row in service_limits
        if "daily_eecu_usage_time" in str(row.get("metric") or "")
        for bucket in row.get("quota_buckets", [])
        if bucket.get("effective_limit") is not None
    ]
    effective_monthly_limit = min(monthly_limit_candidates, default=None)
    effective_daily_limit = min(daily_limit_candidates, default=None)
    selected_tier = (
        "COMMUNITY_INFERRED_FROM_EFFECTIVE_MONTHLY_QUOTA"
        if effective_monthly_limit == COMMUNITY_MONTHLY_EECU_S
        else "UNKNOWN_NOT_EXPOSED_BY_PUBLIC_PROJECT_CONFIG_API"
    )
    batch_operation_lower_bound = current_month_batch_operation_lower_bound(
        month_start_pacific.astimezone(timezone.utc), checked
    )

    registration_pass = project_config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY"
    monitoring_pass = completed["access"].get("ok") is True
    observed_monthly = completed["total_eecu_s"] if monitoring_pass else None
    remaining_lower_bound = (
        COMMUNITY_MONTHLY_EECU_S - observed_monthly if observed_monthly is not None else None
    )
    monthly_headroom_pass = bool(
        remaining_lower_bound is not None and remaining_lower_bound >= required_incremental_eecu_s
    )

    # Exact selected tier is not exposed by getProjectConfig.  The quota APIs
    # must therefore be readable before execution can claim verified remaining
    # quota; otherwise the user-requested lock remains in force.
    quota_api_pass = service_access.get("ok") is True or cloud_quotas_access.get("ok") is True
    monitoring_error = str(completed.get("access", {}).get("error_message") or "")
    monitoring_unavailable_because_billing = (
        not monitoring_pass and "requires billing to be enabled" in monitoring_error.lower()
    )
    community_monthly_quota_verified = (
        registration_pass and effective_monthly_limit == COMMUNITY_MONTHLY_EECU_S
    )
    daily_cap_allows_bounded_stage2 = (
        effective_daily_limit is not None
        and (
            effective_daily_limit >= 9_000_000_000_000_000_000
            or effective_daily_limit >= required_incremental_eecu_s
        )
    )
    quota_exhaustion_evidence_detected = bool(
        batch_operation_lower_bound["reported_batch_eecu_s_lower_bound"]
        >= (effective_monthly_limit or float("inf"))
        or batch_operation_lower_bound["quota_or_restricted_mode_failure_count"] > 0
    )
    noncommercial_bounded_gate_pass = bool(
        community_monthly_quota_verified
        and quota_api_pass
        and monitoring_unavailable_because_billing
        and daily_cap_allows_bounded_stage2
        and not quota_exhaustion_evidence_detected
        and batch_operation_lower_bound["active_or_queued_tasks"] == 0
    )
    batch_concurrency_pass = batch_concurrency["pass"]
    quota_gate_pass = (
        registration_pass
        and monitoring_pass
        and monthly_headroom_pass
        and quota_api_pass
        and batch_concurrency_pass
    )
    blockers: list[str] = []
    if not registration_pass:
        blockers.append("EARTH_ENGINE_PROJECT_NOT_REGISTERED_NONCOMMERCIALLY")
    if not monitoring_pass:
        blockers.append("CLOUD_MONITORING_USAGE_NOT_READABLE")
    if not monthly_headroom_pass:
        blockers.append("COMMUNITY_TIER_MONTHLY_HEADROOM_NOT_VERIFIED")
    if not quota_api_pass:
        blockers.append("GOOGLE_CLOUD_QUOTA_LIMITS_NOT_READABLE")
    if not batch_concurrency_pass:
        blockers.append("BATCH_CONCURRENCY_LIMIT_NOT_PROJECT_VERIFIED")
    noncommercial_blockers: list[str] = []
    if not community_monthly_quota_verified:
        noncommercial_blockers.append("COMMUNITY_MONTHLY_QUOTA_NOT_VERIFIED")
    if not quota_api_pass:
        noncommercial_blockers.append("QUOTA_API_NOT_READABLE")
    if not monitoring_unavailable_because_billing:
        noncommercial_blockers.append("MONITORING_FAILURE_IS_NOT_CONFIRMED_BILLING_LIMITATION")
    if not daily_cap_allows_bounded_stage2:
        noncommercial_blockers.append("DAILY_EECU_CAP_NOT_SUFFICIENT_OR_UNKNOWN")
    if quota_exhaustion_evidence_detected:
        noncommercial_blockers.append("QUOTA_OR_RESTRICTED_MODE_EVIDENCE_DETECTED")
    if batch_operation_lower_bound["active_or_queued_tasks"]:
        noncommercial_blockers.append("PREEXISTING_REMOTE_ACTIVE_OR_QUEUED_OPERATIONS")

    report = {
        "status": "PASS_QUOTA_VERIFIED" if quota_gate_pass else "LOCKED_QUOTA_NOT_FULLY_VERIFIED",
        "checked_at_utc": now(),
        "mode": "READ_ONLY_NO_EARTH_ENGINE_OPERATIONS_CREATED",
        "project": PROJECT,
        "project_config": project_config,
        "credential_diagnostics": {
            "credential_type": type(credentials).__name__,
            "oauth_scopes": sorted(getattr(credentials, "scopes", None) or []),
            "oauth_granted_scopes": sorted(getattr(credentials, "granted_scopes", None) or []),
            "quota_project_id": getattr(credentials, "quota_project_id", None),
            "request_consumer_project_header": PROJECT,
            "tokens_or_secrets_logged": False,
        },
        "iam_permission_diagnostics": {
            "access": permission_access,
            "requested_permissions": requested_permissions,
            "granted_permissions": granted_permissions,
            "missing_permissions": (
                sorted(set(requested_permissions) - set(granted_permissions))
                if permission_access.get("ok") is True
                else None
            ),
            "missing_permissions_determinate": permission_access.get("ok") is True,
        },
        "api_enablement_diagnostics": service_enablement,
        "registration_pass": registration_pass,
        "selected_noncommercial_tier": selected_tier,
        "effective_monthly_quota_eecu_s": effective_monthly_limit,
        "effective_daily_eecu_cap_s": effective_daily_limit,
        "tier_inference_is_direct_selection_evidence": False,
        "official_policy_evidence": {
            "community_monthly_eecu_hours": 150.0,
            "community_monthly_eecu_s": COMMUNITY_MONTHLY_EECU_S,
            "default_when_no_tier_selected": "COMMUNITY",
            "usage_reset": "FIRST_DAY_OF_MONTH_PACIFIC_TIME",
            "source": "https://developers.google.com/earth-engine/guides/noncommercial_tiers",
            "monitoring_source": "https://developers.google.com/earth-engine/guides/monitoring_usage",
        },
        "month_interval": {"start_utc": start, "end_utc": end},
        "completed_usage": completed,
        "in_progress_usage": in_progress,
        "visible_batch_operation_usage_lower_bound": batch_operation_lower_bound,
        "community_monthly_remaining_lower_bound_eecu_s": remaining_lower_bound,
        "authorization_scope": str(args.authorization_scope),
        "required_incremental_budget_eecu_s": required_incremental_eecu_s,
        "stage2_incremental_budget_eecu_s": required_incremental_eecu_s,
        "monthly_headroom_pass": monthly_headroom_pass,
        "service_usage": {
            "access": service_access,
            "relevant_limits": service_limits,
            "returned_metric_count": len(service_metrics),
            "all_metric_names": [row.get("metric") for row in service_metrics],
        },
        "cloud_quotas": {
            "access": cloud_quotas_access,
            "returned_quota_info_count": len(cloud_quotas),
            "all_quota_ids": [row.get("quotaId") for row in cloud_quotas],
            "relevant_quota_infos": [
                row for row in cloud_quotas
                if any(
                    token in json.dumps(row).lower()
                    for token in ("eecu", "cpu", "concurrent", "batch", "export")
                )
            ],
        },
        "batch_concurrency": batch_concurrency,
        "documented_default_average_batch_concurrency": DOCUMENTED_DEFAULT_AVERAGE_BATCH_CONCURRENCY,
        "project_specific_concurrency_status": (
            "VERIFIED" if batch_concurrency["verified_from_project_quota_api"]
            else "PROJECT_SPECIFIC_CONCURRENCY_UNKNOWN"
        ),
        "noncommercial_bounded_authorization_evidence": {
            "status": (
                "ELIGIBLE_NONCOMMERCIAL_MONITORING_UNAVAILABLE"
                if noncommercial_bounded_gate_pass
                else "LOCKED_NONCOMMERCIAL_BOUNDED_GATE"
            ),
            "gate_pass": noncommercial_bounded_gate_pass,
            "registration_verified": registration_pass,
            "community_monthly_quota_verified": community_monthly_quota_verified,
            "monitoring_usage_unknown": not monitoring_pass,
            "monitoring_unavailable_because_billing": monitoring_unavailable_because_billing,
            "current_month_usage_eecu_s": None,
            "remaining_monthly_quota_eecu_s": None,
            "visible_batch_eecu_is_lower_bound_only": True,
            "daily_cap_allows_bounded_stage2": daily_cap_allows_bounded_stage2,
            "quota_exhaustion_evidence_detected": quota_exhaustion_evidence_detected,
            "project_specific_concurrency_unknown": not batch_concurrency["verified_from_project_quota_api"],
            "documented_scheduling_reference": DOCUMENTED_DEFAULT_AVERAGE_BATCH_CONCURRENCY,
            "initial_validation_task_count": 2,
            "blockers": noncommercial_blockers,
        },
        "quota_api_pass": quota_api_pass,
        "quota_gate_pass": quota_gate_pass,
        "blockers": blockers,
        "cloud_console_check": {
            "quotas_url": f"https://console.cloud.google.com/iam-admin/quotas?project={PROJECT}",
            "monitoring_url": f"https://console.cloud.google.com/monitoring/metrics-explorer?project={PROJECT}",
            "required_manual_evidence_if_locked": [
                "Earth Engine noncommercial tier selected for the project",
                "Current monthly EECU usage and remaining monthly quota",
                "Any custom daily EECU cap and its remaining headroom",
                "Concurrent batch export quota/effective limit",
            ],
        },
        "credentials_logged": False,
        "earth_engine_task_submitted": False,
    }
    write_json(args.output.resolve(), report)
    print(json.dumps({
        "status": report["status"],
        "quota_gate_pass": quota_gate_pass,
        "registration": project_config.get("registrationState"),
        "monthly_usage_eecu_s": observed_monthly,
        "monthly_remaining_lower_bound_eecu_s": remaining_lower_bound,
        "service_usage_http": service_access.get("http_status"),
        "cloud_quotas_http": cloud_quotas_access.get("http_status"),
        "output": str(args.output.resolve()),
    }, indent=2))
    return 0 if quota_gate_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
