from datetime import datetime, timezone

import pytest

from src.data.phase12_task_control import (
    assert_unique_outputs,
    classify_failure,
    may_submit,
    recover_task_id,
    retry_delay_seconds,
    submission_fingerprint,
)


def task(**overrides):
    base = {
        "batch_id": "phase12_T1_2_2024_04",
        "export_tile_id": "T1_2",
        "year": 2024,
        "month": 4,
        "asset_id": "projects/p/assets/phase12_T1_2_2024_04",
        "schema_version": "phase12-core-1",
        "local_status": "PENDING",
        "remote_state": None,
        "task_id": None,
        "attempts": 0,
        "max_attempts": 3,
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize("message,category,retryable", [
    ("Unable to export features with null geometry.", "NULL_GEOMETRY", False),
    ("Number.gt received null climate source-coverage flag", "NULL_SOURCE_COVERAGE", False),
    ("User memory limit exceeded", "USER_MEMORY_LIMIT", False),
    ("Client network timeout", "NETWORK_CLIENT_TIMEOUT", True),
    ("429 too many requests", "RATE_LIMIT_QUOTA", True),
])
def test_failure_classification(message, category, retryable):
    result = classify_failure(message)
    assert result["category"] == category
    assert result["retryable"] is retryable


def test_exponential_backoff_is_capped():
    assert [retry_delay_seconds(i) for i in range(1, 5)] == [60, 120, 240, 480]
    assert retry_delay_seconds(20) == 3600


def test_idempotent_submission_and_remediation_gate():
    assert may_submit(task(), asset_exists=False) == (True, "SUBMIT")
    assert may_submit(task(), asset_exists=True)[0] is False
    failed = task(local_status="FAILED", error_message="null geometry", attempts=1)
    assert may_submit(failed, asset_exists=False)[1] == "NON_RETRYABLE_FAILURE_REQUIRES_REMEDIATION"
    delayed = task(local_status="FAILED", error_message="network timeout", attempts=1,
                   retry_not_before_utc="2026-11-22T01:00:00+00:00")
    assert may_submit(delayed, asset_exists=False, now_utc=datetime(2026, 11, 22, tzinfo=timezone.utc))[1] == "BACKOFF_ACTIVE"


def test_task_id_recovery_and_ambiguity():
    remote = [{"id": "ABC", "description": task()["batch_id"]}]
    assert recover_task_id(task(), remote) == "ABC"
    with pytest.raises(ValueError, match="Ambiguous"):
        recover_task_id(task(), remote + [{"id": "DEF", "description": task()["batch_id"]}])


def test_duplicate_output_prevention_and_stable_fingerprint():
    original = task()
    assert submission_fingerprint(original) == submission_fingerprint(dict(original))
    with pytest.raises(ValueError, match="Duplicate remote output"):
        assert_unique_outputs([original, task(batch_id="duplicate")])
