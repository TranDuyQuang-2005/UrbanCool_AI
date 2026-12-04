"""Reconcile one successful sample task and its duplicate overwrite failure."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import ee


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/remote_sample_tasks.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("batch_id")
    parser.add_argument("successful_task_id")
    parser.add_argument("duplicate_failed_task_id")
    args = parser.parse_args()
    ee.Initialize(project="urbancool-ai-huit-2026")
    success = ee.data.getTaskStatus(args.successful_task_id)[0]
    failed = ee.data.getTaskStatus(args.duplicate_failed_task_id)[0]
    if success.get("description") != args.batch_id or success.get("state") != "COMPLETED":
        raise RuntimeError("Successful task validation failed")
    if failed.get("description") != args.batch_id or failed.get("state") != "FAILED":
        raise RuntimeError("Duplicate failed task validation failed")
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    matches = [x for x in queue["tasks"] if x["batch_id"] == args.batch_id]
    if len(matches) != 1:
        raise RuntimeError("Queue batch_id is not unique")
    item = matches[0]
    item.setdefault("duplicate_submission_history", []).append({
        "task_id": args.duplicate_failed_task_id, "state": failed.get("state"),
        "error_message": failed.get("error_message"),
        "batch_eecu_usage_seconds": failed.get("batch_eecu_usage_seconds"),
        "reconciled_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    item["task_id"] = args.successful_task_id
    item["remote_state"] = success.get("state")
    item["local_status"] = "COMPLETED"
    item["batch_eecu_usage_seconds"] = success.get("batch_eecu_usage_seconds")
    item["duration_ms"] = success.get("duration_ms")
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"batch_id": args.batch_id, "canonical_task_id": args.successful_task_id,
                      "duplicate_failed_task_id": args.duplicate_failed_task_id}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
