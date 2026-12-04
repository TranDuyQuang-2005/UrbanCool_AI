"""Recover a known EE task identifier after client interruption post-submit."""
import argparse
import json
from pathlib import Path

import ee


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/remote_sample_tasks.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("batch_id")
    parser.add_argument("task_id")
    args = parser.parse_args()
    ee.Initialize(project="urbancool-ai-huit-2026")
    status = ee.data.getTaskStatus(args.task_id)[0]
    if status.get("description") != args.batch_id:
        raise RuntimeError(f"Task description mismatch: {status.get('description')}")
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    matches = [item for item in queue["tasks"] if item["batch_id"] == args.batch_id]
    if len(matches) != 1:
        raise RuntimeError("Queue batch_id is not unique")
    item = matches[0]
    item["task_id"] = args.task_id
    item["remote_state"] = status.get("state")
    item["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
    if item["attempts"] == 0:
        item["attempts"] = 1
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"batch_id": args.batch_id, "task_id": args.task_id,
                      "remote_state": status.get("state")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
