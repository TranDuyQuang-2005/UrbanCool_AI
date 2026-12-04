"""Preserve a failed EE task in sample queue history before retry."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/remote_sample_tasks.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("batch_id")
    args = parser.parse_args()
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    matches = [x for x in queue["tasks"] if x["batch_id"] == args.batch_id]
    if len(matches) != 1 or matches[0]["local_status"] != "FAILED":
        raise RuntimeError("Expected exactly one FAILED queue row")
    item = matches[0]
    item.setdefault("attempt_history", []).append({
        "attempt": item["attempts"], "task_id": item["task_id"],
        "remote_state": item["remote_state"], "batch_eecu_usage_seconds": item.get("batch_eecu_usage_seconds"),
        "error_message": item.get("error_message"), "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    item["task_id"] = None
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(item["attempt_history"][-1], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
