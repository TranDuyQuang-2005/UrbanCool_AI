"""Refresh final EE metrics and aggregate successful/failed EECU evidence."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import ee


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data/outputs/phase11_tranche_tasks.json"
OUT = ROOT / "reports/phase11_task_metrics.json"


def main() -> int:
    ee.Initialize(project="urbancool-ai-huit-2026")
    queue = json.loads(PATH.read_text(encoding="utf-8"))
    for task in queue["tasks"]:
        if not task.get("task_id"):
            continue
        status = ee.data.getTaskStatus(task["task_id"])[0]
        task["remote_state"] = status.get("state")
        task["duration_ms"] = status.get("duration_ms")
        task["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
        task["error_message"] = status.get("error_message")
        if status.get("state") == "COMPLETED":
            task["local_status"] = "COMPLETED"
            task["completed_at_utc"] = task.get("completed_at_utc") or datetime.now(timezone.utc).isoformat()
    queue["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    PATH.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    success = [float(task["batch_eecu_usage_seconds"]) for task in queue["tasks"]
               if task.get("remote_state") == "COMPLETED" and task.get("batch_eecu_usage_seconds") is not None]
    failed = [float(item["batch_eecu_usage_seconds"]) for task in queue["tasks"]
              for item in task.get("attempt_history", []) if item.get("batch_eecu_usage_seconds") is not None]
    durations = [int(task["duration_ms"]) for task in queue["tasks"] if task.get("duration_ms") is not None]
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_completed_tasks": len(success), "canonical_eecu_seconds": sum(success),
        "failed_attempts_recorded": len(failed), "failed_attempt_eecu_seconds": sum(failed),
        "total_recorded_eecu_seconds": sum(success) + sum(failed),
        "canonical_duration_ms_sum": sum(durations),
        "note": "No linear extrapolation to full city is made. Failed-attempt EECU is reported separately.",
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
