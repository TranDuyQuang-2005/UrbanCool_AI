"""Read-only local/remote runtime reconciliation for Phase 18 annual tasks."""
from __future__ import annotations

import collections
import json
from datetime import datetime, timezone
from pathlib import Path

import ee


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "reports" / "phase18_annual" / "full_city_2025_task_registry.json"
OUTPUT = ROOT / "reports" / "phase18_annual" / "remote_runtime_reconciliation.json"
PROJECT = "urbancool-ai-huit-2026"


def main() -> None:
    ee.Initialize(project=PROJECT)
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    tasks = [task for task in registry["tasks"] if task.get("task_id")]
    task_ids = [task["task_id"] for task in tasks]
    statuses = []
    for offset in range(0, len(task_ids), 50):
        statuses.extend(ee.data.getTaskStatus(task_ids[offset:offset + 50]))
    remote = {item["id"]: item for item in statuses}
    pairs = [
        {
            "task_key": task["task_key"],
            "task_id": task["task_id"],
            "local": task["status"],
            "remote": remote.get(task["task_id"], {}).get("state", "REMOTE_MISSING"),
        }
        for task in tasks
    ]
    expected = {
        "QC_COMPLETED": "COMPLETED",
        "RUNNING": "RUNNING",
        "READY": "READY",
        "SUBMITTED": "READY",
    }
    mismatches = [item for item in pairs if expected.get(item["local"]) != item["remote"]]
    payload = {
        "mode": "READ_ONLY_NO_SUBMIT_NO_CANCEL_NO_REGISTRY_WRITE",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "queried_current_task_ids": len(task_ids),
        "local_counts": dict(collections.Counter(item["local"] for item in pairs)),
        "remote_counts": dict(collections.Counter(item["remote"] for item in pairs)),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "active": [item for item in pairs if item["local"] in {"RUNNING", "READY", "SUBMITTED"}],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
