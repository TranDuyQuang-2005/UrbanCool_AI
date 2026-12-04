"""Archive one rejected sample attempt, delete its exact EE asset, and mark it retryable."""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import ee


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/remote_sample_tasks.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("batch_id")
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    ee.Initialize(project="urbancool-ai-huit-2026")
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    matches = [item for item in queue["tasks"] if item["batch_id"] == args.batch_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one queue item, got {len(matches)}")
    item = matches[0]
    if item["local_status"] != "COMPLETED" or not item.get("asset_id"):
        raise RuntimeError(f"Only an exact completed sample asset may be retried: {item['local_status']}")
    timestamp = datetime.now(timezone.utc).isoformat()
    history = item.setdefault("attempt_history", [])
    history.append({
        "attempt": item["attempts"], "task_id": item.get("task_id"),
        "asset_id": item["asset_id"], "output_csv": item.get("output_csv"),
        "sha256": item.get("sha256"), "rejected_at_utc": timestamp, "reason": args.reason,
    })
    if item.get("output_csv"):
        source = ROOT / item["output_csv"]
        archive = ROOT / "data/outputs/rejected_sample_attempts" / f"{item['batch_id']}_attempt{item['attempts']}.csv"
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, archive)
    # The exact asset identifier is taken from the single validated queue row.
    ee.data.deleteAsset(item["asset_id"])
    item.update(
        local_status="FAILED", remote_state="REJECTED_BY_LOCAL_QC", task_id=None,
        error_message=args.reason, output_csv=None, sha256=None, downloaded_at_utc=None,
        completed_at_utc=None, duration_ms=None, batch_eecu_usage_seconds=None,
    )
    queue["updated_at_utc"] = timestamp
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "READY_FOR_RETRY", "batch_id": item["batch_id"],
                      "attempts_used": item["attempts"], "max_attempts": item["max_attempts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
