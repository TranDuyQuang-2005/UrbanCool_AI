"""Record the two pre-fix null-geometry attempts without altering task scope."""
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/phase11_tranche_tasks.json"
HISTORY = {
    "phase11_hcm_urban_T34_59_2024_01": [
        (1, "6HKTHCHWREOTXYSFCJLV7ZBH", 106.868576049),
        (2, "W7QEP7DZMQIO3J6RVY3U7TCK", 110.043441772),
    ],
    "phase11_hcm_urban_T34_59_2024_02": [
        (1, "XJDKAXLCN5MST3NARJVUJYTP", 129.919647216),
        (2, "FVJEPTAL5GQZWMKF7YCPMXHE", 102.390045166),
    ],
}


def main() -> int:
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    for task in queue["tasks"]:
        if task["batch_id"] not in HISTORY:
            continue
        task["attempt_history"] = [
            {"attempt": attempt, "task_id": task_id, "remote_state": "FAILED",
             "batch_eecu_usage_seconds": eecu,
             "error_message": "Unable to export features with null geometry.",
             "recorded_at_utc": datetime.now(timezone.utc).isoformat()}
            for attempt, task_id, eecu in HISTORY[task["batch_id"]]
        ]
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    print("recorded 4 failed attempts; final retry will use restored grid geometry")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
