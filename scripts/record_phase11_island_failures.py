"""Persist island null-coverage retry evidence before null-safe resubmission."""
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data/outputs/phase11_tranche_tasks.json"
ITEMS = {
    "phase11_con_dao_T33_48_2024_01": [
        (1, "7D7P73HPQA3RZ5YUIEGKIUDR", 74.60458374),
        (2, "VBCB52ZWPO4D2JZANAMHMSAS", 15.217710494),
    ],
    "phase11_con_dao_T33_48_2024_02": [
        (1, "MTVSBG6F4R76UGS7ASCED4LU", 73.412574768),
    ],
}


def main() -> int:
    queue = json.loads(PATH.read_text(encoding="utf-8"))
    for task in queue["tasks"]:
        if task["batch_id"] not in ITEMS:
            continue
        task["attempt_history"] = [
            {"attempt": number, "task_id": task_id, "remote_state": "FAILED",
             "batch_eecu_usage_seconds": eecu,
             "error_message": "Number.gt received null climate source-coverage flag on island cell ID=36.",
             "recorded_at_utc": datetime.now(timezone.utc).isoformat()}
            for number, task_id, eecu in ITEMS[task["batch_id"]]
        ]
    PATH.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    print("island failure history recorded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
