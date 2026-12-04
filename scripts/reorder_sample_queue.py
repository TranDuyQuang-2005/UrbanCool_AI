"""Place one January-2024 task per representative tile at the queue front."""
from __future__ import annotations

import json
from pathlib import Path

QUEUE = Path("data/outputs/remote_sample_tasks.json")
PERIOD_ORDER = {(2024, 1): 0, (2024, 4): 1, (2023, 1): 2}
REGION_ORDER = {"hcm_urban": 0, "binh_duong": 1, "vung_tau": 2, "con_dao": 3}


def main() -> int:
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    queue["tasks"].sort(key=lambda item: (
        PERIOD_ORDER[(item["year"], item["month"])],
        REGION_ORDER[item["representative_region"]],
    ))
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    print([item["batch_id"] for item in queue["tasks"][:4]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
