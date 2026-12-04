"""Measure a full Phase-14 validation pass without modifying source datasets."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase14_data_preparation" / "resource_validation.json"


def main() -> int:
    disk_before = shutil.disk_usage(ROOT)
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="urbancool_phase14_resource_") as temp_dir:
        stdout_path = Path(temp_dir) / "validation_stdout.json"
        with stdout_path.open("w", encoding="utf-8") as stdout_handle:
            process = subprocess.Popen(
                [sys.executable, str(ROOT / "tools" / "validate_phase14_data.py")],
                cwd=ROOT, stdout=stdout_handle, stderr=subprocess.PIPE, text=True,
            )
            peak_rss = 0
            while process.poll() is None:
                try:
                    root = psutil.Process(process.pid)
                    rss = root.memory_info().rss + sum(child.memory_info().rss for child in root.children(recursive=True))
                    peak_rss = max(peak_rss, rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                time.sleep(0.05)
            _, stderr = process.communicate()
        stdout = stdout_path.read_text(encoding="utf-8")
    disk_after = shutil.disk_usage(ROOT)
    validation = json.loads(stdout)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if process.returncode == 0 and validation.get("status") == "PASS" else "FAIL",
        "measured_workload": "complete tools/validate_phase14_data.py pass over promoted master, pairs, source/artifact hashes and QC invariants",
        "wall_seconds": time.time() - started,
        "peak_rss_bytes": peak_rss,
        "peak_rss_mib": peak_rss / 1024**2,
        "disk_free_before_bytes": disk_before.free,
        "disk_free_after_bytes": disk_after.free,
        "disk_free_delta_bytes": disk_after.free - disk_before.free,
        "rebuild_memory_design": "16,384-row streaming batches for master and one export tile at a time for forecasting pairs; no all-master pandas concatenation",
        "rebuild_peak_rss_note": "Not instrumented during the completed promotion; do not substitute this validation peak as rebuild peak.",
        "stderr": stderr,
    }
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
