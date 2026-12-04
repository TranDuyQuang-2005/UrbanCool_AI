"""Measure local resources for the deterministic frozen held-out analysis rerun."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase17_data_recovery" / "holdout_analysis_resource_usage.json"


def main() -> int:
    started = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "analyze_phase17_holdout.py")],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    root = psutil.Process(proc.pid)
    peak_rss = 0
    peak_vms = 0
    while proc.poll() is None:
        processes = [root]
        try:
            processes.extend(root.children(recursive=True))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        rss = 0
        vms = 0
        for item in processes:
            try:
                mem = item.memory_info()
                rss += mem.rss
                vms += mem.vms
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        peak_rss = max(peak_rss, rss)
        peak_vms = max(peak_vms, vms)
        time.sleep(0.05)
    proc.wait()
    result = {
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": "python scripts/analyze_phase17_holdout.py",
        "return_code": proc.returncode,
        "wall_seconds": time.perf_counter() - started,
        "peak_local_rss_bytes": peak_rss,
        "peak_local_vms_bytes": peak_vms,
        "gpu_used": False,
        "vram": "NOT_APPLICABLE",
        "stdout_tail": "NOT_CAPTURED_TO_AVOID_PIPE_BACKPRESSURE",
        "stderr_tail": "NOT_CAPTURED_TO_AVOID_PIPE_BACKPRESSURE",
        "note": "Peak is sampled across the wrapper child process tree at 50 ms intervals.",
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
