"""Local-only benchmark for the Phase 18 historical scheduler terminal path.

No Earth Engine operation is created or queried.  The benchmark compares the
legacy call graph (which selected every terminal task because it had a remote
task id) with the corrected scheduler and uses the final tranche's observed
QC timestamp span as the real I/O-cost evidence for legacy extrapolation.
"""
from __future__ import annotations

import copy
import csv
import json
import statistics
import time
import tracemalloc
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from scripts import run_phase18_historical_full as runner


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase18_annual" / "historical_stage3_post_tranche1_audit"
SIZES = (208, 500, 1000, 1500, 2004)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


@contextmanager
def patched_runner(counters: dict[str, int]):
    names = (
        "initialize", "read_only_retry", "reconcile_task", "download_and_qc",
        "write_batch_validation", "save", "STAGE2_NONCOMMERCIAL_AUTHORIZATION",
    )
    original = {name: getattr(runner, name) for name in names}

    def fake_read_only_retry(_function, *args, **kwargs):
        counters["remote_api_calls"] += 1
        return []

    try:
        runner.initialize = lambda: None
        runner.read_only_retry = fake_read_only_retry
        runner.reconcile_task = lambda *args, **kwargs: counters.__setitem__(
            "reconcile_task_calls", counters["reconcile_task_calls"] + 1
        )
        runner.download_and_qc = lambda *args, **kwargs: counters.__setitem__(
            "download_and_qc_calls", counters["download_and_qc_calls"] + 1
        )
        runner.write_batch_validation = lambda state: None
        runner.save = lambda state: None
        runner.STAGE2_NONCOMMERCIAL_AUTHORIZATION = REPORT / "ABSENT_BENCHMARK_AUTHORIZATION.json"
        yield
    finally:
        for name, value in original.items():
            setattr(runner, name, value)


def synthetic_tasks(source: list[dict], count: int) -> list[dict]:
    tasks: list[dict] = []
    for index in range(count):
        task = copy.deepcopy(source[index % len(source)])
        task["task_key"] = f"BENCHMARK_TERMINAL_{index:04d}"
        tasks.append(task)
    return tasks


def legacy_call_graph(tasks: list[dict]) -> dict[str, float | int]:
    reconcile_calls = 0
    download_calls = 0
    started = time.perf_counter()
    for task in tasks:
        if task["status"] not in {"PENDING", "QC_COMPLETED"} or task.get("task_id"):
            reconcile_calls += 1
            if task.get("remote_state") == "COMPLETED":
                download_calls += 1
    return {
        "legacy_scan_seconds": time.perf_counter() - started,
        "legacy_reconcile_calls": reconcile_calls,
        "legacy_download_and_qc_calls": download_calls,
    }


def observed_legacy_cost(tasks: list[dict]) -> dict[str, float | str]:
    stamps = sorted(
        datetime.fromisoformat(str(task["qc_completed_at_utc"]).replace("Z", "+00:00"))
        for task in tasks
    )
    span = (stamps[-1] - stamps[0]).total_seconds()
    return {
        "source": "FINAL_208_TASK_RECONCILIATION_QC_TIMESTAMP_SPAN",
        "first_qc_timestamp_utc": stamps[0].astimezone(timezone.utc).isoformat(),
        "last_qc_timestamp_utc": stamps[-1].astimezone(timezone.utc).isoformat(),
        "observed_span_seconds": span,
        "observed_seconds_per_terminal_task": span / max(1, len(stamps) - 1),
    }


def benchmark_size(source: list[dict], count: int, observed_seconds_per_task: float) -> dict:
    tasks = synthetic_tasks(source, count)
    legacy = legacy_call_graph(tasks)
    durations: list[float] = []
    peaks: list[int] = []
    last_counters: dict[str, int] = {}
    for _ in range(5):
        counters = {"remote_api_calls": 0, "reconcile_task_calls": 0, "download_and_qc_calls": 0}
        state = {"status": "BENCHMARK", "tasks": tasks}
        tracemalloc.start()
        started = time.perf_counter()
        with patched_runner(counters):
            runner.reconcile_all(state)
        durations.append(time.perf_counter() - started)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak)
        last_counters = counters

    checkpoint_path = runner.Path(
        runner.os.environ.get("URBANCOOL_RUNTIME_ROOT", str(ROOT / ".runtime" / "phase18_historical_full"))
    ) / "temp" / f"scheduler_benchmark_checkpoint_{count}.json"
    checkpoint_started = time.perf_counter()
    runner.write_json(checkpoint_path, {"status": "BENCHMARK", "tasks": tasks})
    checkpoint_seconds = time.perf_counter() - checkpoint_started
    checkpoint_bytes = checkpoint_path.stat().st_size
    checkpoint_path.unlink()

    return {
        "terminal_tasks": count,
        **legacy,
        "legacy_observed_io_extrapolation_seconds": count * observed_seconds_per_task,
        "corrected_loop_seconds_min": min(durations),
        "corrected_loop_seconds_median": statistics.median(durations),
        "corrected_loop_seconds_max": max(durations),
        "corrected_terminal_scan_us_per_task_median": statistics.median(durations) * 1_000_000 / count,
        "corrected_reconcile_task_calls": last_counters["reconcile_task_calls"],
        "corrected_download_and_qc_calls": last_counters["download_and_qc_calls"],
        "corrected_remote_api_calls": last_counters["remote_api_calls"],
        "refill_ready_latency_seconds_median": statistics.median(durations),
        "checkpoint_write_seconds": checkpoint_seconds,
        "checkpoint_bytes": checkpoint_bytes,
        "peak_tracemalloc_bytes": max(peaks),
    }


def main() -> int:
    state = load_json(runner.STATE)
    completed = [task for task in state["tasks"] if task.get("status") == "QC_COMPLETED"]
    if len(completed) != 208:
        raise RuntimeError(f"Benchmark requires the closed tranche checkpoint with 208 QC tasks; found {len(completed)}")
    evidence = observed_legacy_cost(completed)
    rows = [
        benchmark_size(completed, count, float(evidence["observed_seconds_per_terminal_task"]))
        for count in SIZES
    ]
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "scheduler_benchmark.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "status": "PASS" if all(row["corrected_download_and_qc_calls"] == 0 for row in rows) else "FAIL",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "LOCAL_ONLY_NO_EARTH_ENGINE_EXPORT_OR_QUERY",
        "legacy_observed_evidence": evidence,
        "rows": rows,
    }
    write_json(REPORT / "scheduler_benchmark.json", result)
    (REPORT / "scheduler_benchmark.md").write_text(
        "# Canonical scheduler terminal-path benchmark\n\n"
        f"Status: **{result['status']}**. The final legacy loop rewrote 208 QC timestamps over "
        f"{evidence['observed_span_seconds']:.3f} seconds "
        f"({evidence['observed_seconds_per_terminal_task']:.3f} seconds/task).\n\n"
        "The corrected local benchmark performs zero `download_and_qc()` calls for terminal tasks. "
        "`corrected_remote_api_calls=1` is the single task-list inventory per scheduler loop, not one call per terminal task. "
        "`refill_ready_latency` measures the local reconciliation interval before slot selection; no Earth Engine export was submitted.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
