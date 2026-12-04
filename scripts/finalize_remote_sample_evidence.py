"""Finalize the 12-batch remote sample gate, merged Parquet and resource evidence."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import ee
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/remote_sample_tasks.json"
QC = ROOT / "data/outputs/remote_sample_qc/summary.json"
OUT = ROOT / "data/outputs/remote_sample_merged.parquet"
MANIFEST = ROOT / "data/outputs/remote_sample_final_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    ee.Initialize(project="urbancool-ai-huit-2026")
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    qc = json.loads(QC.read_text(encoding="utf-8"))
    tasks = queue["tasks"]
    if len(tasks) != 12 or any(x["local_status"] != "COMPLETED" or not x.get("output_csv") for x in tasks):
        raise RuntimeError("All 12 sample tasks must be remotely completed and locally downloaded")
    if qc["status"] != "PASSED" or qc["batches_passed"] != 12:
        raise RuntimeError("All 12 downloaded batches must pass QC")

    frames = []
    files = []
    for task in tasks:
        status = ee.data.getTaskStatus(task["task_id"])[0]
        if status.get("state") != "COMPLETED":
            raise RuntimeError(f"Remote task is not completed: {task['batch_id']}")
        task["remote_state"] = status.get("state")
        task["duration_ms"] = status.get("duration_ms")
        task["batch_eecu_usage_seconds"] = status.get("batch_eecu_usage_seconds")
        path = ROOT / task["output_csv"]
        actual_sha = sha256(path)
        if actual_sha != task["sha256"]:
            raise RuntimeError(f"Checksum mismatch: {task['batch_id']}")
        frame = pd.read_csv(path)
        frame["representative_region"] = task["representative_region"]
        frame["export_tile_id"] = task["export_tile_id"]
        frames.append(frame)
        files.append({"batch_id": task["batch_id"], "task_id": task["task_id"],
                      "path": task["output_csv"], "sha256": actual_sha, "rows": len(frame)})

    merged = pd.concat(frames, ignore_index=True)
    duplicate_keys = int(merged.duplicated(["cell_id", "year", "month"]).sum())
    expected_rows = sum(int(x["expected_rows"]) for x in tasks)
    if len(merged) != expected_rows or duplicate_keys:
        raise RuntimeError(f"Merged key/row gate failed: rows={len(merged)}/{expected_rows}, duplicates={duplicate_keys}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(OUT, index=False)

    eecu = [float(x["batch_eecu_usage_seconds"]) for x in tasks if x.get("batch_eecu_usage_seconds") is not None]
    durations = [float(x["duration_ms"]) / 1000 for x in tasks if x.get("duration_ms") is not None]
    missing = {column: int(count) for column, count in merged.isna().sum().items() if count}
    coverage = merged.groupby(["representative_region", "year", "month"], dropna=False).agg(
        rows=("cell_id", "size"), lst_missing=("lst_c", lambda x: int(x.isna().sum())),
        dw_missing=("dw_trees_prob", lambda x: int(x.isna().sum())),
        population_missing=("population", lambda x: int(x.isna().sum())),
        climate_missing=("era5_air_temp_c", lambda x: int(x.isna().sum())),
    ).reset_index().to_dict(orient="records")
    manifest = {
        "status": "SAMPLE_GATE_PASSED_WITH_DOCUMENTED_SOURCE_MASK_GAPS",
        "scope": "12 representative tile-month exports only; not a full-city dataset claim.",
        "project": queue["project"], "batches": len(tasks), "rows": len(merged),
        "unique_primary_keys": int(merged.drop_duplicates(["cell_id", "year", "month"]).shape[0]),
        "duplicate_primary_keys": duplicate_keys, "periods": ["2023-01", "2024-01", "2024-04"],
        "merged_parquet": str(OUT.relative_to(ROOT)), "merged_parquet_sha256": sha256(OUT),
        "files": files, "missing_values": missing, "coverage_by_batch": coverage,
        "resource_benchmark": {
            "tasks_with_eecu_metadata": len(eecu), "eecu_seconds_total": float(sum(eecu)),
            "eecu_seconds_min": None if not eecu else float(min(eecu)),
            "eecu_seconds_median": None if not eecu else float(np.median(eecu)),
            "eecu_seconds_max": None if not eecu else float(max(eecu)),
            "tasks_with_duration_metadata": len(durations),
            "wall_seconds_median": None if not durations else float(np.median(durations)),
        },
        "retry_evidence": [
            {"batch_id": x["batch_id"], "attempts": x["attempts"], "attempt_history": x.get("attempt_history", [])}
            for x in tasks if x["attempts"] > 1
        ],
        "full_city_exports_submitted": 0,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ["status", "batches", "rows", "duplicate_primary_keys",
                                               "merged_parquet_sha256", "resource_benchmark"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
