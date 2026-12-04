"""Validate the limited Phase-12 core wave without declaring full-city completion."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/outputs/core_wave_manifest.json"
OUT = ROOT / "data/processed/phase12_core_wave_observations.parquet"
REPORT = ROOT / "reports/phase12_core_wave_qc.json"


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if any(not task.get("output_csv") for task in manifest["tasks"]):
        raise RuntimeError("Core wave is not fully downloaded")
    reference = pd.read_parquet(ROOT / "data/processed/phase11_tranche_observations.parquet")
    canonical = set(reference.columns) - {"system:index", ".geo", "remote_task_id", "representative_region"}
    required = {"cell_id", "year", "month", "lst_median_c", "lst_missing", "sr_missing", "dw_missing", "population_missing", "climate_missing", "dw_source", "climate_source", "population_source_year"}
    parts = []
    batch_qc = []
    for task in manifest["tasks"]:
        path = ROOT / task["output_csv"]
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        frame = pd.read_csv(path)
        missing_optional = canonical - set(frame.columns)
        for column in missing_optional:
            frame[column] = pd.NA
        expected_ids = set(manifest["slices"][task["representative_region"]]["cell_ids"])
        checks = {
            "checksum": checksum == task["sha256"],
            "schema": required <= set(frame.columns),
            "row_count": len(frame) == task["expected_rows"],
            "cell_set": set(frame.cell_id.astype(str)) == expected_ids,
            "period": bool(frame.year.eq(task["year"]).all() and frame.month.eq(task["month"]).all()),
            "unique_keys": not frame.duplicated(["cell_id", "year", "month"]).any(),
        }
        if not all(checks.values()):
            raise ValueError(f"Core-wave QC failed for {task['batch_id']}: {checks}")
        frame["export_tile_id"] = task["export_tile_id"]
        frame["remote_task_id"] = task["task_id"]
        parts.append(frame)
        batch_qc.append({"batch_id": task["batch_id"], "checks": checks, "rows": len(frame), "schema_null_columns_restored": sorted(missing_optional)})
    merged = pd.concat(parts, ignore_index=True, sort=False)
    if merged.duplicated(["cell_id", "year", "month"]).any():
        raise ValueError("Duplicate key across core-wave batches")
    merged.to_parquet(OUT, index=False)
    attempts = [a for task in manifest["tasks"] for a in task.get("attempt_history", [])]
    missing = {name: int(merged[column].astype(str).str.lower().eq("true").sum()) for name, column in {
        "lst": "lst_missing", "sr": "sr_missing", "dynamic_world": "dw_missing",
        "climate": "climate_missing", "worldpop": "population_missing",
    }.items()}
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "LIMITED_CORE_WAVE_QC_PASSED",
        "full_city_complete": False,
        "tasks": len(manifest["tasks"]),
        "rows": len(merged),
        "unique_cells": merged.cell_id.astype(str).nunique(),
        "duplicate_keys": int(merged.duplicated(["cell_id", "year", "month"]).sum()),
        "missing": missing,
        "successful_eecu_seconds": sum(float(a.get("batch_eecu_usage_seconds") or 0) for a in attempts if a.get("remote_state") == "COMPLETED"),
        "failed_eecu_seconds": sum(float(a.get("batch_eecu_usage_seconds") or 0) for a in attempts if a.get("remote_state") != "COMPLETED"),
        "batch_qc": batch_qc,
        "next_wave_recommendation": "Hold expansion until this wave is reviewed; retain max concurrency 2 and select additional non-overlapping tiles only after approval.",
    }
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
