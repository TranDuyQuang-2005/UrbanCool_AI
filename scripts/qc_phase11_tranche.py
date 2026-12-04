"""QC and merge downloaded Phase-11 remote tranche exports."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/phase11_tranche_tasks.json"
OUT = ROOT / "data/outputs/phase11_tranche_qc"
MERGED = ROOT / "data/processed/phase11_tranche_observations.parquet"
REQUIRED = {
    "cell_id", "year", "month", "lst_median_c", "lst_p90_c", "lst_obs_count",
    "lst_valid_pixel", "lst_obs_ge3_pixel", "lst_missing", "ndvi", "ndbi", "mndwi",
    "sr_missing", "dw_source", "dw_fallback_fraction", "dw_missing", "population_total",
    "population_source_year", "population_missing", "climate_temp_c", "climate_precip_mm",
    "climate_source", "climate_missing", "area_m2", "former_region", "spatial_block_id",
}
DW_PROBS = [
    "dw_water_prob", "dw_trees_prob", "dw_grass_prob", "dw_flooded_vegetation_prob",
    "dw_crops_prob", "dw_shrub_and_scrub_prob", "dw_built_prob", "dw_bare_prob", "dw_snow_and_ice_prob",
]


def boolean(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().map({"true": True, "false": False})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    downloaded = [task for task in queue["tasks"] if task.get("output_csv")]
    results, frames = [], []
    OUT.mkdir(parents=True, exist_ok=True)
    for task in downloaded:
        path = ROOT / task["output_csv"]
        frame = pd.read_csv(path)
        expected_ids = set(queue["slices"][task["representative_region"]]["cell_ids"])
        actual_ids = set(frame.cell_id.astype(str)) if "cell_id" in frame else set()
        missing_columns = sorted(REQUIRED - set(frame.columns))
        duplicate_keys = int(frame.duplicated(["cell_id", "year", "month"]).sum()) if not missing_columns else -1
        range_errors = {}
        for column, low, high in [
            ("lst_median_c", -20, 70), ("lst_p90_c", -20, 80),
            ("ndvi", -1.000001, 1.000001), ("ndbi", -1.000001, 1.000001),
            ("mndwi", -1.000001, 1.000001), ("climate_temp_c", -10, 50),
            ("climate_precip_mm", 0, 5000), ("population_total", 0, 1e8),
        ]:
            values = pd.to_numeric(frame[column], errors="coerce").dropna() if column in frame else pd.Series(dtype=float)
            range_errors[column] = int(((values < low) | (values > high)).sum())
        for column in DW_PROBS:
            values = pd.to_numeric(frame[column], errors="coerce").dropna()
            range_errors[column] = int(((values < -0.000001) | (values > 1.000001)).sum())
        dw_complete = frame[DW_PROBS].notna().all(axis=1)
        dw_sum = frame.loc[dw_complete, DW_PROBS].sum(axis=1)
        dw_sum_errors = int((~np.isclose(dw_sum, 1, atol=0.01)).sum())
        flag_errors = {}
        for value, flag in [("lst_median_c", "lst_missing"), ("ndvi", "sr_missing"),
                            ("dw_trees_prob", "dw_missing"), ("population_total", "population_missing"),
                            ("climate_temp_c", "climate_missing")]:
            flag_errors[flag] = int(boolean(frame[flag]).ne(frame[value].isna()).sum())
        checks = {
            "checksum": sha256(path) == task["sha256"], "required_schema": not missing_columns,
            "row_count": len(frame) == task["expected_rows"], "cell_ids": actual_ids == expected_ids,
            "unique_keys": duplicate_keys == 0,
            "period": bool(frame.year.eq(task["year"]).all() and frame.month.eq(task["month"]).all()),
            "ranges": not any(range_errors.values()), "dw_probability_sum": dw_sum_errors == 0,
            "missing_flags": not any(flag_errors.values()),
        }
        frame["representative_region"] = task["representative_region"]
        frame["remote_task_id"] = task["task_id"]
        frames.append(frame)
        result = {"batch_id": task["batch_id"], "task_id": task["task_id"],
                  "status": "PASSED" if all(checks.values()) else "FAILED", "rows": len(frame),
                  "checks": checks, "missing_columns": missing_columns, "duplicate_keys": duplicate_keys,
                  "range_errors": range_errors, "dw_sum_errors": dw_sum_errors, "flag_errors": flag_errors,
                  "missing": {name: int(boolean(frame[name]).sum()) for name in
                              ["lst_missing", "sr_missing", "dw_missing", "population_missing", "climate_missing"]}}
        results.append(result)
        (OUT / f"{task['batch_id']}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not merged.empty:
        MERGED.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(MERGED, index=False)
    monthly = [] if merged.empty else merged.groupby(["year", "month"]).agg(
        rows=("cell_id", "size"), cells=("cell_id", "nunique"),
        lst_missing=("lst_missing", lambda x: int(boolean(x).sum())),
        sr_missing=("sr_missing", lambda x: int(boolean(x).sum())),
        dw_missing=("dw_missing", lambda x: int(boolean(x).sum())),
        climate_missing=("climate_missing", lambda x: int(boolean(x).sum())),
    ).reset_index().to_dict("records")
    same_cells = True
    if not merged.empty:
        for _, group in merged.groupby("representative_region"):
            sets = [set(part.cell_id.astype(str)) for _, part in group.groupby("month")]
            same_cells = same_cells and len(sets) == 3 and all(item == sets[0] for item in sets[1:])
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASSED" if len(results) == 12 and all(item["status"] == "PASSED" for item in results) and same_cells else "INCOMPLETE_OR_FAILED",
        "batches_downloaded": len(results), "batches_passed": sum(item["status"] == "PASSED" for item in results),
        "rows": int(len(merged)), "unique_cells": int(merged.cell_id.nunique()) if not merged.empty else 0,
        "duplicate_keys": int(merged.duplicated(["cell_id", "year", "month"]).sum()) if not merged.empty else 0,
        "same_cell_ids_all_three_months": same_cells, "monthly": monthly, "results": results,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
