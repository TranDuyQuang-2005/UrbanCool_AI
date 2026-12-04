"""QC downloaded Earth Engine sample-table exports and preserve auditable evidence."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from src.data.ee_batch_features import DW_BANDS, OUTPUT_COLUMNS


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/outputs/remote_sample_tasks.json"
GRID = ROOT / "data/spatial/hcm_2025_grid_500m.parquet"
PILOT = ROOT / "data/UrbanCool_2022_2025_Integrated_Audited.csv"
OUT = ROOT / "data/outputs/remote_sample_qc"
REPORT = ROOT / "reports/remote_sample_export_qc.md"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _range_check(frame: pd.DataFrame, column: str, low: float, high: float) -> dict:
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    invalid = int(((values < low) | (values > high)).sum())
    return {
        "minimum": None if values.empty else float(values.min()),
        "maximum": None if values.empty else float(values.max()),
        "invalid_count": invalid,
        "passed": invalid == 0,
    }


def _pilot_comparison(frame: pd.DataFrame) -> dict:
    pilot = pd.read_csv(PILOT)
    ref = pilot[(pilot.year == int(frame.year.iloc[0])) & (pilot.month == int(frame.month.iloc[0]))]
    mapping = {
        "lst_c": "lst_c",
        "dw_trees_prob": "tree_prob",
        "dw_built_prob": "built_prob",
        "population": "population",
    }
    shared = frame.merge(ref, on=["cell_id", "year", "month"], suffixes=("_remote", "_stage05"))
    differences = {}
    for remote, old in mapping.items():
        left = pd.to_numeric(shared[f"{remote}_remote"], errors="coerce")
        right = pd.to_numeric(shared[f"{old}_stage05"], errors="coerce")
        delta = (left - right).abs()
        differences[remote] = {
            "paired_non_null": int((left.notna() & right.notna()).sum()),
            "mean_absolute_difference": None if delta.dropna().empty else float(delta.mean()),
            "max_absolute_difference": None if delta.dropna().empty else float(delta.max()),
        }
    return {"matched_rows": len(shared), "absolute_differences": differences}


def _qc_one(task: dict, expected_ids: set[str]) -> dict:
    path = ROOT / task["output_csv"]
    frame = pd.read_csv(path)
    actual_ids = set(frame.cell_id.astype(str)) if "cell_id" in frame else set()
    key_duplicates = int(frame.duplicated(["cell_id", "year", "month"]).sum())
    schema_missing = sorted(set(OUTPUT_COLUMNS) - set(frame.columns))
    schema_extra = sorted(set(frame.columns) - set(OUTPUT_COLUMNS))

    ranges = {
        "area_m2": _range_check(frame, "area_m2", 0.000001, 250000.01),
        "boundary_intersection_ratio": _range_check(frame, "boundary_intersection_ratio", 0, 1),
        "lst_c": _range_check(frame, "lst_c", -20, 70),
        "lst_obs": _range_check(frame, "lst_obs", 0, 100),
        "frac_lst_valid": _range_check(frame, "frac_lst_valid", 0, 1),
        "frac_obs_ge3": _range_check(frame, "frac_obs_ge3", 0, 1),
        "ndvi": _range_check(frame, "ndvi", -1.000001, 1.000001),
        "ndbi": _range_check(frame, "ndbi", -1.000001, 1.000001),
        "mndwi": _range_check(frame, "mndwi", -1.000001, 1.000001),
        "dw_obs": _range_check(frame, "dw_obs", 0, 500),
        "frac_dw_valid": _range_check(frame, "frac_dw_valid", 0, 1),
        "population": _range_check(frame, "population", 0, 1e7),
        "population_valid_pixels": _range_check(frame, "population_valid_pixels", 0, 1e6),
        "era5_air_temp_c": _range_check(frame, "era5_air_temp_c", -10, 50),
        "era5_precip_mm": _range_check(frame, "era5_precip_mm", 0, 5000),
    }
    for band in DW_BANDS:
        name = f"dw_{band}_prob"
        ranges[name] = _range_check(frame, name, -0.000001, 1.000001)

    dw_columns = [f"dw_{band}_prob" for band in DW_BANDS]
    dw_complete = frame[dw_columns].notna().all(axis=1)
    dw_sum = frame.loc[dw_complete, dw_columns].sum(axis=1)
    dw_sum_invalid = int((~np.isclose(dw_sum, 1.0, atol=0.02)).sum())

    missing_consistency = {}
    for value_col, flag_col in [
        ("lst_c", "lst_missing"),
        ("dw_trees_prob", "dw_missing"),
        ("population", "population_missing"),
        ("era5_air_temp_c", "climate_missing"),
    ]:
        flags = frame[flag_col].astype(str).str.lower().map({"true": True, "false": False})
        mismatches = int((flags.isna() | flags.ne(frame[value_col].isna())).sum())
        missing_consistency[flag_col] = {"mismatches": mismatches, "passed": mismatches == 0}

    source_counts = {}
    for column in ["landsat_scenes", "dw_scenes", "worldpop_images", "era5_images"]:
        values = pd.to_numeric(frame[column], errors="coerce")
        source_counts[column] = {
            "values": sorted(float(x) for x in values.dropna().unique()),
            "all_positive": bool(values.notna().all() and values.gt(0).all()),
        }

    actual_sha = _sha256(path)
    checks = {
        "file_exists": path.is_file(),
        "checksum_matches_manifest": actual_sha == task.get("sha256"),
        "schema_exact": not schema_missing and not schema_extra,
        "row_count": len(frame) == int(task["expected_rows"]),
        "cell_id_set_exact": actual_ids == expected_ids,
        "unique_primary_key": key_duplicates == 0,
        "period_exact": bool(frame.year.eq(task["year"]).all() and frame.month.eq(task["month"]).all()),
        "ranges": all(item["passed"] for item in ranges.values()),
        "dynamic_world_probability_sum": dw_sum_invalid == 0,
        "missing_flags": all(item["passed"] for item in missing_consistency.values()),
        "source_counts_positive": all(item["all_positive"] for item in source_counts.values()),
    }
    return {
        "batch_id": task["batch_id"],
        "status": "PASSED" if all(checks.values()) else "FAILED",
        "task_id": task["task_id"],
        "asset_id": task["asset_id"],
        "output_csv": str(path.relative_to(ROOT)),
        "sha256": actual_sha,
        "rows": len(frame),
        "expected_rows": task["expected_rows"],
        "unique_cells": int(frame.cell_id.nunique()),
        "missing_expected_cells": sorted(expected_ids - actual_ids),
        "unexpected_cells": sorted(actual_ids - expected_ids),
        "duplicate_keys": key_duplicates,
        "schema_missing": schema_missing,
        "schema_extra": schema_extra,
        "checks": checks,
        "ranges": ranges,
        "dynamic_world_sum": {
            "complete_rows": int(dw_complete.sum()),
            "minimum": None if dw_sum.empty else float(dw_sum.min()),
            "maximum": None if dw_sum.empty else float(dw_sum.max()),
            "outside_tolerance_count": dw_sum_invalid,
        },
        "missing_values": {k: int(v) for k, v in frame.isna().sum().items() if v},
        "missing_consistency": missing_consistency,
        "source_counts": source_counts,
        "pilot_comparison": _pilot_comparison(frame),
    }


def main() -> int:
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    grid = gpd.read_parquet(GRID, columns=["cell_id", "export_tile_id"])
    complete = [task for task in queue["tasks"] if task.get("output_csv")]
    results = []
    OUT.mkdir(parents=True, exist_ok=True)
    for task in complete:
        expected = set(grid.loc[grid.export_tile_id == task["export_tile_id"], "cell_id"].astype(str))
        result = _qc_one(task, expected)
        results.append(result)
        (OUT / f'{task["batch_id"]}.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    total_rows = sum(item["rows"] for item in results)
    summary = {
        "status": "PASSED" if results and all(x["status"] == "PASSED" for x in results) else "FAILED",
        "scope": "Downloaded sample exports only; not a full-city completion claim.",
        "batches_qc": len(results),
        "batches_passed": sum(x["status"] == "PASSED" for x in results),
        "rows_qc": total_rows,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Remote sample export QC", "",
        f"Status: **{summary['status']}**", "",
        "> Scope: downloaded representative sample batches only; this is not evidence that the full-city dataset exists.", "",
        f"- Batches checked/passed: {summary['batches_qc']}/{summary['batches_passed']}",
        f"- Rows checked: {summary['rows_qc']:,}", "",
        "| Batch | EE task | Rows | QC | Pilot overlap |", "|---|---|---:|---|---:|",
    ]
    for item in results:
        lines.append(
            f"| `{item['batch_id']}` | `{item['task_id']}` | {item['rows']:,} | {item['status']} | "
            f"{item['pilot_comparison']['matched_rows']} |"
        )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
