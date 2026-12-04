"""QC and assemble the verified January--June 2024 temporal sample."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
P11 = ROOT / "data/processed/phase11_tranche_observations.parquet"
MANIFEST = ROOT / "data/outputs/task_manifest.json"
OBS_OUT = ROOT / "data/processed/grid_month_observations.parquet"
FEATURE_OUT = ROOT / "data/processed/grid_month_features.parquet"
MODEL_A_OUT = ROOT / "data/processed/model_a_ready.parquet"
REPORT_JSON = ROOT / "reports/phase12_temporal_summary.json"
REPORT_MD = ROOT / "reports/phase12_temporal_expansion.md"


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().map({"true": True, "false": False}).fillna(False)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    incomplete = [t["batch_id"] for t in manifest["tasks"] if not t.get("output_csv")]
    if incomplete:
        raise RuntimeError(f"Temporal tranche is not downloaded: {len(incomplete)} batches remain")
    parts = [pd.read_parquet(P11)]
    expected_columns = set(parts[0].columns) - {"system:index", ".geo", "remote_task_id", "representative_region"}
    required_columns = {
        "cell_id", "year", "month", "lst_median_c", "lst_missing", "sr_missing", "dw_missing",
        "population_missing", "climate_missing", "dw_source", "climate_source", "population_source_year",
    }
    batch_qc = []
    for task in manifest["tasks"]:
        path = ROOT / task["output_csv"]
        if sha256(path) != task["sha256"]:
            raise ValueError(f"Checksum mismatch: {task['batch_id']}")
        frame = pd.read_csv(path)
        missing_schema = expected_columns - set(frame.columns)
        missing_required = required_columns - set(frame.columns)
        if missing_required:
            raise ValueError(f"Required schema mismatch {task['batch_id']}: {sorted(missing_required)}")
        # Earth Engine CSV omits a property when every feature in a batch is
        # null. Restore those optional columns as null rather than inventing
        # values or treating source absence as a schema failure.
        for column in missing_schema:
            frame[column] = pd.NA
        if len(frame) != task["expected_rows"]:
            raise ValueError(f"Row-count mismatch: {task['batch_id']}")
        if frame.duplicated(["cell_id", "year", "month"]).any():
            raise ValueError(f"Duplicate keys inside {task['batch_id']}")
        expected_ids = set(manifest["slices"][task["representative_region"]]["cell_ids"])
        if set(frame.cell_id.astype(str)) != expected_ids:
            raise ValueError(f"Cell-set mismatch: {task['batch_id']}")
        if not frame.year.eq(task["year"]).all() or not frame.month.eq(task["month"]).all():
            raise ValueError(f"Period mismatch: {task['batch_id']}")
        frame["representative_region"] = task["representative_region"]
        frame["remote_task_id"] = task["task_id"]
        parts.append(frame)
        batch_qc.append({"batch_id": task["batch_id"], "rows": len(frame), "sha256": task["sha256"], "schema_null_columns_restored": sorted(missing_schema), "status": "PASS"})
    observations = pd.concat(parts, ignore_index=True, sort=False)
    observations["cell_id"] = observations.cell_id.astype(str)
    if observations.duplicated(["cell_id", "year", "month"]).any():
        raise ValueError("Duplicate keys after six-month merge")
    expected_months = {(2024, month) for month in range(1, 7)}
    by_cell = observations.groupby("cell_id").apply(lambda d: set(zip(d.year, d.month)), include_groups=False)
    incomplete_cells = by_cell[by_cell.ne(expected_months)]
    if len(observations) != 6396 or observations.cell_id.nunique() != 1066 or not incomplete_cells.empty:
        raise ValueError("Six-month continuity gate failed")
    observations = observations.sort_values(["cell_id", "year", "month"]).reset_index(drop=True)
    OBS_OUT.parent.mkdir(parents=True, exist_ok=True)
    observations.to_parquet(OBS_OUT, index=False)

    static = pd.read_parquet(ROOT / "data/processed/grid_static_features.parquet")
    static["cell_id"] = static.cell_id.astype(str)
    static_columns = [
        "cell_id", "elevation_m_mean", "elevation_m_median", "elevation_m_stdDev", "slope_deg_mean",
        "dem_coverage", "dem_missing", "LCZ_Filter_mode", "LCZ_Filter_histogram", "lcz_coverage",
        "lcz_missing", "dem_source", "lcz_source", "lcz_source_year", "road_density_km_per_km2",
        "distance_to_major_road_m", "roads_status", "static_export_status",
    ]
    features = observations.merge(static[[c for c in static_columns if c in static]], on="cell_id", how="left", validate="many_to_one")
    features.to_parquet(FEATURE_OUT, index=False)
    model_a = features[~as_bool(features["lst_missing"]) & features.lst_median_c.notna()].copy()
    model_a["dataset_role"] = "MODEL_A_OBSERVED_LST_ONLY"
    model_a.to_parquet(MODEL_A_OUT, index=False)

    missing = {}
    for name, column in {"landsat_lst": "lst_missing", "landsat_sr": "sr_missing", "dynamic_world": "dw_missing", "climate": "climate_missing", "worldpop": "population_missing"}.items():
        count = int(as_bool(observations[column]).sum())
        missing[name] = {"missing": count, "total": len(observations), "rate": count / len(observations)}
    provenance_counts = {
        "dynamic_world": observations.dw_source.fillna("NULL").value_counts().to_dict(),
        "climate": observations.climate_source.fillna("NULL").value_counts().to_dict(),
        "population_source_year": observations.population_source_year.fillna(-1).astype(int).value_counts().to_dict(),
    }
    probability_columns = [column for column in observations if column.startswith("dw_") and column.endswith("_prob")]
    range_checks = {
        "lst_c_or_null_in_minus20_70": bool(observations.lst_median_c.dropna().between(-20, 70).all()),
        "dynamic_world_probabilities_or_null_in_0_1": bool(all(observations[column].dropna().between(0, 1).all() for column in probability_columns)),
        "nonnegative_precip_or_null": bool(observations.climate_precip_mm.dropna().ge(0).all()),
        "worldpop_uses_2024_source_year": bool(observations.population_source_year.dropna().astype(int).eq(2024).all()),
    }
    if not all(range_checks.values()):
        raise ValueError(f"Value/unit gate failed: {range_checks}")
    attempts = [a for task in manifest["tasks"] for a in task.get("attempt_history", [])]
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "SIX_MONTH_TEMPORAL_SAMPLE_VERIFIED",
        "rows": len(observations),
        "unique_cells": observations.cell_id.nunique(),
        "months": sorted(f"{y:04d}-{m:02d}" for y, m in set(zip(observations.year, observations.month))),
        "duplicate_keys": int(observations.duplicated(["cell_id", "year", "month"]).sum()),
        "cells_with_all_six_months": int((by_cell == expected_months).sum()),
        "model_a_observed_rows": len(model_a),
        "missingness": missing,
        "fallback_provenance_counts": provenance_counts,
        "range_and_unit_checks": range_checks,
        "new_tasks": {"submitted": sum(t["attempts"] > 0 for t in manifest["tasks"]), "completed": sum(t["local_status"] == "COMPLETED" for t in manifest["tasks"]), "failed": sum(t["local_status"] == "FAILED" for t in manifest["tasks"])},
        "eecu": {
            "successful_seconds": sum(float(a.get("batch_eecu_usage_seconds") or 0) for a in attempts if a.get("remote_state") == "COMPLETED"),
            "failed_seconds": sum(float(a.get("batch_eecu_usage_seconds") or 0) for a in attempts if a.get("remote_state") != "COMPLETED"),
        },
        "batch_qc": batch_qc,
    }
    REPORT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Phase 12 temporal expansion", "", f"Status: `{summary['status']}`.", "",
        f"- Verified rows: {summary['rows']:,}; unique cells: {summary['unique_cells']:,}; duplicate keys: 0.",
        f"- Complete January--June cells: {summary['cells_with_all_six_months']:,}/1,066.",
        f"- Model A observed-target rows: {summary['model_a_observed_rows']:,}; no training was run.",
        f"- New remote tasks: {summary['new_tasks']['submitted']} submitted, {summary['new_tasks']['completed']} completed, {summary['new_tasks']['failed']} failed.", "",
        f"- EECU: {summary['eecu']['successful_seconds']:.6f} successful seconds; {summary['eecu']['failed_seconds']:.6f} failed seconds.",
        f"- Fallback metadata and value/unit gates: PASS; WorldPop source year is 2024 on all non-null rows.", "",
        "## Missingness", "",
        "| Source | Missing | Rate |", "|---|---:|---:|",
    ]
    for source, values in missing.items():
        lines.append(f"| {source} | {values['missing']:,}/{values['total']:,} | {values['rate']:.3%} |")
    lines += ["", "All targets remain observed Landsat LST values; no target was interpolated or estimated."]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
