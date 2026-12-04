"""Merge observed-LST continuation outputs and apply the frozen hotspot protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_continuation"
RAW = OUT / "raw_tasks"
OLD_RAW = ROOT / "reports" / "phase18_execution" / "raw_tasks"
MANIFEST = OUT / "phase18_continuation_execution_manifest.json"
REGISTRY = OUT / "continuation_task_registry.json"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_task(task: dict, chunk_ids: set[str]) -> pd.DataFrame:
    path = RAW / f"{task['task_key']}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    frame["cell_id"] = frame.cell_id.astype(str)
    if int(task["reused_cell_count"]):
        old_path = OLD_RAW / f"P18_OBS_QA5_{int(task['year']):04d}{int(task['month']):02d}.parquet"
        old = pd.read_parquet(old_path)
        old["cell_id"] = old.cell_id.astype(str)
        old = old[old.cell_id.isin(chunk_ids)].copy()
        if len(old) != int(task["reused_cell_count"]):
            raise RuntimeError(f"Reuse count mismatch for {task['task_key']}: {len(old)}")
        old["continuation_row_source"] = "EXACT_CANARY_REUSE"
        frame["continuation_row_source"] = "NEW_CONTINUATION_EXPORT"
        frame = pd.concat([frame, old], ignore_index=True, sort=False)
    else:
        frame["continuation_row_source"] = "NEW_CONTINUATION_EXPORT"
    frame["continuation_chunk"] = task["chunk"]
    return frame


def build(scope: str) -> pd.DataFrame:
    manifest = load_json(MANIFEST)
    registry = {x["task_key"]: x for x in load_json(REGISTRY)["tasks"]}
    chunks = ["C0"] if scope == "a1" else ["C0", "C1", "C2", "C3"]
    tasks = [x for x in manifest["tasks"] if x["source"] == "OBSERVED_MONTHLY" and x["chunk"] in chunks]
    expected_tasks = 12 if scope == "a1" else 48
    if len(tasks) != expected_tasks:
        raise RuntimeError("Frozen observed task count mismatch")
    incomplete = [x["task_key"] for x in tasks if registry[x["task_key"]]["status"] != "QC_COMPLETED"]
    if incomplete:
        raise RuntimeError(f"Observed scope incomplete: {incomplete[:5]} ({len(incomplete)} total)")
    outputs = []
    for task in tasks:
        chunk_ids = set(str(x) for x in manifest["chunks"][task["chunk"]]["cell_ids"])
        part = read_task(task, chunk_ids)
        if len(part) != 500 or set(part.cell_id) != chunk_ids:
            raise RuntimeError(f"Gross 500-cell task reconstruction failed: {task['task_key']}")
        outputs.append(part)
    frame = pd.concat(outputs, ignore_index=True, sort=False)
    frame["cell_id"] = frame.cell_id.astype(str)
    expected_rows = (500 if scope == "a1" else 2000) * 12
    if len(frame) != expected_rows or frame.duplicated(["cell_id", "year", "month"]).any():
        raise RuntimeError(f"Observed unique cell-month contract failed: {len(frame)} != {expected_rows}")
    return frame.sort_values(["cell_id", "year", "month"]).reset_index(drop=True)


def audit(scope: str, frame: pd.DataFrame) -> dict:
    values = pd.to_numeric(frame.observed_lst_qa5_c, errors="coerce")
    area = pd.to_numeric(frame.analysis_geometry_area_m2, errors="coerce")
    valid_area = pd.to_numeric(frame.valid_pixel_area_m2, errors="coerce")
    structural = {
        "rows": len(frame), "cells": int(frame.cell_id.nunique()), "months": int(frame.month.nunique()),
        "unique_cell_month": not frame.duplicated(["cell_id", "year", "month"]).any(),
        "positive_analysis_area_all": bool((area > 0).all()),
        "valid_area_nonnegative_all": bool((valid_area.fillna(0) >= 0).all()),
        "qa_profile_values": sorted(frame.qa_profile.dropna().astype(str).unique().tolist()),
        "aggregation_values": sorted(frame.aggregation.dropna().astype(str).unique().tolist()),
        "new_rows": int(frame.continuation_row_source.eq("NEW_CONTINUATION_EXPORT").sum()),
        "reused_rows": int(frame.continuation_row_source.eq("EXACT_CANARY_REUSE").sum()),
    }
    monthly = frame.groupby("month").agg(rows=("cell_id", "size"), valid=("observed_lst_qa5_c", "count"), cells=("cell_id", "nunique")).reset_index()
    structural_pass = (
        structural["unique_cell_month"] and structural["positive_analysis_area_all"] and
        structural["valid_area_nonnegative_all"] and structural["qa_profile_values"] == ["qa_5"] and
        structural["cells"] * 12 == structural["rows"] and structural["months"] == 12
    )
    return {
        "status": "PASS_STAGE_GATE" if structural_pass else "FAIL_STOP",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "scope": scope,
        "master_sha256": EXPECTED_MASTER, "structural": structural,
        "observed_valid_rows": int(values.notna().sum()), "observed_missing_rows": int(values.isna().sum()),
        "coverage": float(values.notna().mean()),
        "minimum_c": float(values.min()) if values.notna().any() else None,
        "maximum_c": float(values.max()) if values.notna().any() else None,
        "outside_minus20_plus70_rows": int(((values < -20) | (values > 70)).sum()),
        "monthly": monthly.to_dict("records"),
        "extreme_policy": "preserve and flag; no deletion, clipping or winsorization",
    }


def hotspot(frame: pd.DataFrame) -> dict:
    work = frame[["cell_id", "month", "observed_lst_qa5_c", "former_region"]].copy()
    work["observed"] = work.observed_lst_qa5_c.notna()
    work["relative_hotspot"] = False
    thresholds = []
    for month, idx in work.groupby("month").groups.items():
        valid = work.loc[idx].dropna(subset=["observed_lst_qa5_c"])
        if len(valid):
            threshold = float(valid.observed_lst_qa5_c.quantile(.90, interpolation="linear"))
            work.loc[valid.index, "relative_hotspot"] = valid.observed_lst_qa5_c >= threshold
            thresholds.append({"month": int(month), "valid_n": len(valid), "top10_threshold_c": threshold, "ties_retained_n": int((valid.observed_lst_qa5_c >= threshold).sum())})
    work["fixed_40c_hotspot"] = work.observed_lst_qa5_c.ge(40) & work.observed
    work["season"] = np.where(work.month.isin([12, 1, 2, 3, 4]), "DRY", "WET")
    work["relative_hotspot"] = work["relative_hotspot"].where(work["observed"], pd.NA).astype("boolean")
    work["fixed_40c_hotspot"] = work["fixed_40c_hotspot"].where(work["observed"], pd.NA).astype("boolean")
    work.to_parquet(OUT / "observed_hotspot_monthly.parquet", index=False)
    cells = []
    for cell_id, group in work.groupby("cell_id"):
        eligible = group[group.observed]
        dry = int((eligible.season == "DRY").sum())
        wet = int((eligible.season == "WET").sum())
        relative_frequency = float(eligible.relative_hotspot.mean()) if len(eligible) else None
        enough = len(eligible) >= 8 and dry >= 2 and wet >= 2
        cells.append({
            "cell_id": cell_id, "former_region": group.former_region.dropna().iloc[0] if group.former_region.notna().any() else None,
            "eligible_months": len(eligible), "dry_eligible_months": dry, "wet_eligible_months": wet,
            "relative_hotspot_months": int(eligible.relative_hotspot.sum()),
            "relative_hotspot_frequency": relative_frequency,
            "persistent_relative_hotspot": bool(enough and relative_frequency is not None and relative_frequency >= .50),
            "fixed_40c_months": int(eligible.fixed_40c_hotspot.sum()),
            "status": "ESTIMABLE" if enough else "NOT_ESTIMABLE",
        })
    cells = pd.DataFrame(cells)
    cells.to_csv(OUT / "observed_hotspot_cell_summary.csv", index=False)
    cells.to_parquet(OUT / "observed_persistent_hotspot.parquet", index=False)
    transitions = []
    for month in range(1, 12):
        a = set(work[(work.month == month) & work.relative_hotspot].cell_id)
        b = set(work[(work.month == month + 1) & work.relative_hotspot].cell_id)
        union = a | b
        transitions.append({"from_month": month, "to_month": month + 1, "hot_a": len(a), "hot_b": len(b), "retained": len(a & b), "jaccard": len(a & b) / len(union) if union else None})
    pd.DataFrame(transitions).to_csv(OUT / "observed_hotspot_monthly_transitions.csv", index=False)
    return {
        "protocol": "top 10% per month with ties retained; persistent frequency >=0.50; >=8 eligible months including >=2 dry and >=2 wet",
        "fixed_threshold_c": 40, "fixed_threshold_semantics": "descriptive surface LST only; not air temperature or health threshold",
        "missing_policy": "excluded from denominator; never coded non-hotspot",
        "thresholds": thresholds, "estimable_cells": int(cells.status.eq("ESTIMABLE").sum()),
        "not_estimable_cells": int(cells.status.eq("NOT_ESTIMABLE").sum()),
        "persistent_relative_hotspot_cells": int(cells.persistent_relative_hotspot.sum()),
        "cells_with_any_fixed_40c_month": int(cells.fixed_40c_months.gt(0).sum()),
    }


def write_required_observed_artifacts(frame: pd.DataFrame, result: dict) -> None:
    """Write the frozen-scope delivery tables without changing source data."""
    master = pd.read_parquet(
        MASTER,
        columns=[
            "cell_id", "year", "month", "lst_missing", "former_region", "spatial_block_id",
            "is_boundary_cell", "worldcover_2021_mode", "dw_water_prob", "dw_trees_prob",
            "dw_bare_prob", "dw_missing",
        ],
    )
    master["cell_id"] = master.cell_id.astype(str)
    source = frame.merge(
        master,
        on=["cell_id", "year", "month"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_master"),
        indicator="_master_join",
    )
    if not source._master_join.eq("both").all():
        raise RuntimeError("Observed-to-master transition join is incomplete")
    source["accepted_qa5"] = source.observed_lst_qa5_c.notna()
    source["original_target_missing"] = source.lst_missing.fillna(True).astype(bool)
    source["target_transition"] = np.select(
        [
            ~source.original_target_missing & source.accepted_qa5,
            ~source.original_target_missing & ~source.accepted_qa5,
            source.original_target_missing & source.accepted_qa5,
        ],
        ["OBSERVED_TO_ACCEPTED", "OBSERVED_TO_REJECTED", "MISSING_TO_RECOVERED"],
        default="MISSING_TO_STILL_MISSING",
    )
    source.to_parquet(OUT / "observed_tranche_monthly.parquet", index=False)

    transition_order = [
        "OBSERVED_TO_ACCEPTED", "OBSERVED_TO_REJECTED",
        "MISSING_TO_RECOVERED", "MISSING_TO_STILL_MISSING",
    ]
    transition = (
        source.groupby("target_transition", dropna=False).size()
        .reindex(transition_order, fill_value=0)
        .rename("cell_month_count").rename_axis("target_transition").reset_index()
    )
    transition["share_of_24000"] = transition.cell_month_count / len(source)
    transition.to_csv(OUT / "observed_tranche_target_transition_matrix.csv", index=False)

    coverage_parts = []
    dimensions = {
        "MONTH": ["month"],
        "FORMER_REGION": ["former_region"],
        "SPATIAL_BLOCK": ["spatial_block_id"],
        "BOUNDARY": ["is_boundary_cell"],
        "WORLDCOVER_PROXY": ["worldcover_2021_mode"],
        "DYNAMIC_WORLD_PROXY_AVAILABILITY": ["dw_missing"],
    }
    for dimension, columns in dimensions.items():
        grouped = source.groupby(columns, dropna=False).agg(
            slots=("cell_id", "size"), accepted=("accepted_qa5", "sum"),
            cells=("cell_id", "nunique"),
        ).reset_index()
        grouped["dimension"] = dimension
        grouped["group"] = grouped[columns].astype(str).agg("|".join, axis=1)
        grouped["coverage"] = grouped.accepted / grouped.slots
        coverage_parts.append(grouped[["dimension", "group", "slots", "accepted", "cells", "coverage"]])
    pd.concat(coverage_parts, ignore_index=True).to_csv(OUT / "observed_tranche_coverage.csv", index=False)

    registry = load_json(REGISTRY)
    observed_tasks = [x for x in registry["tasks"] if x["source"] == "OBSERVED_MONTHLY"]
    if len(observed_tasks) != 48 or any(x["status"] != "QC_COMPLETED" for x in observed_tasks):
        raise RuntimeError("Observed task registry is not exactly 48 QC-completed tasks")
    observed_registry = {
        "phase": 18,
        "scope": "OBSERVED_LST_2000_CELLS_X_12_MONTHS",
        "source_registry": str(REGISTRY.relative_to(ROOT)),
        "task_count": len(observed_tasks),
        "tasks": observed_tasks,
    }
    dump_json(OUT / "observed_tranche_task_registry.json", observed_registry)
    duration_ms = sum(int(x.get("duration_ms") or 0) for x in observed_tasks)
    eecu = sum(float(x.get("batch_eecu_usage_seconds") or 0) for x in observed_tasks)
    resource = {
        "status": "MEASURED_FROM_REMOTE_TASK_METADATA",
        "task_count": len(observed_tasks),
        "qc_completed": sum(x["status"] == "QC_COMPLETED" for x in observed_tasks),
        "failed": sum(bool(x.get("error")) for x in observed_tasks),
        "attempts": sum(int(x.get("attempts") or 0) for x in observed_tasks),
        "batch_eecu_usage_seconds": eecu,
        "duration_ms_sum": duration_ms,
        "download_bytes": sum(int(x.get("download_bytes") or 0) for x in observed_tasks),
        "new_export_rows": int(result["structural"]["new_rows"]),
        "exact_reused_rows": int(result["structural"]["reused_rows"]),
        "warning": "Batch EECU is provider-reported task metadata; do not extrapolate full-city cost from it alone.",
    }
    dump_json(OUT / "observed_tranche_resource_usage.json", resource)
    readiness = {
        "decision": "PILOT_TRANCHE_PASS_FULL_CITY_NOT_AUTHORIZED",
        "pilot_cells": int(result["structural"]["cells"]),
        "pilot_cell_months": int(result["structural"]["rows"]),
        "qa5_coverage": result["coverage"],
        "missing_cell_months": result["observed_missing_rows"],
        "measured_batch_eecu_usage_seconds": eecu,
        "full_city_cells": 27962,
        "restriction": "No full-city extraction was submitted; tranche support is not automatically city-representative.",
        "recommendation": "Use the measured tranche for a separately approved, sequential full-city roadmap with explicit quota/cost gates.",
    }
    dump_json(OUT / "full_city_observation_readiness.json", readiness)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=["a1", "full"])
    args = parser.parse_args()
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    frame = build(args.scope)
    output = OUT / ("observed_stage_a1_dataset.parquet" if args.scope == "a1" else "observed_tranche_2000x12.parquet")
    frame.to_parquet(output, index=False)
    result = audit(args.scope, frame)
    if args.scope == "full" and result["status"].startswith("PASS"):
        result["hotspot"] = hotspot(frame)
        result["full_city_readiness"] = "PILOT_TRANCHE_EVIDENCE_ONLY_NOT_FULL_CITY_AUTHORIZATION"
        write_required_observed_artifacts(frame, result)
    report = OUT / ("observed_stage_a1_audit.json" if args.scope == "a1" else "observed_tranche_final_audit.json")
    dump_json(report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
