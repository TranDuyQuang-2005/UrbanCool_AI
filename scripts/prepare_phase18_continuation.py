"""Prepare Phase 18 continuation locks and audits without submitting GEE tasks."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_continuation"
P18 = ROOT / "reports" / "phase18_execution"
P17 = ROOT / "reports" / "phase17_data_recovery"
PILOT = ROOT / "data" / "pilot" / "phase17_data_recovery"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
MASTER_SHA = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def sha_file(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest().upper()


def sha_values(values):
    return hashlib.sha256("\n".join(map(str, values)).encode()).hexdigest().upper()


def stable_chunks(cell_ids: list[str]) -> dict[str, list[str]]:
    ordered = sorted(cell_ids, key=lambda x: (hashlib.sha256(x.encode()).hexdigest(), x))
    return {f"C{i}": ordered[i * 500:(i + 1) * 500] for i in range(4)}


def prepare_manifest():
    source = load(P18 / "updated_observed_lst_tranche_manifest.json")
    records = source["representative_tranche"]["records"]
    ids = [str(x["cell_id"]) for x in records]
    if len(ids) != 2000 or len(set(ids)) != 2000:
        raise RuntimeError("Expected exactly 2,000 unique tranche cells")
    chunks = stable_chunks(ids)
    if any(len(x) != 500 for x in chunks.values()) or len(set().union(*map(set, chunks.values()))) != 2000:
        raise RuntimeError("Chunk partition failure")
    canary = set(str(x["cell_id"]) for x in source["canary"]["records"])
    periods = [f"2025-{m:02d}" for m in range(1, 13)]
    tasks = []
    for chunk, chunk_ids in chunks.items():
        for month in range(1, 13):
            reusable = sorted(set(chunk_ids) & canary) if month in {1, 4, 7, 10} else []
            extraction = [x for x in chunk_ids if x not in set(reusable)]
            tasks.append({
                "task_key": f"P18C_OBS_{chunk}_2025{month:02d}", "source": "OBSERVED_MONTHLY",
                "chunk": chunk, "year": 2025, "month": month,
                "cell_count_contract": len(chunk_ids), "new_export_cell_count": len(extraction),
                "reused_cell_count": len(reusable), "cell_ids_sha256": sha_values(chunk_ids),
                "new_export_cell_ids_sha256": sha_values(extraction),
                "stage": "A1" if chunk == "C0" else "A2", "status": "PENDING",
            })
    old = load(P18 / "phase18_task_registry.json")
    old_submitted = {x["task_key"] for x in old["tasks"] if x.get("task_id")}
    scene_tasks = [
        {"task_key": f"P18C_SCENE_TARGET_2025{m:02d}", "source": "SCENE_TARGET", "year": 2025, "month": m, "stage": "B_TARGET_FIRST", "status": "PENDING"}
        for m in (4, 10)
    ] + [
        {"task_key": f"P18C_SCENE_ERA5_2025{m:02d}", "source": "SCENE_ERA5", "year": 2025, "month": m, "stage": "B_ERA5_2025", "status": "PENDING"}
        for m in (4, 10)
    ]
    sampling = load(P18 / "historical_alignment_manifest.json")
    hist_tasks = []
    for year in (2022, 2023, 2024):
        scenes = [x["scene_id"] for x in sampling["scene_records"] if str(x["acquisition_datetime_utc"]).startswith(str(year))]
        hist_tasks.append({
            "task_key": f"P18C_HIST_ERA5_{year}", "source": "HISTORICAL_ERA5", "year": year,
            "month": 0, "scene_count": len(scenes), "scene_ids_sha256": sha_values(scenes),
            "stage": "B_ERA5_HISTORICAL", "status": "PENDING",
        })
    all_tasks = tasks + scene_tasks + hist_tasks
    if len(all_tasks) != 55 or old_submitted.intersection(x["task_key"] for x in all_tasks):
        raise RuntimeError("Continuation task ceiling or duplicate key failure")
    manifest = {
        "status": "FROZEN_BEFORE_CONTINUATION_SUBMISSION", "generated_at_utc": now(),
        "authorization": "user prompt Phase 18 continuation", "maximum_new_logical_tasks": 55,
        "master_sha256": sha_file(MASTER), "cells": 2000, "periods": periods,
        "cell_ids_sha256": sha_values(sorted(ids)), "chunks": {k: {"cells": len(v), "cell_ids": v, "cell_ids_sha256": sha_values(v)} for k, v in chunks.items()},
        "stage_a1_chunk": "C0_STABLE_SHA256_ORDER_PREDECLARED_BEFORE_2025_TRANCHE_OUTCOMES",
        "reuse_contract": {
            "source": "four completed 500-cell observed-canary outputs",
            "eligible_months": [1, 4, 7, 10], "reuse_only_exact_cell_month_geometry_qa_source_estimand": True,
            "expected_reused_slots": 2000, "expected_new_slots": 22000, "gross_output_slots": 24000,
        },
        "tasks": all_tasks,
        "prohibited": ["paused/new S1 or S2 tasks", "full-city extraction", "blind 2026", "Model B training"],
        "submitted": False,
    }
    dump(OUT / "phase18_continuation_execution_manifest.json", manifest)
    observed_manifest = {
        "status": "FROZEN_STAGED_NOT_SUBMITTED", "generated_at_utc": now(), "cells": 2000,
        "months": list(range(1, 13)), "chunks": manifest["chunks"],
        "tasks": tasks, "stage_a1": [x["task_key"] for x in tasks if x["stage"] == "A1"],
        "stage_a2": [x["task_key"] for x in tasks if x["stage"] == "A2"],
        "qa": "qa_5 unchanged", "estimand": "spatial mean of pixel-level temporal median over clipped geometry",
        "gross_slots": 24000, "new_slots": 22000, "reused_slots": 2000,
        "source_manifest": "reports/phase18_execution/updated_observed_lst_tranche_manifest.json",
    }
    dump(OUT / "observed_tranche_execution_manifest.json", observed_manifest)
    return manifest


def audit_outlier_and_ratios():
    obs = pd.read_parquet(P18 / "observed_canary_monthly.parquet")
    r = obs.loc[obs.observed_lst_qa5_c.idxmax()]
    outlier = {
        "status": "PRESERVED_REQUIRES_SCENE_LINEAGE_REVIEW", "generated_at_utc": now(),
        "cell_id": str(r.cell_id), "year": int(r.year), "month": int(r.month),
        "observed_lst_qa5_c": float(r.observed_lst_qa5_c),
        "previous_reducer_mean_c": float(r.previous_reducer_mean_c),
        "valid_pixel_area_m2": float(r.valid_pixel_area_m2),
        "analysis_geometry_area_m2": float(r.analysis_geometry_area_m2),
        "valid_fraction_analysis_geometry": float(r.valid_fraction_analysis_geometry),
        "valid_observation_count_area_mean": float(r.valid_observation_count_area_mean),
        "scene_count_l2sp": int(r.scene_count_l2sp), "scene_ids": str(r.scene_ids).split("|"),
        "product_ids": str(r.product_ids).split("|"), "processing_versions": str(r.processing_versions).split("|"),
        "former_region": str(r.former_region), "spatial_block_id": str(r.spatial_block_id),
        "surface_proxy_not_truth": str(r.surface_proxy), "source_measurement_deleted_or_winsorized": False,
        "quality_concern": "Only ~2.3 nominal 30 m pixels and one accepted observation on average support the monthly value; source scene cannot be isolated from monthly aggregate alone.",
        "required_followup": "Use authorized April scene-target batch to identify the contributing scene(s), valid area and scene-level value.",
    }
    dump(OUT / "observed_lst_outlier_audit.json", outlier)
    scene = pd.read_parquet(P18 / "scene_aligned_dataset.parquet")
    monthly_mask = pd.to_numeric(obs.valid_fraction_analysis_geometry, errors="coerce") > 1.000001
    scene_mask = pd.to_numeric(scene.target_valid_fraction_vector_geometry, errors="coerce") > 1.000001
    ratio = {
        "status": "RECONCILED_DIFFERENT_DATASETS_AND_ESTIMANDS", "generated_at_utc": now(),
        "monthly_canary": {"rows": len(obs), "periods": 4, "rows_above_one": int(monthly_mask.sum()), "unique_cells": int(obs.loc[monthly_mask, "cell_id"].nunique()), "denominator": "analysis_geometry_area_m2", "numerator": "valid area of pixel-level temporal median"},
        "scene_canary": {"rows": len(scene), "scenes": int(scene.scene_id.nunique()), "rows_above_one": int(scene_mask.sum()), "unique_cells": int(scene.loc[scene_mask, "cell_id"].nunique()), "denominator": "analysis_geometry_area_m2", "numerator": "per-scene qa5 valid pixel area"},
        "explanation": "203 and 156 are both correct for their respective tables. Full raster pixels selected by center-in-polygon are counted, so small clipped boundary polygons can have rasterized area slightly above vector area.",
        "ratios_clamped": False,
    }
    dump(OUT / "raster_vector_ratio_reconciliation.json", ratio)


def historical_reuse_audit():
    files = [PILOT / "supplemental_raw_tasks" / "P17SUP_QA_DEVELOPMENT_2022_2024.parquet", PILOT / "supplemental_raw_tasks" / "P17SUP_QA_HELDOUT_PRE2025.parquet"]
    raw = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    sampling = load(P18 / "historical_alignment_manifest.json")
    scenes = {x["scene_id"] for x in sampling["scene_records"]}
    target = raw[(raw.row_kind == "SCENE_TARGET") & raw.scene_id.isin(scenes)].copy()
    area = raw[(raw.row_kind == "SCENE_AREA") & raw.scene_id.isin(scenes)][["cell_id", "scene_id", "valid_area_qa_5", "scene_covered_area_m2"]].copy()
    keys = ["cell_id", "scene_id"]
    joined = target.merge(area, on=keys, how="left", validate="one_to_one", suffixes=("", "_area"))
    grid = gpd.read_parquet(ROOT / "data" / "spatial" / "hcm_2025_grid_500m.parquet")
    grid["cell_id"] = grid.cell_id.astype(str)
    local_area = dict(zip(grid.cell_id, pd.to_numeric(grid.boundary_intersection_m2, errors="coerce")))
    joined["local_clipped_area_m2"] = joined.cell_id.astype(str).map(local_area)
    delta = (pd.to_numeric(joined.analysis_geometry_area_m2) - joined.local_clipped_area_m2).abs()
    valid = joined.lst_qa_5.notna()
    audit = {
        "status": "CONDITIONALLY_COMPATIBLE_DEVELOPMENT_ONLY", "generated_at_utc": now(),
        "rows": len(joined), "unique_cells": int(joined.cell_id.nunique()), "unique_scenes": int(joined.scene_id.nunique()),
        "valid_targets": int(valid.sum()), "expected_rows": 29500, "expected_valid_targets": 6519,
        "key_duplicates": int(joined.duplicated(keys).sum()), "processing_levels": sorted(joined.processing_level.dropna().unique()),
        "geometry_area_max_abs_delta_m2": float(delta.max()),
        "qa_compatibility": "PASS: base mask + ST_QA*0.01<=5 K in frozen Phase17 qa_5",
        "unit_compatibility": "PASS: ST_B10*0.00341802+149-273.15 Celsius",
        "reducer_compatibility": "SUPPORTED_WITH_DISCLOSURE: Phase17 used 30 m Reducer.mean; Phase18 explicit pixelArea weighting differs by <=8.25e-06 C in the observed canary. No historical re-export is justified solely for this numerical distinction.",
        "lineage_limitation": "Exact scene IDs and processing level are present, but per-row Landsat product ID/software version were not retained in the Phase17 table.",
        "use": "development evidence only; not blind evaluation and not operational truth",
        "historical_landsat_reexport_required": False,
    }
    dump(OUT / "historical_scene_reuse_audit.json", audit)
    keep = ["cell_id", "scene_id", "acquisition_time_ms", "year", "month", "data_role", "processing_level", "lst_qa_5", "valid_area_qa_5", "scene_covered_area_m2", "analysis_geometry_area_m2"]
    joined[keep].rename(columns={"lst_qa_5": "scene_aligned_lst_spatial_mean_c", "valid_area_qa_5": "target_valid_pixel_area_m2"}).to_parquet(OUT / "historical_scene_targets_reused.parquet", index=False)
    hist_manifest = load(P18 / "historical_alignment_manifest.json")
    hist_manifest.update({
        "status": "FROZEN_THREE_YEARLY_ERA5_TASKS_NOT_SUBMITTED", "generated_at_utc": now(),
        "logical_tasks": 3, "batching": {str(y): [x["scene_id"] for x in hist_manifest["scene_records"] if str(x["acquisition_datetime_utc"]).startswith(str(y))] for y in (2022, 2023, 2024)},
        "target_reuse_audit": "reports/phase18_continuation/historical_scene_reuse_audit.json",
    })
    dump(OUT / "historical_era5_alignment_manifest.json", hist_manifest)


def bridge_audit():
    b = pd.read_csv(P18 / "scene_to_monthly_bridge_results.csv")
    paired = b.dropna(subset=["estimand_difference_scene_median_minus_monthly_c"]).copy()
    paired["absolute_difference_c"] = paired.estimand_difference_scene_median_minus_monthly_c.abs()
    rows = []
    for n, g in paired.groupby("eligible_scene_count"):
        rows.append({"eligible_scene_count": int(n), "pairs": len(g), "mae_estimand_difference_c": float(g.absolute_difference_c.mean()), "maximum_absolute_difference_c": float(g.absolute_difference_c.max())})
    multi = paired[paired.eligible_scene_count >= 2]
    audit = {
        "status": "REPRODUCED_DISTINCT_ESTIMANDS", "generated_at_utc": now(), "paired_rows": len(paired),
        "strata": rows, "pairs_ge2_scenes": len(multi), "mae_ge2_scenes_c": float(multi.absolute_difference_c.mean()),
        "overall_mae_c": float(paired.absolute_difference_c.mean()), "maximum_absolute_difference_c": float(paired.absolute_difference_c.max()),
        "model_error_interpretation_allowed": False, "monthly_target_replaced": False,
        "decision": "Retain scene-level and monthly outputs as distinct tasks; no defensible exact reconstruction mapping is established by two periods."
    }
    dump(OUT / "scene_to_monthly_bridge_audit.json", audit)
    pd.DataFrame(rows).to_csv(OUT / "scene_to_monthly_bridge_by_scene_count.csv", index=False)


def protocols():
    hotspot = {
        "status": "PREDECLARED_BEFORE_TRANCHE_OUTCOMES", "generated_at_utc": now(),
        "population": "2,000-cell tranche only; not all-city", "monthly_relative": "top 10% among qa5-observed tranche cells in that month, ties retained and denominator reported",
        "fixed_temperature_c": 40.0, "fixed_threshold_interpretation": "descriptive daytime satellite surface-temperature exceedance, not air temperature or health-risk threshold",
        "persistent_relative_rule": "relative-hotspot frequency >=0.50 among eligible observed months",
        "minimum_eligible_periods": 8, "minimum_dry_periods": 2, "minimum_wet_periods": 2,
        "dry_months": [12, 1, 2, 3, 4], "wet_months": [5, 6, 7, 8, 9, 10, 11],
        "frequency_denominator": "qa5-observed eligible months only", "missing_handling": "missing is excluded from denominator and never non-hotspot",
        "insufficient_status": "NOT_ESTIMABLE", "uncertainty_flags": ["eligible month count", "dry/wet count", "boundary cell", "median valid fraction"],
    }
    dump(OUT / "observed_hotspot_protocol.json", hotspot)
    model = load(P18 / "scene_aligned_experimental_protocol.json")
    model.update({
        "status": "CONTINUATION_FROZEN_BEFORE_NEW_TARGETS", "frozen_at_utc": now(),
        "first_alignment_experiment_requires_s1_s2": False,
        "primary_question": "Does cutoff-aligned ERA5 improve scene-level LST prediction versus monthly ERA5 on identical keys?",
        "historical_role": "development only", "development_2025": ["2025-01", "2025-04"], "evaluation_2025": ["2025-07", "2025-10"],
        "april_october_outcomes_seen_at_freeze": False, "training_executed": False,
    })
    dump(OUT / "scene_alignment_modeling_protocol.json", model)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sha_file(MASTER) != MASTER_SHA:
        raise RuntimeError("Master checksum mismatch")
    manifest = prepare_manifest()
    audit_outlier_and_ratios()
    historical_reuse_audit()
    bridge_audit()
    protocols()
    dump(OUT / "preparation_summary.json", {
        "status": "CONTINUATION_PREPARED_NOT_SUBMITTED", "generated_at_utc": now(),
        "master_sha256": sha_file(MASTER), "registered_new_tasks": len(manifest["tasks"]),
        "new_tasks_submitted": 0, "blind_2026": "UNTOUCHED",
    })
    print(json.dumps(load(OUT / "preparation_summary.json"), indent=2))


if __name__ == "__main__":
    main()
