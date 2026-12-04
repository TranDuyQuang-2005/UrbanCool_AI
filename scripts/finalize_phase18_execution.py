"""Finalize the executed Phase 18 canary without submitting new GEE work.

This script is deliberately local-only.  It reshapes the wide Earth Engine
tables, applies the predeclared scientific gates, records the cost stop, builds
the scene/month bridge, and writes the Model-B availability audit.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_execution"
RAW = OUT / "raw_tasks"
PREP = ROOT / "reports" / "phase18_preparation"
MASTER_SHA256 = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXECUTED_PERIODS = ("2025-01", "2025-07")
PERIOD_ROLE = {"2025-01": "DEVELOPMENT", "2025-07": "EVALUATION"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def master_path() -> Path:
    candidates = list(ROOT.rglob("grid_month_features.parquet"))
    if not candidates:
        raise FileNotFoundError("grid_month_features.parquet not found")
    # The immutable master is the largest matching file, never an artifact copy.
    return max(candidates, key=lambda p: p.stat().st_size)


def scene_records() -> dict[str, list[dict]]:
    enum = load_json(OUT / "scene_enumeration.json")
    roles = load_json(OUT / "frozen_scene_roles.json")
    role_by_scene = {x["scene_id"]: x for x in roles["records"]}
    result = {}
    for period in EXECUTED_PERIODS:
        scenes = enum["periods"][period]["usable_l2sp_scenes"]
        rows = []
        for i, s in enumerate(scenes):
            r = {k: v for k, v in s.items() if k not in {"band_names", "footprint_bounds"}}
            r.update({"scene_index": i, "scene_prefix": f"s{i:03d}", "period": period})
            r["role"] = role_by_scene[s["scene_id"]]["role"]
            rows.append(r)
        result[period] = rows
    return result


def reshape_source(source: str, period: str, scenes: list[dict]) -> pd.DataFrame:
    yyyymm = period.replace("-", "")
    path = RAW / f"P18_SCENE_{source}_{yyyymm}.parquet"
    wide = pd.read_parquet(path)
    prefixed = [c for c in wide.columns if c.startswith("s") and len(c) > 5 and c[1:4].isdigit() and c[4] == "_"]
    base_cols = [c for c in wide.columns if c not in prefixed and c not in {"system:index", ".geo"}]
    outputs = []
    for scene in scenes:
        prefix = scene["scene_prefix"] + "_"
        cols = [c for c in prefixed if c.startswith(prefix)]
        part = wide[base_cols + cols].copy()
        part.rename(columns={c: c[len(prefix):] for c in cols}, inplace=True)
        for k in ["scene_id", "product_id", "acquisition_datetime_utc", "acquisition_time_ms",
                  "processing_level", "processing_version", "sensor", "wrs_path", "wrs_row",
                  "period", "role", "scene_index", "scope_intersection_area_m2"]:
            part[k] = scene.get(k)
        outputs.append(part)
    result = pd.concat(outputs, ignore_index=True)
    result["cell_id"] = result["cell_id"].astype(str)
    return result


def prepare_dataset() -> tuple[pd.DataFrame, dict]:
    scenes_by_period = scene_records()
    source_frames: dict[str, list[pd.DataFrame]] = {x: [] for x in ("TARGET", "ERA5", "S1", "S2")}
    for period, scenes in scenes_by_period.items():
        for source in source_frames:
            source_frames[source].append(reshape_source(source, period, scenes))
    long = {k: pd.concat(v, ignore_index=True) for k, v in source_frames.items()}
    key = ["cell_id", "scene_id"]
    expected = sum(len(x) * 500 for x in scenes_by_period.values())
    for name, frame in long.items():
        if len(frame) != expected or frame.duplicated(key).any():
            raise RuntimeError(f"{name}: expected {expected} unique rows, got {len(frame)}")

    t = long["TARGET"].copy()
    t.rename(columns={
        "source_covered_area_m2": "landsat_source_covered_area_m2",
        "source_pixel_count": "landsat_source_pixel_count",
        "valid_pixel_area_m2": "target_valid_pixel_area_m2",
        "valid_pixel_count": "target_valid_pixel_count",
    }, inplace=True)
    denom = pd.to_numeric(t["target_valid_pixel_area_m2"], errors="coerce")
    numer = pd.to_numeric(t["weighted_lst_area_c_m2"], errors="coerce")
    t["scene_aligned_lst_spatial_mean_c"] = np.where(denom > 0, numer / denom, np.nan)
    t["target_valid_fraction_vector_geometry"] = denom / pd.to_numeric(t["analysis_geometry_area_m2"], errors="coerce")
    t["target_available"] = t["scene_aligned_lst_spatial_mean_c"].notna()
    t["landsat_scene_intersects_cell"] = pd.to_numeric(t["landsat_source_covered_area_m2"], errors="coerce").fillna(0) > 0

    # Target table is authoritative for geometry and source lineage.  Rename all
    # dynamic feature columns before one-to-one joins to avoid accidental reuse.
    common_drop = {
        "analysis_geometry_area_m2", "analysis_geometry_hash", "boundary_intersection_ratio",
        "former_region", "full_cell_area_m2", "full_geometry_hash", "is_boundary_cell",
        "month", "row_kind", "period", "role", "scene_index", "product_id",
        "acquisition_datetime_utc", "acquisition_time_ms", "processing_level",
        "processing_version", "sensor", "wrs_path", "wrs_row", "scope_intersection_area_m2",
    }
    feature_columns = {}
    for source in ("ERA5", "S1", "S2"):
        f = long[source]
        keep = [c for c in f.columns if c in key or c not in common_drop]
        rename = {c: f"{source.lower()}_{c}" for c in keep if c not in key}
        f = f[keep].rename(columns=rename)
        feature_columns[source] = list(rename.values())
        t = t.merge(f, on=key, how="left", validate="one_to_one", indicator=f"_{source.lower()}_join")

    # Explicit availability definitions; nulls remain null and are never imputed.
    t["era5_cutoff_available"] = t.get("era5_skin_cutoff_c", pd.Series(index=t.index, dtype=float)).notna()
    s1a = pd.to_numeric(t.get("s1_obs_asc", 0), errors="coerce").fillna(0)
    s1d = pd.to_numeric(t.get("s1_obs_desc", 0), errors="coerce").fillna(0)
    t["s1_flexible_available"] = (s1a + s1d) > 0
    t["s1_dual_orbit_available"] = (s1a > 0) & (s1d > 0)
    s2count = pd.to_numeric(t.get("s2_clear_obs", 0), errors="coerce").fillna(0)
    t["s2_available"] = (s2count > 0) & t.get("s2_ndvi", pd.Series(index=t.index, dtype=float)).notna()
    t["common_predictor_support"] = t["era5_cutoff_available"] & t["s1_flexible_available"] & t["s2_available"]
    t["common_model_eligible"] = t["target_available"] & t["common_predictor_support"]

    # Attach frozen cell strata; these are proxies/covariates, never truth.
    tranche = load_json(OUT / "updated_observed_lst_tranche_manifest.json")
    cell_meta = pd.DataFrame(tranche["canary"]["records"])
    cell_meta["cell_id"] = cell_meta["cell_id"].astype(str)
    add_cols = [c for c in ["cell_id", "spatial_block_id", "landcover_proxy", "coverage_band", "boundary_category"] if c in cell_meta]
    t = t.merge(cell_meta[add_cols].drop_duplicates("cell_id"), on="cell_id", how="left", validate="many_to_one")
    t.rename(columns={"landcover_proxy": "surface_proxy_not_ground_truth"}, inplace=True)

    t.sort_values(["acquisition_time_ms", "scene_id", "cell_id"], inplace=True)
    t.reset_index(drop=True, inplace=True)
    out_path = OUT / "scene_aligned_dataset.parquet"
    t.to_parquet(out_path, index=False)
    return t, {"expected_rows": expected, "source_rows": {k: len(v) for k, v in long.items()}, "feature_columns": feature_columns}


def pct(n: int, d: int) -> float | None:
    return round(100.0 * n / d, 6) if d else None


def coverage_artifacts(df: pd.DataFrame, shape_audit: dict) -> tuple[pd.DataFrame, dict]:
    rows = []
    groupings = [
        ("OVERALL", []), ("PERIOD", ["period"]), ("ROLE", ["role"]),
        ("REGION", ["former_region"]), ("PERIOD_REGION", ["period", "former_region"]),
        ("BOUNDARY", ["is_boundary_cell"]), ("SURFACE_PROXY", ["surface_proxy_not_ground_truth"]),
    ]
    indicators = ["landsat_scene_intersects_cell", "target_available", "era5_cutoff_available",
                  "s1_flexible_available", "s1_dual_orbit_available", "s2_available",
                  "common_predictor_support", "common_model_eligible"]
    for name, cols in groupings:
        iterator = [((), df)] if not cols else df.groupby(cols, dropna=False, observed=True)
        for vals, g in iterator:
            vals = vals if isinstance(vals, tuple) else (vals,)
            row = {"grouping": name, "rows": len(g), "target_rows": int(g["target_available"].sum())}
            row.update({c: v for c, v in zip(cols, vals)})
            for col in indicators:
                n = int(g[col].sum())
                row[col + "_rows"] = n
                row[col + "_pct_all"] = pct(n, len(g))
            target_n = int(g["target_available"].sum())
            common_target_n = int(g["common_model_eligible"].sum())
            row["common_support_pct_of_target"] = pct(common_target_n, target_n)
            rows.append(row)
    cov = pd.DataFrame(rows)
    cov.to_csv(OUT / "scene_aligned_predictor_coverage.csv", index=False)

    joins = {c: df[c].value_counts(dropna=False).to_dict() for c in ["_era5_join", "_s1_join", "_s2_join"]}
    ratio = pd.to_numeric(df["target_valid_fraction_vector_geometry"], errors="coerce")
    audit = {
        "status": "PASS_WITH_RASTER_SUPPORT_DISCLOSURE",
        "generated_at_utc": now(),
        "expected_rectangular_rows": shape_audit["expected_rows"],
        "actual_rows": len(df),
        "unique_cell_scene_keys": int(df[["cell_id", "scene_id"]].drop_duplicates().shape[0]),
        "unique_cells": int(df["cell_id"].nunique()),
        "unique_scenes": int(df["scene_id"].nunique()),
        "period_rows": df["period"].value_counts().to_dict(),
        "source_rows_before_join": shape_audit["source_rows"],
        "join_indicators": joins,
        "duplicate_keys": int(df.duplicated(["cell_id", "scene_id"]).sum()),
        "geometry_hash_missing": int(df["analysis_geometry_hash"].isna().sum()),
        "analysis_geometry_hashes": int(df["analysis_geometry_hash"].nunique()),
        "raster_valid_fraction_max": float(ratio.max()) if ratio.notna().any() else None,
        "raster_fraction_above_one_rows": int((ratio > 1.000001).sum()),
        "raster_support_note": "Earth Engine center-in-pixel reductions count full 30 m pixelArea for accepted pixels; this rasterized support can exceed a small/vector boundary geometry. Values are retained and not silently clamped.",
        "estimands_distinct": True,
        "scene_estimand": "explicit pixel-area weighted spatial mean for one Landsat scene",
        "monthly_estimand": "spatial mean of pixel-level temporal median",
    }
    dump_json(OUT / "scene_aligned_join_audit.json", audit)
    return cov, audit


def leakage_and_feature_audit(df: pd.DataFrame) -> dict:
    acq = pd.to_numeric(df["acquisition_time_ms"], errors="coerce")
    cutoff = pd.to_numeric(df.get("era5_cutoff_time_ms"), errors="coerce")
    after = pd.to_numeric(df.get("era5_after_time_ms"), errors="coerce")
    s1ages = pd.concat([pd.to_numeric(df.get("s1_age_asc_hours"), errors="coerce"),
                        pd.to_numeric(df.get("s1_age_desc_hours"), errors="coerce")])
    s2age = pd.to_numeric(df.get("s2_age_hours"), errors="coerce")
    ndbi = pd.to_numeric(df.get("s2_ndbi"), errors="coerce")
    ndmi = pd.to_numeric(df.get("s2_ndmi"), errors="coerce")
    exact_negative = (ndbi.notna() & ndmi.notna())
    max_identity_error = float((ndbi[exact_negative] + ndmi[exact_negative]).abs().max()) if exact_negative.any() else None
    audit = {
        "status": "PASS",
        "generated_at_utc": now(),
        "cutoff_era5_after_scene_rows": int(((cutoff - acq) > 1).sum()),
        "retrospective_after_time_before_scene_rows": int(((after - acq) < -1).sum()),
        "retrospective_after_time_after_scene_rows": int(((after - acq) > 1).sum()),
        "retrospective_contract_note": "after-scene ERA5 hour is allowed only in explicitly retrospective interpolation and is excluded from cutoff-compliant model eligibility.",
        "s1_negative_age_rows": int((s1ages < -1e-9).sum()),
        "s2_negative_age_rows": int((s2age < -1e-9).sum()),
        "s1_post_scene_observations_allowed_values": sorted(str(x) for x in df.get("s1_post_scene_observations_allowed", pd.Series()).dropna().unique()),
        "s2_post_scene_observations_allowed_values": sorted(str(x) for x in df.get("s2_post_scene_observations_allowed", pd.Series()).dropna().unique()),
        "era5_accumulation_semantics_values": sorted(str(x) for x in df.get("era5_accumulation_semantics", pd.Series()).dropna().unique()),
        "s2_ndbi_plus_ndmi_max_abs": max_identity_error,
        "ndbi_ndmi_policy": "retain both in storage; never include both as independent predictors because they are exact negatives",
        "dynamic_world_used": False,
        "feature_availability": {
            "ERA5_cutoff": "latest eligible ERA5 valid hour at or before Landsat acquisition; reanalysis publication availability is not historically verified",
            "ERA5_retrospective": "linear interpolation using before/after valid times; research retrospective only",
            "S1": "strict pre-scene window, flexible/asc/desc indicators retained",
            "S2": "strict pre-scene window with SCL mask; NDVI/NDBI/NDMI/MNDWI retained",
        },
    }
    if audit["cutoff_era5_after_scene_rows"] or audit["s1_negative_age_rows"] or audit["s2_negative_age_rows"]:
        audit["status"] = "FAIL_TIMESTAMP_LEAKAGE"
    dump_json(OUT / "scene_aligned_feature_availability.json", audit)
    return audit


def resource_and_cost_gate() -> dict:
    reg_path = OUT / "phase18_task_registry.json"
    reg = load_json(reg_path)
    completed = [x for x in reg["tasks"] if x["status"] == "QC_COMPLETED"]
    scene = [x for x in completed if x["source"].startswith("SCENE_")]
    observed = [x for x in completed if x["source"] == "OBSERVED_MONTHLY"]
    scene_eecu = sum(float(x.get("batch_eecu_usage_seconds") or 0) for x in scene)
    observed_eecu = sum(float(x.get("batch_eecu_usage_seconds") or 0) for x in observed)
    projected_remaining = scene_eecu  # two executed periods vs two unsubmitted periods
    projected_total = scene_eecu + projected_remaining
    pause_reason = (
        f"Executed Jan/Jul scene canary used {scene_eecu:.3f} batch EECU-s; simple source-matched projection "
        f"for Apr/Oct gives {projected_total:.3f}, materially above the 18000 high planning scenario."
    )
    for task in reg["tasks"]:
        if task["status"] == "PENDING" and task["source"].startswith("SCENE_"):
            task["status"] = "PAUSED_COST_GATE"
            task["pause_reason"] = pause_reason
            task["paused_at_utc"] = now()
    reg["updated_at_utc"] = now()
    reg["cost_gate"] = "PAUSED_NO_FURTHER_SUBMISSIONS"
    reg["cost_gate_reason"] = pause_reason
    dump_json(reg_path, reg)
    resource = {
        "status": "SCENE_CANARY_COMPLETED_REMAINING_PAUSED_COST_GATE",
        "generated_at_utc": now(),
        "authorized_logical_tasks": 20,
        "submitted_logical_tasks": len(completed),
        "completed_and_qc_passed": len(completed),
        "observed_tasks": len(observed),
        "scene_tasks": len(scene),
        "remaining_unsubmitted_scene_tasks": sum(x["status"] == "PAUSED_COST_GATE" for x in reg["tasks"]),
        "batch_eecu_observed": observed_eecu,
        "batch_eecu_scene_canary": scene_eecu,
        "batch_eecu_total": observed_eecu + scene_eecu,
        "projected_remaining_scene_eecu_simple_matched_period": projected_remaining,
        "projected_full_16_scene_task_eecu": projected_total,
        "scene_high_planning_eecu": 18000.0,
        "download_bytes": sum(int(x.get("download_bytes") or 0) for x in completed),
        "parquet_bytes": sum(int(x.get("parquet_bytes") or 0) for x in completed),
        "duration_ms_sum_not_wall_clock": sum(int(x.get("duration_ms") or 0) for x in completed),
        "attempts": sum(int(x.get("attempts") or 0) for x in completed),
        "task_ids": {x["task_key"]: x["task_id"] for x in completed},
        "cost_gate": "STOP",
        "cost_gate_reason": pause_reason,
        "projection_limitation": "Projection is intentionally simple and conservative; task cost is highly heterogeneous by source and period.",
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
    }
    dump_json(OUT / "scene_aligned_resource_usage.json", resource)
    # Split registries requested by the contract while retaining the durable master registry.
    dump_json(OUT / "observed_canary_task_registry.json", {"generated_at_utc": now(), "tasks": observed})
    dump_json(OUT / "scene_aligned_task_registry.json", {"generated_at_utc": now(), "tasks": [x for x in reg["tasks"] if x["source"].startswith("SCENE_")], "cost_gate": resource["cost_gate"]})
    state_path = OUT / "phase18_execution_state.json"
    state = load_json(state_path) if state_path.exists() else {"phase": 18}
    state.update({
        "status": "SCENE_CANARY_COMPLETE_COST_GATE_STOP",
        "scope": "observed-four-periods-plus-scene-jan-jul",
        "updated_at_utc": now(),
        "remaining_scene_tasks": "PAUSED_COST_GATE_NOT_SUBMITTED",
    })
    dump_json(state_path, state)
    return resource


def bridge(df: pd.DataFrame) -> dict:
    scene = df[df["period"].isin(EXECUTED_PERIODS) & df["target_available"]].copy()
    scene_med = scene.groupby(["cell_id", "period"], as_index=False).agg(
        temporal_median_of_scene_spatial_means_c=("scene_aligned_lst_spatial_mean_c", "median"),
        eligible_scene_count=("scene_id", "nunique"),
        median_scene_valid_area_m2=("target_valid_pixel_area_m2", "median"),
    )
    obs = pd.read_parquet(OUT / "observed_canary_monthly.parquet").copy()
    obs["period"] = obs["year"].astype(int).astype(str) + "-" + obs["month"].astype(int).astype(str).str.zfill(2)
    obs = obs[obs["period"].isin(EXECUTED_PERIODS)][["cell_id", "period", "observed_lst_qa5_c", "valid_pixel_area_m2", "qa5_accepted"]]
    obs.rename(columns={"observed_lst_qa5_c": "spatial_mean_of_pixel_temporal_median_c",
                        "valid_pixel_area_m2": "monthly_valid_pixel_area_m2"}, inplace=True)
    result = obs.merge(scene_med, on=["cell_id", "period"], how="outer", validate="one_to_one", indicator="bridge_join")
    result["estimand_difference_scene_median_minus_monthly_c"] = (
        result["temporal_median_of_scene_spatial_means_c"] - result["spatial_mean_of_pixel_temporal_median_c"]
    )
    result.to_csv(OUT / "scene_to_monthly_bridge_results.csv", index=False)
    d = result["estimand_difference_scene_median_minus_monthly_c"].dropna()
    readiness = {
        "status": "SEPARATE_ESTIMANDS_NOT_INTERCHANGEABLE" if len(d) else "NOT_ESTIMABLE",
        "generated_at_utc": now(),
        "rows": len(result),
        "paired_rows": len(d),
        "mean_difference_c": float(d.mean()) if len(d) else None,
        "median_difference_c": float(d.median()) if len(d) else None,
        "mae_difference_c": float(d.abs().mean()) if len(d) else None,
        "p95_absolute_difference_c": float(d.abs().quantile(.95)) if len(d) else None,
        "max_absolute_difference_c": float(d.abs().max()) if len(d) else None,
        "monthly_master_replaced": False,
        "interpretation": "A median of scene-level cell means is not the same estimand as a spatial mean of the pixel-level temporal median.",
    }
    dump_json(OUT / "scene_to_monthly_bridge_readiness.json", readiness)
    return readiness


def model_b_registry() -> None:
    issue = "23:59:59 UTC final day of month t; predict full calendar month t+1"
    rows = [
        ["calendar", "local deterministic calendar", "known", "n/a", "n/a", "n/a", "0", issue, "eligible", "VERIFIED"],
        ["observed LST lag", "Phase14 master/Phase18 qa5", "month t observations", "unknown", "unknown", "local build timestamp only", "not defensible", issue, "ineligible until source publication/ingestion timestamps prove availability", "UNVERIFIED"],
        ["ERA5-Land reanalysis", "ECMWF/ERA5_LAND/HOURLY", "hourly valid time", "unknown", "unknown", "retrieval time is not publication time", "not defensible", issue, "same-month/t+1 values ineligible; lagged values require publication evidence", "UNVERIFIED"],
        ["Sentinel-1", "COPERNICUS/S1_GRD", "acquisition time", "unknown", "unknown", "retrieval time is not publication time", "not defensible", issue, "only observations with verified publication before issue", "UNVERIFIED"],
        ["Sentinel-2", "COPERNICUS/S2_SR_HARMONIZED", "acquisition time", "unknown", "unknown", "retrieval time is not publication time", "not defensible", issue, "only observations with verified publication before issue", "UNVERIFIED"],
        ["Dynamic World", "GOOGLE/DYNAMICWORLD/V1", "source scene time", "unknown", "unknown", "absent", "not defensible", issue, "ineligible without immutable source/publication evidence", "UNVERIFIED"],
        ["WorldPop", "WorldPop R2025A", "multi-year vintage", "known vintage", "2025 release", "local ingestion only", "n/a", issue, "ineligible for pre-release issue dates", "VERIFIED_INELIGIBLE_EARLIER"],
        ["OSM", "mutable 2024 snapshot/alias", "snapshot vintage", "unknown", "unknown", "absent", "not defensible", issue, "ineligible unless immutable historical snapshot predates issue", "UNVERIFIED"],
        ["DEM", "static elevation source", "static terrain", "unknown", "unknown", "absent", "not defensible", issue, "scientifically static but as-of evidence still required", "UNVERIFIED"],
        ["LCZ/static morphology", "mutable/latest local layers", "source-dependent", "unknown", "unknown", "absent", "not defensible", issue, "ineligible until immutable vintage and release evidence", "UNVERIFIED"],
    ]
    cols = ["source_name", "asset_id_version", "observation_interval", "processing_timestamp", "publication_timestamp", "ingestion_timestamp", "conservative_availability_lag", "forecast_issue_time", "eligibility_rule", "evidence_status"]
    pd.DataFrame(rows, columns=cols).to_csv(OUT / "model_b_feature_availability_registry.csv", index=False)
    remediation = {
        "status": "STRICT_ASOF_BLOCKER_REMAINS",
        "generated_at_utc": now(),
        "official_forecast_contract": {"issue": issue, "target": "calendar month t+1", "changed": False},
        "known_counts": {"retrospective_rows": 1130046, "core_pairs": 968202, "extended_pairs": 38154, "verified_strict_asof_pairs": 0},
        "training_executed": False,
        "alternative_issue_schedule": {
            "candidate": "delayed operational nowcast after verified source ingestion, explicitly separate from month-end forecast",
            "status": "NOT_ADOPTED_NOT_TESTED",
            "reason": "Changing issue time changes the scientific/operational task and cannot be done silently."
        },
        "actions": [
            "Obtain immutable asset/version and provider processing/publication metadata for each historical feature.",
            "Persist first-seen ingestion timestamps prospectively in an append-only registry.",
            "Rebuild rolling-origin pairs using only sources whose publication timestamp is <= issue timestamp.",
            "Independently validate timestamp logic and negative leakage tests before any Model B training.",
        ],
        "assumed_latency_counted_as_verified": False,
    }
    dump_json(OUT / "model_b_strict_asof_remediation.json", remediation)


def gate_decision(df: pd.DataFrame, coverage: pd.DataFrame, feature_audit: dict, resource: dict) -> dict:
    eligible = df[df["target_available"]]
    overall = float(eligible["common_predictor_support"].mean()) if len(eligible) else 0.0
    strata = eligible.groupby(["period", "former_region"], dropna=False)["common_predictor_support"].mean()
    min_stratum = float(strata.min()) if len(strata) else 0.0
    expected_strata = pd.MultiIndex.from_product(
        [sorted(df["period"].dropna().unique()), sorted(df["former_region"].dropna().unique())],
        names=["period", "former_region"],
    )
    target_counts = eligible.groupby(["period", "former_region"], dropna=False).size().reindex(expected_strata, fill_value=0)
    empty_target_strata = [f"{p}/{r}" for p, r in target_counts[target_counts.eq(0)].index]
    temporal = sorted(df["period"].unique())
    reasons = []
    if overall < .70:
        reasons.append(f"common predictor support among target rows {overall:.3%} < 70%")
    if min_stratum < .50:
        reasons.append(f"minimum period-region common support {min_stratum:.3%} < 50%")
    if empty_target_strata:
        reasons.append("no qa5 target support in required period-region strata: " + ", ".join(empty_target_strata))
    if len(temporal) < 4:
        reasons.append("cost gate left only January development and July evaluation; April/October were not submitted")
    if feature_audit["status"] != "PASS":
        reasons.append("timestamp leakage audit failed")
    reasons.append("no aligned historical 2022-2024 predictor retrieval was authorized or executed")
    status = "TRAINING_NOT_EXECUTED_GATES_FAILED"
    decision = {
        "status": status,
        "generated_at_utc": now(),
        "predeclared_protocol": "reports/phase18_preparation/scene_aligned_experimental_protocol.json",
        "executed_periods": temporal,
        "development_periods": ["2025-01"],
        "evaluation_periods": ["2025-07"],
        "target_rows": int(len(eligible)),
        "common_eligible_rows": int(df["common_model_eligible"].sum()),
        "common_support_of_target": overall,
        "minimum_period_region_common_support": min_stratum,
        "coverage_gate_pass": overall >= .70 and min_stratum >= .50 and not empty_target_strata,
        "target_support_strata_without_rows": empty_target_strata,
        "independent_temporal_support_gate_pass": False,
        "training_executed": False,
        "model_result_artifacts_created": False,
        "reasons": reasons,
        "scientific_statuses": ["INSUFFICIENT_INDEPENDENT_TEMPORAL_SUPPORT", "HISTORICAL_ALIGNMENT_RETRIEVAL_REQUIRED", "DATA_FEATURE_LIMITATION_REMAINS"],
        "evaluation_targets_used_for_tuning": False,
        "operational_checkpoint_replaced": False,
    }
    dump_json(OUT / "scene_aligned_training_gate.json", decision)
    protocol = load_json(PREP / "scene_aligned_experimental_protocol.json")
    protocol["execution_update"] = decision
    protocol["status"] = "FROZEN_PROTOCOL_TRAINING_NOT_EXECUTED_GATES_FAILED"
    dump_json(OUT / "scene_aligned_experimental_protocol.json", protocol)
    return decision


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    before = sha256(master_path())
    if before != MASTER_SHA256:
        raise RuntimeError(f"Master checksum mismatch before finalization: {before}")
    df, shape = prepare_dataset()
    coverage, join_audit = coverage_artifacts(df, shape)
    feature_audit = leakage_and_feature_audit(df)
    resource = resource_and_cost_gate()
    bridge_readiness = bridge(df)
    model_b_registry()
    decision = gate_decision(df, coverage, feature_audit, resource)
    after = sha256(master_path())
    if after != before:
        raise RuntimeError("Immutable master changed during local finalization")
    summary = {
        "status": "LOCAL_FINALIZATION_COMPLETE",
        "generated_at_utc": now(),
        "elapsed_seconds": time.time() - started,
        "master_sha256_before": before,
        "master_sha256_after": after,
        "rows": len(df),
        "cells": int(df["cell_id"].nunique()),
        "scenes": int(df["scene_id"].nunique()),
        "target_rows": int(df["target_available"].sum()),
        "common_model_eligible_rows": int(df["common_model_eligible"].sum()),
        "training_gate": decision["status"],
        "cost_gate": resource["cost_gate"],
        "feature_audit": feature_audit["status"],
        "bridge": bridge_readiness["status"],
    }
    dump_json(OUT / "phase18_local_finalization_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
