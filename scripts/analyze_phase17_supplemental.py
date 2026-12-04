from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
RAW = ROOT / "data" / "pilot" / "phase17_data_recovery" / "supplemental_raw_tasks"
PILOT = ROOT / "data" / "pilot" / "phase17_data_recovery"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER_SHA = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify() -> None:
    if sha(MASTER) != EXPECTED_MASTER_SHA:
        raise RuntimeError("Master checksum changed")
    registry = read_json(REPORT / "supplemental_task_registry.json")
    if len(registry["tasks"]) != 12:
        raise RuntimeError("Supplemental logical task count is not 12")


def profiles(frame: pd.DataFrame, prefix: str) -> list[str]:
    return sorted(column[len(prefix):] for column in frame.columns if column.startswith(prefix))


def pixel_files() -> list[Path]:
    return sorted(RAW.glob("P17SUP_PIXEL_*.parquet"))


def pixel_mask(frame: pd.DataFrame, profile: str) -> pd.Series:
    q0 = pd.to_numeric(frame.q0_mask, errors="coerce").eq(1)
    stqa = pd.to_numeric(frame.ST_QA, errors="coerce") * 0.01
    cdist = pd.to_numeric(frame.ST_CDIST, errors="coerce") * 0.01
    emsd = pd.to_numeric(frame.ST_EMSD, errors="coerce") * 0.0001
    emis = pd.to_numeric(frame.ST_EMIS, errors="coerce") * 0.0001
    if profile in {"q0", "original", "cdist_0"}:
        return q0
    if profile.startswith("qa_"):
        return q0 & stqa.le(float(profile.split("_")[1]))
    if profile.startswith("cdist_"):
        value = float(profile.split("_", 1)[1].replace("p", "."))
        return q0 & cdist.ge(value)
    if profile.startswith("emsd_"):
        value = float(profile.split("_", 1)[1].replace("p", "."))
        return q0 & emsd.le(value)
    if profile == "emis_present":
        return q0 & emis.gt(0)
    if profile == "q1":
        return q0 & stqa.le(3) & cdist.ge(0.5) & emsd.le(0.03)
    if profile == "q2":
        return q0 & stqa.le(2) & cdist.ge(1.0) & emsd.le(0.02)
    if profile == "q3":
        return q0 & stqa.le(1) & cdist.ge(2.0) & emsd.le(0.01)
    raise KeyError(profile)


def load_pixels() -> pd.DataFrame:
    frames = [pd.read_parquet(path) for path in pixel_files()]
    result = pd.concat(frames, ignore_index=True)
    # FULL duplicates exist only for the nine geometry cases; forensic retention uses CLIPPED consistently.
    return result[result.geometry_variant.eq("CLIPPED")].copy()


def create_pixel_evidence() -> pd.DataFrame:
    registry = read_json(REPORT / "supplemental_task_registry.json")
    tasks = {item["task_key"]: item for item in registry["tasks"]}
    records = []
    band_names = ["ST_B10", "QA_PIXEL", "QA_RADSAT", "ST_QA", "ST_CDIST", "ST_EMIS", "ST_EMSD", "ST_ATRAN", "ST_TRAD", "ST_URAD", "ST_DRAD"]
    for path in pixel_files():
        frame = pd.read_parquet(path)
        key = path.stem
        records.append({
            "task_key": key,
            "scene_id": str(frame.scene_id.dropna().iloc[0]),
            "rows": int(len(frame)),
            "unique_cells": int(frame.cell_id.astype(str).nunique()),
            "geometry_variants": sorted(frame.geometry_variant.dropna().astype(str).unique()),
            "projection_crs": sorted(frame.projection_crs.dropna().astype(str).unique()),
            "distributed_raster_spacing_m": sorted(pd.to_numeric(frame.distributed_raster_spacing_m, errors="coerce").dropna().unique().tolist()),
            "native_thermal_resolution_note": sorted(frame.native_thermal_sensor_resolution_note.dropna().astype(str).unique()),
            "bands_present": [name for name in band_names if name in frame.columns],
            "source_mask_bands_present": [f"source_mask_{name}" for name in band_names if f"source_mask_{name}" in frame.columns],
            "masked_fill_value": -9999,
            "masked_zero_as_valid_count": int(((frame.source_mask_ST_B10 == 0) & (frame.ST_B10 == 0)).sum()),
            "parquet_path": str(path.relative_to(ROOT)),
            "sha256": sha(path),
            "registry_sha256": tasks[key].get("sha256"),
            "remote_task_id": tasks[key].get("task_id"),
            "remote_attempts": tasks[key].get("attempts"),
        })
    payload = {
        "status": "VERIFIED_REAL_GEE_PIXEL_EVIDENCE",
        "created_at_utc": now(),
        "scene_count": len(records),
        "evidence": records,
        "resolution_interpretation": "The exported raster grid spacing is 30 m. Landsat 8/9 TIRS native thermal sensor resolution is nominally 100 m and the distributed Collection 2 raster is resampled to 30 m; these are not equivalent claims.",
        "no_masked_zero_conversion": all(item["masked_zero_as_valid_count"] == 0 for item in records),
    }
    write_json(REPORT / "pixel_evidence_manifest.json", payload)
    return pd.DataFrame(records)


def geometry_factorial() -> pd.DataFrame:
    execution = read_json(REPORT / "supplemental_execution_manifest.json")
    nine_cases = execution["geometry_factorial"]["cases"]
    frame = pd.read_parquet(RAW / "P17SUP_AGG_2023_07.parquet")
    targets = frame[(frame.row_kind == "MONTHLY_TARGET") & frame.cell_id.astype(str).isin(nine_cases)].copy()
    areas = frame[(frame.row_kind == "MONTHLY_AREA") & frame.cell_id.astype(str).isin(nine_cases)].copy()
    observations = frame[(frame.row_kind == "MONTHLY_OBSERVATION") & frame.cell_id.astype(str).isin(nine_cases)].copy()
    master = pd.read_parquet(MASTER, columns=["cell_id", "year", "month", "lst_median_c"])
    master = master[(master.year == 2023) & (master.month == 7) & master.cell_id.astype(str).isin(nine_cases)].set_index("cell_id")
    rows = []
    tolerance = execution["geometry_factorial"]["reconstruction_tolerance"]
    for cell in nine_cases:
        clipped = targets[(targets.cell_id.astype(str) == cell) & (targets.geometry_variant == "CLIPPED")].iloc[0]
        full = targets[(targets.cell_id.astype(str) == cell) & (targets.geometry_variant == "FULL")].iloc[0]
        clipped_area = areas[(areas.cell_id.astype(str) == cell) & (areas.geometry_variant == "CLIPPED")].iloc[0]
        full_area = areas[(areas.cell_id.astype(str) == cell) & (areas.geometry_variant == "FULL")].iloc[0]
        clipped_obs = observations[(observations.cell_id.astype(str) == cell) & (observations.geometry_variant == "CLIPPED")].iloc[0]
        full_obs = observations[(observations.cell_id.astype(str) == cell) & (observations.geometry_variant == "FULL")].iloc[0]
        a, b, c, d = clipped.lst_original, full.lst_original, clipped.lst_q0, full.lst_q0
        rows.append({
            "cell_id": cell, "master_target_c": master.loc[cell, "lst_median_c"],
            "A_clipped_original_c": a, "B_full_original_c": b, "C_clipped_q0_c": c, "D_full_q0_c": d,
            "A_minus_master_c": a - master.loc[cell, "lst_median_c"], "B_minus_A_c": b - a,
            "C_minus_A_c": c - a, "D_minus_C_c": d - c, "D_minus_B_c": d - b,
            "geometry_mask_interaction_c": (d - c) - (b - a),
            "A_valid_area_m2": clipped_area.valid_area_original, "B_valid_area_m2": full_area.valid_area_original,
            "C_valid_area_m2": clipped_area.valid_area_q0, "D_valid_area_m2": full_area.valid_area_q0,
            "A_mean_valid_observations": clipped_obs.obs_original, "B_mean_valid_observations": full_obs.obs_original,
            "C_mean_valid_observations": clipped_obs.obs_q0, "D_mean_valid_observations": full_obs.obs_q0,
            "clipped_geometry_area_m2": clipped.analysis_geometry_area_m2, "full_geometry_area_m2": full.analysis_geometry_area_m2,
            "per_cell_reconstruction_pass": abs(a - master.loc[cell, "lst_median_c"]) <= float(tolerance["per_cell_absolute_error_c_max"]),
        })
    result = pd.DataFrame(rows)
    result.to_csv(REPORT / "geometry_factorial_results.csv", index=False, encoding="utf-8-sig")
    return result


def valid_area_comparison() -> pd.DataFrame:
    records = []
    for path in sorted(RAW.glob("P17SUP_AGG_*.parquet")):
        frame = pd.read_parquet(path)
        areas = frame[frame.row_kind == "MONTHLY_AREA"].copy()
        for row in areas.itertuples(index=False):
            for profile in [item for item in profiles(areas, "valid_area_") if item in {"original", "q0", "q1", "q2", "q3", "qa_5"}]:
                valid = getattr(row, f"valid_area_{profile}")
                covered = row.scene_covered_area_m2
                geometry = row.analysis_geometry_area_m2
                records.append({
                    "task_key": path.stem, "cell_id": str(row.cell_id), "year": int(row.year), "month": int(row.month),
                    "cohort": row.cohort, "geometry_variant": row.geometry_variant, "profile": profile,
                    "analysis_geometry_area_m2": geometry, "scene_covered_area_m2": covered, "valid_observation_area_m2": valid,
                    "valid_fraction_analysis_geometry": valid / geometry if geometry else np.nan,
                    "valid_fraction_scene_covered": valid / covered if covered else np.nan,
                    "partial_pixel_weighting": "EE_WEIGHTED_REDUCER_MASK_X_GEOMETRY_OVERLAP",
                    "empty_scene_coverage": bool(not covered or covered == 0), "zero_valid": bool(not valid or valid == 0),
                })
    result = pd.DataFrame(records)
    result.to_csv(REPORT / "valid_area_real_data_comparison.csv", index=False, encoding="utf-8-sig")
    return result


def forensic_report(pixel_manifest: pd.DataFrame, pixels: pd.DataFrame) -> None:
    lines = [
        "# Six-scene native-pixel forensic report", "",
        "All values below come from the six approved native-pixel GEE exports. Masked source values remain -9999 with separate source-mask fields; they are not treated as valid zeros.", "",
        "| Scene | Rows | Q0 rows | Extreme Q0 rows | ST_QA Q0 p50/p95 (K) | ST_CDIST Q0 p05/p50 (km) | ST_EMSD Q0 p50/p95 |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for scene, group in pixels.groupby("scene_id"):
        q0 = group[group.q0_mask == 1]
        extreme = q0[(q0.lst_c < -20) | (q0.lst_c > 70)]
        qa = pd.to_numeric(q0.ST_QA, errors="coerce") * 0.01
        cd = pd.to_numeric(q0.ST_CDIST, errors="coerce") * 0.01
        em = pd.to_numeric(q0.ST_EMSD, errors="coerce") * 0.0001
        short = str(scene).rsplit("/", 1)[-1]
        lines.append(f"| {short} | {len(group):,} | {len(q0):,} | {len(extreme):,} | {qa.quantile(.5):.3f}/{qa.quantile(.95):.3f} | {cd.quantile(.05):.3f}/{cd.quantile(.5):.3f} | {em.quantile(.5):.5f}/{em.quantile(.95):.5f} |")
    lines += [
        "", "## Interpretation", "",
        "The evidence confirms source-pixel anomalies and associated quality-band distributions. It does not establish a physical cause and does not make ERA5 or MODIS a 500 m ground truth.",
        "The six scenes are retained as forensic evidence. May 2025 is forensic-only and is excluded from threshold selection.",
    ]
    (REPORT / "six_scene_pixel_forensic_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_metadata(monthly: pd.DataFrame) -> pd.DataFrame:
    metadata = pd.read_parquet(MASTER, columns=["cell_id", "former_region"]).drop_duplicates("cell_id").rename(columns={"former_region": "representative_region"})
    result = monthly.merge(metadata, on="cell_id", how="left")
    result["season"] = pd.to_numeric(result.month, errors="coerce").map(SEASON)
    return result


def control_extreme_metrics(pixels: pd.DataFrame, profile: str) -> tuple[float, float, float]:
    q0 = pixels.q0_mask.eq(1)
    mask = pixel_mask(pixels, profile)
    control = q0 & pixels.cohort.eq("CORRECTED_CONTROL")
    extreme = q0 & pixels.cohort.eq("OUTLIER") & ((pixels.lst_c < -20) | (pixels.lst_c > 70))
    all_q0 = q0
    return (
        float((mask & control).sum() / control.sum()) if control.sum() else np.nan,
        float((mask & extreme).sum() / extreme.sum()) if extreme.sum() else np.nan,
        float(mask.sum() / all_q0.sum()) if all_q0.sum() else np.nan,
    )


def development_results(pixels: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    frame = pd.read_parquet(RAW / "P17SUP_QA_DEVELOPMENT_2022_2024.parquet")
    monthly = add_metadata(frame[frame.row_kind == "MONTHLY_TARGET"].copy())
    areas = frame[frame.row_kind == "MONTHLY_AREA"].copy()
    scene_targets = frame[frame.row_kind == "SCENE_TARGET"].copy()
    gates = read_json(REPORT / "qa_acceptance_gates.json")["development_candidate_gates"]
    base_count = int(monthly.lst_q0.notna().sum())
    base_area = float(areas.valid_area_q0.sum())
    base_scene = int(scene_targets.lst_q0.notna().sum())
    rows = []
    for profile in profiles(monthly, "lst_"):
        values = monthly[f"lst_{profile}"]
        both = values.notna() & monthly.lst_q0.notna()
        shift = (values[both] - monthly.loc[both, "lst_q0"]).abs()
        region_ratios = []
        for _, group in monthly.groupby("representative_region", dropna=False):
            denominator = group.lst_q0.notna().sum()
            if denominator:
                region_ratios.append(group[f"lst_{profile}"].notna().sum() / denominator)
        season_ratios = []
        for _, group in monthly.groupby("season", dropna=False):
            denominator = group.lst_q0.notna().sum()
            if denominator:
                season_ratios.append(group[f"lst_{profile}"].notna().sum() / denominator)
        control_retention, extreme_retention, forensic_pixel_retention = control_extreme_metrics(pixels, profile)
        area_column = f"valid_area_{profile}"
        scene_column = f"lst_{profile}"
        row = {
            "profile": profile,
            "monthly_valid_rows": int(values.notna().sum()),
            "monthly_coverage_relative_q0": float(values.notna().sum() / base_count),
            "valid_area_retention_relative_q0": float(areas[area_column].sum() / base_area) if area_column in areas else np.nan,
            "scene_level_retention_relative_q0": float(scene_targets[scene_column].notna().sum() / base_scene) if scene_column in scene_targets else np.nan,
            "corrected_control_retention_relative_q0": control_retention,
            "minimum_region_coverage_relative_q0": float(min(region_ratios)) if region_ratios else np.nan,
            "minimum_season_coverage_relative_q0": float(min(season_ratios)) if season_ratios else np.nan,
            "median_absolute_target_shift_c": float(shift.median()) if len(shift) else np.nan,
            "p95_absolute_target_shift_c": float(shift.quantile(.95)) if len(shift) else np.nan,
            "extreme_source_pixel_retention": extreme_retention,
            "forensic_q0_pixel_retention": forensic_pixel_retention,
            "extreme_definition": "Q0 pixel LST < -20C or > 70C (pre-existing Phase 17 definition)",
            "uses_2025_for_selection": False,
        }
        checks = {
            "monthly_coverage": row["monthly_coverage_relative_q0"] >= gates["monthly_coverage_relative_q0_min"],
            "valid_area": row["valid_area_retention_relative_q0"] >= gates["valid_area_retention_relative_q0_min"],
            "control_retention": row["corrected_control_retention_relative_q0"] >= gates["corrected_control_retention_relative_q0_min"],
            "region_coverage": row["minimum_region_coverage_relative_q0"] >= gates["minimum_region_coverage_relative_q0"],
            "season_coverage": row["minimum_season_coverage_relative_q0"] >= gates["minimum_season_coverage_relative_q0"],
            "median_shift": row["median_absolute_target_shift_c"] <= gates["median_absolute_target_shift_c_max"],
            "p95_shift": row["p95_absolute_target_shift_c"] <= gates["p95_absolute_target_shift_c_max"],
            "extreme_retention": row["extreme_source_pixel_retention"] <= gates["extreme_source_pixel_retention_max"],
        }
        row.update({f"gate_{key}": value for key, value in checks.items()})
        row["all_frozen_development_gates_pass"] = all(checks.values())
        rows.append(row)
    result = pd.DataFrame(rows).sort_values("profile")
    result.to_csv(REPORT / "qa_development_results.csv", index=False, encoding="utf-8-sig")

    waterfall = result[["profile", "monthly_valid_rows", "monthly_coverage_relative_q0", "valid_area_retention_relative_q0", "scene_level_retention_relative_q0", "forensic_q0_pixel_retention"]].copy()
    waterfall.to_csv(REPORT / "qa_filter_waterfall.csv", index=False, encoding="utf-8-sig")
    scene_area = frame[frame.row_kind == "SCENE_AREA"]
    overlap_columns = ["reject_qa_area_m2", "reject_cdist_area_m2", "reject_emsd_area_m2", "reject_qa_cdist_area_m2", "reject_qa_emsd_area_m2", "reject_cdist_emsd_area_m2", "reject_all_three_area_m2"]
    overlap = pd.DataFrame([{"metric": column, "area_m2": float(scene_area[column].sum()), "fraction_of_q0_area": float(scene_area[column].sum() / scene_area.valid_area_q0.sum())} for column in overlap_columns])
    overlap.to_csv(REPORT / "qa_rejection_overlap.csv", index=False, encoding="utf-8-sig")

    # Candidate selection is restricted to the predeclared one-factor ST_QA ladder.
    qa_order = ["qa_1", "qa_2", "qa_3", "qa_4", "qa_5", "qa_6", "qa_8", "qa_10"]
    passing = result[result.profile.isin(qa_order) & result.all_frozen_development_gates_pass]
    selected = next((name for name in qa_order if name in set(passing.profile)), None)
    contract_path = REPORT / "locked_candidate_qa_contract.json"
    if selected:
        observed = result[result.profile == selected].iloc[0].to_dict()
        contract = {
            "status": "FROZEN_CANDIDATE_SELECTED", "frozen_at_utc": now(), "selected_profile": selected,
            "selection_rule": "Strictest predeclared ST_QA-only threshold satisfying every frozen development gate; no 2025 or held-out outcomes used.",
            "hard_invalidity_rules": {"QA_PIXEL_bits_0_5": "all clear", "QA_RADSAT": 0, "ST_B10": "> 0"},
            "candidate_thresholds": {"ST_QA_uncertainty_k_max": float(selected.split("_")[1])},
            "soft_quality_indicators_not_hard_filtered": ["ST_CDIST", "ST_EMSD", "ST_EMIS"],
            "minimum_observations": 1,
            "minimum_valid_area": "No additional hard cell threshold selected; retain measured valid area/fractions for downstream filtering and uncertainty.",
            "target_aggregation": "Per-scene scaled ST_B10; monthly per-pixel temporal median over valid observations; weighted spatial mean on boundary-clipped analysis geometry.",
            "selection_metrics": observed,
            "acceptance_gates_path": str((REPORT / "qa_acceptance_gates.json").relative_to(ROOT)),
            "analysis_code_path": str(Path(__file__).relative_to(ROOT)), "analysis_code_sha256": sha(Path(__file__)),
            "development_output_sha256": sha(RAW / "P17SUP_QA_DEVELOPMENT_2022_2024.parquet"),
            "heldout_outcomes_inspected_before_freeze": False, "uses_2025_for_selection": False,
            "no_accuracy_claim": "Retention and target stability do not establish independent LST accuracy.",
            "observation_count_diagnostic_limitation": "obs_* is mean valid observations across the cell; exact per-pixel minimum-observation targets for 2/3 were not exported. Candidate remains minimum 1; 2/3 are not silently approximated as pixel filters.",
        }
    else:
        contract = {"status": "NO_DEFENSIBLE_CANDIDATE", "frozen_at_utc": now(), "heldout_submission_allowed": False}
    write_json(contract_path, contract)
    return result, selected


def resource_usage() -> dict:
    registry = read_json(REPORT / "supplemental_task_registry.json")
    attempts = [entry for task in registry["tasks"] for entry in task.get("attempt_history", [])]
    files = [Path(ROOT / task["download_path"]) for task in registry["tasks"] if task.get("download_path")]
    payload = {
        "status": "MEASURED_TO_DATE", "created_at_utc": now(),
        "logical_tasks": len(registry["tasks"]), "remote_attempts": len(attempts),
        "eecu_seconds": float(sum(float(entry.get("eecu_seconds") or 0) for entry in attempts)),
        "download_bytes_csv": int(sum(int(task.get("download_bytes") or 0) for task in registry["tasks"])),
        "local_parquet_bytes": int(sum(path.stat().st_size for path in files if path.exists())),
        "task_status_counts": pd.Series([task["status"] for task in registry["tasks"]]).value_counts().to_dict(),
        "attempts_by_task": [{"task_key": task["task_key"], "attempts": task["attempts"], "eecu_seconds": sum(float(entry.get("eecu_seconds") or 0) for entry in task.get("attempt_history", [])), "status": task["status"]} for task in registry["tasks"]],
        "peak_ram": "NOT_INSTRUMENTED_BY_REMOTE_EE_BATCH_API",
        "vram": "NOT_APPLICABLE",
    }
    write_json(REPORT / "supplemental_resource_usage.json", payload)
    return payload


def development() -> None:
    verify()
    pixel_manifest = create_pixel_evidence()
    pixels = load_pixels()
    geometry = geometry_factorial()
    valid_area_comparison()
    forensic_report(pixel_manifest, pixels)
    results, selected = development_results(pixels)
    resource_usage()
    print(json.dumps({
        "status": "DEVELOPMENT_ANALYZED", "selected_profile": selected,
        "passing_profiles": results.loc[results.all_frozen_development_gates_pass, "profile"].tolist(),
        "geometry_reconstruction_pass": bool(geometry.per_cell_reconstruction_pass.all()),
        "geometry_A_master_mae_c": float(geometry.A_minus_master_c.abs().mean()),
    }, indent=2))


def heldout_metrics(frame: pd.DataFrame, profile: str) -> dict:
    monthly = frame[frame.row_kind == "MONTHLY_TARGET"].copy()
    areas = frame[frame.row_kind == "MONTHLY_AREA"].copy()
    q0 = monthly.lst_q0
    values = monthly[f"lst_{profile}"]
    both = q0.notna() & values.notna()
    shift = (values[both] - q0[both]).abs()
    month_ratios = []
    for _, group in monthly.groupby(["year", "month"]):
        denominator = group.lst_q0.notna().sum()
        if denominator:
            month_ratios.append(group[f"lst_{profile}"].notna().sum() / denominator)
    return {
        "q0_monthly_valid_rows": int(q0.notna().sum()), "candidate_monthly_valid_rows": int(values.notna().sum()),
        "monthly_coverage_relative_q0": float(values.notna().sum() / q0.notna().sum()),
        "valid_area_retention_relative_q0": float(areas[f"valid_area_{profile}"].sum() / areas.valid_area_q0.sum()),
        "minimum_month_coverage_relative_q0": float(min(month_ratios)) if month_ratios else np.nan,
        "median_absolute_target_shift_c": float(shift.median()), "p95_absolute_target_shift_c": float(shift.quantile(.95)),
        "months": sorted({f"{int(row.year):04d}-{int(row.month):02d}" for row in monthly.itertuples()}),
        "unique_cells": int(monthly.cell_id.astype(str).nunique()),
    }


def create_pilot_target(dev: pd.DataFrame, held: pd.DataFrame, profile: str, accepted: bool) -> pd.DataFrame:
    parts = []
    for role, frame in [("DEVELOPMENT_ALREADY_INFLUENCED", dev), ("HELDOUT_UNTOUCHED_UNTIL_CANDIDATE_FREEZE", held)]:
        target = frame[frame.row_kind == "MONTHLY_TARGET"][["cell_id", "year", "month", "lst_q0", f"lst_{profile}"]].copy()
        area = frame[frame.row_kind == "MONTHLY_AREA"][["cell_id", "year", "month", "analysis_geometry_area_m2", "scene_covered_area_m2", "valid_area_q0", f"valid_area_{profile}"]].copy()
        obs = frame[frame.row_kind == "MONTHLY_OBSERVATION"][["cell_id", "year", "month", "obs_q0", f"obs_{profile}"]].copy()
        merged = target.merge(area, on=["cell_id", "year", "month"], how="left").merge(obs, on=["cell_id", "year", "month"], how="left")
        merged = merged.rename(columns={f"lst_{profile}": "accepted_observed_lst_c", f"valid_area_{profile}": "accepted_valid_area_m2", f"obs_{profile}": "accepted_mean_valid_observations"})
        merged["qa_profile"] = profile
        merged["data_role"] = role
        merged["target_status"] = np.where(merged.accepted_observed_lst_c.notna(), "ACCEPTED_OBSERVED_LST" if accepted else "LOW_CONFIDENCE_OBSERVED_LST", "REJECTED_OR_MISSING")
        merged["accepted_valid_fraction_analysis_geometry"] = merged.accepted_valid_area_m2 / merged.analysis_geometry_area_m2
        merged["accepted_valid_fraction_scene_covered"] = merged.accepted_valid_area_m2 / merged.scene_covered_area_m2.replace(0, np.nan)
        parts.append(merged)
    result = pd.concat(parts, ignore_index=True)
    result.to_parquet(REPORT / "pilot_target_quality.parquet", index=False)
    return result


def modeling_eligibility(target: pd.DataFrame) -> pd.DataFrame:
    pilot = pd.read_parquet(PILOT / "pilot_monthly_level.parquet")
    joined = target.merge(pilot, on=["cell_id", "year", "month"], how="left", suffixes=("", "_prior"))
    accepted = joined.target_status.eq("ACCEPTED_OBSERVED_LST")
    original_missing = joined.lst_q0_c.isna() if "lst_q0_c" in joined else pd.Series(False, index=joined.index)
    s1 = joined[[column for column in ["s1_vv_asc_db", "s1_vv_desc_db"] if column in joined]].notna().any(axis=1)
    optical = pd.to_numeric(joined.get("s2_clear_obs"), errors="coerce").fillna(0).gt(0)
    era5 = pd.to_numeric(joined.get("era5_air2m_c"), errors="coerce").notna()
    dw = pd.to_numeric(joined.get("dw_obs"), errors="coerce").fillna(0).gt(0)
    records = [
        ("all_derived_rows", pd.Series(True, index=joined.index)),
        ("accepted_observed_lst", accepted),
        ("direct_regression_s1_core", accepted & s1),
        ("background_residual_era5", accepted & era5),
        ("historical_optical", accepted & optical),
        ("joint_s1_era5", accepted & s1 & era5),
        ("joint_s1_era5_optical", accepted & s1 & era5 & optical),
        ("dynamic_world_optional_ablation", accepted & dw),
        ("observed_recovery_on_prior_missing_lst", accepted & original_missing),
        ("remaining_missing_after_observed_recovery", ~accepted),
    ]
    result = pd.DataFrame([{"eligibility_group": name, "rows": int(mask.sum()), "fraction_of_derived_rows": float(mask.mean())} for name, mask in records])
    result.to_csv(REPORT / "modeling_eligibility_after_qa.csv", index=False, encoding="utf-8-sig")
    return result


def update_readiness(final_status: str, heldout: dict, eligibility: pd.DataFrame) -> None:
    payload = {
        "status": final_status, "updated_at_utc": now(),
        "selected_qa_profile": read_json(REPORT / "locked_candidate_qa_contract.json").get("selected_profile"),
        "heldout": heldout,
        "modeling_eligibility_rows": eligibility.to_dict("records"),
        "limitations": [
            "QA retention/stability is not independent LST accuracy.",
            "Corrected controls are matched forensic comparisons, not representative normal-temperature ground truth.",
            "Development scenes were already influenced by prior QA exploration; held-out scenes provide the only untouched QA evaluation in this execution.",
            "Scene-aligned ERA5 retrieval remains separate; monthly ERA5 is not relabeled as scene-aligned.",
            "No model was trained and no blind 2026 target was accessed.",
        ],
    }
    write_json(REPORT / "qa_recovery_readiness.json", payload)
    for name in ["project_readiness_update.json", "modeling_readiness.json"]:
        path = REPORT / name
        existing = read_json(path) if path.exists() else {}
        existing["supplemental_qa_recovery"] = payload
        write_json(path, existing)


def final() -> None:
    verify()
    contract = read_json(REPORT / "locked_candidate_qa_contract.json")
    if contract.get("status") != "FROZEN_CANDIDATE_SELECTED":
        raise RuntimeError("No frozen candidate")
    profile = contract["selected_profile"]
    held_path = RAW / "P17SUP_QA_HELDOUT_PRE2025.parquet"
    if not held_path.exists():
        raise RuntimeError("Held-out output not available")
    held = pd.read_parquet(held_path)
    metrics = heldout_metrics(held, profile)
    gates = read_json(REPORT / "qa_acceptance_gates.json")["heldout_gates"]
    checks = {
        "monthly_coverage": metrics["monthly_coverage_relative_q0"] >= gates["monthly_coverage_relative_q0_min"],
        "valid_area": metrics["valid_area_retention_relative_q0"] >= gates["valid_area_retention_relative_q0_min"],
        "minimum_month_coverage": metrics["minimum_month_coverage_relative_q0"] >= gates["minimum_month_coverage_relative_q0"],
        "median_shift": metrics["median_absolute_target_shift_c"] <= gates["median_absolute_target_shift_c_max"],
        "p95_shift": metrics["p95_absolute_target_shift_c"] <= gates["p95_absolute_target_shift_c_max"],
    }
    accepted = all(checks.values())
    heldout = {
        "status": "PASS" if accepted else "FAIL", "evaluated_at_utc": now(), "selected_profile": profile,
        "candidate_frozen_at_utc": contract["frozen_at_utc"], "metrics": metrics, "gates": gates, "gate_results": checks,
        "thresholds_tuned_on_heldout": False, "accuracy_claim": False,
        "heldout_output_sha256": sha(held_path),
    }
    write_json(REPORT / "heldout_qa_evaluation.json", heldout)
    dev = pd.read_parquet(RAW / "P17SUP_QA_DEVELOPMENT_2022_2024.parquet")
    target = create_pilot_target(dev, held, profile, accepted)
    eligibility = modeling_eligibility(target)
    # Even on gate PASS, modeling remains limited: this is QA consistency evidence, not accuracy validation.
    final_status = "QA_ACCEPTED_WITH_MODELING_DATA_LIMITATION" if accepted else "QA_BLOCKER_REMAINS"
    update_readiness(final_status, heldout, eligibility)
    resource_usage()
    print(json.dumps({"status": final_status, "profile": profile, "heldout_gate_results": checks, "target_rows": len(target)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["development", "final"])
    args = parser.parse_args()
    development() if args.action == "development" else final()


if __name__ == "__main__":
    main()
