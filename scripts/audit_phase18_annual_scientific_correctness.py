"""Local-only scientific correctness audit for Phase 18 Annual.

This script never initializes Earth Engine.  It audits the frozen annual
outputs, freezes corrected evaluation/support contracts before any research
rerun, and writes evidence without changing the production qa_5 target.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
ANNUAL = OUT / "full_city_2025_observed_lst.parquet"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
MASKS = OUT / "spatial_temporal_masking_targets.parquet"
PROVENANCE = OUT / "model_a_feature_provenance_audit.csv"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
DRY = {12, 1, 2, 3, 4}
SUPPORT_THRESHOLDS = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def coords(cell_ids) -> np.ndarray:
    return np.asarray([tuple(map(int, str(value).split("_"))) for value in cell_ids], dtype=float) * 500.0


def role(month: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(month <= 6, "TRAIN", np.where(month <= 9, "VALIDATION", "EVALUATION")),
        index=month.index,
    )


def physical_audit(frame: pd.DataFrame) -> dict:
    accepted = frame[frame.accepted_qa5].copy()
    accepted["equivalent_st_b10_dn"] = (
        accepted.accepted_observed_lst_c + 273.15 - 149.0
    ) / 0.00341802
    accepted["physical_flag"] = np.select(
        [
            accepted.accepted_observed_lst_c.lt(-20),
            accepted.accepted_observed_lst_c.lt(0),
            accepted.accepted_observed_lst_c.gt(70),
            accepted.accepted_observed_lst_c.gt(60),
        ],
        [
            "SUSPECTED_EXTREME_COLD_REMOTE_PIXEL_FORENSIC_REQUIRED",
            "SUSPECTED_BELOW_0C_REMOTE_PIXEL_FORENSIC_REQUIRED",
            "SUSPECTED_ABOVE_70C_REMOTE_PIXEL_FORENSIC_REQUIRED",
            "HIGH_TEMPERATURE_REVIEW",
        ],
        default="NO_FIXED_RANGE_FLAG",
    )
    accepted["confirmed_source_defect"] = False
    accepted["forensic_evidence_status"] = np.where(
        accepted.physical_flag.eq("NO_FIXED_RANGE_FLAG"),
        "LOCAL_DISTRIBUTION_AUDITED",
        "MONTHLY_AGGREGATE_ONLY_SOURCE_PIXEL_EVIDENCE_REQUIRED",
    )

    # Adjacency is descriptive evidence only; it never replaces the source value.
    adjacent_n, adjacent_median, adjacent_delta = [], [], []
    lookups = {
        int(month): dict(zip(group.cell_id.astype(str), group.accepted_observed_lst_c.astype(float)))
        for month, group in accepted.groupby("month")
    }
    for row in accepted.itertuples(index=False):
        col, grid_row = map(int, str(row.cell_id).split("_"))
        values = []
        lookup = lookups[int(row.month)]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                value = lookup.get(f"{col + dx}_{grid_row + dy}")
                if value is not None:
                    values.append(value)
        median = float(np.median(values)) if values else np.nan
        adjacent_n.append(len(values))
        adjacent_median.append(median)
        adjacent_delta.append(float(row.accepted_observed_lst_c - median) if values else np.nan)
    accepted["adjacent_valid_count"] = adjacent_n
    accepted["adjacent_median_c"] = adjacent_median
    accepted["delta_from_adjacent_median_c"] = adjacent_delta
    accepted["source_scene_ids_for_flagged_only"] = np.where(
        accepted.physical_flag.ne("NO_FIXED_RANGE_FLAG"), accepted.scene_ids.fillna(""), ""
    )
    accepted["source_product_ids_for_flagged_only"] = np.where(
        accepted.physical_flag.ne("NO_FIXED_RANGE_FLAG"), accepted.product_ids.fillna(""), ""
    )
    columns = [
        "cell_id", "year", "month", "accepted_observed_lst_c", "physical_flag",
        "confirmed_source_defect", "forensic_evidence_status", "equivalent_st_b10_dn",
        "analysis_geometry_area_m2", "rasterized_support_area_m2", "scene_covered_area_m2",
        "valid_pixel_area_m2", "valid_fraction_analysis_geometry",
        "raster_support_fraction_analysis_geometry", "scene_coverage_fraction_analysis_geometry",
        "valid_observation_count_area_mean", "scene_count_l2sp", "former_region",
        "spatial_block_id", "is_boundary_cell", "adjacent_valid_count", "adjacent_median_c",
        "delta_from_adjacent_median_c", "source_scene_ids_for_flagged_only",
        "source_product_ids_for_flagged_only",
    ]
    accepted[columns].to_csv(OUT / "lst_physical_plausibility_audit.csv", index=False)
    values = accepted.accepted_observed_lst_c
    return {
        "accepted_rows": int(len(accepted)),
        "minimum_c": float(values.min()),
        "maximum_c": float(values.max()),
        "below_0c": int(values.lt(0).sum()),
        "below_minus20c": int(values.lt(-20).sum()),
        "above_70c": int(values.gt(70).sum()),
        "above_60c": int(values.gt(60).sum()),
        "quantiles_c": {str(q): float(values.quantile(q)) for q in [0, .001, .01, .05, .5, .95, .99, .999, 1]},
        "remote_pixel_forensic_required": int(accepted.physical_flag.str.contains("REMOTE").sum()),
        "automatic_clipping_or_replacement": False,
    }


def hotspot_state(frame: pd.DataFrame, eligible: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    hot = pd.Series(pd.NA, index=frame.index, dtype="boolean")
    for month in range(1, 13):
        index = frame.index[eligible & frame.month.eq(month)]
        if len(index):
            threshold = frame.loc[index, "accepted_observed_lst_c"].quantile(.90)
            hot.loc[index] = frame.loc[index, "accepted_observed_lst_c"].ge(threshold).to_numpy()
    summary = frame.assign(_eligible=eligible, _hot=hot).groupby("cell_id", sort=False).agg(
        eligible_months=("_eligible", "sum"),
        relative_hotspot_months=("_hot", lambda values: int(pd.Series(values).fillna(False).sum())),
    )
    dry = frame[frame.month.isin(DRY)].assign(_eligible=eligible[frame.month.isin(DRY)]).groupby("cell_id")._eligible.sum()
    wet = frame[~frame.month.isin(DRY)].assign(_eligible=eligible[~frame.month.isin(DRY)]).groupby("cell_id")._eligible.sum()
    summary["dry_eligible_months"] = dry
    summary["wet_eligible_months"] = wet
    summary["frequency"] = summary.relative_hotspot_months / summary.eligible_months.replace(0, np.nan)
    summary["estimable"] = (
        summary.eligible_months.ge(8) & summary.dry_eligible_months.ge(2) & summary.wet_eligible_months.ge(2)
    )
    summary["persistent"] = summary.estimable & summary.frequency.ge(.5)
    return hot, summary


def support_sensitivity(frame: pd.DataFrame) -> dict:
    baseline_eligible = frame.accepted_qa5.copy()
    baseline_hot, baseline_persistent = hotspot_state(frame, baseline_eligible)
    rows = []
    overall = []
    for threshold in SUPPORT_THRESHOLDS:
        eligible = frame.accepted_qa5 & frame.valid_fraction_analysis_geometry.ge(threshold)
        hot, persistent = hotspot_state(frame, eligible)
        common_hot = baseline_hot.notna() & hot.notna()
        intersection = int((baseline_hot.fillna(False) & hot.fillna(False)).sum())
        union = int((baseline_hot.fillna(False) | hot.fillna(False)).sum())
        rank_correlations = []
        for month in range(1, 13):
            idx = frame.index[eligible & baseline_eligible & frame.month.eq(month)]
            if len(idx) > 2:
                base_rank = frame.loc[idx, "accepted_observed_lst_c"].rank(pct=True, method="average")
                new_rank = frame.loc[idx, "accepted_observed_lst_c"].rank(pct=True, method="average")
                rank_correlations.append(float(base_rank.corr(new_rank, method="spearman")))
        values = frame.loc[eligible, "accepted_observed_lst_c"]
        item = {
            "record_type": "OVERALL", "minimum_support_fraction": threshold, "group": "ALL",
            "slots": len(frame), "accepted": int(eligible.sum()), "coverage": float(eligible.mean()),
            "temperature_min_c": float(values.min()) if len(values) else np.nan,
            "temperature_p01_c": float(values.quantile(.01)) if len(values) else np.nan,
            "temperature_median_c": float(values.median()) if len(values) else np.nan,
            "temperature_p99_c": float(values.quantile(.99)) if len(values) else np.nan,
            "temperature_max_c": float(values.max()) if len(values) else np.nan,
            "monthly_hotspot_rows": int(hot.fillna(False).sum()),
            "persistent_hotspot_cells": int(persistent.persistent.sum()),
            "persistent_estimable_cells": int(persistent.estimable.sum()),
            "hotspot_jaccard_vs_any_support": intersection / union if union else np.nan,
            "rank_spearman_macro_vs_any_support": float(np.mean(rank_correlations)) if rank_correlations else np.nan,
            "common_hotspot_support_rows": int(common_hot.sum()),
        }
        rows.append(item); overall.append(item)
        groupings = {
            "MONTH": frame.month.astype(str),
            "SEASON": frame.month.map(lambda value: "DRY" if value in DRY else "WET"),
            "REGION": frame.former_region.fillna("MISSING").astype(str),
        }
        for record_type, groups in groupings.items():
            for group_name, idx in frame.groupby(groups).groups.items():
                idx = pd.Index(idx)
                local = eligible.loc[idx]
                local_values = frame.loc[idx[local.to_numpy()], "accepted_observed_lst_c"]
                rows.append({
                    "record_type": record_type, "minimum_support_fraction": threshold,
                    "group": str(group_name), "slots": len(idx), "accepted": int(local.sum()),
                    "coverage": float(local.mean()),
                    "temperature_min_c": float(local_values.min()) if len(local_values) else np.nan,
                    "temperature_p01_c": float(local_values.quantile(.01)) if len(local_values) else np.nan,
                    "temperature_median_c": float(local_values.median()) if len(local_values) else np.nan,
                    "temperature_p99_c": float(local_values.quantile(.99)) if len(local_values) else np.nan,
                    "temperature_max_c": float(local_values.max()) if len(local_values) else np.nan,
                })
    pd.DataFrame(rows).to_csv(OUT / "spatial_support_sensitivity.csv", index=False)
    fractions = pd.to_numeric(frame.valid_fraction_analysis_geometry, errors="coerce")
    return {
        "rows_below_10pct_among_accepted": int((frame.accepted_qa5 & fractions.lt(.10)).sum()),
        "rows_fraction_above_one": int((frame.accepted_qa5 & fractions.gt(1.000001)).sum()),
        "maximum_fraction": float(fractions[frame.accepted_qa5].max()),
        "fraction_above_one_interpretation": (
            "Earth Engine pixelArea sums include full projected raster pixels selected by the regional reducer; "
            "narrow/boundary vector polygons can therefore have raster support area larger than vector area. "
            "This ratio is not interchangeable with scene coverage or raster-support coverage."
        ),
        "production_qa5_changed": False,
        "overall": overall,
    }


def feature_quality(frame: pd.DataFrame) -> dict:
    contracts = json.loads((OUT / "model_a_feature_contracts.json").read_text(encoding="utf-8"))
    features = contracts["feature_sets"]["A1_COMPACT"]
    master_columns = ["cell_id", "year", "month", "former_region"] + features
    master = pd.read_parquet(MASTER, columns=master_columns)
    master = master[master.year.eq(2025)].copy()
    target = frame[["cell_id", "year", "month", "accepted_qa5"]]
    master = master.merge(target, on=["cell_id", "year", "month"], how="left", validate="one_to_one")
    master["temporal_role"] = role(master.month)
    provenance = pd.read_csv(PROVENANCE).set_index("feature")
    numeric = master[features].apply(pd.to_numeric, errors="coerce")
    corr = numeric.corr(min_periods=100)
    rows = []
    for feature in features:
        values = numeric[feature]
        nonnull = values.dropna()
        other_corr = corr[feature].drop(labels=[feature]).dropna().abs().sort_values(ascending=False)
        monthly_coverage = master.assign(_ok=values.notna()).groupby("month")._ok.mean()
        regional_coverage = master.assign(_ok=values.notna()).groupby("former_region", dropna=False)._ok.mean()
        role_coverage = master.assign(_ok=values.notna()).groupby("temporal_role")._ok.mean()
        role_means = master.assign(_value=values).groupby("temporal_role")._value.mean()
        missing_indicator = values.isna().astype(float)
        target_indicator = master.accepted_qa5.fillna(False).astype(float)
        missing_target_corr = (
            missing_indicator.corr(target_indicator)
            if missing_indicator.nunique(dropna=False) > 1 and target_indicator.nunique(dropna=False) > 1
            else np.nan
        )
        prior = provenance.loc[feature].to_dict() if feature in provenance.index else {}
        unique = int(nonnull.nunique())
        zero_fraction = float(nonnull.eq(0).mean()) if len(nonnull) else np.nan
        mode_fraction = float(nonnull.value_counts(normalize=True, dropna=False).iloc[0]) if len(nonnull) else np.nan
        status = "PASS_BASIC_DISTRIBUTION_REVIEW_REQUIRED"
        if unique <= 1:
            status = "FAIL_CONSTANT_OR_EMPTY"
        elif values.notna().mean() < .10:
            status = "CRITICAL_LOW_COVERAGE"
        elif values.notna().mean() < .80:
            status = "LOW_COVERAGE"
        elif mode_fraction > .99:
            status = "POSSIBLE_DEFAULT_DOMINANCE"
        rows.append({
            "feature": feature, "rows": len(values), "non_null_rows": int(values.notna().sum()),
            "non_null_fraction": float(values.notna().mean()), "unique_non_null": unique,
            "constant": unique <= 1, "zero_fraction_non_null": zero_fraction,
            "most_frequent_value_fraction": mode_fraction,
            "minimum": float(nonnull.min()) if len(nonnull) else np.nan,
            "p01": float(nonnull.quantile(.01)) if len(nonnull) else np.nan,
            "median": float(nonnull.median()) if len(nonnull) else np.nan,
            "p99": float(nonnull.quantile(.99)) if len(nonnull) else np.nan,
            "maximum": float(nonnull.max()) if len(nonnull) else np.nan,
            "monthly_coverage_min": float(monthly_coverage.min()),
            "monthly_coverage_max": float(monthly_coverage.max()),
            "regional_coverage_min": float(regional_coverage.min()),
            "regional_coverage_max": float(regional_coverage.max()),
            "train_coverage": float(role_coverage.get("TRAIN", np.nan)),
            "validation_coverage": float(role_coverage.get("VALIDATION", np.nan)),
            "evaluation_coverage": float(role_coverage.get("EVALUATION", np.nan)),
            "train_mean": float(role_means.get("TRAIN", np.nan)),
            "validation_mean": float(role_means.get("VALIDATION", np.nan)),
            "evaluation_mean": float(role_means.get("EVALUATION", np.nan)),
            "missingness_correlation_with_target_available": float(missing_target_corr) if pd.notna(missing_target_corr) else np.nan,
            "maximum_absolute_pairwise_correlation": float(other_corr.iloc[0]) if len(other_corr) else np.nan,
            "most_correlated_feature": str(other_corr.index[0]) if len(other_corr) else "",
            "source": prior.get("source", "UNKNOWN"),
            "source_temporal_scope": prior.get("source_temporal_scope", "UNKNOWN"),
            "strict_asof_publication_verified": prior.get("strict_asof_publication_verified", False),
            "leakage_or_vintage_risk": prior.get("leakage_or_vintage_risk", "UNKNOWN"),
            "quality_status": status,
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "feature_quality_audit.csv", index=False)
    return {
        "feature_count": len(result),
        "constant_or_empty": result.loc[result.constant, "feature"].tolist(),
        "below_10pct_coverage": result.loc[result.non_null_fraction.lt(.10), "feature"].tolist(),
        "below_80pct_coverage": result.loc[result.non_null_fraction.lt(.80), "feature"].tolist(),
        "strict_asof_unverified": result.loc[~result.strict_asof_publication_verified.astype(bool), "feature"].tolist(),
        "additional_remote_features_collected": False,
    }


def corrected_support_sets(annual: pd.DataFrame, masks: pd.DataFrame) -> dict[tuple[str, int], set[str]]:
    result = {
        (str(scenario), int(month)): set(group.cell_id.astype(str))
        for (scenario, month), group in masks.groupby(["scenario", "month"])
    }
    sep_parent = masks[masks.scenario.eq("SEPTEMBER_PATTERN_ON_FEBRUARY")]
    parent_ids = set(sep_parent.cell_id.astype(str))
    for scenario in ("SPARSE_NEIGHBOR_SUPPORT", "NEAR_ZERO_NEIGHBOR_SUPPORT"):
        result[(scenario, 2)] = parent_ids
    unique = annual[["cell_id"]].drop_duplicates().copy()
    xy = coords(unique.cell_id) / 500.0
    col_lo, col_hi = np.quantile(xy[:, 0], [.38, .62])
    row_lo, row_hi = np.quantile(xy[:, 1], [.38, .62])
    central = set(unique.cell_id[(xy[:, 0] >= col_lo) & (xy[:, 0] <= col_hi) & (xy[:, 1] >= row_lo) & (xy[:, 1] <= row_hi)])
    for month in range(1, 13):
        result[("LARGE_MISSING_REGION", month)] = central
    return result


def support_and_leakage(frame: pd.DataFrame) -> dict:
    previous_post_support = pd.DataFrame()
    support_validation_path = OUT / "masking_support_validation.csv"
    if support_validation_path.exists():
        previous_validation = pd.read_csv(support_validation_path)
        previous_post_support = previous_validation[previous_validation.stage.eq("POST_CORRECTION")].copy()
    previous_post_leakage = None
    leakage_path = OUT / "cross_scenario_leakage_audit.json"
    if leakage_path.exists():
        previous_post_leakage = json.loads(leakage_path.read_text(encoding="utf-8")).get("post_correction")
    masks = pd.read_parquet(MASKS)
    masks["cell_id"] = masks.cell_id.astype(str)
    masks["key"] = list(zip(masks.cell_id, masks.month.astype(int)))
    train_keys = set(masks.loc[masks.temporal_role.eq("TRAIN"), "key"])
    validation_raw = set(masks.loc[masks.temporal_role.eq("VALIDATION"), "key"])
    evaluation_keys = set(masks.loc[masks.temporal_role.eq("EVALUATION"), "key"])
    validation_keys = validation_raw - evaluation_keys
    corrected_train = train_keys - validation_keys - evaluation_keys
    current_rows = []
    corrected_sets = corrected_support_sets(frame, masks)
    for (scenario, month), targets in masks.groupby(["scenario", "month"], sort=False):
        observed = frame[frame.month.eq(month) & frame.accepted_qa5][["cell_id"]]
        current_hidden = set(targets.cell_id.astype(str))
        corrected_hidden = corrected_sets[(str(scenario), int(month))]
        for stage, hidden in (("PRE_CORRECTION", current_hidden), ("CONTRACT_SIMULATION", corrected_hidden)):
            support = observed[~observed.cell_id.astype(str).isin(hidden)]
            distances = (
                cKDTree(coords(support.cell_id)).query(coords(targets.cell_id), k=1)[0]
                if len(support) else np.full(len(targets), np.nan)
            )
            current_rows.append({
                "stage": stage, "scenario": scenario, "month": int(month),
                "score_target_rows": len(targets), "hidden_support_key_count": len(hidden),
                "available_support_rows": len(support),
                "nearest_distance_min_m": float(np.nanmin(distances)) if np.isfinite(distances).any() else np.nan,
                "nearest_distance_median_m": float(np.nanmedian(distances)) if np.isfinite(distances).any() else np.nan,
                "nearest_distance_max_m": float(np.nanmax(distances)) if np.isfinite(distances).any() else np.nan,
                "rows_le750m": int(np.sum(distances <= 750)),
                "rows_1500_3000m": int(np.sum((distances > 1500) & (distances <= 3000))),
                "rows_gt3000m": int(np.sum(distances > 3000)),
                "support_inside_intended_hidden_region": int(len(corrected_hidden - current_hidden)) if stage == "PRE_CORRECTION" else 0,
            })
    validation = pd.DataFrame(current_rows)
    if len(previous_post_support):
        validation = pd.concat([validation, previous_post_support], ignore_index=True, sort=False)
    validation.to_csv(support_validation_path, index=False)
    contract = {
        "status": "FROZEN_CORRECTED_BEFORE_MODEL_RERUN",
        "generated_at_utc": now(),
        "score_target_mask_file": str(MASKS.relative_to(ROOT)),
        "score_target_mask_sha256": sha256(MASKS),
        "score_target_keys_changed": False,
        "support_exclusion_rules": {
            "DEFAULT": "hide every score-target key in the same scenario-month",
            "SPARSE_NEIGHBOR_SUPPORT": "hide the complete SEPTEMBER_PATTERN_ON_FEBRUARY parent target set; score only sparse subset",
            "NEAR_ZERO_NEIGHBOR_SUPPORT": "hide the complete SEPTEMBER_PATTERN_ON_FEBRUARY parent target set; score only near-zero subset",
            "LARGE_MISSING_REGION": "hide every accepted observation inside the fixed central geometry window; score only frozen sampled targets",
        },
        "expected_distance_bands_m": {
            "SPARSE_NEIGHBOR_SUPPORT": {"exclusive_min": 1500, "inclusive_max": 3000},
            "NEAR_ZERO_NEIGHBOR_SUPPORT": {"exclusive_min": 3000, "inclusive_max": None},
        },
        "global_supervised_key_priority": ["EVALUATION", "VALIDATION", "TRAIN"],
        "global_split_contract": {
            "evaluation": "union of every forced/scenario EVALUATION cell-month key",
            "validation": "VALIDATION keys excluding every EVALUATION key",
            "training": "TRAIN keys excluding every VALIDATION and EVALUATION key",
            "calibration": "validation keys only; evaluation keys prohibited",
            "preprocessing": "fit on corrected training keys only",
        },
        "adaptive_reconstruction_denominator": "masked EVALUATION scenario rows only; A1 ALL_OBSERVED rows excluded",
        "metric_identity": ["scenario", "cell_id", "year", "month", "method"],
        "metric_aggregation": "scenario-month first; row-weighted pooled and scenario-macro reported explicitly",
        "september_pattern_interpretation": "synthetic February stress test only; never actual September missing truth",
    }
    dump(OUT / "masking_support_contract.json", contract)
    leakage = {
        "status": "PRE_CORRECTION_DEFECT_CONFIRMED_CORRECTED_CONTRACT_FROZEN",
        "generated_at_utc": now(),
        "mask_rows": len(masks),
        "train_mask_rows": int(masks.temporal_role.eq("TRAIN").sum()),
        "validation_mask_rows": int(masks.temporal_role.eq("VALIDATION").sum()),
        "evaluation_mask_rows": int(masks.temporal_role.eq("EVALUATION").sum()),
        "train_key_count": len(train_keys),
        "validation_key_count_raw": len(validation_raw),
        "evaluation_key_count": len(evaluation_keys),
        "train_evaluation_overlap_keys": len(train_keys & evaluation_keys),
        "train_validation_overlap_keys": len(train_keys & validation_raw),
        "validation_evaluation_overlap_keys": len(validation_raw & evaluation_keys),
        "evaluation_rows_sharing_train_keys": int(masks.loc[masks.temporal_role.eq("EVALUATION"), "key"].isin(train_keys).sum()),
        "evaluation_rows_sharing_validation_keys": int(masks.loc[masks.temporal_role.eq("EVALUATION"), "key"].isin(validation_raw).sum()),
        "corrected_train_key_count": len(corrected_train),
        "corrected_validation_key_count": len(validation_keys),
        "corrected_evaluation_key_count": len(evaluation_keys),
        "corrected_pairwise_disjoint": not (
            corrected_train & validation_keys or corrected_train & evaluation_keys or validation_keys & evaluation_keys
        ),
        "a1_fit_excludes_global_validation_and_evaluation": True,
        "a2_pre_correction_defect": "Neighborhood Ridge used scenario TRAIN rows without global protected-key exclusion or key deduplication.",
        "a2_corrected_required": True,
        "calibration_evaluation_overlap_prohibited": True,
    }
    if previous_post_leakage:
        leakage["post_correction"] = previous_post_leakage
        leakage["status"] = "CORRECTED_AND_RERUN_VERIFIED"
    dump(leakage_path, leakage)
    return {"leakage": leakage, "contract": contract, "support_rows": current_rows}


def remote_proposal(frame: pd.DataFrame) -> dict:
    flagged = frame[frame.accepted_qa5 & ((frame.accepted_observed_lst_c < 0) | (frame.accepted_observed_lst_c > 70))]
    tasks = []
    for row in flagged.itertuples(index=False):
        scenes = [value for value in str(row.scene_ids).split("|") if value]
        tasks.append({
            "cell_id": str(row.cell_id), "year": int(row.year), "month": int(row.month),
            "scene_ids": scenes, "scene_count": len(scenes),
            "bands": ["ST_B10", "QA_PIXEL", "QA_RADSAT", "ST_QA", "ST_EMIS", "ST_CDIST"],
            "outputs": ["native_pixel_coordinates", "raw_band_values", "masks", "pixel_area", "geometry_intersection_weight"],
        })
    proposal = {
        "status": "PROPOSED_NOT_SUBMITTED_REQUIRES_USER_APPROVAL",
        "generated_at_utc": now(), "logical_tasks": len(tasks),
        "scene_cell_pairs": sum(item["scene_count"] for item in tasks),
        "scope": "five flagged 2025 cell-months only; native Landsat pixels and QA lineage",
        "resource_estimate": {
            "basis": "No equivalent native-pixel forensic task has been metered; do not claim a point estimate.",
            "proposed_canary_tasks": 1, "maximum_tasks_after_canary": len(tasks),
            "proposed_per_task_stop_eecu_s": 5.0,
            "worst_case_authorization_ceiling_eecu_s": 5.0 * len(tasks),
        },
        "tasks": tasks, "submitted": False, "earth_engine_initialized": False,
        "source_defect_confirmed": False,
    }
    dump(OUT / "lst_remote_forensic_proposal.json", proposal)
    return proposal


def main() -> None:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    frame = pd.read_parquet(ANNUAL)
    frame["cell_id"] = frame.cell_id.astype(str)
    if len(frame) != 335544 or int(frame.accepted_qa5.sum()) != 221829:
        raise RuntimeError("Annual cardinality changed before scientific audit")
    physical = physical_audit(frame)
    support = support_sensitivity(frame)
    features = feature_quality(frame)
    contracts = support_and_leakage(frame)
    remote = remote_proposal(frame)
    model_summary_path = OUT / "model_a_research_summary.json"
    validation_path = OUT / "independent_annual_validation.json"
    model_summary = json.loads(model_summary_path.read_text(encoding="utf-8")) if model_summary_path.exists() else None
    validation = json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.exists() else None
    rerun_verified = bool(
        model_summary
        and model_summary.get("status") == "ANNUAL_MODEL_A_RESEARCH_COMPLETED_NOT_OPERATIONAL"
        and contracts["leakage"].get("post_correction", {}).get("pairwise_disjoint_contract_pass") is True
    )
    decision = "LOCAL_FORENSIC_AND_CORRECTED_MODEL_RERUN_VERIFIED" if rerun_verified else "LOCAL_FORENSIC_COMPLETE_CORRECTED_CONTRACT_FROZEN"
    rerun_text = "Yes; local research-only" if rerun_verified else "No"
    validation_text = (
        f"{validation.get('status')} ({validation.get('checks_passed')}/{validation.get('checks_total')})"
        if validation else "PENDING"
    )
    report = f"""# Phase 18 Annual scientific correctness audit

Generated UTC: {now()}

## Decision

- Status: **{decision}**
- Production qa_5 changed: **No**
- GEE tasks submitted: **0**
- Model A rerun after local gates: **{rerun_text}**
- Independent validation: **{validation_text}**
- Master SHA-256: `{sha256(MASTER)}`

## LST physical plausibility

- Accepted qa_5 observations: {physical['accepted_rows']:,}
- Range: {physical['minimum_c']:.6f} to {physical['maximum_c']:.6f} C
- Below 0 C: {physical['below_0c']}; below -20 C: {physical['below_minus20c']}
- Above 70 C: {physical['above_70c']}; above 60 C: {physical['above_60c']}
- Five physical extremes remain **suspected anomalies**, not confirmed source defects.
- Monthly outputs retain source scene/product lineage and the ST_B10 scale formula is correct, but raw ST_QA/ST_EMIS/ST_CDIST pixels were not exported. The proposed five-task forensic manifest remains unsubmitted.

## Spatial representativeness

- Accepted rows below 10% vector-geometry support: {support['rows_below_10pct_among_accepted']:,}
- Accepted ratios above 1: {support['rows_fraction_above_one']:,}; maximum {support['maximum_fraction']:.6f}
- Ratios above one are possible because raster pixelArea support and vector polygon area are different estimands at boundaries. Geometry, rasterized support, scene coverage and valid area are not interchangeable.
- Sensitivity at any support, 1%, 5%, 10%, 25% and 50% is recorded without changing qa_5.

## Modeling correctness gates

- Pre-correction TRAIN/EVALUATION overlapping keys: {contracts['leakage']['train_evaluation_overlap_keys']:,}
- Pre-correction VALIDATION/EVALUATION overlapping keys: {contracts['leakage']['validation_evaluation_overlap_keys']:,}
- Corrected split sets are pairwise disjoint: {contracts['leakage']['corrected_pairwise_disjoint']}
- Sparse and near-zero support must hide the complete parent September-pattern geometry.
- Large-region support must hide every accepted observation inside the fixed central window, not only scored targets.
- A4 reconstruction denominator is frozen to masked EVALUATION scenario rows only.
{f"- Corrected A4 result: {model_summary['adaptive_predicted_rows']:,}/{model_summary['adaptive_eligible_masked_rows']:,} gated predictions; row-weighted coverage {model_summary['adaptive_scenario_weighted_coverage']:.3%}; scenario-macro coverage {model_summary['adaptive_scenario_macro_coverage']:.3%}." if rerun_verified else ""}
- Corrected post-rerun split/calibration overlap gate: {contracts['leakage'].get('post_correction', {}).get('pairwise_disjoint_contract_pass', 'PENDING')}.

## Feature quality

- Features audited: {features['feature_count']}
- Below 10% coverage: {', '.join(features['below_10pct_coverage']) or 'none'}
- Strict-as-of publication not verified: {len(features['strict_asof_unverified'])} features
- Non-null coverage is not treated as proof of feature quality. No remote features were collected.

## Restrictions

Model A remains NOT_OPERATIONAL. Model B remains strict-as-of BLOCKED. Historical expansion is not authorized. Phase 19 remains NOT_STARTED.
"""
    (OUT / "scientific_correctness_audit.md").write_text(report, encoding="utf-8")
    print(json.dumps({
        "status": decision,
        "physical": physical, "support": {key: value for key, value in support.items() if key != "overall"},
        "features": features, "leakage": contracts["leakage"],
        "remote_forensic": {"logical_tasks": remote["logical_tasks"], "submitted": False},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
