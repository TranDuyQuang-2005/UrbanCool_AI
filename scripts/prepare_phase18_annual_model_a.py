"""Freeze annual Model A research contracts and realistic masking targets.

Target availability is used to construct eligible masks, but target temperature
values are never inspected by this preparation step.  The resulting masks and
seed are immutable inputs to the research runner.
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
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
PHASE15_PROVENANCE = ROOT / "reports" / "phase15_model_a" / "source_vintage_provenance_audit.csv"
SEED = 20261126


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def stable_rank(value: str) -> str:
    return hashlib.sha256(f"{SEED}|{value}".encode("utf-8")).hexdigest()


def dump(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def coords(cell_ids) -> np.ndarray:
    return np.asarray([tuple(map(int, value.split("_"))) for value in cell_ids], dtype=float)


def records(frame: pd.DataFrame, scenario: str, support_rule: str, forced_role: str | None = None) -> list[dict]:
    return [
        {
            "scenario": scenario,
            "cell_id": str(row.cell_id),
            "year": 2025,
            "month": int(row.month),
            "spatial_block_id": str(row.spatial_block_id),
            "temporal_role": forced_role or ("TRAIN" if row.month <= 6 else ("VALIDATION" if row.month <= 9 else "EVALUATION")),
            "support_rule": support_rule,
        }
        for row in frame.itertuples(index=False)
    ]


def main() -> None:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    frame = pd.read_parquet(
        ANNUAL,
        columns=["cell_id", "year", "month", "accepted_qa5", "spatial_block_id"],
    )
    frame["cell_id"] = frame.cell_id.astype(str)
    eligible = frame[frame.accepted_qa5].copy()
    if len(frame) != 335544 or frame.cell_id.nunique() != 27962 or set(frame.month) != set(range(1, 13)):
        raise RuntimeError("Complete annual observed dataset is required before mask freezing")

    masks: list[dict] = []
    # Random isolated masks: greedily enforce an empty 8-neighbour ring within
    # each month, so hidden targets do not become an accidental contiguous gap.
    for month in range(1, 13):
        pool = eligible[eligible.month == month].copy()
        pool["_rank"] = pool.cell_id.map(lambda value: stable_rank(f"ISO|{month}|{value}"))
        selected, occupied = [], set()
        for row in pool.sort_values("_rank").itertuples(index=False):
            point = tuple(map(int, row.cell_id.split("_")))
            if any((point[0] + dx, point[1] + dy) in occupied for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                continue
            selected.append(row)
            occupied.add(point)
            if len(selected) >= 250:
                break
        masks.extend(records(pd.DataFrame(selected), "RANDOM_ISOLATED", "hide all scenario targets from same-month support"))

    # Two deterministic spatial blocks per month create realistic contiguous gaps.
    for month in range(1, 13):
        pool = eligible[eligible.month == month]
        blocks = sorted(pool.spatial_block_id.astype(str).unique(), key=lambda value: stable_rank(f"BLOCK|{month}|{value}"))[:2]
        target = pool[pool.spatial_block_id.astype(str).isin(blocks)]
        masks.extend(records(target, "CONTIGUOUS_SPATIAL_BLOCKS", "hide both selected blocks from same-month support"))

    # A fixed central grid window is a large-region stress test; membership is
    # based on geometry IDs only, never target temperature.
    unique_cells = frame[["cell_id"]].drop_duplicates().copy()
    xy = coords(unique_cells.cell_id)
    col_lo, col_hi = np.quantile(xy[:, 0], [.38, .62])
    row_lo, row_hi = np.quantile(xy[:, 1], [.38, .62])
    central_ids = set(unique_cells.cell_id[(xy[:, 0] >= col_lo) & (xy[:, 0] <= col_hi) & (xy[:, 1] >= row_lo) & (xy[:, 1] <= row_hi)])
    for month in range(1, 13):
        target = eligible[(eligible.month == month) & eligible.cell_id.isin(central_ids)].copy()
        target["_rank"] = target.cell_id.map(lambda value: stable_rank(f"LARGE|{month}|{value}"))
        target = target.sort_values("_rank").head(1500)
        masks.extend(records(target, "LARGE_MISSING_REGION", "hide fixed central grid window from same-month support"))

    feb = frame[frame.month == 2][["cell_id", "accepted_qa5", "spatial_block_id"]].copy()
    sep = frame[frame.month == 9][["cell_id", "accepted_qa5"]].copy().rename(columns={"accepted_qa5": "sep_accepted"})
    feb = feb.merge(sep, on="cell_id", validate="one_to_one")
    feb_valid = feb[feb.accepted_qa5].copy()
    feb_valid["month"] = 2
    feb_valid["_rank"] = feb_valid.cell_id.map(lambda value: stable_rank(f"FEBHIGH|{value}"))
    masks.extend(records(feb_valid.sort_values("_rank").head(3000), "FEBRUARY_HIGH_COVERAGE", "hide deterministic February sample", "EVALUATION"))

    sep_pattern = feb_valid[~feb_valid.sep_accepted].copy()
    masks.extend(records(sep_pattern, "SEPTEMBER_PATTERN_ON_FEBRUARY", "hide February targets matching actual September missing-cell geometry", "EVALUATION"))

    # Derive sparse and near-zero target strata from the September-pattern mask
    # using only support geometry.  February temperatures are still untouched.
    remaining_support = feb_valid[feb_valid.sep_accepted]
    if len(remaining_support):
        distances = cKDTree(coords(remaining_support.cell_id)).query(coords(sep_pattern.cell_id), k=1)[0] * 500.0
        sep_pattern = sep_pattern.assign(_distance_m=distances)
        sparse = sep_pattern[(sep_pattern._distance_m > 1500) & (sep_pattern._distance_m <= 3000)].copy()
        near_zero = sep_pattern[sep_pattern._distance_m > 3000].copy()
        sparse["_rank"] = sparse.cell_id.map(lambda value: stable_rank(f"SPARSE|{value}"))
        near_zero["_rank"] = near_zero.cell_id.map(lambda value: stable_rank(f"ZERO|{value}"))
        masks.extend(records(sparse.sort_values("_rank").head(2500), "SPARSE_NEIGHBOR_SUPPORT", "September-pattern support; nearest observed 1.5–3.0 km", "EVALUATION"))
        masks.extend(records(near_zero.sort_values("_rank").head(2500), "NEAR_ZERO_NEIGHBOR_SUPPORT", "September-pattern support; nearest observed >3.0 km", "EVALUATION"))

    actual_sep = eligible[eligible.month == 9].copy()
    actual_sep["_rank"] = actual_sep.cell_id.map(lambda value: stable_rank(f"ACTSEP|{value}"))
    masks.extend(records(actual_sep.sort_values("_rank").head(3000), "ACTUAL_SEPTEMBER_OBSERVED_HOLDOUT", "hide deterministic observed September targets; use remaining September observations only", "EVALUATION"))

    mask = pd.DataFrame(masks).drop_duplicates(["scenario", "cell_id", "year", "month"])
    if mask.empty:
        raise RuntimeError("No annual research masks were created")
    scenario_counts = mask.scenario.value_counts().to_dict()
    key_hash = hashlib.sha256(
        "\n".join(
            f"{row.scenario}|{row.cell_id}|{row.year}|{row.month}|{row.support_rule}"
            for row in mask.sort_values(["scenario", "month", "cell_id"]).itertuples(index=False)
        ).encode("utf-8")
    ).hexdigest().upper()
    mask_path = OUT / "spatial_temporal_masking_targets.parquet"
    mask.to_parquet(mask_path, index=False)

    dump(OUT / "spatial_temporal_masking_manifest.json", {
        "status": "FROZEN_BEFORE_MODEL_PREDICTIONS",
        "generated_at_utc": now(),
        "random_seed": SEED,
        "target_values_inspected_during_mask_creation": False,
        "mask_target_sha256": key_hash,
        "mask_file": str(mask_path.relative_to(ROOT)),
        "mask_file_sha256": sha256(mask_path),
        "scenario_counts": scenario_counts,
        "hidden_target_exclusion": [
            "neighbor features", "interpolation", "climatology", "scaling",
            "model fit", "residual correction", "uncertainty calibration",
        ],
        "september_pattern_interpretation": "February stress test only; does not reveal missing September truth",
        "forced_evaluation_scenarios": [
            "FEBRUARY_HIGH_COVERAGE", "SEPTEMBER_PATTERN_ON_FEBRUARY",
            "SPARSE_NEIGHBOR_SUPPORT", "NEAR_ZERO_NEIGHBOR_SUPPORT",
            "ACTUAL_SEPTEMBER_OBSERVED_HOLDOUT",
        ],
        "blind_2026": "untouched",
    })

    feature_sets = {
        "A1_COMPACT": [
            "month_sin", "month_cos", "climate_temp_c", "climate_precip_mm",
            "ndvi", "ndbi", "mndwi", "dw_water_prob", "dw_trees_prob",
            "dw_crops_prob", "dw_built_prob", "dw_bare_prob",
            "population_density_per_km2", "road_density_km_per_km2",
            "distance_to_major_road_m", "elevation_m_mean", "slope_deg_mean",
        ],
        "A2_NEIGHBORHOOD": [
            "nearest_observed_distance_m", "observed_neighbor_count_1500m",
            "idw_observed_lst_c", "nearest_observed_lst_c", "local_observed_lst_std_c",
        ],
        "A3_TEMPORAL_RETROSPECTIVE": [
            "previous_observed_lst_c", "next_observed_lst_c", "cell_observed_mean_other_months_c",
            "previous_observation_gap_months", "next_observation_gap_months",
        ],
        "A3_TEMPORAL_CUTOFF": [
            "previous_observed_lst_c", "past_cell_observed_mean_c", "previous_observation_gap_months",
        ],
    }

    # Reconcile the exact A1 columns against the locked master and the prior
    # source-vintage audit.  Availability here means availability in the
    # existing 2025 research master; it is not a strict-as-of publication claim.
    a1_features = feature_sets["A1_COMPACT"]
    master_2025 = pd.read_parquet(MASTER, columns=["year", "month"] + a1_features)
    master_2025 = master_2025[master_2025.year.eq(2025)]
    provenance = pd.read_csv(PHASE15_PROVENANCE).set_index("feature")
    provenance_rows = []
    for feature in a1_features:
        prior = provenance.loc[feature].to_dict() if feature in provenance.index else {}
        values = master_2025[feature]
        provenance_rows.append({
            "feature": feature,
            "master_dtype": str(values.dtype),
            "available_rows_2025": int(values.notna().sum()),
            "availability_fraction_2025": float(values.notna().mean()),
            "train_availability_fraction_jan_jun": float(values[master_2025.month.le(6)].notna().mean()),
            "available_in_locked_2025_research_master": bool(values.notna().any()),
            "strict_asof_publication_verified": False if feature not in {"month_sin", "month_cos"} else True,
            "source": prior.get("source", "DERIVED_CALENDAR" if feature in {"month_sin", "month_cos"} else "UNRESOLVED"),
            "source_temporal_scope": prior.get("temporal_scope", "DERIVED_FROM_MONTH" if feature in {"month_sin", "month_cos"} else "UNKNOWN"),
            "prior_availability_assessment": prior.get("availability", "DERIVED_AVAILABLE" if feature in {"month_sin", "month_cos"} else "UNKNOWN"),
            "leakage_or_vintage_risk": prior.get("leakage_risk", "NONE_IDENTIFIED" if feature in {"month_sin", "month_cos"} else "UNKNOWN"),
        })
    provenance_path = OUT / "model_a_feature_provenance_audit.csv"
    pd.DataFrame(provenance_rows).to_csv(provenance_path, index=False)
    dump(OUT / "model_a_feature_contracts.json", {
        "status": "FROZEN_BEFORE_MODEL_PREDICTIONS",
        "generated_at_utc": now(),
        "target": "accepted_observed_lst_c on explicitly hidden observed targets",
        "feature_sets": feature_sets,
        "forbidden_predictors": [
            "accepted_observed_lst_c", "observed_lst_qa5_c", "accepted_qa5",
            "valid_pixel_area_m2", "valid_fraction_analysis_geometry",
            "scene_count_l2sp", "valid_observation_count_area_mean",
        ],
        "preprocessing": "median imputation and scaling fit on development training partition only",
        "inference_availability_must_be_verified": True,
        "feature_provenance_audit": str(provenance_path.relative_to(ROOT)),
        "feature_provenance_audit_sha256": sha256(provenance_path),
        "inference_availability_interpretation": "Availability is verified only inside the locked 2025 research master; strict-as-of publication is not inferred.",
        "legacy_master_lst_policy": "kept separate; never treated as qa_5-equivalent truth",
    })
    dump(OUT / "hybrid_model_a_experimental_protocol.json", {
        "status": "FROZEN_BEFORE_MODEL_PREDICTIONS",
        "generated_at_utc": now(),
        "random_seed": SEED,
        "branches": {
            "A1": "feature-based monthly estimation; Ridge and compact CatBoost versus seasonal/climate baselines",
            "A2": "same-period observed-support reconstruction; nearest, IDW, climatology, regression and residual interpolation",
            "A3_RETROSPECTIVE": "surrounding observations explicitly allowed; labelled retrospective only",
            "A3_CUTOFF": "past-only observations; future observations prohibited",
            "A4": "support-aware adaptive method selected using development evidence only with abstention",
        },
        "temporal_roles": {"TRAIN": "Jan-Jun", "VALIDATION": "Jul-Sep", "EVALUATION": "Oct-Dec"},
        "model_selection": "validation only; evaluation outcomes cannot select cell-level method",
        "common_support_required_for_method_comparisons": True,
        "uncertainty": "development residual quantiles by support band; report interval coverage/width only when empirical",
        "abstention": "allowed and required where support/uncertainty gate fails",
        "regression_kriging": "execute only if dependencies and residual spatial structure support it; otherwise NOT_EXECUTED",
        "operational_checkpoint_replacement": False,
        "project_blind_claim": False,
        "blind_2026": "sealed",
    })
    print(json.dumps({
        "status": "FROZEN_BEFORE_MODEL_PREDICTIONS",
        "mask_rows": len(mask),
        "scenario_counts": scenario_counts,
        "mask_sha256": key_hash,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
