"""Build and classify t+1 pairs without conflating temporal and as-of validity."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/grid_month_features.parquet"
OUTPUT = ROOT / "data/modeling/forecasting/forecast_pairs_sample.parquet"
MODEL_B = ROOT / "data/processed/model_b_ready.parquet"
REPORT = ROOT / "reports/forecast_pairs_summary.json"


def flag(series: pd.Series) -> pd.Series:
    return series if series.dtype == bool else series.astype(str).str.lower().eq("true")


def main() -> int:
    data = pd.read_parquet(SOURCE)
    data["observation_date"] = pd.to_datetime(dict(year=data.year, month=data.month, day=1))
    target = data[["cell_id", "observation_date", "year", "month", "lst_median_c", "lst_missing", "lst_valid_pixel"]].copy()
    target["forecast_issue_date"] = target.observation_date - pd.offsets.MonthBegin(1)
    target.rename(columns={"observation_date": "target_date", "year": "target_year", "month": "target_month", "lst_median_c": "target_lst_c", "lst_missing": "target_lst_missing", "lst_valid_pixel": "target_lst_valid_fraction"}, inplace=True)
    pairs = data.merge(target, left_on=["cell_id", "observation_date"], right_on=["cell_id", "forecast_issue_date"], how="inner", validate="one_to_one")
    pairs["horizon_months"] = 1
    pairs["temporally_valid"] = (
        ~flag(pairs.target_lst_missing) & pairs.target_lst_c.notna() & pairs.target_lst_c.between(-20, 70)
        & pd.to_numeric(pairs.target_lst_valid_fraction, errors="coerce").gt(0)
    )
    pairs["retrospective_eligible"] = pairs.temporally_valid
    pairs["strict_asof_eligible"] = False
    pairs["strict_asof_blockers"] = json.dumps([
        "WorldPop R2025A was released September 2025, after 2024 issue dates",
        "per-asset availability timestamps were not captured for issue-month Landsat/Dynamic World",
        "ERA5 reanalysis for issue month is not a forecast-time covariate at exact month-end cutoff",
    ])
    pairs["worldpop_vintage"] = "R2025A_V1_RELEASED_2025-09"
    pairs["population_strict_asof_included"] = False
    pairs["feature_availability_status"] = "RETROSPECTIVE_ONLY_ASSET_AVAILABILITY_NOT_VERIFIED"
    pairs["target_origin"] = "OBSERVED_LANDSAT_LST_NOT_INTERPOLATED"
    pairs["retrospective_feature_set"] = json.dumps([
        "issue_month_landsat_lst_sr", "issue_month_dynamic_world", "issue_month_era5_reanalysis",
        "worldpop_r2025a", "dem", "lcz_2018",
    ])
    pairs["strict_asof_feature_set"] = json.dumps(["dem", "lcz_2018_static_context_only"])
    pairs = pairs[pairs.temporally_valid].copy()
    identity = [
        "cell_id", "observation_date", "forecast_issue_date", "target_date", "target_year", "target_month",
        "horizon_months", "target_lst_c", "temporally_valid", "retrospective_eligible", "strict_asof_eligible",
        "strict_asof_blockers", "worldpop_vintage", "population_strict_asof_included",
        "feature_availability_status", "target_origin", "retrospective_feature_set", "strict_asof_feature_set",
        "representative_region",
    ]
    exclude = {"target_lst_missing", "target_lst_valid_fraction", "year", "month", ".geo", "system:index", "remote_task_id"}
    feature_columns = [c for c in data.columns if c not in exclude and c not in {"cell_id", "observation_date", "representative_region"}]
    rename = {c: f"x_{c}" for c in feature_columns}
    pairs.rename(columns=rename, inplace=True)
    output = pairs[identity + [rename[c] for c in feature_columns]].sort_values(["cell_id", "forecast_issue_date"])
    if output.duplicated(["cell_id", "forecast_issue_date", "target_date"]).any():
        raise ValueError("Duplicate forecast-pair key")
    if not (output.target_date == output.forecast_issue_date + pd.offsets.MonthBegin(1)).all():
        raise ValueError("Non-consecutive forecast pair")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(OUTPUT, index=False)
    model_b = output[output.retrospective_eligible].copy()
    model_b["dataset_role"] = "MODEL_B_RETROSPECTIVE_PAIRS_NOT_STRICT_ASOF"
    model_b.to_parquet(MODEL_B, index=False)
    transitions = output.groupby([output.forecast_issue_date.dt.strftime("%Y-%m"), output.target_date.dt.strftime("%Y-%m")]).size().rename("rows").reset_index().to_dict("records")
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_pairs": 1066 * 5,
        "temporally_valid_pairs": len(output),
        "retrospective_modeling_pairs": int(output.retrospective_eligible.sum()),
        "strict_asof_pairs": int(output.strict_asof_eligible.sum()),
        "transitions": transitions,
        "worldpop_vintage_check": "FAIL_STRICT_ASOF_RELEASED_2025-09",
        "model_b_training_performed": False,
        "status": "PAIR_TIERS_CLASSIFIED",
    }
    REPORT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
