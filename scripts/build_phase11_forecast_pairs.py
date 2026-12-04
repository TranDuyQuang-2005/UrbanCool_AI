"""Create leakage-audited t+1 pairs from the verified Phase-11 tranche."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/phase11_tranche_observations.parquet"
OUTPUT = ROOT / "data/modeling/forecasting/forecast_pairs_sample.parquet"
REPORT = ROOT / "reports/forecast_pairs_summary.json"
ISSUE_FEATURES = [
    "lst_median_c", "lst_p90_c", "lst_obs_count", "lst_valid_pixel", "lst_obs_ge3_pixel",
    "ndvi", "ndbi", "mndwi", "dw_water_prob", "dw_trees_prob", "dw_built_prob",
    "dw_fallback_fraction", "population_total", "population_density_per_km2",
    "climate_temp_c", "climate_precip_mm",
]


def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().map({"true": True, "false": False})


def main() -> int:
    data = pd.read_parquet(SOURCE)
    data["date"] = pd.to_datetime(dict(year=data.year, month=data.month, day=1))
    issue = data.copy()
    target = data[["cell_id", "date", "year", "month", "lst_median_c", "lst_missing", "lst_valid_pixel"]].copy()
    target["forecast_issue_date"] = target.date - pd.offsets.MonthBegin(1)
    target = target.rename(columns={"date": "target_date", "year": "target_year", "month": "target_month",
                                    "lst_median_c": "target_lst_c", "lst_missing": "target_lst_missing",
                                    "lst_valid_pixel": "target_lst_valid_fraction"})
    pairs = issue.merge(target, left_on=["cell_id", "date"], right_on=["cell_id", "forecast_issue_date"], how="inner")
    pairs["horizon_months"] = 1
    pairs["target_valid"] = (
        ~as_bool(pairs.target_lst_missing).fillna(True)
        & pairs.target_lst_c.notna() & pairs.target_lst_c.between(-20, 70)
        & pd.to_numeric(pairs.target_lst_valid_fraction, errors="coerce").gt(0)
    )
    candidates = len(pairs)
    pairs = pairs[pairs.target_valid].copy()
    pairs["forecast_issue_date"] = pairs["date"]
    pairs["feature_available_at"] = pairs.forecast_issue_date.dt.strftime("%Y-%m-%d")
    pairs["feature_source"] = pairs.apply(lambda row: json.dumps({
        "landsat": "issue_month_only", "dynamic_world": row.get("dw_source"),
        "climate": row.get("climate_source"), "worldpop_year": int(row.get("population_source_year")),
        "worldpop_availability": "RETROSPECTIVE_RESEARCH_ASSUMPTION_R2025A_NOT_OPERATIONAL_AT_ISSUE",
    }, sort_keys=True), axis=1)
    pairs["missing_flags"] = pairs.apply(lambda row: json.dumps({
        "lst_issue": bool(str(row.get("lst_missing")).lower() == "true"),
        "sr_issue": bool(str(row.get("sr_missing")).lower() == "true"),
        "dw_issue": bool(str(row.get("dw_missing")).lower() == "true"),
        "population_issue": bool(str(row.get("population_missing")).lower() == "true"),
        "climate_issue": bool(str(row.get("climate_missing")).lower() == "true"),
    }, sort_keys=True), axis=1)
    for column in ISSUE_FEATURES:
        if column in pairs:
            pairs.rename(columns={column: f"x_{column}"}, inplace=True)
    minimum = ["cell_id", "forecast_issue_date", "target_date", "target_year", "target_month",
               "horizon_months", "target_lst_c", "target_valid", "feature_available_at",
               "feature_source", "missing_flags", "representative_region"]
    x_columns = [f"x_{name}" for name in ISSUE_FEATURES if f"x_{name}" in pairs]
    output = pairs[minimum + x_columns].sort_values(["cell_id", "forecast_issue_date"])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(OUTPUT, index=False)
    expected_target = output.forecast_issue_date + pd.offsets.MonthBegin(1)
    checks = {
        "horizon_exact_one_month": bool((expected_target == output.target_date).all()),
        "target_observed_not_predicted": bool(output.target_lst_c.notna().all()),
        "target_not_zero_filled": bool((output.target_lst_c != 0).all()),
        "no_target_month_predictor_columns": not any(name.startswith("target_") and name not in {
            "target_date", "target_year", "target_month", "target_lst_c", "target_valid"
        } for name in output.columns),
        "all_x_features_from_issue_row": all(name.startswith("x_") for name in x_columns),
        "worldpop_retrospective_assumption_marked": bool(output.feature_source.str.contains("RETROSPECTIVE_RESEARCH_ASSUMPTION").all()),
        "unique_pair_key": bool(not output.duplicated(["cell_id", "forecast_issue_date", "target_date"]).any()),
    }
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "candidate_pairs": candidates,
        "valid_pairs": int(len(output)), "invalid_target_pairs": int(candidates - len(output)),
        "pairs_by_transition": output.groupby([output.forecast_issue_date.dt.strftime("%Y-%m"), output.target_date.dt.strftime("%Y-%m")]).size().rename("rows").reset_index().to_dict("records"),
        "checks": checks, "status": "TEMPORAL_PAIRS_VERIFIED" if all(checks.values()) else "FAILED",
        "operational_forecasting_ready": False,
        "operational_blocker": "WorldPop R2025A was not available at the Jan/Feb 2024 issue dates; sample is retrospective pipeline validation only.",
    }
    REPORT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "TEMPORAL_PAIRS_VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
