"""Assemble bounded phase-10 master/readiness tables and objective QC evidence."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    processed = ROOT / "data/processed"
    observations = pd.read_parquet(processed / "grid_month_observations.parquet")
    static = pd.read_parquet(processed / "grid_static_features.parquet")
    static_columns = [
        "cell_id", "elevation_m_mean", "elevation_m_median", "elevation_m_stdDev", "slope_deg_mean",
        "LCZ_Filter_mode", "LCZ_Probability_mean", "road_density_km_per_km2",
        "distance_to_major_road_m", "static_export_status", "roads_status",
    ]
    master = observations.merge(static[static_columns], on="cell_id", how="left", validate="many_to_one")
    master["dataset_scope"] = "BOUNDED_SAMPLE_ONLY"
    master.to_parquet(processed / "grid_month_features.parquet", index=False)

    model_a = master[~master.lst_missing.fillna(True)].copy()
    model_a["readiness_status"] = "SAMPLE_QC_ONLY_DO_NOT_TRAIN"
    model_a.to_parquet(processed / "model_a_ready.parquet", index=False)

    # Construct only leakage-safe adjacent pairs.  The bounded sample contains
    # Jan-2023, Jan-2024 and Apr-2024, so zero rows is the correct evidence.
    current = master.copy()
    current["period"] = pd.to_datetime(dict(year=current.year, month=current.month, day=1))
    previous = current.copy()
    previous["period"] = previous.period + pd.offsets.MonthBegin(1)
    lag_columns = ["cell_id", "period", "lst_median_c", "ndvi", "ndbi", "mndwi", "climate_temp_c"]
    previous = previous[lag_columns].rename(columns={c: f"{c}_lag1" for c in lag_columns if c not in {"cell_id", "period"}})
    model_b = current.merge(previous, on=["cell_id", "period"], how="inner")
    model_b["readiness_status"] = "SAMPLE_QC_ONLY_DO_NOT_TRAIN"
    model_b.to_parquet(processed / "model_b_ready.parquet", index=False)

    old_path = ROOT / "data/outputs/remote_sample_merged.parquet"
    comparison = {"status": "NOT_AVAILABLE"}
    if old_path.exists():
        old = pd.read_parquet(old_path)
        matched = old.merge(observations, on=["cell_id", "year", "month"], suffixes=("_old", "_new"))
        comparison = {
            "status": "MATCHED_KEYS_ONLY",
            "matched_rows": int(len(matched)),
            "matched_cells": sorted(matched.cell_id.unique().tolist()),
            "old_lst_missing": int(matched.lst_missing_old.fillna(True).astype(bool).sum()),
            "new_lst_missing": int(matched.lst_missing_new.fillna(True).astype(bool).sum()),
            "old_dw_missing": int(matched.dw_missing_old.fillna(True).astype(bool).sum()),
            "new_dw_missing": int(matched.dw_missing_new.fillna(True).astype(bool).sum()),
            "new_sr_missing": int(matched.sr_missing.fillna(True).astype(bool).sum()),
        }
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "BOUNDED_SAMPLE_ONLY",
        "observation_rows": int(len(observations)),
        "master_rows": int(len(master)),
        "model_a_sample_rows": int(len(model_a)),
        "model_b_adjacent_pair_rows": int(len(model_b)),
        "model_b_status": "INSUFFICIENT_CONTIGUOUS_SAMPLE" if model_b.empty else "SAMPLE_READY",
        "duplicate_primary_keys": int(master.duplicated(["cell_id", "year", "month"]).sum()),
        "pilot_comparison": comparison,
        "models_retrained": False,
    }
    (ROOT / "reports/phase10_dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
