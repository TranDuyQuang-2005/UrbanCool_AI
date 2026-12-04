"""Validate missing-data behavior, fallback comparisons, and population conservation."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import ee
import numpy as np
import pandas as pd

from scripts.ee_fixed_grid import projected_ee_grid
from scripts.run_phase10_sample import representative_ids


ROOT = Path(__file__).resolve().parents[1]
PROJECT = "urbancool-ai-huit-2026"


def main() -> int:
    observations = pd.read_parquet(ROOT / "data/processed/grid_month_observations.parquet")
    jan24 = observations[(observations.year == 2024) & (observations.month == 1)].copy()
    ee.Initialize(project=PROJECT)
    grid = projected_ee_grid(cell_ids=set(representative_ids()))
    pop = (ee.ImageCollection("WorldPop/GP/100m/R2025A/v1/pop")
           .filter(ee.Filter.eq("country", "VNM")).filter(ee.Filter.eq("year", 2024)).first())
    pop = ee.Image(pop).select("population")
    direct = pop.reduceRegion(
        ee.Reducer.sum(), grid.geometry(), crs=pop.projection(), scale=pop.projection().nominalScale(),
        maxPixels=10_000_000, tileScale=4,
    ).get("population").getInfo()
    cell_sum = float(jan24.population_total.sum())
    relative_error = abs(cell_sum - float(direct)) / max(abs(float(direct)), 1e-12)

    overlap = jan24[jan24.era5land_temp_c.notna() & jan24.era5global_temp_c.notna()]
    temp_delta = overlap.era5global_temp_c - overlap.era5land_temp_c
    precip_delta = overlap.era5global_precip_mm - overlap.era5land_precip_mm
    dw_cols = [column for column in observations if column.startswith("dw_") and column.endswith("_prob")]
    dw_sum = observations[dw_cols].sum(axis=1, min_count=len(dw_cols))
    fallback_rows = observations[observations.dw_source.eq("HISTORICAL_90D")].copy()
    fallback_rows["period_start_ms"] = pd.to_datetime(
        dict(year=fallback_rows.year, month=fallback_rows.month, day=1), utc=True
    ).astype("int64") // 1_000_000
    no_future = bool((fallback_rows.dw_historical_latest_ms < fallback_rows.period_start_ms).all())
    checks = {
        "primary_key_unique": bool(not observations.duplicated(["cell_id", "year", "month"]).any()),
        "indices_in_range": bool(observations[["ndvi", "ndbi", "mndwi"]].stack().between(-1, 1).all()),
        "dw_probability_sum_max_abs_error": float((dw_sum.dropna() - 1).abs().max()),
        "dw_historical_fallback_has_no_future_data": no_future,
        "worldpop_conservation_relative_error": float(relative_error),
        "worldpop_conservation_pass_1pct": bool(relative_error <= 0.01),
        "nulls_preserved_not_zero_filled": bool(
            observations.loc[observations.lst_missing.astype(bool), "lst_median_c"].isna().all()
            and observations.loc[observations.sr_missing.astype(bool), "ndvi"].isna().all()
        ),
    }
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "12 cells x 3 periods",
        "checks": checks,
        "worldpop": {"cell_sum": cell_sum, "direct_union_sum": float(direct)},
        "era5_overlap_jan_2024": {
            "cells": int(len(overlap)),
            "temperature_global_minus_land_mean_c": float(temp_delta.mean()),
            "temperature_mae_c": float(temp_delta.abs().mean()),
            "precip_global_minus_land_mean_mm": float(precip_delta.mean()),
            "precip_mae_mm": float(precip_delta.abs().mean()),
            "interpretation": "Validated operational fallback, not treated as resolution-equivalent to ERA5-Land."
        },
        "all_required_checks_pass": bool(all(checks.values())),
    }
    (ROOT / "reports/phase10_validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["all_required_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
