"""Build the local ERA5/target scene-aligned continuation dataset.

No remote work and no model fitting occurs here. Historical target observations
are reused from the audited Phase 17 exports; only the authorized ERA5 tables
are new.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "reports" / "phase18_execution"
OUT = ROOT / "reports" / "phase18_continuation"
RAW = OUT / "raw_tasks"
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


def scene_records_2025(period: str) -> list[dict]:
    return load_json(OLD / "scene_enumeration.json")["periods"][period]["usable_l2sp_scenes"]


def scene_records_historical(year: int) -> list[dict]:
    rows = load_json(OUT / "historical_era5_alignment_manifest.json")["scene_records"]
    return [x for x in rows if int(str(x["acquisition_datetime_utc"])[:4]) == year]


def reshape_wide(path: Path, scenes: list[dict]) -> pd.DataFrame:
    wide = pd.read_parquet(path)
    prefixed = [c for c in wide if len(c) > 5 and c.startswith("s") and c[1:4].isdigit() and c[4] == "_"]
    base = [c for c in wide if c not in prefixed and c not in {"system:index", ".geo"}]
    outputs = []
    for index, scene in enumerate(scenes):
        prefix = f"s{index:03d}_"
        cols = [c for c in prefixed if c.startswith(prefix)]
        part = wide[base + cols].copy().rename(columns={c: c[len(prefix):] for c in cols})
        part["scene_id"] = scene["scene_id"]
        part["acquisition_time_ms"] = scene.get("acquisition_time_ms")
        part["acquisition_datetime_utc"] = scene.get("acquisition_datetime_utc")
        part["scene_index"] = index
        outputs.append(part)
    frame = pd.concat(outputs, ignore_index=True)
    frame["cell_id"] = frame.cell_id.astype(str)
    return frame


def new_target(period: str) -> pd.DataFrame:
    yyyymm = period.replace("-", "")
    frame = reshape_wide(RAW / f"P18C_SCENE_TARGET_{yyyymm}.parquet", scene_records_2025(period))
    denominator = pd.to_numeric(frame.valid_pixel_area_m2, errors="coerce")
    numerator = pd.to_numeric(frame.weighted_lst_area_c_m2, errors="coerce")
    frame["scene_aligned_lst_spatial_mean_c"] = np.where(denominator > 0, numerator / denominator, np.nan)
    frame.rename(columns={"valid_pixel_area_m2": "target_valid_pixel_area_m2"}, inplace=True)
    frame["target_available"] = frame.scene_aligned_lst_spatial_mean_c.notna()
    frame["period"] = period
    frame["role"] = "DEVELOPMENT" if period == "2025-04" else "CHRONOLOGICAL_EVALUATION_SEALED"
    return frame


def new_era5_2025(period: str) -> pd.DataFrame:
    yyyymm = period.replace("-", "")
    frame = reshape_wide(RAW / f"P18C_SCENE_ERA5_{yyyymm}.parquet", scene_records_2025(period))
    feature_cols = [c for c in frame if c not in {"cell_id", "scene_id", "acquisition_time_ms", "acquisition_datetime_utc", "scene_index"}]
    return frame.rename(columns={c: f"era5_{c}" for c in feature_cols})


def historical() -> pd.DataFrame:
    targets = pd.read_parquet(OUT / "historical_scene_targets_reused.parquet")
    targets["cell_id"] = targets.cell_id.astype(str)
    era5_parts = []
    for year in [2022, 2023, 2024]:
        path = RAW / f"P18C_HIST_ERA5_{year}.parquet"
        era5_parts.append(reshape_wide(path, scene_records_historical(year)))
    era5 = pd.concat(era5_parts, ignore_index=True)
    dynamic_exclude = {"cell_id", "scene_id", "acquisition_time_ms", "acquisition_datetime_utc", "scene_index"}
    era5.rename(columns={c: f"era5_{c}" for c in era5 if c not in dynamic_exclude}, inplace=True)
    keep = [c for c in era5 if c not in {"acquisition_time_ms", "acquisition_datetime_utc"}]
    joined = targets.merge(era5[keep], on=["cell_id", "scene_id"], how="left", validate="one_to_one", indicator="_era5_join")
    joined["target_available"] = joined.scene_aligned_lst_spatial_mean_c.notna()
    acquisition = pd.to_datetime(joined.acquisition_time_ms, unit="ms", utc=True)
    joined["year"] = acquisition.dt.year
    joined["month"] = acquisition.dt.month
    joined["period"] = acquisition.dt.strftime("%Y-%m")
    joined["role"] = "HISTORICAL_INSPECTED_DEVELOPMENT_ONLY"
    return joined


def main() -> None:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    old = pd.read_parquet(OLD / "scene_aligned_dataset.parquet")
    old = old[old.period.isin(["2025-01", "2025-07"])].copy()
    keep_old = [c for c in old if not c.startswith(("s1_", "s2_")) and c not in {"common_predictor_support", "common_model_eligible", "s1_flexible_available", "s1_dual_orbit_available", "s2_available"}]
    old = old[keep_old]

    new_parts = []
    for period in ["2025-04", "2025-10"]:
        target = new_target(period)
        era5 = new_era5_2025(period)
        shared = ["cell_id", "scene_id"]
        joined = target.merge(era5.drop(columns=[c for c in ["acquisition_time_ms", "acquisition_datetime_utc", "scene_index"] if c in era5]), on=shared, how="left", validate="one_to_one", indicator="_era5_join")
        joined["era5_cutoff_available"] = pd.to_numeric(joined.get("era5_skin_cutoff_c"), errors="coerce").notna()
        new_parts.append(joined)
    historical_frame = historical()
    historical_frame["era5_cutoff_available"] = pd.to_numeric(historical_frame.get("era5_skin_cutoff_c"), errors="coerce").notna()

    combined = pd.concat([historical_frame, old] + new_parts, ignore_index=True, sort=False)
    combined["cell_id"] = combined.cell_id.astype(str)
    for name in ["former_region", "spatial_block_id", "analysis_geometry_area_m2"]:
        era5_name = f"era5_{name}"
        if era5_name in combined:
            combined[name] = combined.get(name, pd.Series(index=combined.index, dtype=object)).where(
                combined.get(name, pd.Series(index=combined.index, dtype=object)).notna(), combined[era5_name]
            )
    if combined.duplicated(["cell_id", "scene_id"]).any():
        raise RuntimeError("Duplicate combined cell-scene keys")
    if len(combined) != 67500:
        raise RuntimeError(f"Combined rows {len(combined)} != 67500")
    combined["aligned_model_eligible"] = combined.target_available.fillna(False) & combined.era5_cutoff_available.fillna(False)
    combined.sort_values(["acquisition_time_ms", "scene_id", "cell_id"], inplace=True)
    combined.to_parquet(OUT / "scene_aligned_era5_dataset.parquet", index=False)

    by_role = combined.groupby("role", dropna=False).agg(
        rows=("cell_id", "size"), targets=("target_available", "sum"), eligible=("aligned_model_eligible", "sum"),
    ).reset_index()
    payload = {
        "status": "PASS_DATASET_BUILT_NO_MODEL_TRAINING",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "master_sha256": EXPECTED_MASTER,
        "rows": len(combined),
        "cells": int(combined.cell_id.nunique()),
        "scenes": int(combined.scene_id.nunique()),
        "target_rows": int(combined.target_available.sum()),
        "aligned_model_eligible_rows": int(combined.aligned_model_eligible.sum()),
        "by_role": by_role.to_dict("records"),
        "historical_target_source": "reused audited Phase17 L2SP target observations; no historical Landsat re-export",
        "historical_role": "development only, previously inspected",
        "s1_s2_included": False,
        "evaluation_outcomes_used_for_tuning": False,
        "model_training_executed": False,
    }
    dump_json(OUT / "scene_alignment_dataset_summary.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
