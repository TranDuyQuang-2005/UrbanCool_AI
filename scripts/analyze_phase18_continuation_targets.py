"""Local-only target-first reconciliation after April/October retrieval."""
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


def scenes(period: str) -> list[dict]:
    enumeration = load_json(OLD / "scene_enumeration.json")
    return enumeration["periods"][period]["usable_l2sp_scenes"]


def reshape(period: str) -> pd.DataFrame:
    yyyymm = period.replace("-", "")
    wide = pd.read_parquet(RAW / f"P18C_SCENE_TARGET_{yyyymm}.parquet")
    prefixed = [c for c in wide if len(c) > 5 and c.startswith("s") and c[1:4].isdigit() and c[4] == "_"]
    base = [c for c in wide if c not in prefixed and c not in {"system:index", ".geo"}]
    outputs = []
    for index, scene in enumerate(scenes(period)):
        prefix = f"s{index:03d}_"
        cols = [c for c in prefixed if c.startswith(prefix)]
        part = wide[base + cols].copy().rename(columns={c: c[len(prefix):] for c in cols})
        part["scene_id"] = scene["scene_id"]
        part["acquisition_time_ms"] = scene["acquisition_time_ms"]
        part["acquisition_datetime_utc"] = scene["acquisition_datetime_utc"]
        part["period"] = period
        part["scene_index"] = index
        outputs.append(part)
    frame = pd.concat(outputs, ignore_index=True)
    frame["cell_id"] = frame.cell_id.astype(str)
    denominator = pd.to_numeric(frame.valid_pixel_area_m2, errors="coerce")
    numerator = pd.to_numeric(frame.weighted_lst_area_c_m2, errors="coerce")
    frame["scene_aligned_lst_spatial_mean_c"] = np.where(denominator > 0, numerator / denominator, np.nan)
    frame["target_available"] = frame.scene_aligned_lst_spatial_mean_c.notna()
    frame["target_valid_fraction_vector_geometry"] = denominator / pd.to_numeric(frame.analysis_geometry_area_m2, errors="coerce")
    return frame


def main() -> None:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    parts = [reshape("2025-04"), reshape("2025-10")]
    frame = pd.concat(parts, ignore_index=True)
    if frame.duplicated(["cell_id", "scene_id"]).any():
        raise RuntimeError("Duplicate target cell-scene keys")
    expected = sum(len(scenes(period)) * 500 for period in ["2025-04", "2025-10"])
    if len(frame) != expected:
        raise RuntimeError(f"Target rows {len(frame)} != {expected}")
    frame.to_parquet(OUT / "scene_targets_2025_apr_oct.parquet", index=False)

    outlier_cell = "1477_2332"
    outlier = frame[(frame.cell_id == outlier_cell) & (frame.period == "2025-04")].copy()
    detail_cols = [
        "cell_id", "scene_id", "acquisition_datetime_utc", "scene_aligned_lst_spatial_mean_c",
        "valid_pixel_area_m2", "target_valid_fraction_vector_geometry", "source_covered_area_m2",
    ]
    outlier[detail_cols].to_csv(OUT / "monthly_outlier_63c_april_scene_evidence.csv", index=False)
    valid = outlier[outlier.target_available]
    original = load_json(OUT / "observed_lst_outlier_audit.json")
    payload = {
        "status": "TARGET_FIRST_RETRIEVAL_COMPLETED_NO_AUTOMATIC_DELETION_OR_WINSORIZATION",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "master_sha256": EXPECTED_MASTER,
        "rows": len(frame),
        "periods": {
            period: {
                "scenes": len(scenes(period)),
                "rows": int((frame.period == period).sum()),
                "target_available_rows": int(frame.loc[frame.period == period, "target_available"].sum()),
                "target_available_cells": int(frame.loc[(frame.period == period) & frame.target_available, "cell_id"].nunique()),
            }
            for period in ["2025-04", "2025-10"]
        },
        "outlier_monthly_record": original,
        "outlier_cell_april_scene_evidence": {
            "cell_id": outlier_cell,
            "candidate_scenes": len(outlier),
            "valid_scenes": len(valid),
            "scene_values_c": [float(x) for x in valid.scene_aligned_lst_spatial_mean_c],
            "contributing_scene_ids": valid.scene_id.astype(str).tolist(),
            "minimum_c": float(valid.scene_aligned_lst_spatial_mean_c.min()) if len(valid) else None,
            "maximum_c": float(valid.scene_aligned_lst_spatial_mean_c.max()) if len(valid) else None,
            "maximum_valid_area_m2": float(pd.to_numeric(valid.valid_pixel_area_m2, errors="coerce").max()) if len(valid) else None,
            "adjudication": "RETAIN_AS_OBSERVED_WITH_LOW_SUPPORT_WARNING" if len(valid) else "NO_VALID_SCENE_SUPPORT",
            "not_ground_truth": True,
        },
        "target_first_gate": {
            "status": "PASS_FOR_ERA5_ALIGNMENT" if frame.target_available.any() else "FAIL_NO_TARGET_SUPPORT",
            "reason": "April/October targets were retrieved and QC-preserved; model eligibility remains a later aligned-data gate.",
        },
    }
    dump_json(OUT / "target_first_reconciliation.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
