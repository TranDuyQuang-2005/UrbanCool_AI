"""Finalize real Phase-17 pilot outputs and retrieve the locked forensic cohort.

No model training, master mutation, 2026 access, or extra batch export occurs.
The forensic retrieval uses synchronous table download for the four periods
already frozen in the forensic/control manifests.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import ee
import geopandas as gpd
import numpy as np
import pandas as pd

from scripts.resume_phase17_gee_pilot import (
    PROJECT, PILOT, REPORT, GRID_PATH, initialize, landsat_task, verify_locks,
)


RAW = PILOT / "raw_tasks"
FORENSIC_RAW = PILOT / "forensic_raw"

FORENSIC_COMMON_STRING = ["cell_id", "cohort", "row_kind", "source"]
FORENSIC_MONTHLY_NUMERIC = [
    "original_lst_median_c", "year", "month", "scene_count",
    *[f"lst_{q}_c" for q in ("q0", "q1", "q2", "q3")],
    *[f"obs_{q}" for q in ("q0", "q1", "q2", "q3")],
    *[f"valid_fraction_{q}" for q in ("q0", "q1", "q2", "q3")],
]
FORENSIC_SCENE_STRING = ["scene_id", "spacecraft", "processing_level"]
FORENSIC_SCENE_NUMERIC = [
    "original_lst_median_c", "year", "month", "acquisition_time_ms",
    *[
        f"{band}_{stat}"
        for band in (
            "raw_st_b10_dn", "lst_unmasked_c", "st_qa_k", "st_cdist_km",
            "st_emis", "st_emsd", "qa_pixel_raw", "qa_radsat_raw",
            "lst_q0_c", "lst_q1_c", "lst_q2_c", "lst_q3_c",
            "valid_q0", "valid_q1", "valid_q2", "valid_q3",
        )
        for stat in ("mean", "count")
    ],
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def write_json(path: Path, payload: dict) -> None:
    def safe(value):
        if isinstance(value, dict): return {str(k): safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)): return [safe(v) for v in value]
        if isinstance(value, np.integer): return int(value)
        if isinstance(value, np.floating): value = float(value)
        if isinstance(value, float) and not math.isfinite(value): return None
        if isinstance(value, np.bool_): return bool(value)
        return value
    path.write_text(json.dumps(safe(payload), ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def consolidate_pilot() -> dict:
    registry = json.loads((PILOT / "gee_task_registry.json").read_text(encoding="utf-8"))
    if len(registry["tasks"]) != 72 or any(t["status"] != "QC_COMPLETED" for t in registry["tasks"]):
        raise RuntimeError("All 72 locked tasks must be QC_COMPLETED before consolidation")
    base = pd.read_csv(PILOT / "pilot_cell_month_manifest.csv", dtype={"cell_id": str})
    base = base[["cell_id", "year", "month", "cohort"]].copy()
    keys = ["cell_id", "year", "month"]
    monthly_parts: dict[str, list[pd.DataFrame]] = {}
    scenes = []
    source_rows = {}
    for task in registry["tasks"]:
        frame = pd.read_parquet(ROOT / task["download_path"])
        frame["cell_id"] = frame.cell_id.astype(str)
        monthly = frame[frame.row_kind.eq("MONTHLY")].copy()
        scene = frame[frame.row_kind.eq("SCENE")].copy()
        if len(monthly) != 500 or monthly.cell_id.nunique() != 500:
            raise RuntimeError(f"Invalid monthly partition {task['task_key']}")
        monthly_parts.setdefault(task["source"], []).append(monthly)
        if not scene.empty:
            scene["task_key"] = task["task_key"]
            scenes.append(scene)
        source_rows[task["source"]] = source_rows.get(task["source"], 0) + len(frame)

    wide = base.copy()
    source_coverage = []
    for source, parts in monthly_parts.items():
        frame = pd.concat(parts, ignore_index=True, sort=False)
        if len(frame) != 6000 or frame[keys].duplicated().any():
            raise RuntimeError(f"Source monthly key failure {source}: {len(frame)}")
        always_drop = {"system:index", ".geo", "row_kind", "source", "cohort"}
        keep = keys + [c for c in frame.columns if c not in keys and c not in always_drop and frame[c].notna().any()]
        frame = frame[keep]
        generic = {"aggregation", "scene_count", "image_count", "coarse_mapping", "processing_level", "spacecraft", "scene_id", "acquisition_time_ms"}
        prefix = source.lower()
        frame = frame.rename(columns={c: f"{prefix}_{c}" for c in frame.columns if c in generic})
        collisions = (set(wide.columns) & set(frame.columns)) - set(keys)
        if collisions:
            frame = frame.rename(columns={c: f"{prefix}_{c}" for c in collisions})
        feature_cols = [c for c in frame.columns if c not in keys]
        available = frame[feature_cols].notna().any(axis=1)
        source_coverage.append({"source": source, "rows": len(frame), "available_rows": int(available.sum()),
                                "coverage": float(available.mean()), "feature_columns": len(feature_cols)})
        wide = wide.merge(frame, on=keys, how="left", validate="one_to_one")

    wide["data_status"] = "REAL_GEE_PILOT_QC_COMPLETED"
    if len(wide) != 6000 or wide[keys].duplicated().any():
        raise RuntimeError("Wide pilot is not exactly 6,000 unique cell-months")
    scene_frame = pd.concat(scenes, ignore_index=True, sort=False) if scenes else pd.DataFrame()
    if not scene_frame.empty:
        scene_frame["acquisition_datetime_utc"] = pd.to_datetime(scene_frame.acquisition_time_ms, unit="ms", utc=True, errors="coerce")
        scene_frame["data_status"] = "REAL_GEE_SCENE_LINEAGE_QC_COMPLETED"
    wide.to_parquet(PILOT / "pilot_monthly_level.parquet", index=False)
    scene_frame.to_parquet(PILOT / "pilot_scene_level.parquet", index=False)
    pd.DataFrame(source_coverage).to_csv(REPORT / "pilot_source_coverage.csv", index=False, encoding="utf-8-sig")
    result = {"status": "PASS", "monthly_rows": len(wide), "monthly_columns": len(wide.columns),
              "scene_rows": len(scene_frame), "scene_columns": len(scene_frame.columns),
              "raw_rows": int(sum(source_rows.values())), "source_rows": source_rows,
              "monthly_sha256": sha(PILOT / "pilot_monthly_level.parquet"),
              "scene_sha256": sha(PILOT / "pilot_scene_level.parquet"), "completed_at_utc": now()}
    write_json(PILOT / "pilot_output_manifest.json", result)
    return result


ROOT = Path(__file__).resolve().parents[1]


def forensic_grid(records: pd.DataFrame) -> ee.FeatureCollection:
    grid = gpd.read_parquet(GRID_PATH)
    grid["cell_id"] = grid.cell_id.astype(str)
    geometry = grid.set_index("cell_id").geometry
    crs = grid.crs
    rows = []
    for record in records.itertuples(index=False):
        geom = gpd.GeoSeries([geometry.loc[str(record.cell_id)]], crs=crs).to_crs(4326).iloc[0]
        rows.append(ee.Feature(ee.Geometry(geom.__geo_interface__), {
            "cell_id": str(record.cell_id), "cohort": record.cohort,
            "original_lst_median_c": float(record.lst_median_c),
        }))
    return ee.FeatureCollection(rows)


def download_fc(fc: ee.FeatureCollection, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    last = None
    for attempt in range(1, 7):
        part = path.with_suffix(path.suffix + ".part")
        try:
            url = fc.getDownloadURL(filetype="CSV")
            with urlopen(url, timeout=600) as response, part.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            part.replace(path)
            return
        except (HTTPError, URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = exc
            part.unlink(missing_ok=True)
            time.sleep(min(60, 5 * (2 ** (attempt - 1))))
    raise RuntimeError(f"Forensic synchronous download failed: {last}")


def normalize_forensic_schema(fc: ee.FeatureCollection, kind: str) -> ee.FeatureCollection:
    """Force a stable CSV schema without inventing scientific measurements.

    Earth Engine's synchronous CSV endpoint infers columns from early features.
    Masked reducer properties may therefore disappear even when later features
    contain real values.  Temporary sentinels preserve the columns and are
    immediately converted back to missing values after download.
    """
    string_fields = FORENSIC_COMMON_STRING + (FORENSIC_SCENE_STRING if kind == "SCENE" else [])
    numeric_fields = FORENSIC_SCENE_NUMERIC if kind == "SCENE" else FORENSIC_MONTHLY_NUMERIC

    def normalize(feature):
        feature = ee.Feature(feature)
        names = feature.propertyNames()
        output = ee.Feature(feature.geometry())
        for field in string_fields:
            output = output.set(field, ee.Algorithms.If(names.contains(field), feature.get(field), "__MISSING__"))
        for field in numeric_fields:
            output = output.set(field, ee.Algorithms.If(names.contains(field), feature.get(field), -9999))
        return output

    return fc.map(normalize)


def retrieve_forensic() -> dict:
    outlier = pd.read_csv(REPORT / "target_forensic_audit.csv", dtype={"cell_id": str})
    control = pd.read_csv(REPORT / "target_control_cohort.csv", dtype={"cell_id": str})
    records = pd.concat([outlier, control], ignore_index=True, sort=False)
    if len(outlier) != 224 or len(control) != 224:
        raise RuntimeError("Locked forensic/control cohorts changed")
    outputs = []
    for (year, month), group in records.groupby(["year", "month"], sort=True):
        grid = forensic_grid(group[["cell_id", "cohort", "lst_median_c"]])
        fc = landsat_task(grid, int(year), int(month))
        # Split row kinds and force a stable schema.  The synchronous endpoint
        # otherwise infers columns from early features and can silently omit
        # valid measurements that occur only in later rows.
        for kind in ["MONTHLY", "SCENE"]:
            path = FORENSIC_RAW / f"forensic_{int(year)}_{int(month):02d}_{kind.lower()}_normalized.csv"
            selected = fc.filter(ee.Filter.eq("row_kind", kind))
            download_fc(normalize_forensic_schema(selected, kind), path)
            frame = pd.read_csv(path, dtype={"cell_id": str})
            frame = frame.replace({-9999: np.nan, "__MISSING__": pd.NA})
            frame["year"] = int(year); frame["month"] = int(month)
            frame.to_parquet(path.with_suffix(".parquet"), index=False)
            outputs.append(frame)
    all_rows = pd.concat(outputs, ignore_index=True, sort=False)
    monthly = all_rows[all_rows.row_kind.eq("MONTHLY")].copy()
    scene = all_rows[all_rows.row_kind.eq("SCENE")].copy()
    if len(monthly) != 448:
        raise RuntimeError(f"Expected 448 forensic/control monthly rows, got {len(monthly)}")
    if "acquisition_time_ms" not in scene or scene.acquisition_time_ms.isna().all():
        raise RuntimeError("Scene lineage download did not retain acquisition_time_ms")
    scene["acquisition_datetime_utc"] = pd.to_datetime(scene.acquisition_time_ms, unit="ms", utc=True, errors="coerce")
    all_rows.to_parquet(PILOT / "forensic_source_retrieval.parquet", index=False)
    monthly.to_parquet(PILOT / "forensic_monthly_profiles.parquet", index=False)
    scene.to_parquet(PILOT / "forensic_scene_lineage.parquet", index=False)
    result = {"status": "PASS", "cohort_rows": 448, "monthly_rows": len(monthly), "scene_rows": len(scene),
              "periods": sorted(f"{int(y)}-{int(m):02d}" for y, m in records[["year", "month"]].drop_duplicates().itertuples(index=False, name=None)),
              "source_retrieval_sha256": sha(PILOT / "forensic_source_retrieval.parquet"), "completed_at_utc": now()}
    write_json(PILOT / "forensic_retrieval_manifest.json", result)
    return result


def main() -> int:
    verify_locks()
    initialize()
    combined = consolidate_pilot()
    forensic = retrieve_forensic()
    print(json.dumps({"pilot": combined, "forensic": forensic}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
