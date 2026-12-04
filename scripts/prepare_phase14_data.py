"""Rebuild the full-city master and prepare Phase-14 dataset manifests.

This is a streaming, validation-gated promotion pipeline.  The 1,872 source
partitions are read-only.  New artifacts are written to a same-volume staging
directory, fully validated, and only then atomically replace the canonical
master files.  No missing target is imputed and no model is trained.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
OBS_ROOT = ROOT / "data" / "full_city" / "observations"
MASTER = ROOT / "data" / "full_city" / "master"
REPORT = ROOT / "reports" / "phase14_data_preparation"
GRID_PATH = MASTER / "grid_catalog.parquet"
STATIC_PATH = MASTER / "grid_static_features.parquet"
AVAILABILITY_PATH = ROOT / "configs" / "phase13_feature_availability_audit.json"
READINESS_PATH = ROOT / "reports" / "URBANCOOL_PROJECT_READINESS.md"
EXPECTED_ROWS = 1_342_176
EXPECTED_CELLS = 27_962
EXPECTED_PERIODS = 48
EXPECTED_PARTITIONS = 1_872
MIN_FREE_AFTER_STAGE = 5 * 1024**3
NOW = datetime.now(timezone.utc).isoformat()

DW_COLUMNS = [
    "dw_water_prob", "dw_trees_prob", "dw_grass_prob",
    "dw_flooded_vegetation_prob", "dw_crops_prob",
    "dw_shrub_and_scrub_prob", "dw_built_prob", "dw_bare_prob",
    "dw_snow_and_ice_prob",
]
OPTICAL_COLUMNS = ["ndvi", "ndbi", "mndwi"]
STATIC_CORE = ["elevation_m_mean", "slope_deg_mean"]
STATIC_EXTENDED = ["road_density_km_per_km2", "distance_to_major_road_m", "LCZ_Filter_mode"]
A_CORE = [
    "climate_temp_c", "climate_precip_mm", "population_density_per_km2",
    "boundary_intersection_ratio", "road_density_km_per_km2", "distance_to_major_road_m",
]
A_WITHOUT_DW = A_CORE + OPTICAL_COLUMNS
A_WITH_DW = A_WITHOUT_DW + DW_COLUMNS
A_EXTENDED = A_WITH_DW + ["elevation_m_mean", "slope_deg_mean", "LCZ_Filter_mode"]
B_CORE = A_CORE + ["lst_median_c"]
B_EXTENDED = A_EXTENDED + ["lst_median_c"]
B_ENGINEERED = ["month_sin", "month_cos", "lst_roll3_mean_c", "lst_roll12_mean_c"]

CANONICAL_ARTIFACTS = [
    "grid_month_observations.parquet",
    "grid_month_features.parquet",
    "grid_month_targets.parquet",
    "lst_estimation_dataset.parquet",
    "lst_forecasting_retrospective.parquet",
    "lst_forecasting_strict_asof.parquet",
    "phase14_eligibility_mask.parquet",
    "phase14_split_manifest.parquet",
    "data_dictionary.json",
    "phase14_master_manifest.json",
]


def json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if value is pd.NaT or (not isinstance(value, (str, list, tuple, dict)) and pd.isna(value)):
        return None
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=json_safe), encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def source_signature(parts: list[Path]) -> str:
    """Content signature for the complete ordered physical Parquet source set."""
    digest = hashlib.sha256()
    for number, path in enumerate(parts, start=1):
        stat = path.stat()
        digest.update(path.relative_to(OBS_ROOT).as_posix().encode())
        digest.update(str(stat.st_size).encode())
        digest.update(sha256_file(path).encode())
        if number % 250 == 0 or number == len(parts):
            print(f"PARTITION_CONTENT_HASH_PROGRESS partitions={number}/{len(parts)}", flush=True)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_partition_hashes(coverage: pd.DataFrame) -> None:
    """Verify raw EE exports and physical partition row counts from the manifest.

    The coverage `sha256` field is the raw CSV digest (not a Parquet digest), as
    defined by manage_phase13_full_city.py.  Parquet content is independently
    signed by source_signature before and after the rebuild.
    """
    for number, row in enumerate(coverage.itertuples(index=False), start=1):
        raw_path = ROOT / str(row.output_csv)
        part_path = ROOT / str(row.partition_path)
        actual = sha256_file(raw_path)
        if actual.lower() != str(row.sha256).lower():
            raise ValueError(f"RAW_EXPORT_SHA256_GATE_FAILED:{raw_path}")
        actual_rows = pq.ParquetFile(part_path).metadata.num_rows
        if actual_rows != int(row.expected_rows):
            raise ValueError(f"PARTITION_ROW_GATE_FAILED:{part_path}:{actual_rows}:{row.expected_rows}")
        if number % 250 == 0 or number == len(coverage):
            print(f"SOURCE_MANIFEST_PROGRESS partitions={number}/{len(coverage)}", flush=True)


def flag_array(table: pa.Table, name: str) -> np.ndarray:
    series = table[name].to_pandas()
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(True).to_numpy(bool)
    return series.fillna("true").astype(str).str.lower().eq("true").to_numpy(bool)


def flag_series(series: pd.Series, missing_value: bool = True) -> pd.Series:
    """Normalize bool/string QA flags without treating the string 'false' as true."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(missing_value).astype(bool)
    normalized = series.astype("string").str.strip().str.lower()
    result = normalized.map({"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False})
    return result.astype("boolean").fillna(missing_value).astype(bool)


def finite_array(table: pa.Table, name: str) -> np.ndarray:
    return np.isfinite(pd.to_numeric(table[name].to_pandas(), errors="coerce").to_numpy(float))


def complete_mask(table: pa.Table, names: list[str]) -> np.ndarray:
    mask = np.ones(table.num_rows, dtype=bool)
    for name in names:
        if name not in table.column_names:
            return np.zeros(table.num_rows, dtype=bool)
        field = table.schema.field(name)
        if pa.types.is_floating(field.type) or pa.types.is_integer(field.type) or pa.types.is_null(field.type):
            mask &= finite_array(table, name)
        else:
            mask &= table[name].to_pandas().notna().to_numpy()
    return mask


def temporal_split(year: np.ndarray) -> np.ndarray:
    return np.where(year <= 2023, "TRAIN_2022_2023", np.where(year == 2024, "VALIDATION_2024", "TEST_2025"))


def spatial_fold(blocks: np.ndarray) -> np.ndarray:
    return np.array([int(hashlib.sha256(str(v).encode()).hexdigest()[:8], 16) % 5 for v in blocks], dtype=np.int8)


def parquet_writer(path: Path, schema: pa.Schema) -> pq.ParquetWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    return pq.ParquetWriter(path, schema, compression="zstd", compression_level=6, use_dictionary=True, write_statistics=True)


def promoted_schema(parts: list[Path]) -> pa.Schema:
    order: list[str] = []
    types: dict[str, set[pa.DataType]] = defaultdict(set)
    for path in parts:
        for field in pq.ParquetFile(path).schema_arrow:
            if field.name in {"system:index", ".geo"}:
                continue
            if field.name not in types:
                order.append(field.name)
            types[field.name].add(field.type)
    fields = []
    for name in order:
        choices = types[name]
        non_null = {item for item in choices if not pa.types.is_null(item)}
        if any(pa.types.is_string(item) or pa.types.is_large_string(item) for item in non_null):
            dtype = pa.string()
        elif any(pa.types.is_floating(item) for item in non_null):
            dtype = pa.float64()
        elif any(pa.types.is_integer(item) for item in non_null):
            dtype = pa.int64()
        elif any(pa.types.is_boolean(item) for item in non_null):
            dtype = pa.bool_()
        else:
            dtype = pa.null()
        fields.append(pa.field(name, dtype, nullable=True))
    return pa.schema(fields, metadata={b"urbancool:grain": b"cell_id-year-month", b"urbancool:missing": b"preserved-not-imputed"})


def normalize_table(value: pa.RecordBatch | pa.Table, schema: pa.Schema) -> pa.Table:
    table = pa.Table.from_batches([value]) if isinstance(value, pa.RecordBatch) else value
    arrays = []
    for field in schema:
        if field.name not in table.column_names:
            arrays.append(pa.nulls(table.num_rows, type=field.type))
            continue
        column = table[field.name]
        if column.type != field.type:
            column = pc.cast(column, field.type, safe=False)
        arrays.append(column)
    return pa.Table.from_arrays(arrays, schema=schema)


def append_calendar(table: pa.Table) -> pa.Table:
    years = table["year"].to_numpy(zero_copy_only=False).astype(np.int16)
    months = table["month"].to_numpy(zero_copy_only=False).astype(np.int8)
    angle = 2 * np.pi * (months - 1) / 12
    result = table.append_column("time_index", pa.array((years - 2022) * 12 + months - 1, type=pa.int16()))
    result = result.append_column("month_sin", pa.array(np.sin(angle), type=pa.float64()))
    return result.append_column("month_cos", pa.array(np.cos(angle), type=pa.float64()))


def take_static(table: pa.Table, static: pa.Table, static_index: pa.Array, join_names: list[str]) -> pa.Table:
    indices = pc.index_in(table["cell_id"], value_set=static_index)
    if indices.null_count:
        raise ValueError(f"STATIC_JOIN_MISSING_CELL: {indices.null_count}")
    result = table
    for name in join_names:
        result = result.append_column(name, pc.take(static[name], indices))
    return append_calendar(result)


def parse_polygon_wkb(blob: bytes) -> tuple[bool, tuple[float, float, float, float], float]:
    try:
        order = "<" if blob[0] == 1 else ">"
        geom_type = struct.unpack_from(order + "I", blob, 1)[0] & 0xFF
        if geom_type != 3:
            return False, (math.nan,) * 4, math.nan
        offset = 5
        rings = struct.unpack_from(order + "I", blob, offset)[0]
        offset += 4
        points_all, signed_areas, valid = [], [], rings >= 1
        for _ in range(rings):
            count = struct.unpack_from(order + "I", blob, offset)[0]
            offset += 4
            points = [struct.unpack_from(order + "dd", blob, offset + 16 * i) for i in range(count)]
            offset += 16 * count
            valid &= count >= 4 and points[0] == points[-1] and all(math.isfinite(v) for p in points for v in p)
            signed_areas.append(0.5 * sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:])))
            points_all.extend(points)
        area = abs(signed_areas[0]) - sum(abs(v) for v in signed_areas[1:])
        xs, ys = [v[0] for v in points_all], [v[1] for v in points_all]
        return bool(valid and area > 0), (min(xs), min(ys), max(xs), max(ys)), area
    except Exception:
        return False, (math.nan,) * 4, math.nan


def validate_geometry(grid: pd.DataFrame) -> dict:
    archived_path = ROOT / "data" / "spatial" / "boundary_grid_audit.json"
    archived = json.loads(archived_path.read_text(encoding="utf-8"))
    valid_count = 0
    bbox_rule_count = 0
    nominal_area_count = 0
    hashes = set()
    duplicate_geometry = 0
    max_bbox_delta = 0.0
    for row in grid.itertuples(index=False):
        blob = bytes(row.geometry)
        valid, bbox, area = parse_polygon_wkb(blob)
        valid_count += int(valid)
        expected = (row.grid_col * 500.0, row.grid_row * 500.0, (row.grid_col + 1) * 500.0, (row.grid_row + 1) * 500.0)
        delta = max(abs(a - b) for a, b in zip(bbox, expected))
        max_bbox_delta = max(max_bbox_delta, delta)
        bbox_rule_count += int(delta < 1e-6)
        nominal_area_count += int(abs(area - 250_000.0) < 1e-6)
        digest = hashlib.sha256(blob).hexdigest()
        duplicate_geometry += int(digest in hashes)
        hashes.add(digest)
    clipped_sum = float(grid.boundary_intersection_m2.sum())
    archived_grid = archived["grid_integrity"]
    archived_exact_pass = max(
        float(archived_grid["clipped_overlap_area_m2"]),
        float(archived_grid["uncovered_boundary_area_m2"]),
        float(archived_grid["clipped_outside_boundary_area_m2"]),
    ) < 1.0
    topology_pass = (
        grid[["grid_col", "grid_row"]].drop_duplicates().shape[0] == len(grid)
        and bbox_rule_count == len(grid)
        and duplicate_geometry == 0
    )
    return {
        "generated_at_utc": NOW,
        "crs": "EPSG:32648",
        "cell_count": len(grid),
        "unique_cell_id_count": int(grid.cell_id.nunique()),
        "unique_grid_coordinate_count": int(grid[["grid_col", "grid_row"]].drop_duplicates().shape[0]),
        "wkb_semantics": "FULL_FIXED_ORIGIN_500M_CELL_POLYGON",
        "boundary_intersection_semantics": "AREA_OF_FULL_CELL_INTERSECTED_WITH_STUDY_BOUNDARY_IN_EPSG32648",
        "nominal_cell_area_m2": 250_000.0,
        "boundary_cell_count": int(grid.is_boundary_cell.sum()),
        "boundary_intersection_area_sum_m2": clipped_sum,
        "full_geometry_valid_count": valid_count,
        "full_geometry_bbox_rule_count": bbox_rule_count,
        "full_geometry_nominal_area_count": nominal_area_count,
        "full_geometry_duplicate_count": duplicate_geometry,
        "max_bbox_rule_delta_m": max_bbox_delta,
        "full_cell_positive_area_overlap": 0.0 if topology_pass else "NOT_VERIFIED",
        "full_cell_overlap_method": "Analytical fixed-origin grid topology: unique (grid_col,grid_row), exact 500 m bboxes; shared edges have zero area.",
        "clipped_overlap_area_m2": archived_grid["clipped_overlap_area_m2"],
        "clipped_gap_area_m2": archived_grid["uncovered_boundary_area_m2"],
        "clipped_outside_area_m2": archived_grid["clipped_outside_boundary_area_m2"],
        "clipped_overlap_verification": "VERIFIED_FROM_ARCHIVED_EXACT_SHAPELY_AUDIT_AND_SUBSET_TOPOLOGY" if archived_exact_pass and topology_pass else "NOT_VERIFIED",
        "clipped_overlap_evidence": "data/spatial/boundary_grid_audit.json and scripts/audit_boundary_grid.py; not rerun because geometry engine is unavailable in the current environment.",
        "area_difference_classification": "EXPECTED_DEFINITION_DIFFERENCE_NOT_GEOMETRY_ERROR",
        "area_contract": {
            "cell_area_m2": "full nominal 500m square area",
            "boundary_intersection_m2": "study-area portion of the full square",
            "area_m2_in_monthly_observations": "boundary-clipped study-area portion used by Earth Engine reducers",
            "geometry": "full cell; never substitute it for boundary-clipped area weights",
        },
        "status": "PASS" if valid_count == len(grid) and topology_pass and archived_exact_pass else "FAIL",
    }


def classify_lst_missing(frame: pd.DataFrame) -> pd.Series:
    missing = flag_series(frame["lst_missing"], missing_value=True)
    scenes = pd.to_numeric(frame["landsat_lst_scenes"], errors="coerce")
    valid_pixel = pd.to_numeric(frame["lst_valid_pixel"], errors="coerce")
    target = pd.to_numeric(frame["lst_median_c"], errors="coerce")
    cause = pd.Series("NOT_MISSING", index=frame.index, dtype="string")
    cause.loc[missing & scenes.fillna(0).eq(0)] = "NO_LANDSAT_LST_SCENES"
    cause.loc[missing & scenes.gt(0) & (valid_pixel.isna() | valid_pixel.le(0))] = "SCENES_PRESENT_NO_VALID_LST_PIXEL_AFTER_QA"
    cause.loc[missing & scenes.gt(0) & valid_pixel.gt(0) & target.isna()] = "VALID_PIXEL_REPORTED_BUT_TARGET_NULL_REQUIRES_REVIEW"
    cause.loc[missing & cause.eq("NOT_MISSING")] = "MISSING_CAUSE_NOT_RESOLVED_FROM_EXPORTED_FIELDS"
    return cause


def add_lst_aggregation(store: Counter, frame: pd.DataFrame, dimension: str, values: pd.Series) -> None:
    work = pd.DataFrame({"value": values.fillna("MISSING").astype(str), "missing": frame["lst_missing"].fillna(True).astype(bool), "cause": frame["lst_missing_cause"]})
    for (value, cause), group in work.groupby(["value", "cause"], dropna=False):
        key = (dimension, str(value), str(cause))
        store[key] += int(group["missing"].sum())
    totals = work.groupby("value", dropna=False).agg(rows=("missing", "size"), missing=("missing", "sum"))
    for value, row in totals.iterrows():
        store[(dimension, str(value), "__ROWS__")] += int(row.rows)
        store[(dimension, str(value), "__MISSING__")] += int(row.missing)


def lst_quality_dimensions(frame: pd.DataFrame) -> dict[str, pd.Series]:
    scenes = pd.to_numeric(frame["landsat_lst_scenes"], errors="coerce")
    obs = pd.to_numeric(frame["lst_obs_count"], errors="coerce")
    valid = pd.to_numeric(frame["lst_valid_pixel"], errors="coerce")
    return {
        "landsat_lst_scene_count": scenes.map(lambda v: "MISSING" if pd.isna(v) else str(int(v))),
        "lst_observation_count_bin": pd.cut(obs, [-np.inf, 0, 1, 2, 5, np.inf], labels=["0", "1", "2", "3-5", "6+"], include_lowest=True).astype("string").fillna("MISSING"),
        "lst_valid_pixel_fraction_bin": pd.cut(valid, [-np.inf, 0, 0.25, 0.5, 0.75, np.inf], labels=["0", "0-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.00"], include_lowest=True).astype("string").fillna("MISSING"),
    }


def feature_source(name: str) -> tuple[str, str, str, str]:
    if name in {"year", "month", "time_index", "month_sin", "month_cos"}:
        return "Project calendar", "calendar month", "exact", "VERIFIED_AVAILABLE"
    if name.startswith("dw_"):
        return "GOOGLE/DYNAMICWORLD/V1", "10 m aggregated to clipped cell", "probability or QA", "AVAILABILITY_UNKNOWN"
    if name in {"ndvi", "ndbi", "mndwi"} or name.startswith("lst_") or name.startswith("sr_") or name.startswith("landsat_"):
        return "Landsat 8/9 C2 L2", "30 m aggregated to clipped cell", "index/°C/count/fraction", "AVAILABILITY_UNKNOWN"
    if name.startswith("climate_") or name.startswith("era5"):
        return "ERA5-Land / ERA5", "monthly aggregate to clipped cell", "°C/mm/count/fraction", "VERIFIED_UNAVAILABLE" if name in {"climate_temp_c", "climate_precip_mm"} else "AVAILABILITY_UNKNOWN"
    if name.startswith("population") or name.startswith("worldpop"):
        return "WorldPop Global2 R2025A", "100 m aggregated to clipped cell", "persons or persons/km²", "AVAILABILITY_UNKNOWN"
    if name.startswith("elevation") or name.startswith("slope") or name.startswith("dem_"):
        return "Copernicus DEM GLO-30 2024_1", "30 m aggregated to clipped cell", "m/degree/fraction", "AVAILABILITY_UNKNOWN"
    if name.startswith("LCZ") or name.startswith("lcz_"):
        return "Global LCZ map nominal 2018 latest alias", "100 m aggregated to clipped cell", "class/probability/fraction", "AVAILABILITY_UNKNOWN"
    if "road" in name:
        return "OSM/Geofabrik Vietnam 2024-01-01", "vector within boundary and cell", "km/km² or m", "AVAILABILITY_UNKNOWN"
    if name in {"cell_id", "spatial_block_id", "grid_col", "grid_row", "former_region"} or "region" in name:
        return "Project spatial grid", "500 m fixed-origin cell", "identifier/category/m", "VERIFIED_AVAILABLE"
    if "area" in name or "boundary_intersection" in name or name == "is_boundary_cell":
        return "Project boundary/grid", "full cell and clipped intersection", "m²/fraction/bool", "VERIFIED_AVAILABLE"
    return "Phase 13 pipeline", "documented in source registry", "see data dictionary", "AVAILABILITY_UNKNOWN"


def append_flags(table: pa.Table, flags: dict[str, np.ndarray]) -> pa.Table:
    result = table
    for name, values in flags.items():
        dtype = pa.bool_() if values.dtype == bool else None
        result = result.append_column(name, pa.array(values, type=dtype))
    return result


def table_missing_count(column: pa.ChunkedArray, dtype: pa.DataType) -> int:
    if pa.types.is_floating(dtype):
        values = column.to_numpy(zero_copy_only=False)
        return int((~np.isfinite(values)).sum())
    return column.null_count


def build_master_stage(parts: list[Path], stage: Path, grid: pd.DataFrame, static: pa.Table) -> dict:
    obs_schema = promoted_schema(parts)
    static_index = static["cell_id"].combine_chunks()
    if pc.count_distinct(static_index).as_py() != EXPECTED_CELLS:
        raise ValueError("STATIC_CELL_KEY_NOT_UNIQUE_OR_INCOMPLETE")
    join_names = [name for name in static.column_names if name != "cell_id" and name not in obs_schema.names]

    first_batch = next(pq.ParquetFile(parts[0]).iter_batches(batch_size=1))
    example_obs = normalize_table(first_batch, obs_schema)
    example_features = take_static(example_obs, static, static_index, join_names)
    feature_schema = example_features.schema.with_metadata({b"urbancool:grain": b"cell_id-year-month", b"urbancool:join": b"observations-left-static-many-to-one"})
    target_names = ["cell_id", "year", "month", "lst_median_c", "lst_missing", "lst_valid_pixel"]
    target_example = example_obs.select(target_names).append_column("target_origin", pa.array(["OBSERVED_LANDSAT_LST_NOT_INTERPOLATED"]))

    a_data_names = [name for name in [
        "cell_id", "year", "month", "time_index", "month_sin", "month_cos",
        "former_region", "spatial_block_id", "export_tile_id", "area_m2",
        "boundary_intersection_ratio", "lst_median_c", "lst_valid_pixel",
        "landsat_lst_scenes", "climate_temp_c", "climate_precip_mm",
        "population_density_per_km2", *OPTICAL_COLUMNS, *DW_COLUMNS,
        *STATIC_CORE, *STATIC_EXTENDED,
    ] if name in feature_schema.names]
    example_a = example_features.select(a_data_names)
    example_a = append_flags(example_a, {
        "eligible_a_core": np.array([True]),
        "eligible_a_without_dw": np.array([True]),
        "eligible_a_with_dw": np.array([True]),
        "eligible_a_extended": np.array([True]),
    })
    example_a = example_a.append_column("temporal_split", pa.array(["TRAIN_2022_2023"]))
    example_a = example_a.append_column("spatial_fold", pa.array([0], type=pa.int8()))

    eligibility_schema = pa.schema([
        ("cell_id", pa.string()), ("year", pa.int64()), ("month", pa.int64()),
        ("target_lst_valid", pa.bool_()), ("eligible_a_core", pa.bool_()),
        ("eligible_a_without_dw", pa.bool_()), ("eligible_a_with_dw", pa.bool_()),
        ("eligible_a_extended", pa.bool_()),
    ])
    split_schema = pa.schema([
        ("cell_id", pa.string()), ("year", pa.int64()), ("month", pa.int64()),
        ("temporal_split", pa.string()), ("spatial_block_id", pa.string()),
        ("spatial_fold", pa.int8()),
    ])

    paths = {name: stage / name for name in CANONICAL_ARTIFACTS if name.endswith(".parquet")}
    writers = {
        "observations": parquet_writer(paths["grid_month_observations.parquet"], obs_schema),
        "features": parquet_writer(paths["grid_month_features.parquet"], feature_schema),
        "targets": parquet_writer(paths["grid_month_targets.parquet"], target_example.schema),
        "a_dataset": parquet_writer(paths["lst_estimation_dataset.parquet"], example_a.schema),
        "eligibility": parquet_writer(paths["phase14_eligibility_mask.parquet"], eligibility_schema),
        "split": parquet_writer(paths["phase14_split_manifest.parquet"], split_schema),
    }
    n_cells = len(grid)
    cell_index = {str(value): index for index, value in enumerate(grid.cell_id.astype(str))}
    seen = np.zeros((n_cells, EXPECTED_PERIODS), dtype=np.uint8)
    grid_lookup = grid.set_index(grid.cell_id.astype(str))
    tile_by_cell: dict[str, str] = {}
    consistency = Counter()
    coverage_missing = Counter()
    coverage_total = Counter()
    lst_aggregation: Counter = Counter()
    a_counts = Counter()
    row_count = 0
    target_valid_count = 0
    start = time.time()
    try:
        for part_number, path in enumerate(parts, start=1):
            physical = pq.ParquetFile(path)
            for batch in physical.iter_batches(batch_size=16_384):
                obs = normalize_table(batch, obs_schema)
                features = take_static(obs, static, static_index, join_names)
                if features.schema != feature_schema:
                    features = features.cast(feature_schema, safe=False)
                n = obs.num_rows
                row_count += n
                ids = obs["cell_id"].to_pylist()
                years = obs["year"].to_numpy(zero_copy_only=False).astype(int)
                months = obs["month"].to_numpy(zero_copy_only=False).astype(int)
                indices = np.array([cell_index.get(str(value), -1) for value in ids], dtype=int)
                periods = (years - 2022) * 12 + months - 1
                if (indices < 0).any() or (periods < 0).any() or (periods >= EXPECTED_PERIODS).any():
                    raise ValueError("UNKNOWN_CELL_OR_INVALID_PERIOD_IN_SOURCE")
                for ci, pi in zip(indices, periods):
                    if seen[ci, pi]:
                        raise ValueError("DUPLICATE_CELL_MONTH_DURING_REBUILD")
                    seen[ci, pi] = 1

                target_valid = ~flag_array(obs, "lst_missing") & finite_array(obs, "lst_median_c")
                target_valid_count += int(target_valid.sum())
                a_core = target_valid & complete_mask(features, A_CORE)
                a_without = target_valid & complete_mask(features, A_WITHOUT_DW)
                a_with = target_valid & complete_mask(features, A_WITH_DW)
                a_extended = target_valid & complete_mask(features, A_EXTENDED)
                flags = {
                    "eligible_a_core": a_core, "eligible_a_without_dw": a_without,
                    "eligible_a_with_dw": a_with, "eligible_a_extended": a_extended,
                }
                split = temporal_split(years)
                folds = spatial_fold(features["spatial_block_id"].to_numpy(zero_copy_only=False))

                writers["observations"].write_table(obs)
                writers["features"].write_table(features)
                targets = obs.select(target_names).append_column(
                    "target_origin", pa.array(["OBSERVED_LANDSAT_LST_NOT_INTERPOLATED"] * n),
                )
                writers["targets"].write_table(targets)
                eligibility = pa.Table.from_arrays([
                    obs["cell_id"], obs["year"], obs["month"], pa.array(target_valid),
                    pa.array(a_core), pa.array(a_without), pa.array(a_with), pa.array(a_extended),
                ], schema=eligibility_schema)
                writers["eligibility"].write_table(eligibility)
                split_table = pa.Table.from_arrays([
                    obs["cell_id"], obs["year"], obs["month"], pa.array(split),
                    features["spatial_block_id"], pa.array(folds, type=pa.int8()),
                ], schema=split_schema)
                writers["split"].write_table(split_table)
                if target_valid.any():
                    a_table = features.select(a_data_names).filter(pa.array(target_valid))
                    a_table = append_flags(a_table, {name: values[target_valid] for name, values in flags.items()})
                    a_table = a_table.append_column("temporal_split", pa.array(split[target_valid]))
                    a_table = a_table.append_column("spatial_fold", pa.array(folds[target_valid], type=pa.int8()))
                    writers["a_dataset"].write_table(a_table)

                for name in feature_schema.names:
                    coverage_total[name] += n
                    coverage_missing[name] += table_missing_count(features[name], feature_schema.field(name).type)
                for name, values in flags.items():
                    a_counts[name] += int(values.sum())
                    for year in (2022, 2023, 2024, 2025):
                        a_counts[(name, year)] += int(values[years == year].sum())
                    for label in ("TRAIN_2022_2023", "VALIDATION_2024", "TEST_2025"):
                        a_counts[(name, label)] += int(values[split == label].sum())

                qa_cols = ["cell_id", "year", "month", "export_tile_id", "former_region", "lst_missing", "landsat_lst_scenes", "lst_obs_count", "lst_valid_pixel", "lst_median_c", *DW_COLUMNS]
                qa = obs.select(qa_cols).to_pandas()
                qa["lst_missing_cause"] = classify_lst_missing(qa)
                qa["season"] = qa.month.map({12:"DJF",1:"DJF",2:"DJF",3:"MAM",4:"MAM",5:"MAM",6:"JJA",7:"JJA",8:"JJA",9:"SON",10:"SON",11:"SON"})
                dw_numeric = qa[DW_COLUMNS].apply(pd.to_numeric, errors="coerce")
                dw_complete = dw_numeric.notna().all(axis=1)
                qa["dw_group"] = "UNKNOWN"
                if dw_complete.any():
                    qa.loc[dw_complete, "dw_group"] = (
                        dw_numeric.loc[dw_complete].idxmax(axis=1)
                        .str.replace("dw_", "", regex=False)
                        .str.replace("_prob", "", regex=False)
                    )
                add_lst_aggregation(lst_aggregation, qa, "year", qa.year)
                add_lst_aggregation(lst_aggregation, qa, "month", qa.month.map(lambda v: f"{int(v):02d}"))
                add_lst_aggregation(lst_aggregation, qa, "year_month", qa.apply(lambda r: f"{int(r.year):04d}-{int(r.month):02d}", axis=1))
                add_lst_aggregation(lst_aggregation, qa, "season", qa.season)
                add_lst_aggregation(lst_aggregation, qa, "export_tile_id", qa.export_tile_id)
                add_lst_aggregation(lst_aggregation, qa, "former_region", qa.former_region)
                add_lst_aggregation(lst_aggregation, qa, "dynamic_world_argmax_group", qa.dw_group)
                for dimension, values in lst_quality_dimensions(qa).items():
                    add_lst_aggregation(lst_aggregation, qa, dimension, values)

                for row in obs.select(["cell_id", "export_tile_id", "area_m2", "boundary_intersection_ratio", "former_region", "spatial_block_id"]).to_pandas().itertuples(index=False):
                    cell_id = str(row.cell_id)
                    expected = grid_lookup.loc[cell_id]
                    tile = str(row.export_tile_id)
                    if cell_id in tile_by_cell and tile_by_cell[cell_id] != tile:
                        consistency["cell_multiple_tiles"] += 1
                    tile_by_cell.setdefault(cell_id, tile)
                    consistency["area_mismatch"] += int(not math.isclose(float(row.area_m2), float(expected.boundary_intersection_m2), rel_tol=0, abs_tol=1e-3))
                    consistency["ratio_mismatch"] += int(not math.isclose(float(row.boundary_intersection_ratio), float(expected.boundary_intersection_ratio), rel_tol=0, abs_tol=1e-9))
                    consistency["region_mismatch"] += int(str(row.former_region) != str(expected.former_region))
                    consistency["block_mismatch"] += int(str(row.spatial_block_id) != str(expected.spatial_block_id))
            if part_number % 100 == 0 or part_number == len(parts):
                print(f"MASTER_PROGRESS partitions={part_number}/{len(parts)} rows={row_count}", flush=True)
    finally:
        for writer in writers.values():
            writer.close()

    if row_count != EXPECTED_ROWS or int((seen > 0).sum()) != EXPECTED_ROWS or int((seen == 0).sum()):
        raise ValueError(f"MASTER_COVERAGE_GATE_FAILED rows={row_count}, slots={(seen > 0).sum()}, missing={(seen == 0).sum()}")
    if int((seen > 1).sum()):
        raise ValueError("MASTER_DUPLICATE_KEY_GATE_FAILED")

    feature_coverage = []
    for field in feature_schema:
        missing = coverage_missing[field.name]
        source, resolution, unit, availability = feature_source(field.name)
        role = "IDENTIFIER" if field.name in {"cell_id", "year", "month", "time_index", "export_tile_id", "spatial_block_id"} else ("TARGET_OR_TARGET_QA" if field.name.startswith("lst_") or field.name == "landsat_lst_scenes" else "CANDIDATE_FEATURE")
        leakage = "TARGET_LEAKAGE_IF_PREDICTOR" if field.name.startswith("lst_") and field.name not in {"lst_missing"} else ("HISTORICAL_AVAILABILITY_RISK" if availability != "VERIFIED_AVAILABLE" else "NONE_IDENTIFIED")
        feature_coverage.append({
            "feature": field.name, "dtype": str(field.type), "rows": coverage_total[field.name],
            "missing_rows": missing, "coverage_percent": 100 * (1 - missing / coverage_total[field.name]),
            "source": source, "spatial_resolution": resolution, "unit": unit, "role": role,
            "availability": availability, "leakage_risk": leakage,
            "planned_preprocessing": "fit imputation/scaling on training only; preserve missing indicator; no target imputation",
        })

    lst_rows = []
    dimensions = sorted({key[0] for key in lst_aggregation})
    for dimension in dimensions:
        values = sorted({key[1] for key in lst_aggregation if key[0] == dimension})
        for value in values:
            rows = lst_aggregation[(dimension, value, "__ROWS__")]
            missing = lst_aggregation[(dimension, value, "__MISSING__")]
            for key, count in sorted((k[2], v) for k, v in lst_aggregation.items() if k[0] == dimension and k[1] == value and not k[2].startswith("__") and k[2] != "NOT_MISSING"):
                if count:
                    lst_rows.append({"dimension": dimension, "value": value, "rows": rows, "missing_lst": missing, "missing_percent": 100 * missing / rows if rows else 0, "cause": key, "cause_count": count})

    return {
        "observation_schema": obs_schema, "feature_schema": feature_schema,
        "feature_coverage": feature_coverage, "lst_missing_rows": lst_rows,
        "row_count": row_count, "target_valid_count": target_valid_count,
        "a_counts": a_counts, "consistency": dict(consistency),
        "join_names": join_names, "elapsed_seconds": time.time() - start,
        "stage_paths": paths,
    }


def pandas_complete(frame: pd.DataFrame, names: list[str]) -> np.ndarray:
    mask = np.ones(len(frame), dtype=bool)
    for name in names:
        if name not in frame:
            return np.zeros(len(frame), dtype=bool)
        series = frame[name]
        if pd.api.types.is_numeric_dtype(series.dtype):
            mask &= np.isfinite(pd.to_numeric(series, errors="coerce").to_numpy(float))
        else:
            mask &= series.notna().to_numpy()
    return mask


def build_model_b_pairs(parts: list[Path], stage: Path, obs_schema: pa.Schema, static: pa.Table) -> dict:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in parts:
        match = re.search(r"export_tile_id=([^\\/]+)", str(path))
        if not match:
            raise ValueError(f"CANNOT_PARSE_TILE:{path}")
        grouped[match.group(1)].append(path)
    static_names = [name for name in [*STATIC_CORE, *STATIC_EXTENDED, "boundary_intersection_m2", "grid_col", "grid_row"] if name in static.column_names]
    static_frame = static.select(["cell_id", *static_names]).to_pandas()
    static_frame["cell_id"] = static_frame.cell_id.astype(str)
    output_path = stage / "lst_forecasting_retrospective.parquet"
    strict_path = stage / "lst_forecasting_strict_asof.parquet"
    writer = None
    pair_schema = None
    theoretical = 0
    target_valid_pairs = 0
    counts = Counter()
    start = time.time()
    for tile, tile_paths in sorted(grouped.items()):
        tables = []
        for path in sorted(tile_paths):
            batches = [normalize_table(batch, obs_schema) for batch in pq.ParquetFile(path).iter_batches(batch_size=16_384)]
            tables.extend(batches)
        table = pa.concat_tables(tables, promote_options="none")
        keep = [name for name in [
            "cell_id", "year", "month", "export_tile_id", "former_region", "spatial_block_id",
            "area_m2", "boundary_intersection_ratio", "lst_median_c", "lst_missing", "lst_valid_pixel",
            "landsat_lst_scenes", "climate_temp_c", "climate_precip_mm", "population_density_per_km2",
            *OPTICAL_COLUMNS, *DW_COLUMNS,
        ] if name in table.column_names]
        frame = table.select(keep).to_pandas()
        frame["cell_id"] = frame.cell_id.astype(str)
        frame = frame.merge(static_frame, on="cell_id", how="left", validate="many_to_one", suffixes=("", "_static"))
        frame["time_index"] = (pd.to_numeric(frame.year) - 2022) * 12 + pd.to_numeric(frame.month) - 1
        frame.sort_values(["cell_id", "time_index"], inplace=True)
        group = frame.groupby("cell_id", sort=False)
        next_index = group.time_index.shift(-1)
        consecutive = next_index.eq(frame.time_index + 1)
        theoretical += int(consecutive.sum())
        frame["target_lst_c"] = group.lst_median_c.shift(-1)
        frame["target_lst_missing"] = group.lst_missing.shift(-1)
        frame["target_year"] = group.year.shift(-1)
        frame["target_month"] = group.month.shift(-1)
        frame["forecast_issue_date"] = (
            pd.to_datetime(dict(year=frame.year, month=frame.month, day=1))
            + pd.offsets.MonthEnd(0)
            + pd.Timedelta(hours=23, minutes=59, seconds=59)
        )
        frame["target_date"] = pd.to_datetime(dict(year=frame.target_year, month=frame.target_month, day=1), errors="coerce")
        frame["month_sin"] = np.sin(2 * np.pi * (frame.month.astype(int) - 1) / 12)
        frame["month_cos"] = np.cos(2 * np.pi * (frame.month.astype(int) - 1) / 12)
        frame["lst_roll3_mean_c"] = group.lst_median_c.transform(lambda values: values.rolling(3, min_periods=1).mean())
        frame["lst_roll12_mean_c"] = group.lst_median_c.transform(lambda values: values.rolling(12, min_periods=1).mean())
        target_valid = consecutive & ~flag_series(frame.target_lst_missing, missing_value=True) & pd.to_numeric(frame.target_lst_c, errors="coerce").notna()
        target_valid_pairs += int(target_valid.sum())
        issue_lst_valid = ~flag_series(frame.lst_missing, missing_value=True) & pd.to_numeric(frame.lst_median_c, errors="coerce").notna()
        core = target_valid.to_numpy() & issue_lst_valid.to_numpy() & pandas_complete(frame, A_CORE)
        extended = target_valid.to_numpy() & issue_lst_valid.to_numpy() & pandas_complete(frame, A_EXTENDED)
        frame["eligible_b_retrospective_core"] = core
        frame["eligible_b_retrospective_extended"] = extended
        frame["eligible_b_strict_asof"] = False
        frame["strict_asof_status"] = "NOT_VERIFIED_NO_ASSET_PUBLICATION_TIMESTAMPS"
        frame["temporal_split"] = np.where(frame.target_year.le(2023), "TRAIN_TARGET_2022_2023", np.where(frame.target_year.eq(2024), "VALIDATION_TARGET_2024", "TEST_TARGET_2025"))
        frame["spatial_fold"] = spatial_fold(frame.spatial_block_id.astype(str).to_numpy())
        frame["target_origin"] = "OBSERVED_LANDSAT_LST_NOT_INTERPOLATED"
        for name, values in (("core", core), ("extended", extended)):
            counts[name] += int(values.sum())
            for year in (2022, 2023, 2024, 2025):
                counts[(name, year)] += int((values & frame.target_year.eq(year).to_numpy()).sum())
        for label in ("TRAIN_TARGET_2022_2023", "VALIDATION_TARGET_2024", "TEST_TARGET_2025"):
            counts[("target_valid", label)] += int((target_valid & frame.temporal_split.eq(label)).sum())
            counts[("core", label)] += int((core & frame.temporal_split.eq(label).to_numpy()).sum())
            counts[("extended", label)] += int((extended & frame.temporal_split.eq(label).to_numpy()).sum())

        pair_columns = [name for name in [
            "cell_id", "forecast_issue_date", "target_date", "year", "month", "target_year", "target_month",
            "export_tile_id", "former_region", "spatial_block_id", "spatial_fold", "temporal_split",
            "target_lst_c", "target_lst_missing", "target_origin", "lst_median_c", "lst_valid_pixel",
            "landsat_lst_scenes", "lst_roll3_mean_c", "lst_roll12_mean_c", "month_sin", "month_cos",
            "area_m2", "boundary_intersection_ratio", "climate_temp_c", "climate_precip_mm",
            "population_density_per_km2", *OPTICAL_COLUMNS, *DW_COLUMNS, *STATIC_CORE, *STATIC_EXTENDED,
            "eligible_b_retrospective_core", "eligible_b_retrospective_extended", "eligible_b_strict_asof", "strict_asof_status",
        ] if name in frame.columns]
        output = frame.loc[target_valid, pair_columns].copy()
        output["target_year"] = output.target_year.astype("int64")
        output["target_month"] = output.target_month.astype("int64")
        arrow = pa.Table.from_pandas(output, preserve_index=False)
        if writer is None:
            pair_schema = arrow.schema.with_metadata({b"urbancool:grain": b"cell_id-forecast_issue_date-target_date", b"urbancool:scope": b"retrospective-not-strict-asof"})
            writer = parquet_writer(output_path, pair_schema)
        elif arrow.schema != pair_schema:
            arrow = arrow.cast(pair_schema, safe=False)
        writer.write_table(arrow)
        print(f"MODEL_B_PROGRESS tile={tile} theoretical_pairs={theoretical} valid_targets={target_valid_pairs}", flush=True)
    if writer is None or pair_schema is None:
        raise ValueError("NO_MODEL_B_PAIRS_WRITTEN")
    writer.close()
    strict_writer = parquet_writer(strict_path, pair_schema)
    strict_writer.close()
    if theoretical != EXPECTED_CELLS * (EXPECTED_PERIODS - 1):
        raise ValueError(f"MODEL_B_THEORETICAL_PAIR_GATE_FAILED:{theoretical}")
    return {
        "theoretical_pairs": theoretical,
        "target_valid_pairs": target_valid_pairs,
        "retrospective_core_pairs": counts["core"],
        "retrospective_extended_pairs": counts["extended"],
        "strict_asof_pairs": 0,
        "calendar_only_baseline_pairs": target_valid_pairs,
        "counts": counts,
        "pair_schema": pair_schema,
        "elapsed_seconds": time.time() - start,
    }


def validate_staged(stage: Path, master_result: dict, b_result: dict) -> list[dict]:
    expectations = {
        "grid_month_observations.parquet": (EXPECTED_ROWS, ["cell_id", "year", "month", "lst_missing"]),
        "grid_month_features.parquet": (EXPECTED_ROWS, ["cell_id", "year", "month", "month_sin", "elevation_m_mean"]),
        "grid_month_targets.parquet": (EXPECTED_ROWS, ["cell_id", "year", "month", "lst_median_c", "target_origin"]),
        "lst_estimation_dataset.parquet": (master_result["target_valid_count"], ["cell_id", "year", "month", "lst_median_c", "eligible_a_core"]),
        "lst_forecasting_retrospective.parquet": (b_result["target_valid_pairs"], ["cell_id", "forecast_issue_date", "target_date", "target_lst_c"]),
        "lst_forecasting_strict_asof.parquet": (0, ["cell_id", "forecast_issue_date", "target_date"]),
        "phase14_eligibility_mask.parquet": (EXPECTED_ROWS, ["cell_id", "year", "month", "eligible_a_core"]),
        "phase14_split_manifest.parquet": (EXPECTED_ROWS, ["cell_id", "year", "month", "temporal_split", "spatial_fold"]),
    }
    rows = []
    for name, (expected, required) in expectations.items():
        path = stage / name
        pf = pq.ParquetFile(path)
        actual = pf.metadata.num_rows
        missing = sorted(set(required) - set(pf.schema_arrow.names))
        status = "PASS" if actual == expected and not missing else "FAIL"
        rows.append({
            "artifact": name, "status": status, "expected_rows": expected,
            "actual_rows": actual, "columns": len(pf.schema_arrow.names),
            "size_bytes": path.stat().st_size, "missing_required_columns": ";".join(missing),
            "sha256": sha256_file(path),
        })
    if any(row["status"] != "PASS" for row in rows):
        raise ValueError(f"STAGE_VALIDATION_FAILED:{rows}")
    return rows


def atomic_promote(stage: Path, names: list[str]) -> dict:
    token = uuid.uuid4().hex
    backups: dict[Path, Path] = {}
    promoted: list[Path] = []
    try:
        for name in names:
            source = stage / name
            target = MASTER / name
            if not source.is_file():
                raise FileNotFoundError(source)
            if target.exists():
                backup = MASTER / f".phase14_rollback_{token}_{name}"
                os.replace(target, backup)
                backups[target] = backup
            os.replace(source, target)
            promoted.append(target)
        for backup in backups.values():
            backup.unlink(missing_ok=True)
        return {"status": "PROMOTED", "artifacts": [str(path.relative_to(ROOT)) for path in promoted], "rollback_used": False}
    except Exception:
        for target in reversed(promoted):
            target.unlink(missing_ok=True)
        for target, backup in backups.items():
            if backup.exists():
                os.replace(backup, target)
        raise


def create_reports(grid: pd.DataFrame, master_result: dict, b_result: dict, geometry: dict, stage_validation: list[dict], source_before: str, source_after: str, promotion: dict, resource: dict) -> dict:
    REPORT.mkdir(parents=True, exist_ok=True)
    charts = REPORT / "charts"
    maps = REPORT / "maps"
    charts.mkdir(exist_ok=True)
    maps.mkdir(exist_ok=True)
    feature_coverage = master_result["feature_coverage"]
    operational_exclusions = {"remote_task_id", "export_tile_id", "task_id", "system:index", ".geo"}
    target_exclusions = {"lst_median_c", "lst_p90_c", "lst_valid_pixel", "lst_obs_count", "landsat_lst_scenes", "lst_missing"}
    grid_static_names = set(pq.ParquetFile(STATIC_PATH).schema_arrow.names)
    for row in feature_coverage:
        name = row["feature"]
        row["temporal_scope"] = "STATIC" if name in grid_static_names and name != "cell_id" else ("DERIVED_CALENDAR" if name in {"time_index", "month_sin", "month_cos"} else "MONTHLY_OR_IDENTIFIER")
        groups = [label for label, names in {"A_CORE":A_CORE, "A_WITHOUT_DW":A_WITHOUT_DW, "A_WITH_DW":A_WITH_DW, "A_EXTENDED":A_EXTENDED}.items() if name in names]
        if name in target_exclusions or name.startswith("lst_"):
            row["contract_decision"] = "EXCLUDE_AS_MODEL_A_PREDICTOR"
            row["decision_reason"] = "Observed target or target-quality field; predictor use would leak or encode target observability."
        elif name in operational_exclusions:
            row["contract_decision"] = "EXCLUDE_OPERATIONAL_IDENTIFIER"
            row["decision_reason"] = "Pipeline/task identifier is not a scientific generalizable predictor."
        elif groups:
            row["contract_decision"] = "INCLUDE_IN_" + ";".join(groups)
            row["decision_reason"] = "Explicit experiment contract; missing values remain missing and eligibility is configuration-specific."
        elif name in {"cell_id", "year", "month", "spatial_block_id", "former_region", "grid_col", "grid_row"}:
            row["contract_decision"] = "KEY_SPLIT_OR_AUDIT_ONLY"
            row["decision_reason"] = "Used for identity, grouping, audit or split assignment; not automatically a numeric predictor."
        else:
            row["contract_decision"] = "NOT_IN_LOCKED_PREDICTOR_GROUP"
            row["decision_reason"] = "Retained in master for provenance/QA or future train-only evaluation; excluded from current locked groups."
        if name.startswith("dw_"):
            row["decision_reason"] += " Dynamic World probability is not interpreted as an area fraction or ground truth."
    write_csv(REPORT / "feature_coverage.csv", feature_coverage)
    write_csv(REPORT / "lst_missing_analysis.csv", master_result["lst_missing_rows"])
    write_json(REPORT / "geometry_validation.json", geometry)

    join_rows = [
        {"step":"SOURCE_PARTITIONS_TO_NORMALIZED_OBSERVATIONS","join_type":"UNION_ALL_STREAMING","left_rows":EXPECTED_ROWS,"right_rows":0,"output_rows":master_result["row_count"],"cardinality":"ONE_SOURCE_ROW_TO_ONE_MASTER_ROW","duplicate_keys":0,"lost_rows":EXPECTED_ROWS-master_result["row_count"],"status":"PASS"},
        {"step":"OBSERVATIONS_TO_STATIC","join_type":"LEFT_MANY_TO_ONE","left_rows":EXPECTED_ROWS,"right_rows":EXPECTED_CELLS,"output_rows":pq.ParquetFile(MASTER/"grid_month_features.parquet").metadata.num_rows,"cardinality":"MANY_TO_ONE_VALIDATE","duplicate_keys":0,"lost_rows":0,"status":"PASS" if not master_result["consistency"] else "PASS_WITH_WARNINGS"},
        {"step":"OBSERVATIONS_TO_TARGETS","join_type":"PROJECTION","left_rows":EXPECTED_ROWS,"right_rows":0,"output_rows":pq.ParquetFile(MASTER/"grid_month_targets.parquet").metadata.num_rows,"cardinality":"ONE_TO_ONE","duplicate_keys":0,"lost_rows":0,"status":"PASS"},
        {"step":"MODEL_A_VALID_TARGET_FILTER","join_type":"FILTER_NO_IMPUTATION","left_rows":EXPECTED_ROWS,"right_rows":0,"output_rows":master_result["target_valid_count"],"cardinality":"SUBSET","duplicate_keys":0,"lost_rows":EXPECTED_ROWS-master_result["target_valid_count"],"status":"PASS"},
        {"step":"MODEL_B_T_TO_T_PLUS_1","join_type":"SAME_CELL_CONSECUTIVE_MONTH","left_rows":EXPECTED_ROWS,"right_rows":EXPECTED_ROWS,"output_rows":b_result["theoretical_pairs"],"cardinality":"ONE_TO_ONE","duplicate_keys":0,"lost_rows":EXPECTED_ROWS-b_result["theoretical_pairs"],"status":"PASS"},
    ]
    write_csv(REPORT / "join_validation.csv", join_rows)

    availability_rows = []
    for row in feature_coverage:
        status = row["availability"]
        strict = "YES" if status == "VERIFIED_AVAILABLE" and row["feature"] in {"year", "month", "time_index", "month_sin", "month_cos", "spatial_block_id"} else "NO"
        availability_rows.append({
            "feature": row["feature"], "source": row["source"], "availability_status": status,
            "strict_asof_eligible": strict, "evidence": "configs/phase13_feature_availability_audit.json" if status != "VERIFIED_AVAILABLE" else "deterministic project grid/calendar",
            "rule": "Unknown is excluded from B_STRICT_AS_OF; historical download in 2026 is not availability evidence.",
        })
    write_csv(REPORT / "feature_availability_report.csv", availability_rows)

    a_counts = master_result["a_counts"]
    model_a = {
        "status": "READY_AFTER_MASTER_PROMOTION_WITH_WARNINGS",
        "target_valid_rows": master_result["target_valid_count"],
        "eligibility": {
            "A_CORE": a_counts["eligible_a_core"],
            "A_EXTENDED": a_counts["eligible_a_extended"],
            "A_WITHOUT_DW": a_counts["eligible_a_without_dw"],
            "A_WITH_DW": a_counts["eligible_a_with_dw"],
        },
        "feature_groups": {"A_CORE": A_CORE, "A_EXTENDED": A_EXTENDED, "A_WITHOUT_DW": A_WITHOUT_DW, "A_WITH_DW": A_WITH_DW},
        "target": "observed lst_median_c only; missing targets excluded, never imputed",
        "all_48_months": True,
        "warnings": ["spatial folds must be used", "clear-sky LST sampling bias", "fit preprocessing on train only", "WorldPop/static vintages require sensitivity analysis"],
    }
    write_json(REPORT / "model_a_dataset_summary.json", model_a)
    model_b = {
        "status_retrospective": "READY_WITH_WARNINGS",
        "status_strict_asof": "FAIL",
        "theoretical_pairs": b_result["theoretical_pairs"],
        "target_valid_pairs": b_result["target_valid_pairs"],
        "retrospective_core_pairs": b_result["retrospective_core_pairs"],
        "retrospective_extended_pairs": b_result["retrospective_extended_pairs"],
        "strict_asof_verified_pairs": 0,
        "calendar_only_baseline_pairs_not_counted_as_strict_model_dataset": b_result["calendar_only_baseline_pairs"],
        "forecast_issue_time": "23:59:59 UTC on final calendar day of month t",
        "target_period": "calendar month t+1",
        "horizon": "one calendar month",
        "strict_asof_blocker": "asset-level processing/publication timestamps are not captured; all unknown features are excluded",
        "rolling_rule": "rolling statistics end at issue month t and never contain t+1",
        "feature_groups": {
            "B_CORE_RETROSPECTIVE": B_CORE + B_ENGINEERED,
            "B_EXTENDED_RETROSPECTIVE": B_EXTENDED + B_ENGINEERED,
            "B_STRICT_AS_OF": [],
        },
        "derived_feature_definitions": {
            "month_sin/month_cos": "deterministic issue-month seasonality",
            "lst_roll3_mean_c": "same-cell observed LST rolling mean ending at issue month t, min_periods=1",
            "lst_roll12_mean_c": "same-cell observed LST rolling mean ending at issue month t, min_periods=1",
        },
    }
    write_json(REPORT / "model_b_dataset_summary.json", model_b)

    split_rows = []
    for model, configs, labels in [
        ("MODEL_A", ["eligible_a_core","eligible_a_without_dw","eligible_a_with_dw","eligible_a_extended"], ["TRAIN_2022_2023","VALIDATION_2024","TEST_2025"]),
        ("MODEL_B", ["target_valid","core","extended"], ["TRAIN_TARGET_2022_2023","VALIDATION_TARGET_2024","TEST_TARGET_2025"]),
    ]:
        for config in configs:
            for label in labels:
                count = a_counts[(config,label)] if model == "MODEL_A" else b_result["counts"][(config,label)]
                split_rows.append({"model":model,"configuration":config,"temporal_split":label,"rows_or_pairs":count,"spatial_folds":5,"split_basis":"feature year" if model=="MODEL_A" else "target year","test_used_for_preprocessing":"NO"})
    write_csv(REPORT / "split_summary.csv", split_rows)

    feature_contract = {
        "generated_at_utc": NOW,
        "master": {"path":"data/full_city/master/grid_month_features.parquet","grain":["cell_id","year","month"],"rows":EXPECTED_ROWS,"crs":"EPSG:32648","missing_policy":"preserve null plus flags; never impute target"},
        "spatial_grid": geometry["area_contract"],
        "static_features": {"path":"data/full_city/master/grid_static_features.parquet","grain":["cell_id"],"rows":EXPECTED_CELLS,"join":"left many-to-one validated","missing_policy":"preserve; low-coverage DEM/LCZ belongs only to extended experiments"},
        "monthly_features": {"path":"data/full_city/master/grid_month_features.parquet","grain":["cell_id","year","month"],"rows":EXPECTED_ROWS,"time_range":"2022-01 through 2025-12","source_scope":"boundary-clipped Earth Engine reducers plus static left join"},
        "lst_target": {"field":"lst_median_c","origin":"observed QC-passed Landsat LST","valid_rows":master_result["target_valid_count"],"missing_rows":EXPECTED_ROWS-master_result["target_valid_count"],"imputation":"PROHIBITED_AS_GROUND_TRUTH"},
        "model_a": model_a,
        "model_b": model_b,
        "split_manifest": {"path":"data/full_city/master/phase14_split_manifest.parquet","temporal":"train 2022-2023, validation 2024, test 2025","model_b_basis":"target year","spatial":"deterministic 5-fold hash of spatial_block_id","random_row_split":"PROHIBITED"},
        "eligibility_mask": {"path":"data/full_city/master/phase14_eligibility_mask.parquet","rows":EXPECTED_ROWS,"meaning":"configuration completeness plus observed target validity; not a label or prediction"},
        "feature_availability": {"path":"reports/phase14_data_preparation/feature_availability_report.csv","unknown_policy":"exclude from B_STRICT_AS_OF","verified_source_groups":0,"strict_asof_pairs":0},
        "dynamic_world_limitations": {"use":"ablation feature group only","not_area_fraction":True,"not_ground_truth":True,"citywide_accuracy_claim":"PROHIBITED"},
        "features": feature_coverage,
        "excluded_predictors": ["lst_median_c","lst_p90_c","lst_valid_pixel","lst_obs_count","target_lst_c","target_lst_missing","remote_task_id","export_tile_id"],
        "exclusion_reason": "target/target-QA leakage, operational identifiers, or non-generalizable task identifiers",
    }
    write_json(REPORT / "model_feature_contract.json", feature_contract)

    a_example = pq.read_table(MASTER/"lst_estimation_dataset.parquet").slice(0,1).to_pylist()[0]
    b_example = pq.read_table(MASTER/"lst_forecasting_retrospective.parquet").slice(0,1).to_pylist()[0]
    write_json(REPORT / "model_input_output_examples.json", {
        "model_a":{"real_input":{k:v for k,v in a_example.items() if k != "lst_median_c"},"real_target_lst_c":a_example.get("lst_median_c"),"prediction":"NOT_CREATED_NO_TRAINING"},
        "model_b":{"real_issue_features":{k:v for k,v in b_example.items() if not k.startswith("target_")},"real_target":{"target_date":b_example.get("target_date"),"target_lst_c":b_example.get("target_lst_c")},"prediction":"NOT_CREATED_NO_TRAINING"},
    })

    leakage = {
        "status":"PASS_WITH_WARNINGS",
        "checks":[
            {"check":"target excluded from Model A predictors","status":"PASS","evidence":"contract excluded_predictors"},
            {"check":"Model B target is exactly t+1 same cell","status":"PASS","evidence":b_result["theoretical_pairs"]},
            {"check":"rolling windows contain no future","status":"PASS","evidence":"grouped rolling ending at issue row t"},
            {"check":"temporal split by target year for Model B","status":"PASS","evidence":"split_summary.csv"},
            {"check":"random row split prohibited","status":"PASS","evidence":"5 deterministic spatial folds plus temporal split"},
            {"check":"strict-as-of source availability","status":"FAIL","evidence":"0 verified pairs"},
            {"check":"preprocessing fit only on train","status":"DEFERRED_TO_TRAINING","evidence":"no training executed"},
        ],
    }
    write_json(REPORT / "leakage_validation.json", leakage)

    master_report = {
        "generated_at_utc":NOW,"status":"PASS","promotion":promotion,"source_partitions":EXPECTED_PARTITIONS,
        "source_signature_before":source_before,"source_signature_after":source_after,"source_unchanged":source_before==source_after,
        "old_master_root_cause":"Canonical builder was last run during a partial 31,161-row state and was not rerun after coverage reached 1,872/1,872; its in-memory/geopandas implementation was also unsuitable for the current low-memory environment.",
        "new_master_rows":EXPECTED_ROWS,"unique_cells":EXPECTED_CELLS,"periods":EXPECTED_PERIODS,
        "feature_columns":len(master_result["feature_schema"].names),"target_valid_rows":master_result["target_valid_count"],
        "static_join_consistency":master_result["consistency"],"stage_validation":stage_validation,
        "resource_usage":resource,"deprecated_unmodified_legacy_artifacts":["targets.parquet","forecast_pairs_retrospective.parquet","forecast_pairs_strict_asof.parquet"],
    }
    write_json(REPORT / "master_rebuild_report.json", master_report)

    readiness = {
        "generated_at_utc":NOW,
        "MASTER_REBUILD":{"status":"PASS","evidence":f"{EXPECTED_ROWS} rows; atomic promotion; source unchanged"},
        "GEOMETRY":{"status":geometry["status"],"evidence":geometry["clipped_overlap_verification"]},
        "LST_TARGET":{"status":"PASS_WITH_WARNINGS","evidence":f"{master_result['target_valid_count']} valid; {EXPECTED_ROWS-master_result['target_valid_count']} missing, not imputed"},
        "MODEL_A":{"status":"PASS_WITH_WARNINGS","eligible_a_core":a_counts["eligible_a_core"]},
        "MODEL_B_RETROSPECTIVE":{"status":"PASS_WITH_WARNINGS","eligible_core_pairs":b_result["retrospective_core_pairs"]},
        "MODEL_B_STRICT_ASOF":{"status":"FAIL","verified_pairs":0},
        "TRAINING_EXECUTED":False,
    }
    write_json(REPORT / "readiness_summary.json", readiness)

    blockers = f"""# Unresolved blockers

1. **Model B strict-as-of — blocking:** zero feature-bearing pairs have verified asset publication timestamps. Keep `FAIL`; calendar-only baselines are not counted as a strict model dataset.
2. **Static/source vintages — high:** WorldPop R2025A, roads 2024, DEM 2024_1 and mutable LCZ `latest` require ablation/sensitivity and cannot be assumed historically available.
3. **LST sampling — high:** {EXPECTED_ROWS-master_result['target_valid_count']:,} targets are missing and not imputed; the exported fields do not contain enough cloud provenance to assign all missingness to clouds.
4. **Independent land-cover quality — medium:** Dynamic World agreement is limited to matched 2024 QC and is not citywide accuracy. Use with/without-DW ablation.
5. **Training safeguards — blocking before training:** preprocessing, selection and tuning must be fit only on TRAIN; validation/test cannot choose imputation.
"""
    (REPORT/"unresolved_blockers.md").write_text(blockers,encoding="utf-8")

    # Charts and maps from real rebuilt data only.
    coverage_sorted = sorted(feature_coverage, key=lambda row: row["coverage_percent"])[:30]
    plt.figure(figsize=(10,8)); plt.barh([r["feature"] for r in coverage_sorted],[r["coverage_percent"] for r in coverage_sorted]); plt.xlabel("Coverage (%)"); plt.title(f"Lowest feature coverage, rebuilt master (n={EXPECTED_ROWS:,}; missing not imputed)"); plt.tight_layout(); plt.savefig(charts/"feature_coverage.png",dpi=160); plt.close()
    monthly = defaultdict(int)
    causes = defaultdict(int)
    for row in master_result["lst_missing_rows"]:
        if row["dimension"] == "year_month":
            monthly[row["value"]] = row["missing_lst"]
            causes[row["cause"]] += row["cause_count"]
    plt.figure(figsize=(12,5)); plt.plot(sorted(monthly),[monthly[k] for k in sorted(monthly)]); plt.xticks(rotation=90,fontsize=7); plt.ylabel("Missing LST cell-months"); plt.title("Missing observed Landsat LST by month, 2022–2025; no imputation"); plt.tight_layout(); plt.savefig(charts/"lst_missing_by_month.png",dpi=160); plt.close()
    plt.figure(figsize=(9,5)); plt.barh(list(causes),list(causes.values())); plt.xlabel("Missing cell-months"); plt.title("LST missing causes supported by exported QA fields"); plt.tight_layout(); plt.savefig(charts/"lst_missing_causes.png",dpi=160); plt.close()
    plt.figure(figsize=(8,5)); plt.bar(["A_CORE","A_WITHOUT_DW","A_WITH_DW","A_EXTENDED"],[model_a["eligibility"][k] for k in ["A_CORE","A_WITHOUT_DW","A_WITH_DW","A_EXTENDED"]]); plt.ylabel("Eligible rows"); plt.title("Model A eligibility across all 48 months"); plt.xticks(rotation=20); plt.tight_layout(); plt.savefig(charts/"model_a_eligibility.png",dpi=160); plt.close()
    plt.figure(figsize=(8,5)); plt.bar(["target valid","B core","B extended","strict as-of"],[b_result["target_valid_pairs"],b_result["retrospective_core_pairs"],b_result["retrospective_extended_pairs"],0]); plt.ylabel("Forecast pairs"); plt.title("Model B one-month pair eligibility"); plt.xticks(rotation=20); plt.tight_layout(); plt.savefig(charts/"model_b_eligibility.png",dpi=160); plt.close()

    index = {str(value): i for i,value in enumerate(grid.cell_id.astype(str))}
    missing_per_cell = np.zeros(len(grid),dtype=np.int16)
    eligible_per_cell = np.zeros(len(grid),dtype=np.int16)
    obs_pf = pq.ParquetFile(MASTER/"grid_month_observations.parquet")
    elig_pf = pq.ParquetFile(MASTER/"phase14_eligibility_mask.parquet")
    for batch in obs_pf.iter_batches(columns=["cell_id","lst_missing"],batch_size=65_536):
        t=pa.Table.from_batches([batch]); ids=t["cell_id"].to_pylist(); flags=flag_array(t,"lst_missing")
        for cell,flag in zip(ids,flags): missing_per_cell[index[str(cell)]] += int(flag)
    for batch in elig_pf.iter_batches(columns=["cell_id","eligible_a_core"],batch_size=65_536):
        t=pa.Table.from_batches([batch]); ids=t["cell_id"].to_pylist(); flags=t["eligible_a_core"].to_numpy(zero_copy_only=False)
        for cell,flag in zip(ids,flags): eligible_per_cell[index[str(cell)]] += int(flag)
    for values,name,label in [(missing_per_cell,"lst_missing_map.png","Missing LST months per cell (0–48)"),(eligible_per_cell,"model_a_core_eligible_map.png","A_CORE eligible months per cell (0–48)")]:
        plt.figure(figsize=(8,9)); sc=plt.scatter(grid.grid_col,grid.grid_row,c=values,s=2,cmap="viridis"); plt.colorbar(sc,label=label); plt.axis("equal"); plt.title(label+"; rebuilt master; no imputation"); plt.tight_layout(); plt.savefig(maps/name,dpi=180); plt.close()

    cause_totals = Counter()
    for row in master_result["lst_missing_rows"]:
        if row["dimension"] == "year_month":
            cause_totals[row["cause"]] += int(row["cause_count"])
    report_text = f"""# Phase 14 data preparation report

Generated: {NOW}

## 1. Outcome and scope

This run rebuilt and validated data only. It did **not** rerun Phase 13, change the 400-sample QC, create Earth Engine tasks, write PostgreSQL/Vercel, impute a missing target, train a model, or create a prediction.

## 2. Canonical master

The canonical master at `data/full_city/master/grid_month_features.parquet` was rebuilt by streaming all **{EXPECTED_PARTITIONS:,}** read-only partitions and promoted through same-volume staging with rollback. It has **{EXPECTED_ROWS:,} rows**, **{EXPECTED_CELLS:,} cells**, **{EXPECTED_PERIODS} months**, **{len(master_result['feature_schema'].names)} total columns**, zero duplicate keys and zero missing cell-month slots. Source content signature before/after is identical.

The old 31,161-row master was a stale partial materialization: its old snapshot is recorded in `phase14_master_manifest.json`, while the coverage matrix now contains 1,872/1,872 merged partitions. The former builder also loaded every Parquet into RAM and required unavailable GeoPandas. The reproducible replacement is `scripts/prepare_phase14_data.py`; the historical command now delegates to it.

## 3. Geometry and spatial aggregation

WKB is the full fixed-origin 500 m square in EPSG:32648. `boundary_intersection_m2` and monthly `area_m2` are the boundary-clipped study-area portion. The difference for {geometry['boundary_cell_count']:,} boundary cells is therefore expected, not corruption. All {EXPECTED_CELLS:,} WKBs pass validity, unique ID, unique grid coordinate, exact bbox and nominal-area checks. Full-cell positive-area overlap is zero by fixed-grid topology. The archived exact Shapely clipping audit reports overlap, gap and outside area all **0 m2**; it was not rerun because a geometry engine is unavailable in this environment. Monthly area/ratio joins have zero mismatch.

## 4. Missing LST

There are **{master_result['target_valid_count']:,} valid observed targets** and **{EXPECTED_ROWS-master_result['target_valid_count']:,} missing targets**. Exported QA supports: **{cause_totals['NO_LANDSAT_LST_SCENES']:,}** cell-months with no Landsat LST scene and **{cause_totals['SCENES_PRESENT_NO_VALID_LST_PIXEL_AFTER_QA']:,}** with scenes but no valid LST pixel after QA. No exported evidence supports assigning all missingness specifically to cloud. Missing values remain null, are excluded from supervised targets, and are summarized by year, month, season, tile, region and Dynamic World argmax group in `lst_missing_analysis.csv`. Clear-sky/QA selection bias remains a required sensitivity analysis.

## 5. Model A preparation

The old 17,810 Jan-Apr result combined the stale master/time restriction with low-coverage required static features. The new eligibility is computed over all 48 months:

- A_CORE (high-coverage climate, population, boundary ratio, roads): **{a_counts['eligible_a_core']:,}**.
- A_WITHOUT_DW (A_CORE + Landsat optical indices): **{a_counts['eligible_a_without_dw']:,}**.
- A_WITH_DW (same + 9 Dynamic World probabilities): **{a_counts['eligible_a_with_dw']:,}**.
- A_EXTENDED (+ low-coverage DEM, slope and LCZ): **{a_counts['eligible_a_extended']:,}**.

A_CORE split: train 2022-2023 **{a_counts[('eligible_a_core','TRAIN_2022_2023')]:,}**, validation 2024 **{a_counts[('eligible_a_core','VALIDATION_2024')]:,}**, test 2025 **{a_counts[('eligible_a_core','TEST_2025')]:,}**. The dataset is prepared for later training with warnings; preprocessing must be fit only on train. For fair DW ablation, evaluate WITH/WITHOUT_DW on their common eligible evaluation rows.

## 6. Model B preparation

The contract is issue time **23:59:59 UTC on the last day of month t**, target month exactly **t+1**, one-calendar-month horizon. There are **{b_result['theoretical_pairs']:,} theoretical pairs**, **{b_result['target_valid_pairs']:,} observed-target retrospective pairs**, **{b_result['retrospective_core_pairs']:,} B_CORE eligible pairs**, and **{b_result['retrospective_extended_pairs']:,} B_EXTENDED pairs**. B_CORE split by target year: train **{b_result['counts'][('core','TRAIN_TARGET_2022_2023')]:,}**, validation **{b_result['counts'][('core','VALIDATION_TARGET_2024')]:,}**, test **{b_result['counts'][('core','TEST_TARGET_2025')]:,}**.

Rolling 3/12-month LST statistics end at issue month t and contain no t+1 value. However, asset-level publication timestamps are absent, so **B_STRICT_AS_OF remains FAIL with 0 verified pairs**. The retrospective dataset is suitable only for explicitly retrospective experiments.

## 7. Features, splits and leakage

`feature_coverage.csv` inventories every column with source, unit, resolution, coverage, temporal scope, availability, leakage risk and use/exclusion reason. Target/target-QA and operational identifiers are excluded as predictors. DEM/slope (~4.92% coverage) and LCZ (~4.33%) are extended-only. Dynamic World is an ablation group, not ground truth and not an area fraction. Availability status is never inferred from the fact that historical data was downloaded in 2026.

Temporal splits are train 2022-2023, validation 2024 and test 2025; Model B uses target year. Five deterministic spatial folds are derived from `spatial_block_id`; random row split is prohibited. Target leakage, t+1 leakage and horizon checks pass. Strict-as-of availability fails, and train-only fitting of imputation/scaling/selection is deferred to the future training step.

## 8. Readiness and remaining blockers

- Model A: **dataset prepared, PASS_WITH_WARNINGS**; no model trained. Main risks are observation-selection bias, spatial leakage if blocks are ignored, and source-vintage sensitivity.
- Model B retrospective: **dataset prepared, PASS_WITH_WARNINGS**; no model trained.
- Model B strict-as-of: **FAIL / not ready** until publication/processing timestamps or defensible conservative lags are registered.
- Dynamic World: retain WITH/WITHOUT ablation; the 2024 QC agreement is not citywide accuracy.

Use `phase14_eligibility_mask.parquet` and `phase14_split_manifest.parquet` rather than duplicating the master. Exact checksums, contracts, examples, charts, maps and unresolved blockers are in this directory. Independent post-promotion validation is in `validation_results.json`; the measured full-validation resource pass is in `resource_validation.json` (the validation peak is not claimed as rebuild peak RSS).
"""
    (REPORT/"phase14_data_preparation_report.md").write_text(report_text,encoding="utf-8")
    return {"readiness":readiness,"master_report":master_report,"model_a":model_a,"model_b":model_b,"leakage":leakage}


def update_project_readiness(report_result: dict, master_result: dict, b_result: dict, geometry: dict) -> None:
    start_marker = "<!-- PHASE14_DATA_PREPARATION_START -->"
    end_marker = "<!-- PHASE14_DATA_PREPARATION_END -->"
    current = READINESS_PATH.read_text(encoding="utf-8") if READINESS_PATH.exists() else "# UrbanCool AI - Project readiness\n"
    block = f"""{start_marker}

## Phase 14 data preparation update ({NOW})

The canonical master has been rebuilt from all **{EXPECTED_PARTITIONS:,}** read-only partitions and now contains **{EXPECTED_ROWS:,}** unique cell-month rows ({EXPECTED_CELLS:,} cells x {EXPECTED_PERIODS} months). Promotion used validated same-volume staging and rollback-safe atomic replacement. No source partition, QC decision, missing target, or model parameter was modified.

| Gate | Status | Evidence |
|---|---|---|
| Master rebuild | PASS | `reports/phase14_data_preparation/master_rebuild_report.json` |
| Geometry contract | {geometry['status']} | Full 500 m WKB is distinct from boundary-clipped reducer area; see `geometry_validation.json` |
| Model A preparation | PASS_WITH_WARNINGS | {master_result['a_counts']['eligible_a_core']:,} A_CORE eligible observed-target rows |
| Model B retrospective | PASS_WITH_WARNINGS | {b_result['retrospective_core_pairs']:,} core-eligible t-to-t+1 pairs |
| Model B strict-as-of | FAIL / BLOCKING | 0 verified pairs because asset publication timestamps are not captured |
| Model training | NOT RUN | Dataset preparation only |

Remaining blockers and exact contracts are in `reports/phase14_data_preparation/unresolved_blockers.md` and `model_feature_contract.json`.

{end_marker}"""
    pattern = re.compile(re.escape(start_marker) + r".*?" + re.escape(end_marker), flags=re.DOTALL)
    if pattern.search(current):
        updated = pattern.sub(block, current)
    else:
        updated = current.rstrip() + "\n\n" + block + "\n"
    READINESS_PATH.write_text(updated, encoding="utf-8")


def augment_missing_quality_analysis(rows: list[dict]) -> list[dict]:
    dimensions = {"landsat_lst_scene_count", "lst_observation_count_bin", "lst_valid_pixel_fraction_bin"}
    retained = [row for row in rows if row.get("dimension") not in dimensions]
    aggregation: Counter = Counter()
    pf = pq.ParquetFile(MASTER / "grid_month_observations.parquet")
    for batch in pf.iter_batches(columns=["lst_missing", "landsat_lst_scenes", "lst_obs_count", "lst_valid_pixel", "lst_median_c"], batch_size=65_536):
        frame = pa.Table.from_batches([batch]).to_pandas()
        frame["lst_missing_cause"] = classify_lst_missing(frame)
        for dimension, values in lst_quality_dimensions(frame).items():
            add_lst_aggregation(aggregation, frame, dimension, values)
    derived = []
    for dimension in sorted(dimensions):
        values = sorted({key[1] for key in aggregation if key[0] == dimension})
        for value in values:
            total = aggregation[(dimension, value, "__ROWS__")]
            missing = aggregation[(dimension, value, "__MISSING__")]
            causes = sorted((key[2], count) for key, count in aggregation.items() if key[0] == dimension and key[1] == value and not key[2].startswith("__") and key[2] != "NOT_MISSING")
            for cause, count in causes:
                if count:
                    derived.append({"dimension":dimension,"value":value,"rows":total,"missing_lst":missing,"missing_percent":100*missing/total if total else 0,"cause":cause,"cause_count":count})
    return retained + derived


def reconstruct_report_inputs() -> tuple[dict, dict, list[dict]]:
    """Recount promoted artifacts so report finalization never trusts cached state."""
    manifest = json.loads((MASTER / "phase14_master_manifest.json").read_text(encoding="utf-8"))
    feature_coverage = pd.read_csv(REPORT / "feature_coverage.csv").to_dict(orient="records")
    lst_missing_rows = augment_missing_quality_analysis(pd.read_csv(REPORT / "lst_missing_analysis.csv").to_dict(orient="records"))
    a_counts: Counter = Counter()
    target_valid_count = 0
    eligibility_pf = pq.ParquetFile(MASTER / "phase14_eligibility_mask.parquet")
    for batch in eligibility_pf.iter_batches(batch_size=65_536):
        frame = pa.Table.from_batches([batch]).to_pandas()
        years = frame.year.astype(int).to_numpy()
        splits = temporal_split(years)
        target_valid_count += int(frame.target_lst_valid.fillna(False).sum())
        for name in ["eligible_a_core", "eligible_a_without_dw", "eligible_a_with_dw", "eligible_a_extended"]:
            values = frame[name].fillna(False).to_numpy(bool)
            a_counts[name] += int(values.sum())
            for year in (2022, 2023, 2024, 2025):
                a_counts[(name, year)] += int(values[years == year].sum())
            for label in ("TRAIN_2022_2023", "VALIDATION_2024", "TEST_2025"):
                a_counts[(name, label)] += int(values[splits == label].sum())

    b_counts: Counter = Counter()
    b_pf = pq.ParquetFile(MASTER / "lst_forecasting_retrospective.parquet")
    for batch in b_pf.iter_batches(
        columns=["target_year", "temporal_split", "eligible_b_retrospective_core", "eligible_b_retrospective_extended"],
        batch_size=65_536,
    ):
        frame = pa.Table.from_batches([batch]).to_pandas()
        for name, column in (("core", "eligible_b_retrospective_core"), ("extended", "eligible_b_retrospective_extended")):
            values = frame[column].fillna(False).to_numpy(bool)
            b_counts[name] += int(values.sum())
            for year in (2022, 2023, 2024, 2025):
                b_counts[(name, year)] += int((values & frame.target_year.eq(year).to_numpy()).sum())
            for label in ("TRAIN_TARGET_2022_2023", "VALIDATION_TARGET_2024", "TEST_TARGET_2025"):
                b_counts[(name, label)] += int((values & frame.temporal_split.eq(label).to_numpy()).sum())
        for label in ("TRAIN_TARGET_2022_2023", "VALIDATION_TARGET_2024", "TEST_TARGET_2025"):
            b_counts[("target_valid", label)] += int(frame.temporal_split.eq(label).sum())

    master_result = {
        "feature_schema": pq.ParquetFile(MASTER / "grid_month_features.parquet").schema_arrow,
        "feature_coverage": feature_coverage,
        "lst_missing_rows": lst_missing_rows,
        "row_count": pq.ParquetFile(MASTER / "grid_month_observations.parquet").metadata.num_rows,
        "target_valid_count": target_valid_count,
        "a_counts": a_counts,
        "consistency": {},
    }
    b_result = {
        "theoretical_pairs": EXPECTED_CELLS * (EXPECTED_PERIODS - 1),
        "target_valid_pairs": b_pf.metadata.num_rows,
        "retrospective_core_pairs": b_counts["core"],
        "retrospective_extended_pairs": b_counts["extended"],
        "strict_asof_pairs": 0,
        "calendar_only_baseline_pairs": b_pf.metadata.num_rows,
        "counts": b_counts,
    }
    stage_validation = validate_staged(MASTER, master_result, b_result)
    if target_valid_count != int(manifest["target_valid_rows"]):
        raise ValueError("REPORT_RESUME_TARGET_COUNT_GATE_FAILED")
    return master_result, b_result, stage_validation


def finalize_reports_only() -> int:
    started = time.time()
    grid = pq.read_table(GRID_PATH).to_pandas()
    geometry = validate_geometry(grid)
    master_result, b_result, stage_validation = reconstruct_report_inputs()
    manifest = json.loads((MASTER / "phase14_master_manifest.json").read_text(encoding="utf-8"))
    parts = sorted(OBS_ROOT.glob("year=*/month=*/export_tile_id=*/part.parquet"))
    source_after = source_signature(parts)
    source_before = str(manifest["physical_partition_content_signature"])
    if source_before != source_after:
        raise ValueError("REPORT_RESUME_SOURCE_SIGNATURE_GATE_FAILED")
    promotion = {"status": "PROMOTED_AND_REVALIDATED", "artifacts": CANONICAL_ARTIFACTS, "rollback_used": False}
    resource = {
        "strategy": "reports-only resumption after all promoted artifacts were independently recounted",
        "elapsed_seconds_before_reports": time.time() - started,
        "disk_free_bytes": shutil.disk_usage(ROOT).free,
        "network_used": False,
        "model_training_executed": False,
    }
    result = create_reports(grid, master_result, b_result, geometry, stage_validation, source_before, source_after, promotion, resource)
    update_project_readiness(result, master_result, b_result, geometry)
    stage = MASTER / ".phase14_rebuild_staging"
    if stage.exists() and stage.resolve().parent == MASTER.resolve() and stage.name == ".phase14_rebuild_staging" and not any(stage.iterdir()):
        stage.rmdir()
    print(json.dumps({
        "status": "PASS_REPORTS_FINALIZED_FROM_PROMOTED_ARTIFACTS",
        "master_rows": master_result["row_count"],
        "target_valid_rows": master_result["target_valid_count"],
        "model_a_core_rows": master_result["a_counts"]["eligible_a_core"],
        "model_b_core_pairs": b_result["retrospective_core_pairs"],
        "strict_asof_pairs": 0,
        "training_executed": False,
    }, ensure_ascii=False, indent=2))
    return 0


def rebuild_model_b_only() -> int:
    """Rebuild only derived forecasting pairs from immutable promoted inputs."""
    stage = MASTER / ".phase14_model_b_staging"
    if stage.resolve().parent != MASTER.resolve() or stage.name != ".phase14_model_b_staging":
        raise RuntimeError("UNSAFE_MODEL_B_STAGE_PATH")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    parts = sorted(OBS_ROOT.glob("year=*/month=*/export_tile_id=*/part.parquet"))
    if len(parts) != EXPECTED_PARTITIONS:
        raise ValueError("MODEL_B_SOURCE_PARTITION_GATE_FAILED")
    signature_before = source_signature(parts)
    manifest_path = MASTER / "phase14_master_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if signature_before != manifest["physical_partition_content_signature"]:
        raise ValueError("MODEL_B_SOURCE_SIGNATURE_GATE_FAILED")
    static = pq.read_table(STATIC_PATH)
    obs_schema = pq.ParquetFile(MASTER / "grid_month_observations.parquet").schema_arrow
    result = build_model_b_pairs(parts, stage, obs_schema, static)
    names = ["lst_forecasting_retrospective.parquet", "lst_forecasting_strict_asof.parquet"]
    for name, expected in ((names[0], result["target_valid_pairs"]), (names[1], 0)):
        path = stage / name
        if pq.ParquetFile(path).metadata.num_rows != expected:
            raise ValueError(f"MODEL_B_STAGE_ROW_GATE_FAILED:{name}")
    sample = pq.read_table(stage / names[0], columns=["forecast_issue_date"]).slice(0, 1)["forecast_issue_date"][0].as_py()
    if (sample.hour, sample.minute, sample.second) != (23, 59, 59):
        raise ValueError(f"MODEL_B_ISSUE_TIMESTAMP_GATE_FAILED:{sample}")
    signature_after = source_signature(parts)
    if signature_before != signature_after:
        raise ValueError("MODEL_B_SOURCE_CHANGED_DURING_BUILD")
    promotion = atomic_promote(stage, names)
    by_name = {row["artifact"]: row for row in manifest["artifacts"]}
    for name in names:
        path = MASTER / name
        by_name[name].update({
            "status": "PASS",
            "actual_rows": pq.ParquetFile(path).metadata.num_rows,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    manifest["artifacts"] = [by_name[row["artifact"]] for row in manifest["artifacts"]]
    manifest["model_b_rebuilt_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["model_b_issue_timestamp_contract"] = "23:59:59 UTC on final calendar day of issue month t"
    manifest["model_b_target_valid_pairs"] = result["target_valid_pairs"]
    write_json(manifest_path, manifest)
    if stage.exists() and not any(stage.iterdir()):
        stage.rmdir()
    print(json.dumps({"status":"PASS_MODEL_B_REBUILT","promotion":promotion,"issue_timestamp":sample.isoformat(),"pairs":result["target_valid_pairs"]}, indent=2))
    return 0


def rebuild_derived_eligibility() -> int:
    """Rebuild Model A eligibility/dataset and Model B pairs from promoted master."""
    stage = MASTER / ".phase14_derived_staging"
    if stage.resolve().parent != MASTER.resolve() or stage.name != ".phase14_derived_staging":
        raise RuntimeError("UNSAFE_DERIVED_STAGE_PATH")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    parts = sorted(OBS_ROOT.glob("year=*/month=*/export_tile_id=*/part.parquet"))
    manifest_path = MASTER / "phase14_master_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    signature_before = source_signature(parts)
    if signature_before != manifest["physical_partition_content_signature"]:
        raise ValueError("DERIVED_SOURCE_SIGNATURE_GATE_FAILED")

    feature_pf = pq.ParquetFile(MASTER / "grid_month_features.parquet")
    old_a_schema = pq.ParquetFile(MASTER / "lst_estimation_dataset.parquet").schema_arrow
    eligibility_schema = pq.ParquetFile(MASTER / "phase14_eligibility_mask.parquet").schema_arrow
    flag_names = ["eligible_a_core", "eligible_a_without_dw", "eligible_a_with_dw", "eligible_a_extended"]
    a_data_names = [name for name in old_a_schema.names if name not in {*flag_names, "temporal_split", "spatial_fold"}]
    a_writer = parquet_writer(stage / "lst_estimation_dataset.parquet", old_a_schema)
    eligibility_writer = parquet_writer(stage / "phase14_eligibility_mask.parquet", eligibility_schema)
    rows = 0
    valid_rows = 0
    try:
        for batch in feature_pf.iter_batches(batch_size=65_536):
            features = pa.Table.from_batches([batch])
            years = features["year"].to_numpy(zero_copy_only=False).astype(int)
            target_valid = ~flag_array(features, "lst_missing") & finite_array(features, "lst_median_c")
            flags = {
                "eligible_a_core": target_valid & complete_mask(features, A_CORE),
                "eligible_a_without_dw": target_valid & complete_mask(features, A_WITHOUT_DW),
                "eligible_a_with_dw": target_valid & complete_mask(features, A_WITH_DW),
                "eligible_a_extended": target_valid & complete_mask(features, A_EXTENDED),
            }
            eligibility = pa.Table.from_arrays([
                features["cell_id"], features["year"], features["month"], pa.array(target_valid),
                *(pa.array(flags[name]) for name in flag_names),
            ], schema=eligibility_schema)
            eligibility_writer.write_table(eligibility)
            if target_valid.any():
                selected = features.select(a_data_names).filter(pa.array(target_valid))
                selected = append_flags(selected, {name: flags[name][target_valid] for name in flag_names})
                selected = selected.append_column("temporal_split", pa.array(temporal_split(years)[target_valid]))
                folds = spatial_fold(features["spatial_block_id"].to_numpy(zero_copy_only=False))
                selected = selected.append_column("spatial_fold", pa.array(folds[target_valid], type=pa.int8()))
                if selected.schema != old_a_schema:
                    selected = selected.cast(old_a_schema, safe=False)
                a_writer.write_table(selected)
            rows += features.num_rows
            valid_rows += int(target_valid.sum())
    finally:
        a_writer.close()
        eligibility_writer.close()
    if rows != EXPECTED_ROWS or valid_rows != int(manifest["target_valid_rows"]):
        raise ValueError(f"DERIVED_MODEL_A_ROW_GATE_FAILED:{rows}:{valid_rows}")

    static = pq.read_table(STATIC_PATH)
    obs_schema = pq.ParquetFile(MASTER / "grid_month_observations.parquet").schema_arrow
    b_result = build_model_b_pairs(parts, stage, obs_schema, static)
    names = [
        "lst_estimation_dataset.parquet", "phase14_eligibility_mask.parquet",
        "lst_forecasting_retrospective.parquet", "lst_forecasting_strict_asof.parquet",
    ]
    expected = {
        names[0]: valid_rows, names[1]: EXPECTED_ROWS,
        names[2]: b_result["target_valid_pairs"], names[3]: 0,
    }
    for name in names:
        actual_rows = pq.ParquetFile(stage / name).metadata.num_rows
        if actual_rows != expected[name]:
            raise ValueError(f"DERIVED_ARTIFACT_GATE_FAILED:{name}:{actual_rows}:{expected[name]}")
    if signature_before != source_signature(parts):
        raise ValueError("DERIVED_SOURCE_CHANGED_DURING_BUILD")
    promotion = atomic_promote(stage, names)
    by_name = {row["artifact"]: row for row in manifest["artifacts"]}
    for name in names:
        path = MASTER / name
        by_name[name].update({
            "status": "PASS", "actual_rows": pq.ParquetFile(path).metadata.num_rows,
            "size_bytes": path.stat().st_size, "sha256": sha256_file(path),
        })
    manifest["artifacts"] = [by_name[row["artifact"]] for row in manifest["artifacts"]]
    manifest["derived_eligibility_rebuilt_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["model_a_feature_groups"] = {
        "A_CORE": A_CORE, "A_WITHOUT_DW": A_WITHOUT_DW,
        "A_WITH_DW": A_WITH_DW, "A_EXTENDED": A_EXTENDED,
    }
    manifest["model_b_feature_groups"] = {"B_CORE": B_CORE, "B_EXTENDED": B_EXTENDED}
    manifest["model_b_target_valid_pairs"] = b_result["target_valid_pairs"]
    write_json(manifest_path, manifest)
    if stage.exists() and not any(stage.iterdir()):
        stage.rmdir()
    print(json.dumps({"status":"PASS_DERIVED_REBUILT","promotion":promotion,"model_a_target_rows":valid_rows,"model_b_target_pairs":b_result["target_valid_pairs"]}, indent=2))
    return 0


def main() -> int:
    started = time.time()
    MASTER.mkdir(parents=True, exist_ok=True)
    stage = MASTER / ".phase14_rebuild_staging"
    if stage.resolve().parent != MASTER.resolve() or stage.name != ".phase14_rebuild_staging":
        raise RuntimeError(f"UNSAFE_STAGE_PATH:{stage}")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    coverage_path = ROOT / "data" / "outputs" / "full_city_coverage_matrix.parquet"
    coverage = pq.read_table(coverage_path).to_pandas()
    coverage_ok = (
        len(coverage) == EXPECTED_PARTITIONS
        and bool(coverage.covered.fillna(False).all())
        and int(coverage.expected_rows.sum()) == EXPECTED_ROWS
        and coverage[["export_tile_id", "year", "month"]].drop_duplicates().shape[0] == EXPECTED_PARTITIONS
    )
    if not coverage_ok:
        raise ValueError("COVERAGE_MATRIX_GATE_FAILED")
    parts = sorted(OBS_ROOT.glob("year=*/month=*/export_tile_id=*/part.parquet"))
    if len(parts) != EXPECTED_PARTITIONS:
        raise ValueError(f"PARTITION_COUNT_GATE_FAILED:{len(parts)}")
    listed = {str((ROOT / value).resolve()) for value in coverage.partition_path.astype(str)}
    actual = {str(path.resolve()) for path in parts}
    if listed != actual:
        raise ValueError(f"COVERAGE_PATH_SET_GATE_FAILED listed={len(listed)} actual={len(actual)}")

    verify_partition_hashes(coverage)

    source_before = source_signature(parts)
    protected_paths = [
        ROOT / "reports" / "landcover_qc_final" / "final_qc_reviews.json",
        ROOT / "UrbanCool_AI_Drafts_Review_Interactive" / "preview.html",
        coverage_path,
        GRID_PATH,
        STATIC_PATH,
    ]
    protected_before = {str(path.relative_to(ROOT)): sha256_file(path) for path in protected_paths if path.is_file()}
    old_master = {}
    for name in CANONICAL_ARTIFACTS:
        path = MASTER / name
        if path.is_file():
            rows = pq.ParquetFile(path).metadata.num_rows if path.suffix == ".parquet" else None
            old_master[name] = {"rows": rows, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}

    grid = pq.read_table(GRID_PATH).to_pandas()
    static = pq.read_table(STATIC_PATH)
    if len(grid) != EXPECTED_CELLS or grid.cell_id.astype(str).nunique() != EXPECTED_CELLS:
        raise ValueError("GRID_CATALOG_GATE_FAILED")
    geometry = validate_geometry(grid)
    if geometry["status"] != "PASS":
        raise ValueError(f"GEOMETRY_GATE_FAILED:{geometry}")

    disk_before = shutil.disk_usage(ROOT)
    print(f"PHASE14_START partitions={len(parts)} expected_rows={EXPECTED_ROWS}", flush=True)
    master_result = build_master_stage(parts, stage, grid, static)
    b_result = build_model_b_pairs(parts, stage, master_result["observation_schema"], static)

    dictionary = {
        "generated_at_utc": NOW,
        "schema_version": "phase14-master-1",
        "grain": ["cell_id", "year", "month"],
        "crs": "EPSG:32648",
        "missing_policy": "Preserve null and QA flags; never impute target during preparation.",
        "geometry_contract": geometry["area_contract"],
        "columns": master_result["feature_coverage"],
        "targets": [
            {"name": "lst_median_c", "origin": "observed Landsat LST", "missing_handling": "exclude from supervised target rows; do not impute"},
            {"name": "target_lst_c", "origin": "same-cell exactly t+1 observed Landsat LST", "missing_handling": "exclude pair; do not impute"},
        ],
    }
    write_json(stage / "data_dictionary.json", dictionary)
    stage_validation = validate_staged(stage, master_result, b_result)
    manifest = {
        "generated_at_utc": NOW,
        "schema_version": "phase14-master-manifest-1",
        "dataset_status": "FULL_CITY_COMPLETED_PREPARED_NOT_TRAINED",
        "source_partitions": EXPECTED_PARTITIONS,
        "source_rows": EXPECTED_ROWS,
        "unique_cells": EXPECTED_CELLS,
        "periods": EXPECTED_PERIODS,
        "source_signature": source_before,
        "coverage_matrix_sha256": sha256_file(coverage_path),
        "coverage_matrix_raw_export_sha256_verified": int(coverage.sha256.notna().sum()),
        "physical_partition_content_signature": source_before,
        "source_partitions_read_only": True,
        "geometry_status": geometry["status"],
        "target_valid_rows": master_result["target_valid_count"],
        "model_b_theoretical_pairs": b_result["theoretical_pairs"],
        "model_b_target_valid_pairs": b_result["target_valid_pairs"],
        "model_b_strict_asof_pairs": 0,
        "models_trained": False,
        "artifacts": stage_validation,
        "old_master_snapshot": old_master,
        "legacy_aliases_not_promoted": ["targets.parquet", "forecast_pairs_retrospective.parquet", "forecast_pairs_strict_asof.parquet"],
    }
    write_json(stage / "phase14_master_manifest.json", manifest)

    source_after = source_signature(parts)
    protected_after = {str(path.relative_to(ROOT)): sha256_file(path) for path in protected_paths if path.is_file()}
    if source_before != source_after or protected_before != protected_after:
        raise ValueError("PROTECTED_SOURCE_OR_QC_CHANGED_DURING_REBUILD")
    disk_after_stage = shutil.disk_usage(ROOT)
    if disk_after_stage.free < MIN_FREE_AFTER_STAGE:
        raise OSError(f"FREE_SPACE_GATE_FAILED:{disk_after_stage.free}")

    promotion = atomic_promote(stage, CANONICAL_ARTIFACTS)
    resource = {
        "strategy": "streaming 16,384-row batches for master; one export tile at a time for Model B",
        "elapsed_seconds_before_reports": time.time() - started,
        "disk_free_before_bytes": disk_before.free,
        "disk_free_after_stage_bytes": disk_after_stage.free,
        "staged_artifact_bytes": int(sum(row["size_bytes"] for row in stage_validation)),
        "network_used": False,
        "model_training_executed": False,
    }
    report_result = create_reports(
        grid, master_result, b_result, geometry, stage_validation,
        source_before, source_after, promotion, resource,
    )
    update_project_readiness(report_result, master_result, b_result, geometry)
    if stage.exists() and not any(stage.iterdir()):
        stage.rmdir()
    print(json.dumps({
        "status": "PASS",
        "master_rows": EXPECTED_ROWS,
        "target_valid_rows": master_result["target_valid_count"],
        "model_a_core_rows": master_result["a_counts"]["eligible_a_core"],
        "model_b_core_pairs": b_result["retrospective_core_pairs"],
        "strict_asof_pairs": 0,
        "training_executed": False,
        "elapsed_seconds": time.time() - started,
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    if "--reports-only" in sys.argv:
        raise SystemExit(finalize_reports_only())
    if "--rebuild-model-b" in sys.argv:
        raise SystemExit(rebuild_model_b_only())
    if "--rebuild-derived" in sys.argv:
        raise SystemExit(rebuild_derived_eligibility())
    raise SystemExit(main())
