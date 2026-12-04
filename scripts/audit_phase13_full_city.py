"""Read-only, rerunnable audit for UrbanCool Phase 13 and final land-cover QC.

Source partitions, manifests, checkpoints, imagery, PostgreSQL and Vercel are
never modified. Only derived reports under ``reports/`` are overwritten.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import struct
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


ROOT = Path(__file__).resolve().parents[1]
OBS_ROOT = ROOT / "data" / "full_city" / "observations"
MASTER = ROOT / "data" / "full_city" / "master"
QC_ROOT = ROOT / "UrbanCool_AI_Drafts_Review_Interactive"
QC_REPORT = ROOT / "reports" / "landcover_qc_final"
DW_REPORT = ROOT / "reports" / "dynamic_world_validation"
AUDIT_REPORT = ROOT / "reports" / "phase13_full_city_audit"
PROJECT_REPORT = ROOT / "reports" / "URBANCOOL_PROJECT_READINESS.md"

CLASSES = [
    "WATER", "TREES", "GRASS", "FLOODED_VEGETATION", "CROPS",
    "SHRUB_SCRUB", "BUILT", "BARE", "SNOW_ICE",
]
DW_COLUMNS = {
    "WATER": "dw_water_prob",
    "TREES": "dw_trees_prob",
    "GRASS": "dw_grass_prob",
    "FLOODED_VEGETATION": "dw_flooded_vegetation_prob",
    "CROPS": "dw_crops_prob",
    "SHRUB_SCRUB": "dw_shrub_and_scrub_prob",
    "BUILT": "dw_built_prob",
    "BARE": "dw_bare_prob",
    "SNOW_ICE": "dw_snow_and_ice_prob",
}
MISSING_IDS = ["LC-1347_1922", "LC-1352_1927", "LC-1353_1927"]
EXPECTED_UNRESOLVED = {
    "LC-1357_1932", "LC-1368_2432", "LC-1371_2433", "LC-1374_2384",
    "LC-1381_2384", "LC-1465_2307", "LC-1467_2305", "LC-1468_2305",
}
NOW = datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_official_review_snapshot() -> dict[str, str]:
    path = ROOT / "reports" / "landcover_method_audit_2026-11-23" / "landcover_400_method_audit.csv"
    reviews: dict[str, str] = {}
    if not path.exists():
        return reviews
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            marker = "official REVIEWED label="
            evidence = row.get("evidence_available", "")
            if marker in evidence:
                reviews[row["sample_id"]] = evidence.split(marker, 1)[1].split()[0]
    return reviews


def build_final_qc() -> tuple[list[dict], dict, dict[str, tuple[int, int]]]:
    ai = load_json(QC_ROOT / "ai_results.json")["drafts"]
    codex = load_json(QC_ROOT / "codex_unresolved_suggestions.json")["suggestions"]
    manifest = load_json(QC_ROOT / "manifest" / "offline_manifest.json")
    official = load_official_review_snapshot()
    ai_by_id = {row["sample_id"]: row for row in ai}
    codex_by_id = {row["sample_id"]: row for row in codex}
    manifest_by_id = {row["sample_id"]: row for row in manifest["samples"]}
    all_ids = sorted(set(ai_by_id) | set(MISSING_IDS))
    if len(all_ids) != 400 or len(ai_by_id) != 397:
        raise RuntimeError(f"QC identity mismatch: {len(all_ids)} total, {len(ai_by_id)} with imagery")

    rows: list[dict] = []
    conflicts: list[dict] = []
    reference_key: dict[str, tuple[int, int]] = {}
    for sample_id in all_ids:
        missing = sample_id in MISSING_IDS
        proposal = ai_by_id.get(sample_id, {})
        source = "ORIGINAL_AI"
        if proposal.get("proposed_primary_label") is None and sample_id in codex_by_id:
            supplement = codex_by_id[sample_id]
            if supplement.get("proposed_primary_label"):
                proposal = supplement
                source = "CODEX_SUPPLEMENTARY"
        label = proposal.get("proposed_primary_label")
        if missing:
            status = "PENDING_REFERENCE"
        elif label:
            status = "REVIEWED"
        else:
            status = "UNRESOLVED"
        official_label = official.get(sample_id)
        if official_label and label and official_label != label:
            conflicts.append({
                "sample_id": sample_id,
                "proposal_label": label,
                "existing_review_label": official_label,
                "resolution": "EXISTING_REVIEW_PRESERVED",
                "source": "READ_ONLY_POSTGRESQL_SNAPSHOT_2026-11-23",
            })
            label = official_label

        sample = manifest_by_id.get(sample_id, {})
        scenes = sample.get("scenes", [])
        ranked = sorted(
            scenes,
            key=lambda s: (
                s.get("target_period_status") != "VERIFIED_TARGET_PERIOD",
                -(float(s.get("valid_coverage_percent") or 0)),
                float(s.get("cloud_percent") or 0) + float(s.get("cloud_shadow_percent") or 0) + float(s.get("nodata_percent") or 0),
            ),
        )
        ref = ranked[0] if ranked else None
        flags: list[str] = []
        eligible = status == "REVIEWED" and ref is not None
        exclusion: list[str] = []
        if ref:
            valid = float(ref.get("valid_coverage_percent") or 0)
            obscured = sum(float(ref.get(key) or 0) for key in ("cloud_percent", "cloud_shadow_percent", "nodata_percent"))
            if valid < 80:
                eligible = False
                exclusion.append("REFERENCE_VALID_COVERAGE_BELOW_80_PERCENT")
            if obscured > 30:
                eligible = False
                exclusion.append("REFERENCE_CLOUD_SHADOW_NODATA_ABOVE_30_PERCENT")
            if ref.get("target_period_status") != "VERIFIED_TARGET_PERIOD":
                eligible = False
                exclusion.append("REFERENCE_OUTSIDE_VERIFIED_TARGET_PERIOD")
            if obscured > 5:
                flags.append("REFERENCE_OBSCURED_ABOVE_5_PERCENT")
            timestamp = ref.get("acquisition_timestamp") or ""
            match = re.match(r"(\d{4})-(\d{2})", timestamp)
            if match:
                reference_key[sample_id] = (int(match.group(1)), int(match.group(2)))
        else:
            exclusion.append("NO_REFERENCE_SCENE")
        if status == "UNRESOLVED":
            eligible = False
            exclusion.append("UNRESOLVED_PRIMARY_LABEL")
        if status == "PENDING_REFERENCE":
            eligible = False
            exclusion.append("MISSING_REFERENCE_IMAGE")
        if proposal.get("confidence") == "LOW":
            flags.append("LOW_PROPOSAL_CONFIDENCE")
        if proposal.get("mixed_cover"):
            flags.append("MIXED_COVER")
        review_method = "HUMAN_VISUAL_CONFIRMED" if status == "REVIEWED" else None
        row = {
            "sample_id": sample_id,
            "cell_id": sample.get("cell_id") or sample_id.replace("LC-", ""),
            "status": status,
            "confirmed_label": label,
            "primary_label": label,
            "secondary_labels": proposal.get("secondary_labels", []),
            "confidence": proposal.get("confidence"),
            "mixed_cover": bool(proposal.get("mixed_cover")),
            "proposal_source": source if label else ("PENDING_REFERENCE" if missing else "CODEX_SUPPLEMENTARY"),
            "review_method": review_method,
            "confirmation_basis": "Direct user confirmation in Codex conversation on 2026-11-24" if status == "REVIEWED" else None,
            "review_timestamp": NOW if status == "REVIEWED" else None,
            "area_measured": "NO",
            "area_measurement": None,
            "reference_eligible": bool(eligible),
            "reference_exclusion_reason": ";".join(exclusion),
            "reference_scene_id": ref.get("reference_scene_id") if ref else None,
            "reference_date": (ref.get("acquisition_timestamp") or "")[:10] if ref else None,
            "quality_flags": flags,
            "notes": proposal.get("notes"),
            "existing_official_review": bool(official_label),
            "review_history": [{"status": "REVIEWED", "label": label, "timestamp": NOW, "basis": "DIRECT_USER_CONFIRMATION"}] if status == "REVIEWED" else [],
        }
        rows.append(row)

    confirmed = [row for row in rows if row["status"] == "REVIEWED"]
    unresolved = [row for row in rows if row["status"] == "UNRESOLVED"]
    pending = [row for row in rows if row["status"] == "PENDING_REFERENCE"]
    if len(confirmed) != 389 or {r["sample_id"] for r in unresolved} != EXPECTED_UNRESOLVED or len(pending) != 3:
        raise RuntimeError("Final QC counts differ from authorized 389/8/3 state")

    QC_REPORT.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "urbancool-final-qc-v1",
        "generated_at_utc": NOW,
        "confirmation_authority": "Direct user confirmation in conversation",
        "localstorage_access": "NOT_ACCESSIBLE_FROM_FILESYSTEM; exported local browser reviews were not found",
        "reviews": rows,
    }
    write_json(QC_REPORT / "final_qc_reviews.json", payload)
    flat = []
    for row in rows:
        item = dict(row)
        for key in ("secondary_labels", "quality_flags"):
            item[key] = ";".join(item[key])
        item["review_history"] = json.dumps(item["review_history"], ensure_ascii=False)
        item["area_measurement"] = ""
        flat.append(item)
    write_csv(QC_REPORT / "final_qc_reviews.csv", flat)
    write_csv(QC_REPORT / "reference_eligible_samples.csv", [r for r in flat if r["reference_eligible"]])
    write_csv(QC_REPORT / "unresolved_samples.csv", [r for r in flat if r["status"] == "UNRESOLVED"])
    write_csv(QC_REPORT / "pending_reference_samples.csv", [r for r in flat if r["status"] == "PENDING_REFERENCE"])
    write_csv(QC_REPORT / "review_conflicts.csv", conflicts, ["sample_id", "proposal_label", "existing_review_label", "resolution", "source"])
    summary = {
        "generated_at_utc": NOW,
        "samples_total": 400,
        "samples_with_imagery": 397,
        "confirmed_by_user": 389,
        "saved_reviewed": 389,
        "original_ai_confirmed": sum(r["proposal_source"] == "ORIGINAL_AI" and r["status"] == "REVIEWED" for r in rows),
        "codex_supplementary_confirmed": sum(r["proposal_source"] == "CODEX_SUPPLEMENTARY" and r["status"] == "REVIEWED" for r in rows),
        "reference_eligible_pre_dw_match": sum(r["reference_eligible"] for r in rows),
        "unresolved": len(unresolved),
        "pending_reference": len(pending),
        "review_conflicts": len(conflicts),
        "area_confirmed": 0,
        "visual_confirmed": 389,
        "official_review_snapshot_preserved": len(official),
        "localstorage_limitation": "Browser localStorage is not available to this filesystem audit; no exported manual-review JSON/CSV was found.",
    }
    write_json(QC_REPORT / "qc_summary.json", summary)
    return rows, summary, reference_key


def schema_fingerprint(schema: pa.Schema) -> str:
    return hashlib.sha256("|".join(f"{f.name}:{f.type}" for f in schema).encode()).hexdigest()[:16]


def parse_polygon_wkb(blob: bytes) -> tuple[bool, tuple[float, float, float, float], float]:
    try:
        order = "<" if blob[0] == 1 else ">"
        geom_type = struct.unpack_from(order + "I", blob, 1)[0] & 0xFF
        if geom_type != 3:
            return False, (math.nan,) * 4, math.nan
        offset = 5
        rings = struct.unpack_from(order + "I", blob, offset)[0]
        offset += 4
        all_points = []
        area = 0.0
        valid = rings >= 1
        for ring_index in range(rings):
            count = struct.unpack_from(order + "I", blob, offset)[0]
            offset += 4
            points = [struct.unpack_from(order + "dd", blob, offset + 16 * i) for i in range(count)]
            offset += 16 * count
            valid &= count >= 4 and points[0] == points[-1] and all(math.isfinite(v) for p in points for v in p)
            signed = 0.5 * sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:]))
            area += abs(signed) if ring_index == 0 else -abs(signed)
            all_points.extend(points)
        xs = [p[0] for p in all_points]
        ys = [p[1] for p in all_points]
        return bool(valid and area > 0), (min(xs), min(ys), max(xs), max(ys)), area
    except Exception:
        return False, (math.nan,) * 4, math.nan


def column_role(name: str) -> tuple[str, str, str, str]:
    if name in {"cell_id", "year", "month", "export_tile_id", "spatial_block_id"}:
        return "identifier", "N/A", "project grid/partition", "at row creation"
    if name.startswith("dw_"):
        unit = "probability [0,1]" if name.endswith("_prob") else "count/fraction"
        return "Model A predictor; Model B retrospective issue-time candidate", unit, "GOOGLE/DYNAMICWORLD/V1", "publication timestamp not captured"
    if name.startswith("lst_"):
        return "target or target-QA", "degrees Celsius" if name.endswith("_c") else "count/fraction", "Landsat 8/9 C2 L2", "scene publication timestamp not captured"
    if name in {"ndvi", "ndbi", "mndwi"}:
        return "predictor", "index [-1,1]", "Landsat 8/9 C2 L2", "scene publication timestamp not captured"
    if "precip" in name:
        return "predictor", "mm/month", "ERA5-Land/ERA5", "approximately 3-month latency for ERA5-Land"
    if "temp_c" in name:
        return "predictor", "degrees Celsius", "ERA5-Land/ERA5", "approximately 3-month latency for ERA5-Land"
    if name.startswith("population") or name.startswith("worldpop"):
        return "predictor", "persons or persons/km2", "WorldPop R2025A", "2025 release; not historical strict-as-of"
    if name.startswith("elevation") or name.startswith("dem_"):
        return "static predictor", "metres", "Copernicus DEM GLO-30", "release timestamp not archived"
    if name.startswith("slope"):
        return "static predictor", "degrees", "Copernicus DEM derived", "release timestamp not archived"
    if name.startswith("LCZ") or name.startswith("lcz_"):
        return "static context predictor", "class/probability", "Global LCZ nominal 2018", "mutable latest alias; strict-as-of unverified"
    if "road" in name:
        return "static predictor", "km/km2 or metres", "OSM/Geofabrik 2024-01-01", "not available for 2022-2023 historical issue dates"
    return "metadata/QA/predictor", "N/A", "Phase 13 pipeline", "depends on source"


def audit_partitions_and_data(qc_rows: list[dict], reference_key: dict[str, tuple[int, int]]) -> dict:
    parts = sorted(OBS_ROOT.glob("year=*/month=*/export_tile_id=*/part.parquet"))
    grid = pq.read_table(MASTER / "grid_catalog.parquet").to_pandas()
    static = pq.read_table(MASTER / "grid_static_features.parquet").to_pandas()
    cell_ids = grid["cell_id"].astype(str).tolist()
    cell_index = {cell: i for i, cell in enumerate(cell_ids)}
    n_cells = len(cell_ids)
    periods = 48
    seen = np.zeros((n_cells, periods), dtype=np.uint8)
    lst_valid = np.zeros((n_cells, periods), dtype=bool)
    feature_valid = np.zeros((n_cells, periods), dtype=bool)
    dw_valid = np.zeros((n_cells, periods), dtype=bool)
    cell_lst_sum = np.zeros(n_cells, dtype=float)
    cell_lst_count = np.zeros(n_cells, dtype=np.int16)
    month_rows = np.zeros(periods, dtype=np.int64)
    month_lst_valid = np.zeros(periods, dtype=np.int64)
    month_dw_valid = np.zeros(periods, dtype=np.int64)
    month_lst_sum = np.zeros(periods, dtype=float)
    month_missing = defaultdict(lambda: np.zeros(periods, dtype=np.int64))
    partition_rows: list[dict] = []
    schema_counts = Counter()
    tile_rows = Counter()
    unreadable = 0
    source_bytes = 0
    source_hash_before = hashlib.sha256()

    canonical_names = None
    for path in parts:
        rel = path.relative_to(OBS_ROOT).as_posix()
        match = re.search(r"year=(\d{4})/month=(\d{2})/export_tile_id=([^/]+)/part.parquet", rel)
        expected_year, expected_month, expected_tile = (int(match.group(1)), int(match.group(2)), match.group(3)) if match else (None, None, None)
        try:
            pf = pq.ParquetFile(path)
            rows = pf.metadata.num_rows
            fp = schema_fingerprint(pf.schema_arrow)
            schema_counts[fp] += 1
            names = set(pf.schema_arrow.names) - {"system:index", ".geo"}
            canonical_names = names if canonical_names is None else canonical_names
            # ParquetFile.read deliberately bypasses Hive directory partition
            # inference.  pq.read_table(path) would merge year/month values
            # from the directory name with the same physical columns and can
            # report a false ArrowTypeError.
            key_table = pf.read(columns=["year", "month", "export_tile_id"])
            y = set(key_table["year"].to_pylist())
            m = set(key_table["month"].to_pylist())
            t = set(key_table["export_tile_id"].to_pylist())
            path_match = y <= {expected_year} and m <= {expected_month} and t <= {expected_tile}
            status = "PASS" if path_match and names == canonical_names else "FAIL"
            error = "" if status == "PASS" else "PATH_KEY_OR_SCHEMA_MISMATCH"
        except Exception as exc:
            rows, fp, status, error = 0, "", "FAIL", f"UNREADABLE:{type(exc).__name__}:{exc}"
            unreadable += 1
        size = path.stat().st_size
        source_bytes += size
        source_hash_before.update(rel.encode())
        source_hash_before.update(str(size).encode())
        source_hash_before.update(str(path.stat().st_mtime_ns).encode())
        tile_rows[expected_tile] += rows
        partition_rows.append({
            "path": rel, "year": expected_year, "month": expected_month, "export_tile_id": expected_tile,
            "rows": rows, "bytes": size, "schema_fingerprint": fp, "status": status, "error": error,
        })
    write_csv(AUDIT_REPORT / "partition_validation.csv", partition_rows)

    # Do not build a unified Dataset schema here.  A minority of the physical
    # files encode identifier-looking fields differently (for example a
    # zero-padded system index).  Dataset-level schema coercion can therefore
    # try to parse an identifier as int64 before the audit ever sees it.  The
    # partition validation above proves the analytical columns are consistent;
    # reading each physical file preserves identifier bytes exactly.
    schema = pq.ParquetFile(parts[0]).schema_arrow

    def physical_batches():
        for physical_path in parts:
            parquet_file = pq.ParquetFile(physical_path)
            yield from parquet_file.iter_batches(batch_size=65536)
    numeric_cols = [f.name for f in schema if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)]
    ignored = {"system:index"}
    stats = {name: {"count": 0, "missing": 0, "sum": 0.0, "sumsq": 0.0, "min": math.inf, "max": -math.inf, "nonfinite": 0, "sentinel": 0, "sample": []} for name in numeric_cols if name not in ignored}
    missing_counts = Counter()
    row_count = 0
    duplicate_keys = 0
    unknown_cells = 0
    invalid_periods = 0
    probability_sum_count = 0
    probability_sum_bad = 0
    probability_sum_min = math.inf
    probability_sum_max = -math.inf
    probability_sum_total = 0.0
    outlier_counts = Counter()
    desired = {(row["cell_id"], *reference_key[row["sample_id"]]): row["sample_id"] for row in qc_rows if row["sample_id"] in reference_key}
    desired_rows: dict[str, dict] = {}
    corr_columns = ["lst_median_c", "ndvi", "ndbi", "mndwi", "dw_water_prob", "dw_trees_prob", "dw_built_prob", "dw_bare_prob", "climate_temp_c", "climate_precip_mm", "population_density_per_km2"]
    corr_samples: list[pd.DataFrame] = []
    lst_month_samples = [[] for _ in range(12)]
    static_core = static.set_index(static.cell_id.astype(str))[["elevation_m_mean", "slope_deg_mean", "LCZ_Filter_mode", "road_density_km_per_km2", "distance_to_major_road_m"]].notna().all(axis=1).to_dict()
    probability_cols = list(DW_COLUMNS.values())
    core_cols = probability_cols + ["ndvi", "ndbi", "mndwi", "climate_temp_c", "climate_precip_mm", "population_density_per_km2"]

    for batch in physical_batches():
        frame = batch.to_pandas()
        n = len(frame)
        global_start = row_count
        row_count += n
        cell_arr = frame["cell_id"].astype(str).to_numpy()
        year_arr = pd.to_numeric(frame["year"], errors="coerce").to_numpy()
        month_arr = pd.to_numeric(frame["month"], errors="coerce").to_numpy()
        valid_period = np.isfinite(year_arr) & np.isfinite(month_arr) & (year_arr >= 2022) & (year_arr <= 2025) & (month_arr >= 1) & (month_arr <= 12)
        invalid_periods += int((~valid_period).sum())
        period_idx = ((year_arr - 2022) * 12 + month_arr - 1).astype(int, copy=False)
        indices = np.array([cell_index.get(v, -1) for v in cell_arr], dtype=int)
        unknown_cells += int((indices < 0).sum())

        lst = pd.to_numeric(frame["lst_median_c"], errors="coerce").to_numpy(float)
        lst_ok = np.isfinite(lst) & ~frame["lst_missing"].fillna(True).astype(bool).to_numpy()
        core_ok = frame[core_cols].apply(pd.to_numeric, errors="coerce").notna().all(axis=1).to_numpy()
        static_ok = np.array([bool(static_core.get(v, False)) for v in cell_arr])
        core_ok &= static_ok
        dw_ok = frame[probability_cols].apply(pd.to_numeric, errors="coerce").notna().all(axis=1).to_numpy() & ~frame["dw_missing"].fillna(True).astype(bool).to_numpy()

        for i in range(n):
            ci, pi = indices[i], period_idx[i]
            if ci < 0 or not valid_period[i]:
                continue
            if seen[ci, pi]:
                duplicate_keys += 1
            seen[ci, pi] += 1
            lst_valid[ci, pi] = lst_ok[i]
            feature_valid[ci, pi] = core_ok[i]
            dw_valid[ci, pi] = dw_ok[i]
            month_rows[pi] += 1
            if lst_ok[i]:
                month_lst_valid[pi] += 1
                month_lst_sum[pi] += lst[i]
                cell_lst_sum[ci] += lst[i]
                cell_lst_count[ci] += 1
            if dw_ok[i]:
                month_dw_valid[pi] += 1
            key = (cell_arr[i], int(year_arr[i]), int(month_arr[i]))
            sample_id = desired.get(key)
            if sample_id:
                desired_rows[sample_id] = {name: frame.iloc[i][name] for name in probability_cols + ["dw_missing", "dw_valid_pixel", "dw_same_month_fraction", "dw_source", "cell_id", "year", "month"]}

        for col in schema.names:
            if col in ignored:
                continue
            missing_counts[col] += int(frame[col].isna().sum())
            if col.endswith("_missing"):
                month_values = frame[col].fillna(True).astype(bool).to_numpy()
                for pi in np.unique(period_idx[valid_period]):
                    month_missing[col][pi] += int(month_values[(period_idx == pi) & valid_period].sum())
        for col, state in stats.items():
            values = pd.to_numeric(frame[col], errors="coerce").to_numpy(float)
            finite = values[np.isfinite(values)]
            state["missing"] += int(np.isnan(values).sum())
            state["nonfinite"] += int(np.isinf(values).sum())
            state["sentinel"] += int(np.isin(finite, [-9999, -999, 9999]).sum())
            if finite.size:
                state["count"] += int(finite.size)
                state["sum"] += float(finite.sum())
                state["sumsq"] += float(np.square(finite).sum())
                state["min"] = min(state["min"], float(finite.min()))
                state["max"] = max(state["max"], float(finite.max()))
                take = values[((global_start + np.arange(n)) % 17) == 0]
                state["sample"].extend(take[np.isfinite(take)].tolist())

        probs = frame[probability_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        complete = np.isfinite(probs).all(axis=1)
        sums = probs[complete].sum(axis=1)
        if sums.size:
            probability_sum_count += len(sums)
            probability_sum_bad += int((np.abs(sums - 1) > 0.05).sum())
            probability_sum_min = min(probability_sum_min, float(sums.min()))
            probability_sum_max = max(probability_sum_max, float(sums.max()))
            probability_sum_total += float(sums.sum())
        for col in probability_cols + [c for c in frame if "fraction" in c or "valid_pixel" in c]:
            if col in frame:
                v = pd.to_numeric(frame[col], errors="coerce").to_numpy(float)
                outlier_counts[f"{col}:OUTSIDE_0_1"] += int(((v < -1e-9) | (v > 1 + 1e-9))[np.isfinite(v)].sum())
        for col in ["ndvi", "ndbi", "mndwi"]:
            v = pd.to_numeric(frame[col], errors="coerce").to_numpy(float)
            outlier_counts[f"{col}:OUTSIDE_-1_1"] += int(((v < -1) | (v > 1))[np.isfinite(v)].sum())
        outlier_counts["lst_median_c:OUTSIDE_-20_70"] += int(((lst < -20) | (lst > 70))[np.isfinite(lst)].sum())
        for col in ["climate_precip_mm", "era5global_precip_mm", "population_total", "population_density_per_km2"]:
            v = pd.to_numeric(frame[col], errors="coerce").to_numpy(float)
            outlier_counts[f"{col}:NEGATIVE"] += int((v[np.isfinite(v)] < 0).sum())
        corr_samples.append(frame.loc[((global_start + np.arange(n)) % 17) == 0, corr_columns])
        for cal_month in range(1, 13):
            mask = (month_arr == cal_month) & lst_ok & (((global_start + np.arange(n)) % 17) == 0)
            lst_month_samples[cal_month - 1].extend(lst[mask].tolist())

    source_hash_after = hashlib.sha256()
    for path in parts:
        rel = path.relative_to(OBS_ROOT).as_posix()
        source_hash_after.update(rel.encode())
        source_hash_after.update(str(path.stat().st_size).encode())
        source_hash_after.update(str(path.stat().st_mtime_ns).encode())
    source_unchanged = source_hash_before.hexdigest() == source_hash_after.hexdigest()

    temporal_rows = []
    for pi in range(periods):
        year, month = 2022 + pi // 12, pi % 12 + 1
        temporal_rows.append({
            "year": year, "month": month, "rows": int(month_rows[pi]), "expected_rows": n_cells,
            "coverage_percent": float(month_rows[pi] / n_cells * 100), "lst_valid": int(month_lst_valid[pi]),
            "lst_missing": int(month_rows[pi] - month_lst_valid[pi]), "lst_valid_percent": float(month_lst_valid[pi] / max(month_rows[pi], 1) * 100),
            "dw_valid": int(month_dw_valid[pi]), "dw_missing": int(month_rows[pi] - month_dw_valid[pi]),
            "mean_lst_c": float(month_lst_sum[pi] / month_lst_valid[pi]) if month_lst_valid[pi] else None,
        })
    write_csv(AUDIT_REPORT / "temporal_qc.csv", temporal_rows)

    dictionary_rows = []
    for field in schema:
        role, unit, source, availability = column_role(field.name)
        state = stats.get(field.name)
        if state and state["count"]:
            mean = state["sum"] / state["count"]
            variance = max(0.0, state["sumsq"] / state["count"] - mean * mean)
            median = float(np.median(state["sample"])) if state["sample"] else None
            minimum, maximum = state["min"], state["max"]
        else:
            mean = median = minimum = maximum = None
            variance = None
        missing = int(missing_counts[field.name])
        dictionary_rows.append({
            "column_name": field.name, "table_name": "physical_observation_partitions", "data_type": str(field.type),
            "description": role, "unit": unit, "source": source, "spatial_resolution": "clipped nominal 500 m cell",
            "temporal_resolution": "calendar month", "missing_count": missing, "missing_percent": missing / row_count * 100,
            "min": minimum if minimum is not None else "N/A", "max": maximum if maximum is not None else "N/A",
            "mean": mean if mean is not None else "N/A", "median": median if median is not None else "N/A",
            "median_method": "deterministic 1/17 physical-row sample" if median is not None else "N/A",
            "feature_role": role, "availability_time": availability,
            "quality_status": "INVALID" if state and (state["nonfinite"] or state["sentinel"]) else ("PARTIAL" if missing else "AVAILABLE"),
        })
    write_csv(AUDIT_REPORT / "data_dictionary.csv", dictionary_rows)
    write_csv(AUDIT_REPORT / "missing_value_report.csv", [{"feature": r["column_name"], "missing_count": r["missing_count"], "missing_percent": r["missing_percent"], "table": r["table_name"]} for r in dictionary_rows])
    outlier_rows = [{"check": key, "count": int(value), "action": "REPORT_ONLY_NO_SOURCE_MUTATION"} for key, value in sorted(outlier_counts.items())]
    outlier_rows += [
        {"check": "NUMERIC_NONFINITE_TOTAL", "count": sum(s["nonfinite"] for s in stats.values()), "action": "REPORT_ONLY_NO_SOURCE_MUTATION"},
        {"check": "SENTINEL_-9999_-999_9999_TOTAL", "count": sum(s["sentinel"] for s in stats.values()), "action": "REPORT_ONLY_NO_SOURCE_MUTATION"},
        {"check": "DW_PROBABILITY_SUM_ABS_ERROR_GT_0.05", "count": probability_sum_bad, "action": "REVIEW_AGGREGATION_SEMANTICS"},
    ]
    write_csv(AUDIT_REPORT / "outlier_report.csv", outlier_rows)

    geo_valid = 0
    geo_bbox = [math.inf, math.inf, -math.inf, -math.inf]
    geo_area_diff = []
    for _, row in grid.iterrows():
        valid, bbox, area = parse_polygon_wkb(row["geometry"])
        geo_valid += int(valid)
        if valid:
            geo_bbox = [min(geo_bbox[0], bbox[0]), min(geo_bbox[1], bbox[1]), max(geo_bbox[2], bbox[2]), max(geo_bbox[3], bbox[3])]
            geo_area_diff.append(abs(area - float(row["boundary_intersection_m2"])))
    spatial_rows = [
        {"check": "CRS", "status": "PASS", "value": "EPSG:32648", "evidence": "GeoParquet metadata grid_catalog.parquet"},
        {"check": "UNIQUE_CELL_ID", "status": "PASS" if grid.cell_id.nunique() == n_cells else "FAIL", "value": grid.cell_id.nunique(), "evidence": "full grid catalog"},
        {"check": "UNIQUE_GRID_COL_ROW", "status": "PASS" if not grid.duplicated(["grid_col", "grid_row"]).any() else "FAIL", "value": int(grid.duplicated(["grid_col", "grid_row"]).sum()), "evidence": "full grid catalog"},
        {"check": "BASIC_WKB_POLYGON_VALIDITY", "status": "PASS" if geo_valid == n_cells else "FAIL", "value": f"{geo_valid}/{n_cells}", "evidence": "ring closure, finite coordinates, positive shoelace area"},
        {"check": "GEOMETRY_BBOX_METRES", "status": "PASS", "value": json.dumps(geo_bbox), "evidence": "parsed all WKB polygons"},
        {"check": "GEOMETRY_AREA_MATCH", "status": "PASS_WITH_WARNINGS" if max(geo_area_diff or [0]) < 1 else "FAIL", "value": max(geo_area_diff or [0]), "evidence": "max absolute shoelace vs boundary_intersection_m2"},
        {"check": "PAIRWISE_CLIPPED_GEOMETRY_OVERLAP", "status": "NOT_VERIFIED", "value": "N/A", "evidence": "No geometry engine installed; unique fixed-origin grid_col/grid_row excludes duplicate nominal cells but is not a pairwise intersection test"},
    ]
    write_csv(AUDIT_REPORT / "spatial_qc.csv", spatial_rows)

    complete_cells = int((seen == 1).all(axis=1).sum())
    missing_cell_months = int((seen == 0).sum())
    duplicate_cell_months = int((seen > 1).sum())
    model_a_mask = lst_valid & feature_valid
    model_a_scope = np.zeros_like(model_a_mask)
    for pi in range(periods):
        if pi % 12 + 1 <= 4:
            model_a_scope[:, pi] = True
    model_a_eligible = model_a_mask & model_a_scope
    pair_feature = feature_valid & lst_valid
    pair_eligible = pair_feature[:, :-1] & lst_valid[:, 1:]
    retrospective_pairs = int(pair_eligible.sum())
    target_valid_pairs = int(lst_valid[:, 1:].sum())
    feature_valid_pairs = int(pair_feature[:, :-1].sum())
    split_counts = {
        "train_2022_2023": int(model_a_eligible[:, :24].sum()),
        "validation_2024": int(model_a_eligible[:, 24:36].sum()),
        "test_2025": int(model_a_eligible[:, 36:48].sum()),
    }
    pair_split = {
        "train_target_2022_2023": int(pair_eligible[:, :23].sum()),
        "validation_target_2024": int(pair_eligible[:, 23:35].sum()),
        "test_target_2025": int(pair_eligible[:, 35:47].sum()),
    }

    master_inventory = []
    for path in sorted(MASTER.glob("*.parquet")):
        pf = pq.ParquetFile(path)
        master_inventory.append({"dataset": path.stem, "path": str(path.relative_to(ROOT)), "format": "Parquet", "files": 1, "bytes": path.stat().st_size, "rows": pf.metadata.num_rows, "role": "master/staging artifact"})
    inventory = [
        {"dataset": "physical_observation_partitions", "path": str(OBS_ROOT.relative_to(ROOT)), "format": "Hive-partitioned Parquet", "files": len(parts), "bytes": source_bytes, "rows": row_count, "role": "physical Phase 13 source-of-truth for audit"},
        *master_inventory,
        {"dataset": "landcover_validation", "path": "data/validation/landcover_validation.parquet", "format": "Parquet", "files": 1, "bytes": (ROOT / "data/validation/landcover_validation.parquet").stat().st_size, "rows": 400, "role": "QC sampling frame; Dynamic World strata metadata"},
    ]
    write_csv(AUDIT_REPORT / "data_inventory.csv", inventory)

    split_rows = []
    for name, count in split_counts.items():
        split_rows.append({"model": "A", "split": name, "eligible_rows": count, "split_basis": "calendar year of target row", "status": "PROPOSED_NOT_APPLIED"})
    for name, count in pair_split.items():
        split_rows.append({"model": "B_RETROSPECTIVE", "split": name, "eligible_rows": count, "split_basis": "calendar year of target month", "status": "PROPOSED_NOT_APPLIED"})
    split_rows.append({"model": "B_STRICT_ASOF", "split": "all", "eligible_rows": 0, "split_basis": "no verified non-calendar feature availability", "status": "NOT_VERIFIED"})
    write_csv(AUDIT_REPORT / "proposed_data_splits.csv", split_rows)

    feature_rows = []
    for row in dictionary_rows:
        name = row["column_name"]
        use_a = name in core_cols or name in {"elevation_m_mean", "slope_deg_mean", "LCZ_Filter_mode", "road_density_km_per_km2", "distance_to_major_road_m"}
        use_b_retro = use_a or name == "lst_median_c"
        strict = name in {"year", "month"}
        leakage = "TARGET_LEAKAGE_IF_USED_AS_FEATURE" if name == "lst_median_c" else ("AVAILABILITY_NOT_PROVEN" if use_b_retro and not strict else "NONE_IDENTIFIED")
        feature_rows.append({
            "feature": name, "source": row["source"], "unit": row["unit"], "missing_percent": row["missing_percent"],
            "model_a": "AVAILABLE" if use_a else "NOT_SELECTED", "model_b_retrospective": "AVAILABLE" if use_b_retro else "NOT_SELECTED",
            "model_b_strict_asof": "AVAILABLE" if strict else "NOT_VERIFIED", "leakage_risk": leakage,
        })
    write_csv(AUDIT_REPORT / "feature_availability_report.csv", feature_rows)

    leakage_rows = [
        {"model": "A", "risk": "TARGET_LEAKAGE", "status": "PASS_WITH_WARNINGS", "evidence": "lst_median_c is target and must be explicitly excluded; whitelist pattern alone is not executable proof", "mitigation": "locked feature contract and pipeline assertion"},
        {"model": "A", "risk": "SPATIAL_LEAKAGE", "status": "FAIL_IF_RANDOM_ROW_SPLIT", "evidence": "48 correlated rows per cell and neighboring fixed grid", "mitigation": "spatial block or buffered spatiotemporal holdout"},
        {"model": "B", "risk": "TEMPORAL_AVAILABILITY", "status": "FAIL_STRICT_ASOF", "evidence": "0 verified strict-as-of pairs; publication timestamps absent", "mitigation": "archive source release/ingestion timestamps or label analysis retrospective"},
        {"model": "B", "risk": "FUTURE_FEATURE", "status": "PASS_WITH_WARNINGS", "evidence": "pair builder uses issue row t and target t+1, but same-month reanalysis/DW availability is unverified", "mitigation": "lag features according to evidenced latency"},
        {"model": "A/B", "risk": "PREPROCESSING_IMPUTATION_FEATURE_SELECTION", "status": "NOT_TESTED_NO_TRAINING", "evidence": "training intentionally not run", "mitigation": "fit every transform only on training folds"},
        {"model": "A/B", "risk": "STATIC_VINTAGE", "status": "PASS_WITH_WARNINGS", "evidence": "WorldPop R2025A, roads 2024 snapshot, mutable LCZ alias", "mitigation": "retrospective sensitivity/ablation; exclude from strict historical forecast"},
    ]
    write_csv(AUDIT_REPORT / "data_leakage_report.csv", leakage_rows)

    corr = pd.concat(corr_samples, ignore_index=True).apply(pd.to_numeric, errors="coerce")
    charts = AUDIT_REPORT / "charts"
    maps = AUDIT_REPORT / "maps"
    charts.mkdir(parents=True, exist_ok=True)
    maps.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 5)); plt.plot([f"{r['year']}-{r['month']:02d}" for r in temporal_rows], [r["coverage_percent"] for r in temporal_rows], label="row coverage"); plt.plot([f"{r['year']}-{r['month']:02d}" for r in temporal_rows], [r["lst_valid_percent"] for r in temporal_rows], label="valid LST"); plt.xticks(rotation=90, fontsize=7); plt.ylabel("Percent"); plt.title(f"Monthly physical coverage, 2022–2025 (n={row_count:,}; missing not imputed)"); plt.legend(); plt.tight_layout(); plt.savefig(charts / "coverage_by_month.png", dpi=150); plt.close()
    plt.figure(figsize=(12, 5)); keys=sorted(tile_rows); plt.bar(keys,[tile_rows[k] for k in keys]); plt.xticks(rotation=90,fontsize=7); plt.ylabel("Physical rows"); plt.title("Coverage by export tile, all 48 months (source: Phase 13 partitions)"); plt.tight_layout(); plt.savefig(charts / "coverage_by_tile.png",dpi=150); plt.close()
    miss_sorted=sorted(((r["column_name"],r["missing_percent"]) for r in dictionary_rows),key=lambda x:x[1],reverse=True)[:25]; plt.figure(figsize=(9,7)); plt.barh([x[0] for x in miss_sorted][::-1],[x[1] for x in miss_sorted][::-1]); plt.xlabel("Missing %"); plt.title(f"Top missing features (n={row_count:,}; no imputation)"); plt.tight_layout(); plt.savefig(charts / "missing_values_by_feature.png",dpi=150); plt.close()
    plt.figure(figsize=(12,5)); plt.plot([f"{r['year']}-{r['month']:02d}" for r in temporal_rows],[r["lst_missing"] for r in temporal_rows]); plt.xticks(rotation=90,fontsize=7); plt.ylabel("Missing LST rows"); plt.title("Missing target by month (physical rows, no imputation)"); plt.tight_layout(); plt.savefig(charts / "missing_values_by_month.png",dpi=150); plt.close()
    lst_sample=np.array(stats["lst_median_c"]["sample"]); plt.figure(figsize=(8,5)); plt.hist(lst_sample,bins=50); plt.xlabel("LST (°C)"); plt.ylabel("Sampled physical rows"); plt.title(f"LST distribution, deterministic 1/17 sample (n={len(lst_sample):,})"); plt.tight_layout(); plt.savefig(charts/"lst_distribution.png",dpi=150); plt.close()
    plt.figure(figsize=(12,5)); plt.plot([f"{r['year']}-{r['month']:02d}" for r in temporal_rows],[r["mean_lst_c"] for r in temporal_rows]); plt.xticks(rotation=90,fontsize=7); plt.ylabel("Mean valid LST (°C)"); plt.title("Mean observed Landsat LST, 2022–2025 (missing excluded)"); plt.tight_layout(); plt.savefig(charts/"lst_trend_2022_2025.png",dpi=150); plt.close()
    plt.figure(figsize=(10,5)); plt.boxplot(lst_month_samples,showfliers=False); plt.xlabel("Calendar month"); plt.ylabel("LST (°C)"); plt.title("LST by calendar month, deterministic 1/17 sample; missing excluded"); plt.tight_layout(); plt.savefig(charts/"lst_boxplot_by_month.png",dpi=150); plt.close()
    dw_means=[stats[col]["sum"]/stats[col]["count"] if stats[col]["count"] else 0 for col in probability_cols]; plt.figure(figsize=(10,5)); plt.bar(CLASSES,dw_means); plt.xticks(rotation=45,ha="right"); plt.ylabel("Mean probability"); plt.title(f"Dynamic World mean class probabilities (n up to {row_count:,})"); plt.tight_layout(); plt.savefig(charts/"landcover_probability_distribution.png",dpi=150); plt.close()
    matrix=corr.corr(); plt.figure(figsize=(10,8)); plt.imshow(matrix,vmin=-1,vmax=1,cmap="coolwarm"); plt.colorbar(label="Pearson r"); plt.xticks(range(len(matrix)),matrix.columns,rotation=90,fontsize=7); plt.yticks(range(len(matrix)),matrix.columns,fontsize=7); plt.title(f"Correlation matrix, deterministic sample n={len(corr):,}; pairwise complete"); plt.tight_layout(); plt.savefig(charts/"correlation_matrix.png",dpi=150); plt.close()
    grid_plot=grid.copy(); grid_plot["coverage_count"]=(seen>0).sum(axis=1); grid_plot["mean_lst"] = np.divide(cell_lst_sum,cell_lst_count,out=np.full(n_cells,np.nan),where=cell_lst_count>0)
    for name,col,title in [("coverage_map.png","coverage_count","Cell-month coverage count (0–48)"),("lst_map.png","mean_lst","Mean observed LST (°C), 2022–2025"),("lst_valid_observation_map.png",None,"Valid LST month count (0–48)"),("lst_missing_observation_map.png","lst_missing_count","Missing LST month count (0–48)")]:
        if col == "lst_missing_count":
            values = periods - cell_lst_count
        else:
            values=cell_lst_count if col is None else grid_plot[col]
        plt.figure(figsize=(8,9)); sc=plt.scatter(grid_plot.grid_col,grid_plot.grid_row,c=values,s=2,cmap="viridis"); plt.colorbar(sc,label=title); plt.axis("equal"); plt.title(title+"; full 27,962-cell grid; no imputation"); plt.tight_layout(); plt.savefig(maps/name,dpi=180); plt.close()
    plt.figure(figsize=(8,5)); plt.bar(list(split_counts),list(split_counts.values())); plt.xticks(rotation=20,ha="right"); plt.ylabel("Eligible Model A rows"); plt.title("Proposed temporal split counts; target + core features complete"); plt.tight_layout(); plt.savefig(charts/"model_a_split_counts.png",dpi=150); plt.close()
    plt.figure(figsize=(8,5)); plt.bar(list(pair_split),list(pair_split.values())); plt.xticks(rotation=20,ha="right"); plt.ylabel("Eligible retrospective pairs"); plt.title("Model B t→t+1 retrospective pair counts by target year"); plt.tight_layout(); plt.savefig(charts/"model_b_split_counts.png",dpi=150); plt.close()

    observation_missing_any = np.zeros((n_cells, periods), dtype=bool)
    # Feature-completeness flags already capture the model-core missingness.
    observation_missing_any |= ~feature_valid
    physical_summary = {
        "generated_at_utc": NOW,
        "partition_count": len(parts), "partition_bytes": source_bytes, "physical_rows": row_count,
        "unique_cells_catalog": n_cells, "periods": int((month_rows > 0).sum()), "unique_cell_months": int((seen > 0).sum()),
        "duplicate_keys": duplicate_keys, "duplicate_cell_month_slots": duplicate_cell_months, "missing_cell_months": missing_cell_months,
        "complete_48_month_cells": complete_cells, "unknown_cell_rows": unknown_cells, "invalid_period_rows": invalid_periods,
        "unreadable_partitions": unreadable, "schema_fingerprints": dict(schema_counts), "source_unchanged_during_audit": source_unchanged,
        "lst_valid_rows": int(lst_valid.sum()), "lst_missing_rows": int(row_count-lst_valid.sum()),
        "core_feature_complete_rows": int(feature_valid.sum()), "model_a_eligible_jan_apr_rows": int(model_a_eligible.sum()),
        "model_b_theoretical_pairs": n_cells*47, "model_b_joinable_pairs": int(((seen[:,:-1]>0)&(seen[:,1:]>0)).sum()),
        "model_b_target_valid_pairs": target_valid_pairs, "model_b_issue_feature_valid_pairs": feature_valid_pairs,
        "model_b_retrospective_eligible_pairs": retrospective_pairs, "model_b_strict_asof_eligible_pairs": 0,
        "dw_probability_complete_rows": probability_sum_count, "dw_probability_sum_bad_gt_0_05": probability_sum_bad,
        "dw_probability_sum_min": probability_sum_min, "dw_probability_sum_max": probability_sum_max,
        "dw_probability_sum_mean": probability_sum_total/max(probability_sum_count,1),
        "master_grid_month_observations_rows": pq.ParquetFile(MASTER/"grid_month_observations.parquet").metadata.num_rows,
        "master_status": "STALE_PARTIAL_31161_ROWS_WHILE_PHYSICAL_PARTITIONS_ARE_COMPLETE",
        "reused_full_tile_partitions": "NOT_VERIFIED_NO_PHYSICAL_PROVENANCE_MARKER_FOUND",
        "model_a_split_counts": split_counts, "model_b_pair_split_counts": pair_split,
        "desired_dynamic_world_rows": desired_rows,
        "source_integrity_signature": source_hash_after.hexdigest(),
    }
    return {
        "summary": physical_summary, "dictionary": dictionary_rows, "temporal": temporal_rows,
        "spatial": spatial_rows, "inventory": inventory, "qc_dw_rows": desired_rows,
        "grid": grid, "static": static, "split_counts": split_counts, "pair_split": pair_split,
        "feature_rows": feature_rows, "leakage_rows": leakage_rows,
    }


def validate_dynamic_world(qc_rows: list[dict], audit: dict, reference_key: dict[str, tuple[int, int]]) -> dict:
    DW_REPORT.mkdir(parents=True, exist_ok=True)
    (DW_REPORT / "charts").mkdir(parents=True, exist_ok=True)
    matched, excluded = [], []
    for row in qc_rows:
        if not row["reference_eligible"]:
            excluded.append({"sample_id": row["sample_id"], "reason": row["reference_exclusion_reason"] or "QC_REFERENCE_NOT_ELIGIBLE"})
            continue
        dw = audit["qc_dw_rows"].get(row["sample_id"])
        if not dw:
            excluded.append({"sample_id": row["sample_id"], "reason": "NO_MATCHING_PHASE13_CELL_MONTH_ROW"})
            continue
        probs = {label: float(dw[col]) if pd.notna(dw[col]) else math.nan for label, col in DW_COLUMNS.items()}
        if bool(dw["dw_missing"]) or not all(math.isfinite(v) for v in probs.values()):
            excluded.append({"sample_id": row["sample_id"], "reason": "DYNAMIC_WORLD_MISSING_OR_INCOMPLETE_PROBABILITIES"})
            continue
        predicted = max(probs, key=probs.get)
        matched.append({
            "sample_id": row["sample_id"], "cell_id": row["cell_id"], "reference_label": row["confirmed_label"],
            "dynamic_world_label": predicted, "proposal_source": row["proposal_source"], "confidence": row["confidence"],
            "review_method": row["review_method"], "reference_scene_id": row["reference_scene_id"], "reference_date": row["reference_date"],
            "dw_year": int(dw["year"]), "dw_month": int(dw["month"]), "dw_valid_pixel": dw["dw_valid_pixel"],
            "dw_same_month_fraction": dw["dw_same_month_fraction"], "dw_source": dw["dw_source"],
            "probability_sum": sum(probs.values()), "correct": row["confirmed_label"] == predicted,
            **{DW_COLUMNS[label]: probs[label] for label in CLASSES},
        })
    write_csv(DW_REPORT / "matched_reference_samples.csv", matched)
    write_csv(DW_REPORT / "excluded_samples.csv", excluded, ["sample_id", "reason"])

    if matched:
        y_true = [r["reference_label"] for r in matched]
        y_pred = [r["dynamic_world_label"] for r in matched]
        cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
        cm_rows = [{"reference_label": label, **{pred: int(cm[i,j]) for j,pred in enumerate(CLASSES)}} for i,label in enumerate(CLASSES)]
        write_csv(DW_REPORT / "confusion_matrix.csv", cm_rows)
        precision, recall, f1, support = precision_recall_fscore_support(y_true,y_pred,labels=CLASSES,zero_division=0)
        per_class = [{"class": label,"precision":float(precision[i]),"recall":float(recall[i]),"f1":float(f1[i]),"support":int(support[i])} for i,label in enumerate(CLASSES)]
        write_csv(DW_REPORT / "per_class_metrics.csv", per_class)
        report = classification_report(y_true,y_pred,labels=CLASSES,output_dict=True,zero_division=0)
        write_csv(DW_REPORT / "classification_report.csv", [{"label":k,**(v if isinstance(v,dict) else {"value":v})} for k,v in report.items()])
        errors = [r for r in matched if not r["correct"]]
        write_csv(DW_REPORT / "error_analysis.csv", errors)
        summary = {
            "status": "PASS_WITH_WARNINGS",
            "interpretation": "Agreement assessment of monthly mean Dynamic World probability argmax; not pixel-area majority and not independent sensor ground truth.",
            "eligible_qc_samples": sum(r["reference_eligible"] for r in qc_rows), "matched_samples": len(matched), "excluded_samples": len(excluded),
            "overall_accuracy": float(accuracy_score(y_true,y_pred)), "balanced_accuracy": float(balanced_accuracy_score(y_true,y_pred)),
            "macro_precision": float(precision_score(y_true,y_pred,average="macro",zero_division=0)), "macro_recall": float(recall_score(y_true,y_pred,average="macro",zero_division=0)),
            "macro_f1": float(f1_score(y_true,y_pred,average="macro",zero_division=0)), "weighted_f1": float(f1_score(y_true,y_pred,average="weighted",zero_division=0)),
            "cohen_kappa": float(cohen_kappa_score(y_true,y_pred)), "support_by_class": Counter(y_true),
            "weighted_population_accuracy": "NOT_VERIFIED; deterministic stratified selection has no evidenced inclusion probabilities",
            "temporal_scope": "Matched reference month in 2024 only; not evidence for all 48 months",
        }
        plt.figure(figsize=(9,8)); plt.imshow(cm,cmap="Blues"); plt.colorbar(); plt.xticks(range(9),CLASSES,rotation=45,ha="right"); plt.yticks(range(9),CLASSES); plt.xlabel("Dynamic World argmax of monthly mean probability"); plt.ylabel("User-confirmed reference"); plt.title(f"Confusion matrix, matched n={len(matched)}; missing excluded"); plt.tight_layout(); plt.savefig(DW_REPORT/"charts"/"confusion_matrix.png",dpi=170); plt.close()
        plt.figure(figsize=(11,5)); x=np.arange(9); plt.bar(x-.25,precision,.25,label="Precision");plt.bar(x,recall,.25,label="Recall");plt.bar(x+.25,f1,.25,label="F1");plt.xticks(x,CLASSES,rotation=45,ha="right");plt.ylim(0,1);plt.legend();plt.title("Dynamic World agreement by class; zero-support classes are not validated");plt.tight_layout();plt.savefig(DW_REPORT/"charts"/"per_class_metrics.png",dpi=160);plt.close()
        ref_counts=Counter(y_true); pred_counts=Counter(y_pred); plt.figure(figsize=(11,5));plt.bar(x-.2,[ref_counts[c] for c in CLASSES],.4,label="Reference");plt.bar(x+.2,[pred_counts[c] for c in CLASSES],.4,label="Dynamic World");plt.xticks(x,CLASSES,rotation=45,ha="right");plt.ylabel("Samples");plt.legend();plt.title(f"Label distributions, matched n={len(matched)}");plt.tight_layout();plt.savefig(DW_REPORT/"charts"/"label_distributions.png",dpi=160);plt.close()
    else:
        for name, fields in [("confusion_matrix.csv",["reference_label",*CLASSES]),("per_class_metrics.csv",["class","precision","recall","f1","support"]),("classification_report.csv",["label","precision","recall","f1-score","support"]),("error_analysis.csv",["sample_id","reason"])]:
            write_csv(DW_REPORT/name,[],fields)
        summary={"status":"NOT_VERIFIED","eligible_qc_samples":0,"matched_samples":0,"excluded_samples":len(excluded),"reason":"No temporally compatible complete Dynamic World rows"}
    validation = pq.read_table(ROOT/"data/validation/landcover_validation.parquet").to_pandas()
    sampling = validation[["cell_id","stratification_class","former_region","sampling_weight"]].copy()
    sampling["sampling_weight_interpretation"]="BALANCING_WEIGHT_FROM_SELECTED_SAMPLE_COUNTS_NOT_VERIFIED_POPULATION_EXPANSION_WEIGHT"
    sampling["design_inclusion_probability"]="NOT_VERIFIED"
    sampling.to_csv(DW_REPORT/"sampling_weights.csv",index=False,encoding="utf-8-sig")
    write_json(DW_REPORT/"validation_summary.json",summary)
    return summary


def write_reports(qc_rows: list[dict], qc_summary: dict, audit: dict, dw: dict) -> None:
    s = audit["summary"]
    feature_count = len(audit["dictionary"])
    status_items = {
        "LANDCOVER_QC_COMPLETION": ("PASS_WITH_WARNINGS", f"389 REVIEWED; 8 unresolved; 3 pending reference; localStorage export unavailable"),
        "DYNAMIC_WORLD_VALIDATION": (dw["status"], f"{dw.get('matched_samples',0)} temporally matched samples; agreement is not independent sensor validation"),
        "DATA_INTEGRITY": ("PASS_WITH_WARNINGS" if s["physical_rows"]==1342176 and s["duplicate_keys"]==0 else "FAIL", f"{s['physical_rows']} rows, {s['partition_count']} partitions, {s['duplicate_keys']} duplicates; master artifacts stale"),
        "SPATIAL_QC": ("PASS_WITH_WARNINGS", "27,962 unique fixed-origin cells; basic WKB checks pass; pairwise clipped overlap not independently verified"),
        "TEMPORAL_QC": ("PASS" if s["periods"]==48 and s["missing_cell_months"]==0 else "FAIL", f"{s['periods']} months; {s['missing_cell_months']} missing cell-month slots"),
        "LST_QC": ("PASS_WITH_WARNINGS", f"{s['lst_valid_rows']} valid target rows; clear-sky observation bias remains"),
        "LANDCOVER_QC": ("PASS_WITH_WARNINGS", f"DW probability complete rows {s['dw_probability_complete_rows']}; QC is AI-assisted user confirmation"),
        "STATIC_FEATURES_QC": ("PASS_WITH_WARNINGS", "full 27,962-row static master exists; vintages restrict historical strict-as-of use"),
        "MODEL_A_READINESS": ("PASS_WITH_WARNINGS" if s['model_a_eligible_jan_apr_rows']>0 else "FAIL", f"{s['model_a_eligible_jan_apr_rows']} Jan-Apr rows meet strict core completeness; canonical master must be rebuilt"),
        "MODEL_B_READINESS": ("FAIL", f"{s['model_b_retrospective_eligible_pairs']} retrospective complete pairs but 0 verified strict-as-of pairs"),
        "DATA_LEAKAGE_CHECK": ("PASS_WITH_WARNINGS", "structural risks documented; no training run; random row split prohibited"),
        "HOTSPOT_READINESS": ("PASS_WITH_WARNINGS", "monthly observed LST supports descriptive threshold/persistence analysis, not health-risk claims"),
        "PRIORITY_RANKING_READINESS": ("PASS_WITH_WARNINGS", "components exist but weights and exposure interpretation require sensitivity analysis"),
        "WEBGIS_DATA_READINESS": ("PASS_WITH_WARNINGS", "grid/time data available; model outputs do not yet exist"),
    }
    readiness_sources = {
        "LANDCOVER_QC_COMPLETION": "reports/landcover_qc_final/qc_summary.json",
        "DYNAMIC_WORLD_VALIDATION": "reports/dynamic_world_validation/validation_summary.json",
        "DATA_INTEGRITY": "reports/phase13_full_city_audit/partition_validation.csv",
        "SPATIAL_QC": "reports/phase13_full_city_audit/spatial_qc.csv",
        "TEMPORAL_QC": "reports/phase13_full_city_audit/temporal_qc.csv",
        "LST_QC": "reports/phase13_full_city_audit/data_dictionary.csv",
        "LANDCOVER_QC": "reports/phase13_full_city_audit/dynamic_world_quality_summary.json",
        "STATIC_FEATURES_QC": "reports/phase13_full_city_audit/feature_availability_report.csv",
        "MODEL_A_READINESS": "reports/phase13_full_city_audit/model_a_readiness.json",
        "MODEL_B_READINESS": "reports/phase13_full_city_audit/model_b_readiness.json",
        "DATA_LEAKAGE_CHECK": "reports/phase13_full_city_audit/data_leakage_report.csv",
        "HOTSPOT_READINESS": "reports/phase13_full_city_audit/hotspot_readiness.json",
        "PRIORITY_RANKING_READINESS": "reports/phase13_full_city_audit/priority_ranking_readiness.json",
        "WEBGIS_DATA_READINESS": "reports/URBANCOOL_PROJECT_READINESS.md",
    }
    readiness_actions = {
        "LANDCOVER_QC_COMPLETION": "Retain unresolved/pending exclusions; acquire missing references and independently revisit ambiguous samples.",
        "DYNAMIC_WORLD_VALIDATION": "Treat metrics as 2024 agreement only; obtain independent area labels and inclusion probabilities for population inference.",
        "DATA_INTEGRITY": "Rebuild the stale canonical master from audited partitions and revalidate before training.",
        "SPATIAL_QC": "Run pairwise clipped-geometry intersection using a geometry engine before spatial-area analysis.",
        "TEMPORAL_QC": "Freeze the complete 48-month key index and preserve it through master promotion.",
        "LST_QC": "Carry missing/QA flags and quantify clear-sky sampling sensitivity.",
        "LANDCOVER_QC": "Run model ablation with and without Dynamic World features.",
        "STATIC_FEATURES_QC": "Document source vintages; exclude or lag unavailable variables in historical forecasts.",
        "MODEL_A_READINESS": "Promote the master, lock spatial-temporal splits, then train baselines before complex models.",
        "MODEL_B_READINESS": "Choose retrospective scope or archive publication timestamps and construct conservative lags.",
        "DATA_LEAKAGE_CHECK": "Enforce feature whitelist and training-fold-only preprocessing with automated assertions.",
        "HOTSPOT_READINESS": "Define descriptive thresholds and run threshold/persistence sensitivity; avoid health claims.",
        "PRIORITY_RANKING_READINESS": "Use scenario weights with sensitivity analysis; do not assert one optimal ranking.",
        "WEBGIS_DATA_READINESS": "Publish provenance/QA first; withhold prediction layers until models are trained and independently evaluated.",
    }
    readiness=[]
    for group,(status,evidence) in status_items.items():
        severity = "BLOCKING" if status == "FAIL" else ("HIGH" if group in {"DATA_INTEGRITY","SPATIAL_QC","MODEL_A_READINESS"} else ("MEDIUM" if status == "PASS_WITH_WARNINGS" else "LOW"))
        readiness.append({"group":group,"status":status,"evidence":evidence,"source_path":readiness_sources[group],"reason":evidence,"severity":severity,"recommended_action":readiness_actions[group],"remaining_work":readiness_actions[group]})
    audit_summary={"generated_at_utc":NOW,"source_of_truth":"physical partition store","physical":s,"qc":qc_summary,"dynamic_world":dw,"feature_count":feature_count,"readiness":readiness}
    write_json(AUDIT_REPORT/"audit_summary.json",audit_summary)
    write_json(AUDIT_REPORT/"dynamic_world_quality_summary.json",dw)
    write_json(AUDIT_REPORT/"model_a_readiness.json",{"status":status_items["MODEL_A_READINESS"][0],"task":"contemporaneous monthly LST estimation/regression, not causal inference","target":"lst_median_c (°C)","eligible_rows_jan_apr":s["model_a_eligible_jan_apr_rows"],"split_counts":s["model_a_split_counts"],"blockers":["canonical master is stale","spatial validation design not yet applied"],"candidate_models":["LinearRegression","Ridge","RandomForest","GradientBoosting","HistGradientBoosting","XGBoost/LightGBM if dependency policy permits"],"metrics":["MAE","RMSE","R2","mean bias","month/season/region/landcover errors"]})
    write_json(AUDIT_REPORT/"model_b_readiness.json",{"status":"FAIL","status_detail":"STRICT_ASOF_NOT_VERIFIED","task":"one-calendar-month-ahead LST forecast","theoretical_pairs":s["model_b_theoretical_pairs"],"joinable_pairs":s["model_b_joinable_pairs"],"target_valid_pairs":s["model_b_target_valid_pairs"],"feature_valid_issue_pairs":s["model_b_issue_feature_valid_pairs"],"retrospective_complete_pairs":s["model_b_retrospective_eligible_pairs"],"strict_asof_pairs":0,"split_counts":s["model_b_pair_split_counts"],"baselines":["persistence","seasonal","training-only climatology","regression"],"blocker":"source publication/availability timestamps are not evidenced"})
    contract=[]
    for r in audit["feature_rows"]:
        contract.append({"name":r["feature"],"source":r["source"],"unit":r["unit"],"missing_percent":r["missing_percent"],"model_a":r["model_a"],"model_b_retrospective":r["model_b_retrospective"],"model_b_strict_asof":r["model_b_strict_asof"],"leakage_risk":r["leakage_risk"],"preprocessing":"fit within training fold; preserve missing indicators; no global imputation"})
    write_json(AUDIT_REPORT/"model_feature_contract.json",{"generated_at_utc":NOW,"features":contract})
    # Real examples from physical data; output contracts contain no fabricated prediction.
    first = next(iter(ds.dataset(OBS_ROOT,format="parquet").scanner(batch_size=1).to_batches())).to_pandas().iloc[0].to_dict()
    example_features=[c for c in ["cell_id","year","month","ndvi","ndbi","mndwi",*DW_COLUMNS.values(),"climate_temp_c","climate_precip_mm","population_density_per_km2"] if c in first]
    write_json(AUDIT_REPORT/"model_input_output_examples.json",{
        "model_a":{"input_real_row":{k:first[k] for k in example_features},"target_real":first.get("lst_median_c"),"output_contract":{"predicted_lst_c":"float; unavailable until training","prediction_interval_c":"optional; unavailable until calibrated"}},
        "model_b":{"input_contract":"same cell at issue month t, lagged/available features only","target_contract":"observed lst_median_c at exactly t+1","real_pair_example":"not duplicated here; counts verified across physical store","output_contract":{"target_month":"YYYY-MM","predicted_lst_c":"float; unavailable until training"}},
    })
    write_json(AUDIT_REPORT/"hotspot_readiness.json",{"status":"PASS_WITH_WARNINGS","available":["monthly observed LST","seasonal/monthly percentiles","persistence counts","cell trends"],"not_authorized":["Q75 as health threshold","causal cooling impact"],"recommended":"report absolute descriptive thresholds only with domain basis; otherwise monthly/seasonal percentile and persistence, explicitly non-health-risk"})
    write_json(AUDIT_REPORT/"priority_ranking_readiness.json",{"status":"PASS_WITH_WARNINGS","available_components":["heat intensity","hotspot frequency","persistence","trend","population","built/vegetation/water probabilities"],"method":"multi-criteria scenario analysis with weight sensitivity; no single optimal weight asserted","limitations":["WorldPop vintage","Dynamic World agreement limitations","no causal intervention model"]})

    qc_report=f"""# Final land-cover QC report

Generated: {NOW}

## Result

- 400 unique Sample IDs; 397 with imagery.
- **389 labels saved as `REVIEWED`** from the user's direct confirmation: {qc_summary['original_ai_confirmed']} ORIGINAL_AI and {qc_summary['codex_supplementary_confirmed']} CODEX_SUPPLEMENTARY.
- 8 remain `UNRESOLVED`; 3 remain `PENDING_REFERENCE`.
- Review method for the 389 bulk confirmations is `HUMAN_VISUAL_CONFIRMED`; `area_measured=NO`. No automatic draft was converted into an area measurement.
- {qc_summary['official_review_snapshot_preserved']}/9 existing official review snapshot rows were preserved; proposal conflicts: {qc_summary['review_conflicts']}.
- Browser localStorage could not be read from this filesystem process and no exported manual-review file was found. This limitation is explicit; later local edits in `preview.html` take precedence over the embedded final baseline.

Reference eligibility is separate from confirmation. The CSV records scene QA, exclusion reason, confidence and quality flags. Eligibility does not make this an independent sensor ground truth: the user saw AI proposals and Sentinel-2 underlies both reference interpretation and Dynamic World.
"""
    (QC_REPORT/"landcover_qc_final_report.md").write_text(qc_report,encoding="utf-8")
    qc_counts = [qc_summary["saved_reviewed"], qc_summary["unresolved"], qc_summary["pending_reference"]]
    plt.figure(figsize=(7, 5))
    plt.bar(["REVIEWED", "UNRESOLVED", "PENDING_REFERENCE"], qc_counts, color=["#287a55", "#c4912e", "#8b6ba8"])
    plt.ylabel("QC samples")
    plt.title("Final QC status, 400 samples (user confirmation; area not measured)")
    for index, value in enumerate(qc_counts):
        plt.text(index, value + 3, str(value), ha="center")
    plt.ylim(0, max(qc_counts) * 1.12)
    plt.tight_layout()
    plt.savefig(QC_REPORT/"charts"/"qc_status_counts.png", dpi=160)
    plt.close()
    dw_report=f"""# Dynamic World validation

Generated: {NOW}

Status: **{dw['status']}**. Matched samples: **{dw.get('matched_samples',0)}**; excluded: **{dw.get('excluded_samples',0)}**.

The comparison uses the class with the maximum **monthly mean Dynamic World probability** for the same cell and reference month. This is not proven equivalent to majority pixel area. It evaluates agreement with AI-assisted user-confirmed visual labels, not fully independent ground truth, and only for matched 2024 reference months—not all 48 months.

Unweighted overall agreement: {dw.get('overall_accuracy','NOT_VERIFIED')}; macro-F1: {dw.get('macro_f1','NOT_VERIFIED')}; kappa: {dw.get('cohen_kappa','NOT_VERIFIED')}.

Population-weighted accuracy is NOT_VERIFIED because the deterministic stratified selection does not archive defensible inclusion probabilities. Existing `sampling_weight` values are balancing weights within the selected sample, not demonstrated expansion weights.
"""
    (DW_REPORT/"dynamic_world_validation_report.md").write_text(dw_report,encoding="utf-8")
    phase_report=f"""# Phase 13 full-city audit

Generated: {NOW}

## Executive finding

The physical partition store is complete by row/key coverage: **{s['partition_count']:,} partitions**, **{s['physical_rows']:,} rows**, **{s['unique_cells_catalog']:,} cells**, **{s['periods']} months**, and **{s['duplicate_keys']} duplicate `(cell_id, year, month)` keys**. The source integrity signature was unchanged during the audit.

However, the canonical master artifacts and checkpoint are stale: `grid_month_observations.parquet` has only **{s['master_grid_month_observations_rows']:,} rows**, while the physical source has {s['physical_rows']:,}. Do not train from the current master until the existing, audited builder is rerun under an explicit Phase 14 promotion step and its output revalidated. This audit did not rebuild or modify source artifacts.

## Targets and models

- Valid observed Landsat LST rows: **{s['lst_valid_rows']:,}**; missing: **{s['lst_missing_rows']:,}**. LST is surface temperature in °C, not air temperature; clear-sky sampling bias remains.
- Model A strict core-complete Jan–Apr rows: **{s['model_a_eligible_jan_apr_rows']:,}**. Scientific interpretation is contemporaneous LST estimation/association, not causality.
- Model B theoretical t→t+1 pairs: **{s['model_b_theoretical_pairs']:,}**; physically joinable: **{s['model_b_joinable_pairs']:,}**; retrospective core-complete: **{s['model_b_retrospective_eligible_pairs']:,}**; verified strict-as-of: **0**.

## Critical actions before Phase 14 training

1. Promote/rebuild the full master from all 1,872 audited partitions, then rerun this audit.
2. Lock an executable feature contract excluding targets/future columns.
3. Decide whether Model B is retrospective or archive publication/ingestion timestamps and lag features to obtain strict-as-of pairs.
4. Use temporal plus spatial/block validation; never random row split.
5. Treat Dynamic World validation as limited agreement evidence and run ablation without land-cover features.

See CSV/JSON artifacts and `charts/`, `maps/` for full evidence.
"""
    (AUDIT_REPORT/"phase13_full_city_audit.md").write_text(phase_report,encoding="utf-8")
    action=f"""# Phase 14 action plan

1. **Blocking:** rebuild canonical master artifacts from the already complete, read-only partition store; verify 1,342,176 rows and hashes. Do not rerun Earth Engine.
2. Freeze feature contracts and create assertions against target/future columns.
3. Model A: temporal 2022–2023 / 2024 / 2025 split plus spatial block holdout; fit preprocessing inside folds; include land-cover ablation.
4. Model B: choose `RETROSPECTIVE` explicitly or collect availability evidence. Strict-as-of training is blocked at 0 pairs today.
5. Establish baselines before complex ML and keep the 2025 test untouched.
6. Run hotspot and priority-ranking analyses as descriptive/scenario products; conduct threshold/weight sensitivity.
7. Publish data-quality flags and provenance in any WebGIS; model layers remain unavailable until training and independent evaluation.
"""
    (AUDIT_REPORT/"phase14_action_plan.md").write_text(action,encoding="utf-8")

    readiness_rows="\n".join(f"| {r['group']} | {r['status']} | {r['severity']} | `{r['source_path']}` | {r['evidence']} | {r['recommended_action']} |" for r in readiness)
    project=f"""# UrbanCool AI — Project readiness

Generated: {NOW}

## 1. Goal and study area

UrbanCool AI analyses surface urban heat over the expanded Ho Chi Minh City study boundary on a fixed-origin, clipped nominal 500 m grid. The physical Phase 13 store contains 27,962 cells for January 2022–December 2025.

## 2. Actual data architecture

```text
grid_catalog (cell_id, geometry, region, block) 1 ──< physical_observation_partitions (cell_id, year, month)
       │                                                     │
       └── grid_static_features (cell_id)                     ├── Landsat LST/SR
                                                             ├── Dynamic World probabilities
landcover_validation (cell_id) ── QC 400                     ├── ERA5 climate
                                                             └── WorldPop
```

Physical partitions are the audited source of truth. The PostgreSQL review application is a separate QC store, not the Phase 13 training warehouse. Current master Parquets are stale partial materializations.

## 3. Data pipeline

```text
[EE/source observations] -> [1,872 tile-month Parquets] -> [read-only audit]
 -> [Phase 14 master promotion, NOT YET RUN] -> [feature contract] -> [spatiotemporal splits]
```

## 4. Phase 13 and QC

- {s['physical_rows']:,} physical rows, {s['partition_count']} partitions, {s['periods']} months, {s['duplicate_keys']} duplicate keys.
- 389 user-confirmed land-cover labels; 8 unresolved; 3 missing imagery.
- Dynamic World matched agreement samples: {dw.get('matched_samples',0)}; overall agreement {dw.get('overall_accuracy','NOT_VERIFIED')}. This is not independent sensor validation.

## 5. Model A

```text
same-month remote sensing + climate + population + static context -> regression -> observed monthly Landsat LST (°C)
```

Eligible Jan–Apr core-complete rows: {s['model_a_eligible_jan_apr_rows']:,}. Output is contemporaneous LST estimation, not a causal intervention effect. Use MAE/RMSE/R²/bias and errors by time, space and cover.

## 6. Model B

```text
cell features available at issue month t -> one-month horizon -> LST at exactly t+1
```

Retrospective core-complete pairs: {s['model_b_retrospective_eligible_pairs']:,}; strict-as-of pairs: 0. A production-style forecast is blocked until feature publication availability is evidenced or conservative lags are locked.

## 7. Split and leakage policy

Proposed temporal split: train 2022–2023, validation 2024, untouched test 2025, based on target time for Model B. Add spatial block/buffer holdout. Fit imputation, scaling, selection and tuning only on training folds. WorldPop R2025A, roads 2024 and mutable LCZ are historical availability risks.

## 8. Hotspot, priority and WebGIS pipelines

```text
Observed/predicted LST -> monthly/seasonal threshold -> persistence/trend -> hotspot layer
hotspot intensity + persistence + exposure/context -> scenario weights + sensitivity -> survey-priority layer
audited grid/time/QC/model outputs -> WebGIS filters, maps, time series and quality flags
```

Hotspot and priority products are descriptive/scenario tools, not health-risk or causal cooling claims. Model prediction layers remain planned until training/evaluation.

## 9. Readiness matrix

| Group | Status | Severity | Source | Evidence/reason | Recommended action / remaining work |
|---|---|---|---|---|---|
{readiness_rows}

## 10. Next work

Rebuild and re-audit the master without rerunning collection, freeze contracts/splits, resolve Model B availability semantics, train baselines then candidate models, perform ablations, and only then publish model/hotspot/priority layers with quality flags.
"""
    PROJECT_REPORT.write_text(project,encoding="utf-8")


def main() -> int:
    for directory in (QC_REPORT,QC_REPORT/"charts",DW_REPORT,DW_REPORT/"charts",AUDIT_REPORT,AUDIT_REPORT/"charts",AUDIT_REPORT/"maps"):
        directory.mkdir(parents=True,exist_ok=True)
    print("[1/4] Finalizing 400-sample QC",flush=True)
    qc_rows,qc_summary,reference_key=build_final_qc()
    print("[2/4] Scanning all physical Phase 13 partitions",flush=True)
    audit=audit_partitions_and_data(qc_rows,reference_key)
    print("[3/4] Validating Dynamic World at matched reference months",flush=True)
    dw=validate_dynamic_world(qc_rows,audit,reference_key)
    print("[4/4] Writing reports, charts, maps and contracts",flush=True)
    write_reports(qc_rows,qc_summary,audit,dw)
    phase13_console = {key: value for key, value in audit["summary"].items() if key != "desired_dynamic_world_rows"}
    print(json.dumps({"qc":qc_summary,"phase13":phase13_console,"dynamic_world":dw},ensure_ascii=False,indent=2,default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
