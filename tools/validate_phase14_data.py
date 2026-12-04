"""Independent post-promotion validation for Phase-14 prepared datasets."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "full_city" / "master"
OBS_ROOT = ROOT / "data" / "full_city" / "observations"
REPORT = ROOT / "reports" / "phase14_data_preparation"
EXPECTED_ROWS = 1_342_176
EXPECTED_CELLS = 27_962
EXPECTED_PERIODS = 48


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def source_signature(parts: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in parts:
        digest.update(path.relative_to(OBS_ROOT).as_posix().encode())
        digest.update(str(path.stat().st_size).encode())
        digest.update(sha256_file(path).encode())
    return digest.hexdigest()


def add(checks: list[dict], name: str, passed: bool, evidence) -> None:
    checks.append({"check": name, "status": "PASS" if passed else "FAIL", "evidence": evidence})


def main() -> int:
    checks: list[dict] = []
    manifest = json.loads((MASTER / "phase14_master_manifest.json").read_text(encoding="utf-8"))
    required_reports = [
        "phase14_data_preparation_report.md", "readiness_summary.json", "master_rebuild_report.json",
        "join_validation.csv", "feature_coverage.csv", "geometry_validation.json",
        "lst_missing_analysis.csv", "model_a_dataset_summary.json", "model_b_dataset_summary.json",
        "model_feature_contract.json", "feature_availability_report.csv", "leakage_validation.json",
        "split_summary.csv", "model_input_output_examples.json", "unresolved_blockers.md",
    ]
    add(checks, "required_reports", all((REPORT / name).stat().st_size > 0 for name in required_reports), required_reports)

    expected_rows = {
        "grid_month_observations.parquet": EXPECTED_ROWS,
        "grid_month_features.parquet": EXPECTED_ROWS,
        "grid_month_targets.parquet": EXPECTED_ROWS,
        "lst_estimation_dataset.parquet": 1_157_877,
        "lst_forecasting_retrospective.parquet": 1_130_046,
        "lst_forecasting_strict_asof.parquet": 0,
        "phase14_eligibility_mask.parquet": EXPECTED_ROWS,
        "phase14_split_manifest.parquet": EXPECTED_ROWS,
    }
    for name, expected in expected_rows.items():
        actual = pq.ParquetFile(MASTER / name).metadata.num_rows
        add(checks, f"row_count:{name}", actual == expected, {"expected": expected, "actual": actual})

    grid = pq.read_table(MASTER / "grid_catalog.parquet").to_pandas()
    cell_index = {str(value): index for index, value in enumerate(grid.cell_id.astype(str))}
    area_lookup = dict(zip(grid.cell_id.astype(str), grid.boundary_intersection_m2.astype(float)))
    ratio_lookup = dict(zip(grid.cell_id.astype(str), grid.boundary_intersection_ratio.astype(float)))
    seen = np.zeros((EXPECTED_CELLS, EXPECTED_PERIODS), dtype=np.uint8)
    valid_target = 0
    missing_target = 0
    area_mismatch = 0
    ratio_mismatch = 0
    observations = pq.ParquetFile(MASTER / "grid_month_observations.parquet")
    region_lookup = dict(zip(grid.cell_id.astype(str), grid.former_region.astype(str)))
    block_lookup = dict(zip(grid.cell_id.astype(str), grid.spatial_block_id.astype(str)))
    region_mismatch = 0
    block_mismatch = 0
    for batch in observations.iter_batches(columns=["cell_id", "year", "month", "area_m2", "boundary_intersection_ratio", "former_region", "spatial_block_id", "lst_median_c", "lst_missing"], batch_size=65_536):
        frame = pa.Table.from_batches([batch]).to_pandas()
        ids = frame.cell_id.astype(str)
        ci = np.array([cell_index.get(value, -1) for value in ids], dtype=int)
        pi = (frame.year.astype(int).to_numpy() - 2022) * 12 + frame.month.astype(int).to_numpy() - 1
        if (ci < 0).any() or (pi < 0).any() or (pi >= EXPECTED_PERIODS).any():
            add(checks, "key_domain", False, "unknown cell or period")
            break
        np.add.at(seen, (ci, pi), 1)
        flags = frame.lst_missing.fillna(True).astype(bool).to_numpy()
        finite = np.isfinite(pd.to_numeric(frame.lst_median_c, errors="coerce").to_numpy(float))
        valid_target += int((~flags & finite).sum())
        missing_target += int((flags | ~finite).sum())
        expected_area = ids.map(area_lookup).to_numpy(float)
        expected_ratio = ids.map(ratio_lookup).to_numpy(float)
        area_mismatch += int((~np.isclose(frame.area_m2.to_numpy(float), expected_area, rtol=0, atol=1e-3)).sum())
        ratio_mismatch += int((~np.isclose(frame.boundary_intersection_ratio.to_numpy(float), expected_ratio, rtol=0, atol=1e-9)).sum())
        region_mismatch += int((frame.former_region.astype(str).to_numpy() != ids.map(region_lookup).to_numpy()).sum())
        block_mismatch += int((frame.spatial_block_id.astype(str).to_numpy() != ids.map(block_lookup).to_numpy()).sum())
    add(checks, "unique_complete_cell_month_matrix", int((seen == 1).sum()) == EXPECTED_ROWS and not (seen != 1).any(), {"exactly_once": int((seen == 1).sum()), "duplicates": int((seen > 1).sum()), "missing": int((seen == 0).sum())})
    add(checks, "lst_target_accounting", valid_target == 1_157_877 and missing_target == 184_299, {"valid": valid_target, "missing": missing_target})
    add(checks, "spatial_join_consistency", area_mismatch == 0 and ratio_mismatch == 0 and region_mismatch == 0 and block_mismatch == 0, {"area_mismatch": area_mismatch, "ratio_mismatch": ratio_mismatch, "region_mismatch": region_mismatch, "block_mismatch": block_mismatch})

    estimation = pq.ParquetFile(MASTER / "lst_estimation_dataset.parquet")
    estimation_bad = 0
    for batch in estimation.iter_batches(columns=["lst_median_c"], batch_size=65_536):
        values = pa.Table.from_batches([batch])["lst_median_c"].to_numpy(zero_copy_only=False)
        estimation_bad += int((~np.isfinite(values)).sum())
    add(checks, "model_a_observed_target_only", estimation_bad == 0, {"invalid_targets": estimation_bad})

    pair_pf = pq.ParquetFile(MASTER / "lst_forecasting_retrospective.parquet")
    bad_horizon = 0
    bad_issue_time = 0
    for batch in pair_pf.iter_batches(columns=["forecast_issue_date", "target_date"], batch_size=65_536):
        frame = pa.Table.from_batches([batch]).to_pandas()
        issue = pd.to_datetime(frame.forecast_issue_date)
        target = pd.to_datetime(frame.target_date)
        expected_target = (issue.dt.to_period("M") + 1).dt.to_timestamp()
        bad_horizon += int((target != expected_target).sum())
        bad_issue_time += int(((issue.dt.hour != 23) | (issue.dt.minute != 59) | (issue.dt.second != 59)).sum())
    add(checks, "model_b_exact_t_plus_1", bad_horizon == 0, {"bad_pairs": bad_horizon})
    add(checks, "model_b_issue_timestamp_contract", bad_issue_time == 0, {"bad_pairs": bad_issue_time})
    add(checks, "model_b_strict_asof_empty", pq.ParquetFile(MASTER / "lst_forecasting_strict_asof.parquet").metadata.num_rows == 0, "0 verified strict-as-of pairs")

    split_pf = pq.ParquetFile(MASTER / "phase14_split_manifest.parquet")
    bad_temporal_split = 0
    bad_fold = 0
    for batch in split_pf.iter_batches(columns=["year", "temporal_split", "spatial_fold"], batch_size=65_536):
        frame = pa.Table.from_batches([batch]).to_pandas()
        expected_split = np.where(frame.year.le(2023), "TRAIN_2022_2023", np.where(frame.year.eq(2024), "VALIDATION_2024", "TEST_2025"))
        bad_temporal_split += int((frame.temporal_split.to_numpy() != expected_split).sum())
        bad_fold += int((~frame.spatial_fold.between(0, 4)).sum())
    add(checks, "split_integrity", bad_temporal_split == 0 and bad_fold == 0, {"bad_temporal_split": bad_temporal_split, "bad_spatial_fold": bad_fold})

    model_a = json.loads((REPORT / "model_a_dataset_summary.json").read_text(encoding="utf-8"))
    eligibility_pf = pq.ParquetFile(MASTER / "phase14_eligibility_mask.parquet")
    eligibility_counts = {name: 0 for name in ["eligible_a_core", "eligible_a_without_dw", "eligible_a_with_dw", "eligible_a_extended"]}
    for batch in eligibility_pf.iter_batches(columns=list(eligibility_counts), batch_size=65_536):
        frame = pa.Table.from_batches([batch]).to_pandas()
        for name in eligibility_counts:
            eligibility_counts[name] += int(frame[name].fillna(False).sum())
    reported_counts = {"eligible_a_core":model_a["eligibility"]["A_CORE"], "eligible_a_without_dw":model_a["eligibility"]["A_WITHOUT_DW"], "eligible_a_with_dw":model_a["eligibility"]["A_WITH_DW"], "eligible_a_extended":model_a["eligibility"]["A_EXTENDED"]}
    add(checks, "model_a_eligibility_report_consistency", eligibility_counts == reported_counts, {"actual":eligibility_counts,"reported":reported_counts})

    artifact_hash_failures = []
    for item in manifest["artifacts"]:
        actual = sha256_file(MASTER / item["artifact"])
        if actual != item["sha256"]:
            artifact_hash_failures.append(item["artifact"])
    add(checks, "promoted_artifact_hashes", not artifact_hash_failures, artifact_hash_failures or "all match manifest")
    parts = sorted(OBS_ROOT.glob("year=*/month=*/export_tile_id=*/part.parquet"))
    signature = source_signature(parts)
    add(checks, "immutable_source_signature", len(parts) == 1_872 and signature == manifest["physical_partition_content_signature"], {"partitions": len(parts), "signature": signature})

    qc = json.loads((ROOT / "reports" / "landcover_qc_final" / "qc_summary.json").read_text(encoding="utf-8"))
    qc_ok = qc["confirmed_by_user"] == 389 and qc["unresolved"] == 8 and qc["pending_reference"] == 3 and qc["official_review_snapshot_preserved"] == 9
    add(checks, "qc_snapshot_preserved", qc_ok, {key: qc[key] for key in ["confirmed_by_user", "unresolved", "pending_reference", "official_review_snapshot_preserved"]})
    leftovers = [path.name for path in MASTER.glob(".phase14_*staging")] + [path.name for path in MASTER.glob(".phase14_rollback_*")]
    add(checks, "no_staging_or_rollback_leftovers", not leftovers, leftovers)
    readiness = json.loads((REPORT / "readiness_summary.json").read_text(encoding="utf-8"))
    add(checks, "no_training_claim", readiness["TRAINING_EXECUTED"] is False and manifest["models_trained"] is False, {"readiness": readiness["TRAINING_EXECUTED"], "manifest": manifest["models_trained"]})

    status = "PASS" if all(item["status"] == "PASS" for item in checks) else "FAIL"
    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": status, "checks": checks}
    (REPORT / "validation_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
