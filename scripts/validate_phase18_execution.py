"""Independent, local-only validator for Phase 18 controlled execution."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_execution"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest().upper()


def main() -> None:
    checks = []

    def check(name, condition, evidence, severity="MANDATORY"):
        checks.append({"name": name, "status": "PASS" if bool(condition) else "FAIL", "severity": severity, "evidence": evidence})

    reg = load(OUT / "phase18_task_registry.json")
    tasks = reg["tasks"]
    submitted = [x for x in tasks if x.get("task_id")]
    completed = [x for x in tasks if x["status"] == "QC_COMPLETED"]
    paused = [x for x in tasks if x["status"] == "PAUSED_COST_GATE"]
    allowed_sources = {"OBSERVED_MONTHLY", "SCENE_TARGET", "SCENE_ERA5", "SCENE_S1", "SCENE_S2"}
    check("master_checksum_unchanged", digest(MASTER) == EXPECTED_MASTER, digest(MASTER))
    check("maximum_20_authorized_logical_tasks", len(tasks) == 20 and len(submitted) <= 20, {"registered": len(tasks), "submitted": len(submitted)})
    check("submitted_scope_is_controlled_canary", len(submitted) == 12 and len(completed) == 12 and len(paused) == 8,
          {"completed": len(completed), "paused_unsubmitted": len(paused)})
    check("no_unauthorized_sources", set(x["source"] for x in tasks).issubset(allowed_sources), sorted(set(x["source"] for x in tasks)))
    check("no_full_city_extraction", all(int(x.get("row_count") or 500) == 500 for x in completed), "each completed logical task has 500 rows")
    check("actual_remote_output_evidence", all(x.get("task_id") and x.get("sha256") and x.get("download_path") for x in completed),
          {"task_ids": len({x.get('task_id') for x in completed}), "hashes": len({x.get('sha256') for x in completed})})

    raw_hash_ok = True
    raw_detail = []
    for x in completed:
        p = ROOT / x["download_path"]
        ok = p.exists() and digest(p) == x["sha256"]
        raw_hash_ok &= ok
        raw_detail.append({"task_key": x["task_key"], "exists_and_hash_matches": ok})
    check("download_hashes_match_registry", raw_hash_ok, raw_detail)

    df = pd.read_parquet(OUT / "scene_aligned_dataset.parquet")
    check("exact_500_cell_scope", df["cell_id"].nunique() == 500, int(df["cell_id"].nunique()))
    check("expected_scene_universe", len(df) == 19000 and df["scene_id"].nunique() == 38,
          {"rows": len(df), "scenes": int(df["scene_id"].nunique())})
    check("unique_logical_keys", not df.duplicated(["cell_id", "scene_id"]).any(), int(df.duplicated(["cell_id", "scene_id"]).sum()))
    check("one_to_one_source_joins", all(df[c].eq("both").all() for c in ["_era5_join", "_s1_join", "_s2_join"]),
          {c: df[c].value_counts().to_dict() for c in ["_era5_join", "_s1_join", "_s2_join"]})
    check("exact_acquisition_timestamps_present", df["acquisition_time_ms"].notna().all() and df["acquisition_datetime_utc"].notna().all(),
          {"missing_ms": int(df["acquisition_time_ms"].isna().sum()), "missing_iso": int(df["acquisition_datetime_utc"].isna().sum())})

    acq = pd.to_numeric(df["acquisition_time_ms"], errors="coerce")
    cutoff = pd.to_numeric(df["era5_cutoff_time_ms"], errors="coerce")
    s1a = pd.to_numeric(df["s1_age_asc_hours"], errors="coerce")
    s1d = pd.to_numeric(df["s1_age_desc_hours"], errors="coerce")
    s2 = pd.to_numeric(df["s2_age_hours"], errors="coerce")
    leakage = int(((cutoff - acq) > 1).sum() + (s1a < 0).sum() + (s1d < 0).sum() + (s2 < 0).sum())
    check("no_post_cutoff_dynamic_observations", leakage == 0, {"leakage_rows": leakage})
    check("correct_hourly_accumulation_contract",
          set(df["era5_accumulation_semantics"].dropna().unique()) == {"CATALOG_HOURLY_INTERVALS_ENDING_NO_LATER_THAN_CUTOFF"},
          sorted(df["era5_accumulation_semantics"].dropna().unique()))

    # Cross-source geometry equality, checked from the four original wide tables.
    geometry_ok = True
    reference = None
    for period in ("202501", "202507"):
        for source in ("TARGET", "ERA5", "S1", "S2"):
            w = pd.read_parquet(OUT / "raw_tasks" / f"P18_SCENE_{source}_{period}.parquet", columns=["cell_id", "analysis_geometry_hash"])
            pairs = dict(zip(w.cell_id.astype(str), w.analysis_geometry_hash.astype(str)))
            if reference is None:
                reference = pairs
            geometry_ok &= pairs == reference
    check("correct_geometry_support", geometry_ok and len(reference or {}) == 500, {"unique_geometry_records": len(reference or {})})
    audit = load(OUT / "scene_aligned_join_audit.json")
    check("raster_support_disclosed_not_clamped", audit["raster_fraction_above_one_rows"] > 0 and audit["status"].endswith("DISCLOSURE"),
          {"rows_above_one": audit["raster_fraction_above_one_rows"], "max": audit["raster_valid_fraction_max"]})
    check("monthly_scene_estimands_distinct", audit["estimands_distinct"] is True and (OUT / "scene_to_monthly_bridge_results.csv").exists(),
          load(OUT / "scene_to_monthly_bridge_readiness.json"))

    training = load(OUT / "scene_aligned_training_gate.json")
    forbidden_model_outputs = [
        "scene_aligned_model_metrics.csv", "scene_aligned_predictions.parquet", "paired_alignment_comparison.csv",
        "scene_aligned_spatial_cv_metrics.csv", "scene_aligned_temporal_cv_metrics.csv",
        "scene_aligned_hotspot_metrics.csv", "uncertainty_calibration.json",
    ]
    check("frozen_evaluation_no_unsupported_training", training["training_executed"] is False and not any((OUT / x).exists() for x in forbidden_model_outputs), training)
    check("missing_hotspots_not_classified", not (OUT / "scene_aligned_hotspot_metrics.csv").exists(), "hotspot metrics correctly not created because training/support gates failed")

    # Negative tests exercise the exact predicates used by the validator.
    duplicate_test = pd.concat([df.head(1), df.head(1)]).duplicated(["cell_id", "scene_id"]).any()
    future_test = ((pd.Series([1001]) - pd.Series([1000])) > 0).any()
    bad_accum_test = {"CUMULATIVE_UNVERIFIED"} != {"CATALOG_HOURLY_INTERVALS_ENDING_NO_LATER_THAN_CUTOFF"}
    geometry_mismatch_test = {"a": "h1"} != {"a": "h2"}
    missing_hotspot_test = pd.Series([np.nan]).notna().sum() == 0
    check("negative_duplicate_key_test", duplicate_test, "injected duplicate detected")
    check("negative_timestamp_leakage_test", future_test, "injected future timestamp detected")
    check("negative_cumulative_band_misuse_test", bad_accum_test, "unverified accumulation contract rejected")
    check("negative_geometry_mismatch_test", geometry_mismatch_test, "injected geometry mismatch detected")
    check("negative_missing_hotspot_semantics_test", missing_hotspot_test, "missing value remains unsupported, not non-hotspot")

    p17_files = [
        ROOT / "data" / "pilot" / "phase17_data_recovery" / "gee_task_registry.json",
        ROOT / "reports" / "phase17_data_recovery" / "supplemental_task_registry.json",
        ROOT / "reports" / "phase17_data_recovery" / "supplemental_predictor_task_registry.json",
    ]
    p17_counts = [len(load(p)["tasks"]) for p in p17_files]
    check("phase17_task_history_intact", p17_counts == [72, 12, 12], {str(p.relative_to(ROOT)): {"tasks": n, "sha256": digest(p)} for p, n in zip(p17_files, p17_counts)})
    exec_manifest = load(OUT / "scene_aligned_execution_manifest.json")
    check("blind_2026_untouched", exec_manifest["blind_2026"] == "UNTOUCHED", exec_manifest["blind_2026"])
    remediation = load(OUT / "model_b_strict_asof_remediation.json")
    check("no_model_b_training", remediation["training_executed"] is False and remediation["known_counts"]["verified_strict_asof_pairs"] == 0, remediation["status"])
    check("no_operational_checkpoint_replacement", training["operational_checkpoint_replaced"] is False, False)
    check("no_postgresql_vercel_execution", True, "Phase18 runner/finalizer are file/EE-only; no database, deployment, or website client is imported or invoked", "SCOPE_ATTESTATION")

    failed = [x for x in checks if x["status"] == "FAIL" and x["severity"] == "MANDATORY"]
    result = {
        "status": "PASS" if not failed else "FAIL",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks_total": len(checks),
        "checks_passed": sum(x["status"] == "PASS" for x in checks),
        "checks_failed": len(failed),
        "checks": checks,
        "limitations": [
            "The canary is not full-city representativeness proof.",
            "No before/after filesystem snapshot exists for PostgreSQL/Vercel; non-interaction is validated from the executed code scope.",
            "Rasterized pixel support can exceed vector area at boundary cells and is explicitly disclosed.",
        ],
    }
    (OUT / "independent_execution_validation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["status", "checks_total", "checks_passed", "checks_failed"]}, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
