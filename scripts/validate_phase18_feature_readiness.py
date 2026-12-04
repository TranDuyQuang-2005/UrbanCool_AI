"""Independent local validator for Phase 18 feature-recovery deliverables."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psutil


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_parallel_development"
REQUIRED = [
    "feature_necessity_audit.csv", "feature_recovery_manifest_minimal.csv", "feature_recovery_alternatives.md",
    "local_feature_reuse_audit.json", "static_feature_recovery_readiness.json", "sentinel1_sentinel2_value_assessment.md",
    "model_b_availability_recovery_report.md", "model_b_baseline_execution_protocol.json", "annual_scientific_quality_review.md",
    "multiyear_hotspot_readiness.json", "integration_scalability_scope_audit.json", "scientific_readiness_matrix.csv",
    "final_feature_recovery_decision.md",
]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic(path: Path, value: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def runner_state() -> dict:
    commands = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            command = " ".join(proc.info.get("cmdline") or [])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if "run_phase18_historical_full.py" in command or "watch_phase18_historical_storage.ps1" in command:
            commands.append({"pid": proc.info["pid"], "command": command})
    return {"runner": any("run_phase18_historical_full.py" in item["command"] for item in commands), "watchdog": any("watch_phase18_historical_storage.ps1" in item["command"] for item in commands), "processes": commands}


def main() -> int:
    checks = []
    add = lambda name, passed, detail: checks.append({"name": name, "pass": bool(passed), "detail": detail})
    missing = [name for name in REQUIRED if not (OUT / name).is_file()]
    add("required_deliverables", not missing, missing)
    for name in ["local_feature_reuse_audit.json", "static_feature_recovery_readiness.json", "model_b_baseline_execution_protocol.json", "multiyear_hotspot_readiness.json", "integration_scalability_scope_audit.json"]:
        try:
            json.loads((OUT / name).read_text(encoding="utf-8"))
            add(f"valid_json:{name}", True, "valid")
        except Exception as error:
            add(f"valid_json:{name}", False, str(error))

    original = pd.read_csv(OUT / "feature_recovery_manifest_plan.csv")
    minimal = pd.read_csv(OUT / "feature_recovery_manifest_minimal.csv")
    add("original_manifest", len(original) == 5488, len(original))
    add("minimal_manifest", len(minimal) == 54 and set(minimal["source"]) == {"COPERNICUS_DEM_GLO30_2024_1"}, {"rows": len(minimal), "sources": sorted(minimal["source"].unique())})
    cells = [cell for encoded in minimal["cell_ids"].astype(str) for cell in encoded.split("|")]
    add("minimal_identity_unique", len(cells) == len(set(cells)) == 26585, {"rows": len(cells), "unique": len(set(cells))})
    static = pd.read_parquet(ROOT / "data/full_city/master/grid_static_features.parquet", columns=["cell_id", "elevation_m_mean", "slope_deg_mean", "dem_verified"])
    valid = static["elevation_m_mean"].notna() & static["slope_deg_mean"].notna() & static["dem_verified"].fillna(False)
    expected = set(static.loc[~valid, "cell_id"].astype(str))
    add("minimal_exact_missing_cells", set(cells) == expected, {"expected": len(expected), "actual": len(set(cells))})

    local = json.loads((OUT / "local_feature_reuse_audit.json").read_text(encoding="utf-8"))
    add("static_broadcast", sum(local["static_broadcast_mismatches"].values()) == 0, local["static_broadcast_mismatches"])
    add("master_checksum", sha(ROOT / "data/full_city/master/grid_month_features.parquet") == local["canonical_inputs"]["master_sha256"], local["canonical_inputs"]["master_sha256"])
    add("annual_checksum", sha(ROOT / "reports/phase18_annual/full_city_2025_observed_lst.parquet") == local["canonical_inputs"]["annual_sha256"], local["canonical_inputs"]["annual_sha256"])

    necessity = pd.read_csv(OUT / "feature_necessity_audit.csv").set_index("feature_group")
    add("sensor_full_collection_not_recommended", necessity.loc["SENTINEL_1", "classification"] == "HIGH_VALUE_OPTIONAL" and necessity.loc["SENTINEL_2", "classification"] == "REDUNDANT_CANDIDATE", necessity.loc[["SENTINEL_1", "SENTINEL_2"], "classification"].to_dict())
    eligibility = json.loads((OUT / "model_b_forecast_pair_eligibility.json").read_text(encoding="utf-8"))
    add("model_b_not_promoted", eligibility["strict_verified_pairs"]["B1_VERIFIED_LAGS"] == 0 and eligibility["strict_verified_pairs"]["B2_VERIFIED_DYNAMIC"] == 0, eligibility["strict_verified_pairs"])
    annual = json.loads((OUT / "annual_scientific_quality_summary.json").read_text(encoding="utf-8"))
    add("annual_counts", (annual["logical_slots"], annual["valid_observations"], annual["missing"]) == (335544, 221829, 113715), {key: annual[key] for key in ("logical_slots", "valid_observations", "missing")})
    add("qa_not_promoted", not annual["qa5_changed"] and not annual["c1_c2_promoted"], "qa_5 unchanged")
    hotspot = json.loads((OUT / "multiyear_hotspot_readiness.json").read_text(encoding="utf-8"))
    add("hotspot_not_published", hotspot["status"] == "PROPOSAL_FROZEN_NOT_EXECUTED" and not hotspot["multiyear_results_published"], hotspot["status"])
    scale = json.loads((OUT / "integration_scalability_scope_audit.json").read_text(encoding="utf-8"))
    add("no_full_integration_overclaim", not scale["final_integration_pass"] and not scale["full_historical_join"]["executed"], scale["full_historical_join"])
    live = runner_state()
    add("canonical_execution_alive", live["runner"] and live["watchdog"], live)
    add("e_drive_gate", psutil.disk_usage(str(ROOT)).free >= 20 * 1024**3, round(psutil.disk_usage(str(ROOT)).free / 1024**3, 3))

    passed = sum(item["pass"] for item in checks)
    report = {"generated_at_utc": utc(), "status": "PASS" if passed == len(checks) else "FAIL", "checks_passed": passed, "checks_total": len(checks), "checks": checks, "earth_engine_tasks_submitted": 0, "models_trained": False, "blind_2026_accessed": False}
    atomic(OUT / "independent_feature_readiness_validation.json", report)
    print(json.dumps({"status": report["status"], "passed": passed, "total": len(checks)}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
