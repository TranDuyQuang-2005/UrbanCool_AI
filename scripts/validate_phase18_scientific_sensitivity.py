"""Independent local validator for terrain/support/B0 sensitivity artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_parallel_development"
RESULT = OUT / "independent_scientific_sensitivity_validation.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    checks: list[dict[str, object]] = []

    def check(name: str, condition: bool, evidence: object) -> None:
        checks.append({"check": name, "pass": bool(condition), "evidence": evidence})

    required = [
        "terrain_sample_representativeness.csv", "terrain_sample_distribution.png",
        "terrain_sensitivity_metrics.csv", "terrain_sensitivity_report.md", "terrain_acquisition_decision.json",
        "dem_slope_canary_plan.json", "annual_support_sensitivity_protocol.json",
        "annual_support_sensitivity_results.csv", "annual_hotspot_stability.csv",
        "extreme_value_sensitivity_report.md", "model_b0_execution_protocol.json",
        "model_b0_authorization_proposal.json", "scientific_sensitivity_completion_report.md",
        "scientific_sensitivity_workstream_status.json",
        "scientific_sensitivity_runner_health.json",
    ]
    for name in required:
        check(f"required:{name}", (OUT / name).is_file(), str(OUT / name))

    decision = json.loads((OUT / "terrain_acquisition_decision.json").read_text(encoding="utf-8"))
    manifest = decision["manifest_validation"]
    check("terrain_count", decision["terrain_summary"]["logical_slots_before_filtering"] == 16_524, decision["terrain_summary"])
    check("manifest_identity", manifest["missing_cells"] == 26_585 and manifest["existing_reusable_cells"] == 1_377 and manifest["duplicate_cells"] == 0 and manifest["expected_final_static_coverage"] == 27_962, manifest)
    check("terrain_not_generalized", decision["full_study_area_representativeness"] is False, decision["classification"])
    check("no_acquisition", not decision["acquisition_opened"] and not decision["canary_submitted"], decision["classification"])

    protocol = json.loads((OUT / "annual_support_sensitivity_protocol.json").read_text(encoding="utf-8"))
    check("support_semantics", protocol["support_field"] == "valid_fraction_analysis_geometry" and protocol["prohibited_support_field"] == "raster_support_fraction_analysis_geometry", protocol["support_definition"])
    check("support_not_clipped", protocol["no_clipping_to_unit_interval"] is True, protocol["definition_max_absolute_recalculation_error"])
    check("scenario_frozen", [(x["scenario"], x["minimum_valid_fraction"]) for x in protocol["scenarios"]] == [("S0", 0.0), ("S1", .1), ("S2", .25), ("S3", .5)], protocol["scenarios"])

    support = pd.read_csv(OUT / "annual_support_sensitivity_results.csv")
    overall = support[support.record_type.eq("OVERALL")]
    s0 = overall[overall.scenario.eq("S0")]
    check("support_result_grain", len(overall) == 8 and not overall[["scenario", "threshold_branch"]].duplicated().any(), len(overall))
    check("s0_reproduces_1138", len(s0) == 2 and set(s0.persistent_hotspot_cells.astype(int)) == {1_138} and set(s0.jaccard_vs_canonical) == {1.0}, s0.to_dict("records"))
    fixed = overall[overall.threshold_branch.eq("A_FIXED_CANONICAL_THRESHOLDS")].sort_values("minimum_valid_fraction")
    check("eligible_monotonic", fixed.eligible_observations.is_monotonic_decreasing, fixed.eligible_observations.astype(int).tolist())

    stability = pd.read_csv(OUT / "annual_hotspot_stability.csv")
    check("stability_complete", len(stability) == 27_962 * 8 and not stability[["cell_id", "scenario", "threshold_branch"]].duplicated().any(), len(stability))
    check("not_estimable_explicit", stability.research_status.eq("NOT_ESTIMABLE").any(), int(stability.research_status.eq("NOT_ESTIMABLE").sum()))

    b0 = json.loads((OUT / "model_b0_execution_protocol.json").read_text(encoding="utf-8"))
    auth = json.loads((OUT / "model_b0_authorization_proposal.json").read_text(encoding="utf-8"))
    check("b0_not_run", b0["training_or_evaluation_executed"] is False and auth["status"] == "PROPOSED_NOT_AUTHORIZED", b0["status"])
    check("b1_b2_blocked", b0["verified_B1_pairs"] == 0 and b0["verified_B2_pairs"] == 0, [b0["verified_B1_pairs"], b0["verified_B2_pairs"]])
    check("future_labels_prohibited", b0["future_labels_in_climatology"] is False, b0["rolling_origin"])

    status = json.loads((OUT / "scientific_sensitivity_workstream_status.json").read_text(encoding="utf-8"))
    sources = {
        "grid": ROOT / "data/full_city/master/grid_catalog.parquet",
        "static": ROOT / "data/full_city/master/grid_static_features.parquet",
        "annual": ROOT / "reports/phase18_annual/full_city_2025_observed_lst.parquet",
        "hotspot": ROOT / "reports/phase18_annual/full_city_2025_persistent_hotspot.parquet",
    }
    current = {key: sha256(path) for key, path in sources.items()}
    check("source_checksums_preserved", current == status["source_checksums"], current)
    check("safety_boundaries", status["earth_engine_tasks_submitted"] == 0 and status["models_fit"] is False and status["blind_2026_accessed"] is False, status)
    health = json.loads((OUT / "scientific_sensitivity_runner_health.json").read_text(encoding="utf-8"))
    check("runner_health_before_after", health["health_pass"] is True and health["pre_analysis"]["runner_present"] and health["post_analysis"]["runner_present"] and health["pre_analysis"]["watchdog_present"] and health["post_analysis"]["watchdog_present"], health)

    passed = sum(bool(item["pass"]) for item in checks)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed == len(checks) else "FAIL",
        "checks_passed": passed, "checks_total": len(checks), "checks": checks,
    }
    RESULT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "checks_passed": passed, "checks_total": len(checks)}, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
