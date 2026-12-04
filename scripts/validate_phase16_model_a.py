"""Independent artifact and safety validator for Phase 16 Model A."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data/full_city/master/grid_month_features.parquet"
MANIFEST = ROOT / "data/full_city/master/phase14_master_manifest.json"
OUT = ROOT / "reports/phase16_model_a"
RESULT = ROOT / "results/phase16_model_a"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> None:
    checks = []
    expected = {x["artifact"]: x for x in json.loads(MANIFEST.read_text(encoding="utf-8"))["artifacts"]}[MASTER.name]["sha256"].upper()
    checks.append({"check": "source_master_checksum", "status": "PASS" if sha(MASTER) == expected else "FAIL"})
    required = [
        OUT / "feature_inventory_109.csv", OUT / "target_semantics_audit.json",
        OUT / "root_cause_analysis.json", OUT / "missing_target_coverage.json",
        OUT / "evaluation_protocol.json", OUT / "algorithm_screening.csv",
        OUT / "feature_ablation.csv", OUT / "spatial_temporal_cv.csv",
        OUT / "gap_mask_simulation.csv", OUT / "uncertainty_calibration.json",
        OUT / "native_common_coverage_comparison.csv", OUT / "tiered_model_evaluation.json",
        OUT / "phase16_residual_spatial_autocorrelation.json", OUT / "feature_importance.csv",
        OUT / "scene_aligned_collection_plan.json", OUT / "training_resource_report.json",
        OUT / "phase15_phase16_historical_comparison.csv",
        OUT / "target_value_quality_audit.json",
        OUT / "validation_results.json", OUT / "phase16_model_a_report.md",
        RESULT / "model_a_phase16_candidate.joblib",
        RESULT / "historical_2025_predictions.parquet",
    ]
    for path in required:
        checks.append({"check": f"artifact:{path.relative_to(ROOT)}", "status": "PASS" if path.exists() and path.stat().st_size > 0 else "FAIL"})
    if (OUT / "feature_inventory_109.csv").exists():
        inv = pd.read_csv(OUT / "feature_inventory_109.csv")
        checks.append({"check": "inventory_109_rows", "status": "PASS" if len(inv) == 109 and inv.feature.nunique() == 109 else "FAIL", "rows": len(inv)})
        checks.append({"check": "target_not_predictor", "status": "PASS" if inv.loc[inv.feature == "lst_median_c", "eligible_as_predictor"].eq("NO").all() else "FAIL"})
    derived = ROOT / "data/full_city/derived/phase16_model_a_derived_features.parquet"
    checks.append({"check": "derived_is_separate", "status": "PASS" if derived.exists() and derived.resolve() != MASTER.resolve() else "FAIL"})
    if derived.exists():
        pf = pq.ParquetFile(derived)
        checks.append({"check": "derived_rows", "status": "PASS" if pf.metadata.num_rows == 1_342_176 else "FAIL", "rows": pf.metadata.num_rows})
        names = pf.schema_arrow.names
        checks.append({"check": "derived_no_current_target", "status": "PASS" if "lst_median_c" not in names else "FAIL"})
    if (OUT / "evaluation_protocol.json").exists():
        protocol = json.loads((OUT / "evaluation_protocol.json").read_text(encoding="utf-8"))
        checks.append({"check": "2025_historical_not_blind", "status": "PASS" if "not blind" in protocol.get("historical_benchmark", "").lower() else "FAIL"})
    if (OUT / "gap_mask_simulation.csv").exists():
        gap = pd.read_csv(OUT / "gap_mask_simulation.csv")
        checks.append({"check": "gap_target_removed_before_history", "status": "PASS" if len(gap) == 4 and gap.masked_target_removed_before_history_derivation.astype(bool).all() else "FAIL"})
    if (OUT / "native_common_coverage_comparison.csv").exists():
        comp = pd.read_csv(OUT / "native_common_coverage_comparison.csv")
        required_coverage = {"NATIVE_COMPLETE_CASE", "COMMON_COMPLETE_CASE"}
        checks.append({"check": "native_common_separated", "status": "PASS" if required_coverage <= set(comp.coverage) else "FAIL"})
    if (OUT / "scene_aligned_collection_plan.json").exists():
        plan = json.loads((OUT / "scene_aligned_collection_plan.json").read_text(encoding="utf-8"))
        checks.append({"check": "no_gee_task_launched", "status": "PASS" if plan.get("status") == "PLAN_ONLY_NO_GEE_TASK_LAUNCHED" else "FAIL"})
    if (RESULT / "model_a_phase16_candidate.joblib").exists():
        artifact = joblib.load(RESULT / "model_a_phase16_candidate.joblib")
        forbidden = {"lst_median_c", "lst_p90_c", "lst_valid_pixel", "lst_obs_count", "landsat_lst_scenes", "remote_task_id", "export_tile_id"}
        checks.append({"check": "checkpoint_no_forbidden_feature", "status": "PASS" if not (set(artifact["features"]) & forbidden) else "FAIL", "intersection": sorted(set(artifact["features"]) & forbidden)})
        checks.append({"check": "checkpoint_unapproved", "status": "PASS" if artifact.get("status") == "RESEARCH_CANDIDATE_NOT_OPERATIONAL" else "FAIL"})
    overall = "PASS" if all(x["status"] == "PASS" for x in checks) else "FAIL"
    result = {"status": overall, "checks": checks}
    (OUT / "independent_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if overall != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
