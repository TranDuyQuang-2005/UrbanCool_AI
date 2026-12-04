"""Independent post-run validator for Phase 15 Model A artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
MANIFEST14 = ROOT / "data" / "full_city" / "master" / "phase14_master_manifest.json"
FORBIDDEN = {"lst_median_c", "lst_p90_c", "lst_valid_pixel", "lst_obs_count", "target_lst_c", "target_lst_missing", "remote_task_id", "export_tile_id"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(name: str, condition: bool, evidence: Any) -> dict[str, Any]:
    return {"check": name, "status": "PASS" if condition else "FAIL", "evidence": evidence}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    artifact = args.artifact_dir.resolve()
    output = args.output or artifact / "validation_results.json"
    checks: list[dict[str, Any]] = []

    required = [
        "best_model.joblib", "preprocessing_pipeline.joblib", "feature_contract.json", "training_config.json",
        "random_seed.json", "training_history.json", "metrics.json", "metrics.csv", "predictions.parquet",
        "actual_vs_predicted.png", "residual_distribution.png", "error_by_month.png", "error_spatial_map.png",
        "feature_importance.csv", "feature_importance.png", "ablation_metrics.csv", "ablation_comparison.png",
        "training_resource_report.json", "training_resource_report.csv", "spatial_cv_metrics.csv",
        "selection_bias_environment.csv", "phase15_model_a_report.md", "artifact_manifest.json",
        "algorithm_selection_lock.json", "model_selection.json",
    ]
    missing = [name for name in required if not (artifact / name).is_file()]
    checks.append(check("required_artifacts", not missing, missing))

    manifest = json.loads((artifact / "artifact_manifest.json").read_text(encoding="utf-8"))
    bad_hashes = []
    for item in manifest["files"]:
        path = artifact / item["path"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            bad_hashes.append(item["path"])
    checks.append(check("artifact_hashes", not bad_hashes, bad_hashes))

    phase14 = json.loads(MANIFEST14.read_text(encoding="utf-8"))
    expected_master = next(a["sha256"] for a in phase14["artifacts"] if a["artifact"] == "grid_month_features.parquet")
    actual_master = sha256_file(MASTER)
    checks.append(check("phase14_master_unchanged", actual_master == expected_master, {"expected": expected_master, "actual": actual_master}))
    pf = pq.ParquetFile(MASTER)
    checks.append(check("master_shape", pf.metadata.num_rows == 1_342_176 and len(pf.schema_arrow.names) == 109, {"rows": pf.metadata.num_rows, "columns": len(pf.schema_arrow.names)}))

    config = json.loads((artifact / "training_config.json").read_text(encoding="utf-8"))
    used = {feature for group in config["feature_groups"].values() for feature in group}
    checks.append(check("no_forbidden_predictors", not (used & FORBIDDEN), sorted(used & FORBIDDEN)))
    checks.append(check("split_contract", config["temporal_split"] == {"train": "2022-2023", "validation": "2024", "test": "2025"}, config["temporal_split"]))
    checks.append(check("test_not_used_for_selection", config.get("test_selection_use") == "PROHIBITED_AND_NOT_USED", config.get("test_selection_use")))
    checks.append(check("train_only_preprocessing_contract", "train only" in config.get("preprocessing_rule", ""), config.get("preprocessing_rule")))
    algorithm_lock = json.loads((artifact / "algorithm_selection_lock.json").read_text(encoding="utf-8"))
    model_lock = json.loads((artifact / "model_selection.json").read_text(encoding="utf-8"))
    checks.append(check("algorithm_locked_before_test", bool(algorithm_lock.get("locked_at_utc_before_test_evaluation")) and "test unopened" in algorithm_lock.get("selection_rule", ""), algorithm_lock))
    checks.append(check("feature_group_locked_before_test", bool(model_lock.get("locked_at_utc_before_test_evaluation")) and "test not used" in model_lock.get("selection_rule", ""), model_lock))

    metrics_json = json.loads((artifact / "metrics.json").read_text(encoding="utf-8"))
    checks.append(check("run_status", metrics_json.get("status") == "PASS", metrics_json.get("status")))
    checks.append(check("readiness_honest", metrics_json.get("readiness_status") == "NOT_READY_FOR_OPERATIONAL_INTEGRATION", metrics_json.get("readiness_status")))
    algorithms = set(pd.read_csv(artifact / "algorithm_screening_metrics.csv")["algorithm"])
    required_algorithms = {"MEAN_BASELINE", "CLIMATOLOGY_BASELINE", "RIDGE", "RANDOM_FOREST", "LIGHTGBM", "XGBOOST", "CATBOOST"}
    checks.append(check("all_required_algorithms", required_algorithms <= algorithms, sorted(algorithms)))
    spatial = pd.read_csv(artifact / "spatial_cv_metrics.csv")
    fold_counts = spatial[spatial["status"] == "PASS"].groupby("feature_group")["spatial_fold"].nunique().to_dict()
    checks.append(check("five_spatial_folds_each_group", set(fold_counts.values()) == {5} and len(fold_counts) == 4, fold_counts))

    pred = pd.read_parquet(artifact / "predictions.parquet")
    required_pred_cols = {"cell_id", "year", "month", "actual_lst_c", "predicted_lst_c", "residual_c", "absolute_error_c"}
    checks.append(check("prediction_schema", required_pred_cols <= set(pred.columns), list(pred.columns)))
    recomputed = {
        "mae": float(mean_absolute_error(pred["actual_lst_c"], pred["predicted_lst_c"])),
        "rmse": float(math.sqrt(mean_squared_error(pred["actual_lst_c"], pred["predicted_lst_c"]))),
        "r2": float(r2_score(pred["actual_lst_c"], pred["predicted_lst_c"])),
        "mean_bias_error": float(np.mean(pred["predicted_lst_c"] - pred["actual_lst_c"])),
    }
    claimed = metrics_json["selected_native_test_metrics"]
    delta = {key: abs(recomputed[key] - claimed[key]) for key in recomputed}
    checks.append(check("prediction_metrics_recomputed", max(delta.values()) < 1e-6, {"recomputed": recomputed, "claimed": claimed, "absolute_delta": delta}))

    missing_pred = pd.read_parquet(artifact / "missing_lst_predictions_unverified.parquet")
    safe_status = set(missing_pred["prediction_status"].unique()) <= {"UNVERIFIED_MODEL_INFERENCE_NOT_GROUND_TRUTH"}
    checks.append(check("missing_predictions_not_ground_truth", safe_status and "actual_lst_c" not in missing_pred.columns, {"rows": len(missing_pred), "statuses": sorted(missing_pred["prediction_status"].unique())}))
    model = joblib.load(artifact / "best_model.joblib")
    selected_group = metrics_json["model_selection"]["feature_group"]
    expected_features = len(config["feature_groups"][selected_group])
    actual_features = int(getattr(model, "n_features_in_", expected_features))
    checks.append(check("checkpoint_feature_count", actual_features == expected_features, {"expected": expected_features, "actual": actual_features}))

    status = "PASS" if all(item["status"] == "PASS" for item in checks) else "FAIL"
    result = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": status, "artifact_dir": artifact.as_posix(), "checks": checks}
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
