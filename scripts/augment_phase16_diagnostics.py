"""Coverage-fair comparisons and diagnostic supplements for Phase 16."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_phase16_model_a as p16  # noqa: E402
import run_phase15_model_a as p15  # noqa: E402

OUT = p16.OUT
RESULT = p16.RESULT


def fit_predict(df: pd.DataFrame, features: list[str], algorithm: str, config: dict,
                train: np.ndarray, evaluate: np.ndarray):
    model, row, idx, y, pred = p16.fit_eval(df, features, algorithm, config, train, evaluate)
    return model, row, idx, y, pred


def coverage_comparison(df: pd.DataFrame, algorithm: str, config: dict) -> pd.DataFrame:
    observed = df.lst_median_c.notna().to_numpy()
    years, months = df.year.to_numpy(), df.month.to_numpy()
    train_base = observed & (years <= 2023)
    val_base = observed & (years == 2024) & (months <= 6)
    hist_base = observed & (years == 2025)
    groups = {
        "OLD_CORE": p16.FEATURE_SETS["OLD_CORE"],
        "OPTICAL_CALENDAR": p16.FEATURE_SETS["OPTICAL_CALENDAR"],
        "DW_CALENDAR": p16.FEATURE_SETS["DW_CALENDAR"],
        "OPTICAL_HISTORY_SPATIAL": p16.FEATURE_SETS["OPTICAL_HISTORY_SPATIAL"],
    }
    union = list(dict.fromkeys(c for cols in groups.values() for c in cols))
    common_complete = df[union].notna().all(axis=1).to_numpy()
    rows = []
    for group, features in groups.items():
        native = df[features].notna().all(axis=1).to_numpy()
        for coverage, complete in [("NATIVE_COMPLETE_CASE", native), ("COMMON_COMPLETE_CASE", common_complete)]:
            tr = train_base & complete
            for split, ev in [("VALIDATION_2024_H1", val_base & complete), ("HISTORICAL_2025", hist_base & complete)]:
                if not tr.any() or not ev.any():
                    rows.append({"feature_set": group, "coverage": coverage, "split": split, "status": "INSUFFICIENT_ROWS", "train_n": int(tr.sum()), "evaluation_n": int(ev.sum())})
                    continue
                model, row, *_ = fit_predict(df, features, algorithm, config, tr, ev)
                row.update({"feature_set": group, "coverage": coverage, "split": split, "status": "PASS"})
                rows.append(row)
    table = pd.DataFrame(rows)
    table.drop(columns=["history"], errors="ignore").to_csv(OUT / "native_common_coverage_comparison.csv", index=False, encoding="utf-8-sig")
    return table


def tiered_evaluation(df: pd.DataFrame, algorithm: str, config: dict) -> dict:
    observed = df.lst_median_c.notna().to_numpy()
    years, months = df.year.to_numpy(), df.month.to_numpy()
    train_base = observed & (years <= 2023)
    val = observed & (years == 2024) & (months <= 6)
    miss = ~observed
    definitions = [
        ("DW", p16.FEATURE_SETS["DW_CALENDAR"], p16.DW),
        ("OPTICAL", p16.FEATURE_SETS["OPTICAL_CALENDAR"], p16.OPTICAL),
        ("CORE", p16.FEATURE_SETS["CORE_CALENDAR"], p16.CORE),
    ]
    models = {}
    for name, features, required in definitions:
        complete = df[required].notna().all(axis=1).to_numpy()
        models[name], _, *_ = fit_predict(df, features, algorithm, config, train_base & complete, val & complete)
    assignment = np.full(len(df), "UNAVAILABLE", dtype=object)
    for name, _, required in reversed(definitions):
        assignment[df[required].notna().all(axis=1).to_numpy()] = name
    pred = np.full(len(df), np.nan, dtype=np.float32)
    for name, features, _ in definitions:
        use = val & (assignment == name)
        if use.any(): pred[use] = models[name].predict(df.loc[use, features].to_numpy(np.float32))
    use = val & np.isfinite(pred)
    metrics = p16.met(df.loc[use, "lst_median_c"].to_numpy(np.float32), pred[use], df.loc[train_base, "lst_median_c"].to_numpy())
    val_routes = pd.Series(assignment[val]).value_counts().to_dict()
    miss_routes = pd.Series(assignment[miss]).value_counts().to_dict()
    result = {"status": "DIAGNOSTIC_NOT_MODEL_SELECTION", "validation_2024_h1_n": int(use.sum()),
              "validation_metrics": metrics, "validation_routes": val_routes,
              "missing_target_routes": miss_routes,
              "warning": "CORE supplies high missing-target coverage but its errors on cloud-selected missing targets are not directly observable; selection-like mask simulation is the relevant stress test."}
    p16.write_json(OUT / "tiered_model_evaluation.json", result)
    return result


def diagnostics(df: pd.DataFrame, artifact: dict) -> None:
    model = artifact["model"]
    features = artifact["features"]
    hist = pd.read_parquet(RESULT / "historical_2025_predictions.parquet")
    source = df[(df.year == 2025) & df.lst_median_c.notna()].copy()
    if len(source) != len(hist):
        raise RuntimeError("Historical prediction/source row mismatch")
    source["actual_lst_c"] = hist.actual_lst_c.to_numpy()
    source["predicted_lst_c"] = hist.predicted_lst_c.to_numpy()
    source["residual_c"] = hist.residual_c.to_numpy()
    source["absolute_error_c"] = hist.absolute_error_c.to_numpy()
    source["target_quantile"] = pd.qcut(source.actual_lst_c, 10, duplicates="drop")
    quant = source.groupby("target_quantile", observed=True).agg(n=("residual_c", "size"),
        mae=("absolute_error_c", "mean"), rmse=("residual_c", lambda x: float(np.sqrt(np.mean(x*x)))),
        bias=("residual_c", "mean")).reset_index()
    quant["target_quantile"] = quant.target_quantile.astype(str)
    quant.to_csv(OUT / "historical_2025_error_by_target_quantile.csv", index=False, encoding="utf-8-sig")
    dw_cols = [c for c in p16.DW if c.startswith("dw_")]
    arr = source[dw_cols].to_numpy(float)
    labels = np.array([c.removeprefix("dw_").removesuffix("_prob").upper() for c in dw_cols])
    valid = np.isfinite(arr).any(axis=1)
    proxy = np.full(len(source), "DW_UNAVAILABLE", dtype=object)
    proxy[valid] = labels[np.argmax(np.where(np.isfinite(arr[valid]), arr[valid], -np.inf), axis=1)]
    source["dw_argmax_proxy"] = proxy
    lc = source.groupby("dw_argmax_proxy", observed=True).agg(n=("residual_c", "size"), mae=("absolute_error_c", "mean"),
        rmse=("residual_c", lambda x: float(np.sqrt(np.mean(x*x)))), bias=("residual_c", "mean")).reset_index()
    lc["warning"] = "Dynamic World argmax is an error stratum, not independent ground truth"
    lc.to_csv(OUT / "historical_2025_error_by_dw_proxy.csv", index=False, encoding="utf-8-sig")
    moran = p15.morans_i_from_cell_residuals(hist[["cell_id", "residual_c"]])
    p16.write_json(OUT / "phase16_residual_spatial_autocorrelation.json", moran)
    sample = source.sample(min(30_000, len(source)), random_state=p16.SEED)
    perm = permutation_importance(model, sample[features].to_numpy(np.float32), sample.lst_median_c.to_numpy(np.float32),
                                  scoring="neg_root_mean_squared_error", n_repeats=3, random_state=p16.SEED, n_jobs=4)
    importance = pd.DataFrame({"feature": features, "permutation_importance_mean": perm.importances_mean,
                               "permutation_importance_std": perm.importances_std}).sort_values("permutation_importance_mean", ascending=False)
    importance.to_csv(OUT / "feature_importance.csv", index=False, encoding="utf-8-sig")
    plt.figure(figsize=(8, 6)); top = importance.head(20).sort_values("permutation_importance_mean")
    plt.barh(top.feature, top.permutation_importance_mean); plt.xlabel("Permutation importance (decrease in negative RMSE score)"); plt.tight_layout()
    plt.savefig(RESULT / "feature_importance.png", dpi=170); plt.close()


def resource_summary() -> None:
    files = ["algorithm_screening.csv", "feature_ablation.csv", "spatial_temporal_cv.csv", "native_common_coverage_comparison.csv"]
    frames = []
    for name in files:
        p = OUT / name
        if p.exists():
            x = pd.read_csv(p)
            keep = [c for c in ["algorithm", "feature_set", "coverage", "split", "protocol", "fold", "training_seconds", "inference_seconds", "peak_process_rss_mb", "peak_gpu_used_mb"] if c in x]
            y = x[keep].copy(); y.insert(0, "source", name); frames.append(y)
    report = pd.concat(frames, ignore_index=True, sort=False)
    report.to_csv(OUT / "training_resource_report.csv", index=False, encoding="utf-8-sig")
    p16.write_json(OUT / "training_resource_report.json", {"rows": report.to_dict(orient="records"),
        "note": "Peak GPU is observed nvidia-smi usage during each fit, not an allocation attributed exclusively to the process; all selected Ridge fits used CPU."})


def collection_plan() -> None:
    plan = {
        "status": "PLAN_ONLY_NO_GEE_TASK_LAUNCHED",
        "purpose": "Test whether scene-aligned Landsat LST and retrieval-quality features reduce monthly-composite target noise.",
        "required_fields": ["cell_id", "scene_id", "acquisition_time_utc", "sensor", "processing_level", "ST_B10_c",
                            "ST_QA", "ST_EMIS", "ST_EMSD", "QA_PIXEL", "QA_RADSAT", "valid_pixel_fraction",
                            "cloud_shadow_fraction", "spatial_mean_c", "spatial_median_c", "spatial_p90_c"],
        "design": ["Freeze representative cells/months before collection", "Keep polygon-clipped reducers and per-scene timestamps",
                   "Separate development/calibration/future test scenes", "Never replace missing target with prediction"],
        "approval_required_before_execution": True,
    }
    p16.write_json(OUT / "scene_aligned_collection_plan.json", plan)


def phase15_phase16_comparison() -> None:
    old = pd.read_csv(ROOT / "reports/phase15_model_a/metrics.csv")
    new = pd.read_csv(OUT / "native_common_coverage_comparison.csv")
    rows = []
    old_selected = old[(old.result_family == "ABLATION") & (old.algorithm == "RIDGE") &
                       (old.experiment == "A_EXTENDED") & (old.split == "test") & (old.coverage == "NATIVE")].iloc[0]
    rows.append({"phase": 15, "model": "RIDGE/A_EXTENDED", "period": "2025", "evaluation_role": "FORMER_TEST_NOW_HISTORICAL",
                 "coverage": "A_EXTENDED_NATIVE", "n": int(old_selected.n), "mae": old_selected.mae, "rmse": old_selected.rmse,
                 "r2": old_selected.r2, "bias": old_selected.mean_bias_error,
                 "comparability_warning": "Not directly comparable to Phase16 full/native because A_EXTENDED covers a small static tranche"})
    for coverage in ["NATIVE_COMPLETE_CASE", "COMMON_COMPLETE_CASE"]:
        x = new[(new.feature_set == "DW_CALENDAR") & (new.coverage == coverage) & (new.split == "HISTORICAL_2025")].iloc[0]
        rows.append({"phase": 16, "model": "RIDGE/DW_CALENDAR", "period": "2025", "evaluation_role": "HISTORICAL_BENCHMARK",
                     "coverage": coverage, "n": int(x.evaluation_n), "mae": x.mae, "rmse": x.rmse, "r2": x.r2,
                     "bias": x.mean_bias_error,
                     "comparability_warning": "Compare feature sets only within identical COMMON_COMPLETE_CASE rows"})
    pd.DataFrame(rows).to_csv(OUT / "phase15_phase16_historical_comparison.csv", index=False, encoding="utf-8-sig")


def target_quality_audit(df: pd.DataFrame) -> None:
    y = df.lst_median_c.dropna().astype(float)
    hist = pd.read_parquet(RESULT / "historical_2025_predictions.parquet")
    keep = hist.actual_lst_c.between(-20, 70)
    qc_metrics = p16.met(hist.loc[keep, "actual_lst_c"].to_numpy(), hist.loc[keep, "predicted_lst_c"].to_numpy(),
                         df.loc[(df.year <= 2023) & df.lst_median_c.notna(), "lst_median_c"].to_numpy())
    result = {"observed_rows": len(y), "min_c": float(y.min()), "max_c": float(y.max()),
              "below_minus20_c": int((y < -20).sum()), "above_70_c": int((y > 70).sum()),
              "below_0_c": int((y < 0).sum()), "above_60_c": int((y > 60).sum()),
              "quantiles_c": {str(q): float(y.quantile(q)) for q in [0, .0001, .001, .01, .5, .99, .999, .9999, 1]},
              "historical_2025_within_minus20_70": {"n": int(keep.sum()), **qc_metrics},
              "assessment": "Values outside [-20,70] violate the earlier QC expectation and require source-row review; no rows were removed or relabeled in Phase 16."}
    p16.write_json(OUT / "target_value_quality_audit.json", result)
    root_path = OUT / "root_cause_analysis.json"
    root = json.loads(root_path.read_text(encoding="utf-8"))
    finding = {"status": "VERIFIED", "cause": "The master retains 223 targets below -20 C and 1 above 70 C, including a minimum -77.77 C; these violate the earlier QC expectation.",
               "evidence": "target_value_quality_audit.json", "scope": "Small fraction; important for QC and lower-tail errors but insufficient to explain the broad 2025 bias alone."}
    if not any(x.get("evidence") == finding["evidence"] for x in root.get("causes", [])):
        root.setdefault("causes", []).append(finding)
        p16.write_json(root_path, root)
    supplement = f"""

## Target-value QC finding

The master contains **{result['below_minus20_c']}** observed targets below -20 °C and **{result['above_70_c']}** above 70 °C (minimum {result['min_c']:.2f} °C). These violate the earlier QC expectation and require source-row review. Phase 16 did not delete, clip or relabel them. Their small count cannot by itself explain the broad historical 2025 bias; metrics restricted to [-20,70] remain RMSE {qc_metrics['rmse']:.3f} °C and bias {qc_metrics['mean_bias_error']:+.3f} °C.
"""
    for path in [OUT / "phase16_model_a_report.md", RESULT / "phase16_model_a_report.md"]:
        text = path.read_text(encoding="utf-8")
        if "## Target-value QC finding" not in text:
            path.write_text(text + supplement, encoding="utf-8")


def main() -> None:
    df = p16.load_data()
    history = p16.derive_history(df)
    for c in p16.HISTORY: df[c] = history[c]
    artifact = joblib.load(RESULT / "model_a_phase16_candidate.joblib")
    lock = artifact["config"]
    comparison = coverage_comparison(df, lock["algorithm"], lock["config"])
    tiered = tiered_evaluation(df, lock["algorithm"], lock["config"])
    diagnostics(df, artifact)
    resource_summary(); collection_plan(); phase15_phase16_comparison(); target_quality_audit(df)
    supplement = f"""

## Coverage-fair supplement

`native_common_coverage_comparison.csv` reports complete-case native and common-intersection results separately; no metric from different coverage is used to choose the feature set. `tiered_model_evaluation.json` shows routing among DW, optical and core availability tiers. For the {tiered['missing_target_routes'].get('CORE', 0):,} missing-target rows routed to CORE, selection-like mask simulation remains the stronger warning because true error is unobservable.

Phase 16 residual Moran diagnostics, target-quantile errors, Dynamic-World-proxy strata, permutation importance and a non-executed scene-aligned collection plan are supplied as separate artifacts. Dynamic World is used only as a predictor/error stratum here, not as ground truth.
"""
    for path in [OUT / "phase16_model_a_report.md", RESULT / "phase16_model_a_report.md"]:
        text = path.read_text(encoding="utf-8")
        if "## Coverage-fair supplement" not in text:
            path.write_text(text + supplement, encoding="utf-8")
    p16.write_json(OUT / "diagnostic_augmentation.json", {"status": "PASS", "coverage_rows": len(comparison),
        "tiered": tiered, "source_master_sha256": p16.sha(p16.MASTER), "source_master_modified": False})


if __name__ == "__main__":
    main()
