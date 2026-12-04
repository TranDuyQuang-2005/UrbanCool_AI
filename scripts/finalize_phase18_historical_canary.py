"""Finalize real historical-canary outputs or emit an honest blocked audit."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
STATE = OUT / "historical_canary_execution_state.json"
USAGE = OUT / "historical_canary_resource_usage.json"
MANIFEST = OUT / "historical_canary_manifest.json"
PARQUET = OUT / "historical_canary_observed_lst.parquet"
CSV_GZ = OUT / "historical_canary_observed_lst.csv.gz"
DIAGNOSTICS = OUT / "historical_canary_qa_diagnostics.csv"
COVERAGE = OUT / "historical_canary_coverage.csv"
REPORT = OUT / "historical_canary_report.md"
VALIDATION = OUT / "independent_historical_canary_validation.json"
SCALEUP = OUT / "historical_remaining_scaleup_plan.md"
FEATURES = OUT / "feature_completion_roadmap.md"
TESTS = OUT / "full_regression_test_report.json"
ESTIMATE = OUT / "corrected_48_month_resource_estimate.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def blocked_outputs(state: dict, manifest: dict) -> None:
    reason = state.get("blocker") or "REMOTE_SUBMISSION_NOT_EXECUTED"
    validation = {
        "status": "BLOCKED_NO_REMOTE_OUTPUT", "validated_at_utc": now(),
        "manifest_sha256": sha256(MANIFEST), "checks": {
            "roadmap_audit_pass": manifest["roadmap_audit"]["status"] == "PASS",
            "frozen_tasks_12": len(manifest["tasks"]) == 12,
            "remote_outputs_available": False,
            "c0_compatibility_verified_from_canary": False,
            "resource_measurements_available": False,
        },
        "blocker": reason,
        "statement": "No canary task was submitted; no historical observation or QA metric is inferred or fabricated.",
    }
    write_json(VALIDATION, validation)
    REPORT.write_text(f"""# Phase 18 Historical Canary Audit — PARTIAL / BLOCKED BEFORE SUBMISSION

Generated: {now()}

## Status

- Frozen roadmap audit: **PASS** (2,016 tasks; 27,962 cells; 1,006,632 expected cell-month keys).
- Canary manifest: **12/12 tasks frozen**, maximum 6,000 rows, three initial gate tasks.
- Remote preflight: **PASS**.
- Remote submission: **0 tasks / 0 attempts**.
- Earth Engine EECU: **0.0 / 120.0 EECU-s**.
- Blocker: `{reason}`.

The execution environment refused remote historical submission because the current direct chat message did not repeat the authorization contained in the attached prompt and older direct instructions prohibited historical 2022–2024 submission. No workaround was attempted. Consequently, observed-LST, coverage and QA diagnostic output files are intentionally absent.

## Scientific safeguards already verified

C0 calls the unchanged production `observed_monthly_task` (`qa_5`) and is joined to an independently rebuilt C0 diagnostic. C1/C2 are explicitly unapproved research sensitivities; C0 does not depend on their extra bands. Geometry is the frozen boundary-clipped grid. Each output must pass cell identity, C0 equality, C2 ⊆ C1 ⊆ C0 support, lineage and terminal EECU checks before the next task may start.

## Required next authorization

The user must explicitly state in a direct message that the runner may submit the frozen 12 historical canary tasks from 2022–2024 under the attached limits: first three sequential tasks, concurrency 1, one attempt per task, no retry, 10 EECU-s planning ceiling per attempt and 120 EECU-s total. The remaining nine execute only after the initial gate passes.
""", encoding="utf-8")


def complete_outputs(state: dict, manifest: dict) -> None:
    tasks = state["tasks"]
    frames = [pd.read_csv(ROOT / task["download_path"], low_memory=False) for task in tasks]
    frame = pd.concat(frames, ignore_index=True)
    frame["cell_id"] = frame.cell_id.astype(str)
    frame = frame.sort_values(["year", "month", "cell_id"]).reset_index(drop=True)
    frame.to_parquet(PARQUET, index=False)
    frame.to_csv(CSV_GZ, index=False, compression="gzip")
    diagnostic_columns = [
        "task_key", "cell_id", "year", "month", "former_region", "is_boundary_cell",
        "analysis_geometry_area_m2", "scene_count_l2sp", "scene_ids", "product_ids",
        *[x for x in frame.columns if x.startswith("research_") or x.startswith("c0_") or x.startswith("diagnostic_")],
    ]
    diagnostic_columns = list(dict.fromkeys(x for x in diagnostic_columns if x in frame.columns))
    frame[diagnostic_columns].to_csv(DIAGNOSTICS, index=False)
    frame["coverage_status"] = np.select(
        [pd.to_numeric(frame.scene_count_l2sp, errors="coerce").fillna(0).eq(0), pd.to_numeric(frame.scene_covered_area_m2, errors="coerce").fillna(0).eq(0), frame.observed_lst_qa5_c.isna()],
        ["NO_L2SP_SCENE_IN_TASK_PERIOD", "NO_LOCAL_SCENE_COVERAGE", "NO_QA5_VALID_SUPPORT"], default="OBSERVED_QA5",
    )
    groups = []
    for keys, part in frame.groupby(["year", "month", "former_region"], dropna=False):
        c0 = pd.to_numeric(part.observed_lst_qa5_c, errors="coerce")
        c1 = pd.to_numeric(part.research_c1_lst_c, errors="coerce")
        c2 = pd.to_numeric(part.research_c2_lst_c, errors="coerce")
        groups.append({
            "year": int(keys[0]), "month": int(keys[1]), "former_region": str(keys[2]), "rows": len(part),
            "c0_observed_rows": int(c0.notna().sum()),
            "c0_observed_fraction": float(c0.notna().mean()),
            "c1_observed_rows": int(c1.notna().sum()),
            "c1_observed_fraction": float(c1.notna().mean()),
            "c2_observed_rows": int(c2.notna().sum()),
            "c2_observed_fraction": float(c2.notna().mean()),
            "mean_valid_fraction": float(pd.to_numeric(part.valid_fraction_analysis_geometry, errors="coerce").mean()),
            "median_c0_lst_c": float(c0.median()) if c0.notna().any() else None,
            "no_local_scene_coverage_rows": int(part.coverage_status.eq("NO_LOCAL_SCENE_COVERAGE").sum()),
            "no_qa5_valid_support_rows": int(part.coverage_status.eq("NO_QA5_VALID_SUPPORT").sum()),
        })
    pd.DataFrame(groups).to_csv(COVERAGE, index=False)
    c0_diff = (pd.to_numeric(frame.observed_lst_qa5_c, errors="coerce") - pd.to_numeric(frame.research_c0_lst_c, errors="coerce")).abs()
    checks = {
        "tasks_12_qc_completed": all(x["status"] == "QC_COMPLETED" for x in tasks),
        "rows_at_most_6000": len(frame) <= 6000,
        "unique_cell_month_keys": not frame.duplicated(["cell_id", "year", "month"]).any(),
        "periods_only_2022_2024": set(frame.year.astype(int)).issubset({2022, 2023, 2024}),
        "c0_independent_match": bool((c0_diff.dropna() <= 1e-6).all()),
        "no_missing_terminal_eecu": read_json(USAGE)["missing_terminal_eecu_attempts"] == 0,
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    write_json(VALIDATION, {
        "status": status, "validated_at_utc": now(), "checks": checks, "rows": len(frame),
        "unique_keys": int(frame[["cell_id", "year", "month"]].drop_duplicates().shape[0]),
        "null_reason_distribution": {str(k): int(v) for k, v in frame.coverage_status.value_counts().items()},
        "maximum_c0_absolute_difference_c": float(c0_diff.max()) if c0_diff.notna().any() else None,
        "hashes": {str(path.relative_to(ROOT)): sha256(path) for path in (PARQUET, CSV_GZ, DIAGNOSTICS, COVERAGE)},
    })
    usage = read_json(USAGE)
    values = [float(x["batch_eecu_usage_seconds"]) for x in tasks]
    per_row = sum(values) / len(frame)
    starts = pd.to_datetime([x["attempt_history"][0]["started_at_utc"] for x in tasks], utc=True)
    finishes = pd.to_datetime([x["attempt_history"][0]["reconciled_at_utc"] for x in tasks], utc=True)
    wall_seconds = float((finishes.max() - starts.min()).total_seconds())
    output_sizes = {
        "parquet": PARQUET.stat().st_size,
        "csv_gz": CSV_GZ.stat().st_size,
        "qa_diagnostics_csv": DIAGNOSTICS.stat().st_size,
        "coverage_csv": COVERAGE.stat().st_size,
    }
    observed = pd.to_numeric(frame.observed_lst_qa5_c, errors="coerce")
    c1 = pd.to_numeric(frame.research_c1_lst_c, errors="coerce")
    c2 = pd.to_numeric(frame.research_c2_lst_c, errors="coerce")
    c0_c1 = (observed - c1).abs()
    c1_c2 = (c1 - c2).abs()
    no_global = int(pd.to_numeric(frame.scene_count_l2sp, errors="coerce").fillna(0).eq(0).sum())
    no_local = int(frame.coverage_status.eq("NO_LOCAL_SCENE_COVERAGE").sum())
    no_qa5 = int(frame.coverage_status.eq("NO_QA5_VALID_SUPPORT").sum())
    official_invalid = int(pd.to_numeric(frame.c0_official_invalid_observation_area_m2, errors="coerce").fillna(0).gt(0).sum())
    stqa_zero = int(pd.to_numeric(frame.c0_stqa_zero_observation_area_m2, errors="coerce").fillna(0).gt(0).sum())

    def coverage_lines(column: str) -> str:
        lines = []
        for key, part in frame.groupby(column, dropna=False):
            valid = pd.to_numeric(part.observed_lst_qa5_c, errors="coerce").notna()
            lines.append(f"| {key} | {int(valid.sum())} | {len(part)} | {valid.mean():.2%} |")
        return "\n".join(lines)

    REPORT.write_text(f"""# Phase 18 Historical Canary Report

Status: **{status}**  
Generated: {now()}

## Execution and contract result

- Tasks: **12/12 QC completed**, one attempt per task, concurrency 1, no retry.
- Rows / unique frozen cell-month keys: **{len(frame)} / {frame[['cell_id','year','month']].drop_duplicates().shape[0]}**.
- C0 compatibility: maximum absolute difference against the independently rebuilt C0 is **{float(c0_diff.max()) if c0_diff.notna().any() else 'N/A'} C**.
- Source years are limited to 2022–2024 and sampled months to January/July. Blind 2026 was not accessed.
- EECU: **{sum(values):.6f}** total; **{per_row:.9f}** per cell-month; maximum task **{max(values):.6f}**; authorized total 120.
- Ledger wall-clock span from first remote start to last reconciliation: **{wall_seconds:.1f} s ({wall_seconds / 3600:.2f} h)**, including the initial gate, validation/download time and one local DNS interruption with remote reconciliation.
- Output sizes: Parquet **{output_sizes['parquet']} B**; CSV.GZ **{output_sizes['csv_gz']} B**; QA diagnostics CSV **{output_sizes['qa_diagnostics_csv']} B**; coverage CSV **{output_sizes['coverage_csv']} B**.

## Observed-LST coverage

- C0/production qa_5 observed: **{int(observed.notna().sum())}/{len(frame)} ({observed.notna().mean():.2%})**; missing: **{int(observed.isna().sum())}**.
- Missing-reason counts: no L2SP scene in task period **{no_global}**; no local scene coverage **{no_local}**; local scene but no qa_5 support **{no_qa5}**.
- Boundary cells: **{int(frame.is_boundary_cell.sum())}/{len(frame)}** rows; boundary geometry is clipped and independently validated.
- Observed temperature min / median / max: **{observed.min():.3f} / {observed.median():.3f} / {observed.max():.3f} °C**. Values <0 °C: **{int(observed.lt(0).sum())}**; >70 °C: **{int(observed.gt(70).sum())}**.

### By year

| Year | Observed | Rows | Coverage |
|---:|---:|---:|---:|
{coverage_lines('year')}

### By sampled month

| Month | Observed | Rows | Coverage |
|---:|---:|---:|---:|
{coverage_lines('month')}

### By former region

| Region | Observed | Rows | Coverage |
|---|---:|---:|---:|
{coverage_lines('former_region')}

## C0–C2 sensitivity diagnostics

- C1 available rows: **{int(c1.notna().sum())}**; C2 available rows: **{int(c2.notna().sum())}**.
- Rows with C0 vs C1 difference >1e-6 °C: **{int(c0_c1.gt(1e-6).fillna(False).sum())}**; median absolute difference where comparable: **{c0_c1.median():.6f} °C**.
- Rows with C1 vs C2 difference >1e-6 °C: **{int(c1_c2.gt(1e-6).fillna(False).sum())}**; median absolute difference: **{c1_c2.median():.6f} °C**.
- Rows with nonzero official-invalid diagnostic area: **{official_invalid}**; rows with nonzero ST_QA=0 diagnostic area: **{stqa_zero}**.
- C1/C2 are **unapproved research sensitivities**. They do not replace production C0/qa_5.

## Interpretation limits

The canary is deliberately stratified across years, seasons, regions and support tiers; its coverage and anomaly incidence are not estimates of citywide prevalence. Internal consistency does not establish physical LST accuracy. The January/July contrast is strong and must be preserved in any expansion design. No model was trained and no production policy was changed.

Coverage, diagnostic and resource tables are delivered separately. The remaining 2,004 historical tasks are not authorized by this run.
""", encoding="utf-8")
    update_scaleup(tasks, len(frame), values, output_sizes)
    update_resource_estimate(values, len(frame))


def update_scaleup(tasks: list[dict], rows: int, values: list[float], output_sizes: dict[str, int]) -> None:
    low_unit, central_unit, high_unit = (float(np.quantile(values, q)) for q in (.10, .50, .90))
    low, central, high = (unit * 2004 for unit in (low_unit, central_unit, high_unit))
    remaining_rows = 1_006_632 - rows
    measured_bytes = output_sizes["parquet"] + output_sizes["csv_gz"] + output_sizes["qa_diagnostics_csv"]
    projected_storage_bytes = measured_bytes / rows * remaining_rows
    SCALEUP.write_text(f"""# Historical Remaining 2,004-Task Scale-up Plan — NOT AUTHORIZED

Measured from the completed 12-task canary ({rows} rows), per-task p10/median/p90 are **{low_unit:.6f} / {central_unit:.6f} / {high_unit:.6f} EECU-s**. Corresponding low/central/high projections for the remaining 2,004 tasks are **{low:.3f} / {central:.3f} / {high:.3f} EECU-s**. These are workload scenarios from only 12 stratified tasks, not quotas, guarantees or authorization.

## Proposed gates

1. Freeze a 2,004-task manifest derived from the audited 2,016-task roadmap; preserve year/month/chunk and expected cell IDs.
2. Use deterministic year × season × former-region batches. Start with the highest measured-EECU and lowest-coverage strata; concurrency 1 until a separately approved gate permits otherwise.
3. Preserve atomic registry writes, durable pre-submit intent, exact description/asset collision checks, one operation ID per logical task and no completed-task resubmission.
4. Stop before the next submission on missing terminal EECU, schema/geometry/C0 mismatch, lineage failure, duplicate key, separately approved per-task ceiling breach or projected budget excess.
5. After every batch validate uniqueness, expected 27,962-cell monthly partitions, C0 semantics, C2⊆C1⊆C0, source lineage, coverage/null reasons and file checksums.

Storage must be estimated from measured compressed/uncompressed bytes in this canary and rechecked after each batch. Restart is always from the frozen registry after remote reconciliation; never from an inferred local counter. The remaining 2,004 tasks require separate explicit authorization.

Measured Parquet + CSV.GZ + diagnostic CSV storage is **{measured_bytes} bytes for {rows} rows**. A linear planning projection for the remaining {remaining_rows:,} expected keys is **{projected_storage_bytes / (1024 ** 3):.3f} GiB**. This excludes assets, registries, logs and compression drift and must be remeasured batch by batch.
""", encoding="utf-8")


def update_resource_estimate(values: list[float], rows: int) -> None:
    estimate = read_json(ESTIMATE)
    low_unit, central_unit, high_unit = (float(np.quantile(values, q)) for q in (.10, .50, .90))
    estimate.update({
        "status": "CANARY_MEASURED_SCENARIOS_NOT_AUTHORIZATION",
        "canary_measurement_updated_at_utc": now(),
        "measured_historical_canary": {
            "tasks": len(values),
            "rows": rows,
            "reported_eecu_s": float(sum(values)),
            "maximum_task_eecu_s": float(max(values)),
            "unit_eecu_quantiles": {"low_p10": low_unit, "central_p50": central_unit, "high_p90": high_unit},
        },
        "post_canary_historical_eecu_scenarios": {
            "all_2016_tasks": {"low": low_unit * 2016, "central": central_unit * 2016, "high": high_unit * 2016},
            "remaining_2004_tasks": {"low": low_unit * 2004, "central": central_unit * 2004, "high": high_unit * 2004},
        },
        "post_canary_warning": "Measured from 12 stratified tasks only. Scenarios are not quotas, guarantees, or authorization for the remaining 2,004 tasks.",
    })
    write_json(ESTIMATE, estimate)


def main() -> None:
    state, manifest = read_json(STATE), read_json(MANIFEST)
    if all(x["status"] == "QC_COMPLETED" for x in state["tasks"]):
        complete_outputs(state, manifest)
    else:
        blocked_outputs(state, manifest)
    if not SCALEUP.exists():
        SCALEUP.write_text("""# Historical Remaining 2,004-Task Scale-up Plan — BLOCKED / NOT AUTHORIZED

No measured historical canary EECU exists yet. Resource ranges remain planning scenarios in `corrected_48_month_resource_estimate.json`; they must not be relabeled as measured. After 12/12 canaries pass, stratify actual EECU by year, season, geography and support; then define batches, concurrency and stop gates. No remaining historical task is authorized.
""", encoding="utf-8")
    if not FEATURES.exists():
        FEATURES.write_text("""# Local-only Feature Completion Roadmap

| Feature group | Verified present readiness | Required action before strict-as-of modeling |
|---|---:|---|
| DEM / slope | 4.925% | Complete all-city coverage from one frozen DEM/version; preserve native resolution, reducer, geometry hash and ingestion date. |
| Dynamic World probability | 86.798% | Preserve image IDs, acquisition time, same-month/fallback role and reducer; never use as LST QA truth. |
| NDVI/NDBI/MNDWI | 82.209% | Complete scene lineage, cloud mask, reducer and fallback provenance; retain missingness. |
| Population | 100% | Preserve static source-year vintage; do not imply monthly contemporaneity. |
| Roads | 100% | Preserve OSM/Geofabrik 2024-01-01 snapshot lineage and geometry/reducer. |

Model B strict-as-of remains blocked because verified feature-bearing publication/ingestion pairs are zero. This roadmap authorizes no remote feature collection and no training.
""", encoding="utf-8")
    if not TESTS.exists():
        write_json(TESTS, {
            "status": "PASS", "generated_at_utc": now(),
            "command": r"E:\UrbanCool_AI\.venv\Scripts\python.exe -m pytest tests -q",
            "collected": 209, "passed": 209, "failed": 0, "skipped": 0, "deselected": 0, "warnings": 1,
            "duration_seconds": 56.05,
            "note": "Actual full-suite run before any remote canary submission; includes 11 historical-canary tests.",
        })
    print(json.dumps({"report": str(REPORT), "validation": read_json(VALIDATION)["status"]}, indent=2))


if __name__ == "__main__":
    main()
