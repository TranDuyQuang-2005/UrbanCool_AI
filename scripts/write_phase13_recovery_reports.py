"""Write recovery, progress, source, QC and readiness reports from live state."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load(relative: str, default=None):
    path = ROOT / relative
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def size_under(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) if path.exists() else 0


def write(name: str, text: str) -> None:
    (REPORTS / name).write_text(text, encoding="utf-8")


def main() -> int:
    stamp = datetime.now(timezone.utc).isoformat()
    manifest = load("data/outputs/phase13_full_city_manifest.json", {"tasks": []})
    state = load("data/outputs/phase13_scheduler_state.json", {})
    static_manifest = load("data/outputs/phase13_static_manifest.json", {"tasks": []})
    static_audit = load("reports/phase13_static_artifact_audit.json", {"counts": {}})
    roads = load("reports/phase13_roads_validation.json", {})
    landcover = load("reports/landcover_review_summary.json", {})
    holdout = load("reports/phase13_2026_holdout_availability.json", {})
    master_status = load("reports/phase13_master_dataset_status.json", {})
    tasks = manifest["tasks"]
    statuses = {str(key): int(value) for key, value in pd.Series([task["status"] for task in tasks]).value_counts().items()}
    covered = [task for task in tasks if task["status"] in {"QC_PASSED", "MERGED"}]
    covered_rows = sum(int(task["expected_rows"]) for task in covered)
    attempts = [attempt for task in tasks for attempt in task.get("attempt_history", [])]
    success_eecu = sum(float(item.get("batch_eecu_usage_seconds") or 0) for item in attempts if item.get("remote_state") == "COMPLETED")
    failed_eecu = sum(float(item.get("batch_eecu_usage_seconds") or 0) for item in attempts if item.get("remote_state") != "COMPLETED")
    free = shutil.disk_usage(ROOT).free
    raw_bytes = size_under(ROOT / "data/raw/earth_engine")
    partition_bytes = size_under(ROOT / "data/full_city/observations")
    bytes_per_row = (raw_bytes + partition_bytes) / covered_rows if covered_rows else 0
    projected_bytes = int(bytes_per_row * 1_342_176)
    observation_path = ROOT / "data/full_city/master/grid_month_observations.parquet"
    observations = pd.read_parquet(observation_path) if observation_path.exists() else pd.DataFrame()
    flag = lambda series: series.astype(str).str.lower().eq("true")
    missing = {}
    for name, column in {"lst": "lst_missing", "sr": "sr_missing", "dynamic_world": "dw_missing", "climate": "climate_missing", "population": "population_missing"}.items():
        if column in observations:
            missing[name] = {"rows": int(flag(observations[column]).sum()), "rate": float(flag(observations[column]).mean())}
    observed_lst = int((~flag(observations.lst_missing) & observations.lst_median_c.notna()).sum()) if not observations.empty else 0
    lst_qc = int((~flag(observations.lst_missing) & observations.lst_median_c.between(-20, 70)).sum()) if not observations.empty else 0
    static_master = pd.read_parquet(ROOT / "data/processed/grid_static_features.parquet")
    static_processed = int(static_master.static_export_status.ne("FULL_CITY_EXPORT_PENDING").sum())
    static_tasks = {str(key): int(value) for key, value in pd.Series([task["status"] for task in static_manifest["tasks"]]).value_counts().items()}
    recovery = fr"""# Phase 13 recovery report

Updated: {stamp}

## Root causes

- Core resume: `run()` cleared `pause_requested` only in memory, then immediately reloaded the persisted `PAUSED` state before saving the cleared flag. Resume therefore returned without entering normal execution.
- Core download: an Earth Engine download URL returned transient HTTP 500; the old client had no atomic `.part` download/backoff at this layer.
- Static: direct `DataFrame.to_parquet(destination)` truncated `phase13_static_T30_47_C01.parquet` to 0 bytes before PyArrow rejected an empty LCZ histogram struct.

## Recovery actions

- Resume now persists released user-control flags before reading scheduler state; W0002 and all prior task IDs are preserved.
- Completed remote tasks are persisted before download; downloads use `.part`, atomic replace and three-attempt exponential backoff.
- Parquet writes use same-filesystem temporary files, metadata/read-back/schema/row/key/cell-set validation and `os.replace()`.
- Static reconciliation classifies `MISSING`, `ZERO_BYTE`, `CORRUPTED`, schema, row, duplicate and cell-set failures without crashing the whole scheduler.
- One zero-byte artifact was quarantined with provenance; its chunk remains recoverable and is not counted complete.
- LCZ histogram is losslessly normalized to JSON counts; class fractions, dominant class, coverage and missing/source fields are retained.

## Live evidence

- Core task states: `{json.dumps(statuses, ensure_ascii=False)}`.
- Active wave: `{state.get('active_wave', {}).get('wave_id') if state.get('active_wave') else None}`; completed waves: {len(state.get('completed_waves', []))}.
- Covered: {len(covered)}/1,872 partitions and {covered_rows:,}/1,342,176 real rows.
- Static artifact audit: `{json.dumps(static_audit.get('counts', {}), ensure_ascii=False)}`.
- Static task states: `{json.dumps(static_tasks, ensure_ascii=False)}`.
- Successful/failed EECU-s: {success_eecu:.6f}/{failed_eecu:.6f}.
- Tests: run `python -m pytest -q` and `python verify_stage06.py`; latest recorded result is maintained in the execution checkpoint.

## Remaining blockers and commands

- Full-city core and static extraction are incomplete; no completion claim is permitted.
- Independent land-cover labels: {landcover.get('independently_reviewed', 0)}; validation metrics remain locked.
- Strict-as-of pairs: {holdout.get('strict_asof_rows', 0)}; publication-time evidence remains insufficient.

```cmd
.venv\Scripts\python.exe -m scripts.manage_phase13_full_city status
.venv\Scripts\python.exe -m scripts.manage_phase13_full_city resume --wave-size 24 --max-waves 0 --poll-seconds 30
.venv\Scripts\python.exe -m scripts.manage_phase13_static resume --max-tasks 0
```
"""
    write("phase13_recovery_report.md", recovery)
    progress = f"""# Full-city export progress

Updated: {stamp}

- Required partitions: 1,872; task states: `{json.dumps(statuses, ensure_ascii=False)}`.
- QC/merged partitions: {len(covered)}; exported rows: {covered_rows:,}; expected rows: 1,342,176.
- Current staging master rows: {len(observations):,}; LST observed: {observed_lst:,}; LST range-QC: {lst_qc:,}.
- Missingness: `{json.dumps(missing, ensure_ascii=False)}`.
- Static processed: {static_processed:,}/27,962; DEM valid: {int(static_master.dem_verified.fillna(False).sum()):,}; LCZ valid: {int(static_master.lcz_verified.fillna(False).sum()):,}.
- Roads: {roads.get('feature_rows', 0):,}/27,962 rows; missing major-road distance: {roads.get('major_road_distance_missing')}.
- Land-cover review: {landcover.get('independently_reviewed', 0)}/{landcover.get('rows', 0)} independently labeled.
- Retrospective/strict-as-of pairs: {master_status.get('retrospective_pairs', 0)}/{master_status.get('strict_asof_pairs', 0)}.
- Successful/failed EECU-s: {success_eecu:.6f}/{failed_eecu:.6f}.
- Disk free: {free / 1024**3:.3f} GiB; current raw+partition bytes: {raw_bytes + partition_bytes:,}; linear storage projection: {projected_bytes / 1024**3:.3f} GiB.
- Scheduler stop reason: `{state.get('stop_reason')}`. Full city complete: `false` unless all promotion gates pass.
"""
    write("full_city_export_progress.md", progress)
    qc = f"""# Full-city dataset QC

Updated: {stamp}

Status: `{master_status.get('dataset_status', 'STAGING_NOT_ASSEMBLED')}`.

- Rows/expected: {len(observations):,}/1,342,176.
- Duplicate cell-month keys: {int(observations.duplicated(['cell_id','year','month']).sum()) if not observations.empty else 0}.
- Unique cells: {int(observations.cell_id.nunique()) if not observations.empty else 0}; periods: {int(observations[['year','month']].drop_duplicates().shape[0]) if not observations.empty else 0}.
- LST observed/range-QC: {observed_lst:,}/{lst_qc:,}; missing measurements remain null.
- Source missingness: `{json.dumps(missing, ensure_ascii=False)}`.
- Promotion is blocked until 1,872 QC partitions produce exactly 1,342,176 unique rows.
"""
    write("full_city_dataset_qc.md", qc)
    write("static_features_validation.md", f"""# Static features validation

Updated: {stamp}

- Processed: {static_processed:,}/27,962; pending: {int(static_master.static_export_status.eq('FULL_CITY_EXPORT_PENDING').sum()):,}.
- DEM valid: {int(static_master.dem_verified.fillna(False).sum()):,}; LCZ valid: {int(static_master.lcz_verified.fillna(False).sum()):,}.
- Static task states: `{json.dumps(static_tasks, ensure_ascii=False)}`.
- Artifact audit: `{json.dumps(static_audit.get('counts', {}), ensure_ascii=False)}`; zero-byte artifact is quarantined and not counted.
- DEM/LCZ missing values remain explicit; LCZ codes are categorical and are not interpolated.
""")
    write("road_source_validation.md", f"""# Road source validation

Updated: {stamp}

- Status: `{roads.get('status')}`; feature rows: {roads.get('feature_rows')}; geometries: {roads.get('eligible_geometries')}.
- Snapshot: Geofabrik Vietnam 2024-01-01; SHA-256 `{roads.get('source_sha256')}`; ODbL attribution retained.
- Invalid geometries after clip: {roads.get('invalid_geometries_after_clip')}; major-road distance missing: {roads.get('major_road_distance_missing')}.
- Zero road-length cells: {roads.get('zero_road_length_cells')} are measured absence, not missing.
- Snapshot 2024 is retrospective context and is ineligible strict-as-of before its availability date; road density is not traffic volume.
""")
    write("landcover_validation.md", f"""# Land-cover validation

Updated: {stamp}

- Queue: {landcover.get('rows')} cells; independently reviewed: {landcover.get('independently_reviewed')}.
- Predictions/sampling strata are hidden during labeling and are never copied into reference labels.
- Supported decisions: REVIEWED, UNSURE, INVALID_REFERENCE and UNOBSERVABLE; reviewer/source/date/confidence are required.
- Accuracy, precision, recall, F1 and confusion matrix remain locked: `{not landcover.get('metrics_allowed', False)}`.
""")
    write("strict_asof_validation.md", f"""# Strict-as-of validation

Updated: {stamp}

- Strict-as-of pairs: {master_status.get('strict_asof_pairs', 0)}; status: `BLOCKED_UNVERIFIED_AVAILABILITY`.
- Retrospective pairs: {master_status.get('retrospective_pairs', 0)} and must not be described as operational forecasts.
- Observation/nominal dates are not publication dates. WorldPop R2025A, monthly ERA5, LCZ 2018 and the 2024 road snapshot remain availability-gated.
- 2026 core-source months observed: `{holdout.get('ended_core_source_months', [])}`; targets remain protected from fitting/tuning.
""")
    write("modeling_readiness.md", f"""# Modeling readiness

Updated: {stamp}

- MODEL_A_READY: `false` (full January-April dataset incomplete).
- MODEL_B_RETROSPECTIVE_READY: `false` (full contiguous pair dataset incomplete).
- MODEL_B_STRICT_ASOF_READY: `false` (0 evidenced strict-as-of pairs).
- LANDCOVER_VALIDATION_READY: `false` ({landcover.get('independently_reviewed', 0)} independent labels).
- Model A/B training performed in Phase 13: `false`; Stage 06 checkpoints unchanged.
""")
    write("dataset_sources_audit.md", f"""# UrbanCool AI dataset sources audit

Updated: {stamp}

- Landsat 8/9 C2 L2, Dynamic World, ERA5-Land/global fallback and WorldPop R2025A use the frozen Phase-13 null-safe temporal graph; missing values remain null with flags.
- DEM: Copernicus GLO30 2024; processed coverage {static_processed:,}/27,962.
- LCZ: global LCZ nominal 2018; static context only; valid {int(static_master.lcz_verified.fillna(False).sum()):,}/27,962 so far.
- Roads: verified Geofabrik/OSM 2024-01-01 snapshot, SHA-256 `{roads.get('source_sha256')}`, ODbL attribution retained.
- Land-cover reference validation: {landcover.get('independently_reviewed', 0)} independent labels; metrics locked.
- Exact feature-time eligibility is recorded separately; no nominal date is treated as publication evidence.
""")
    write("earth_engine_quota_benchmark.md", f"""# Earth Engine quota and benchmark

Updated: {stamp}

- Project: `urbancool-ai-huit-2026`; global batch concurrency cap: 2; no alternate account/project or quota bypass.
- Task states: `{json.dumps(statuses, ensure_ascii=False)}`.
- Successful/failed EECU-s: {success_eecu:.6f}/{failed_eecu:.6f}.
- No observed EECU quota or OAuth blocker. Codex execution approvals and Earth Engine quotas are tracked as distinct blocker classes.
- Static synchronous requests do not expose batch EECU; no cost is invented.
""")
    write("implementation_status.md", f"""# UrbanCool AI implementation status

Updated: {stamp}

Overall: `PHASE13_RECOVERY_VERIFIED / FULL_CITY_CORE_PARTIAL / STATIC_PARTIAL / ROADS_FULL_CITY_ELIGIBLE / NO_MODEL_RETRAINING`.

- Core: {len(covered)}/1,872 partitions, {covered_rows:,}/1,342,176 rows; states `{json.dumps(statuses, ensure_ascii=False)}`.
- Static: {static_processed:,}/27,962 cells; task states `{json.dumps(static_tasks, ensure_ascii=False)}`.
- Roads: {roads.get('feature_rows', 0):,}/27,962.
- Land-cover independent labels: {landcover.get('independently_reviewed', 0)}; strict-as-of pairs: {master_status.get('strict_asof_pairs', 0)}.
- No Model A/B retraining and no Stage 06 checkpoint changes.
- Full-city completion remains false until all structural and QC gates pass.
""")
    print(json.dumps({"status": "REPORTS_UPDATED", "covered_tasks": len(covered), "covered_rows": covered_rows, "disk_free_gb": round(free/1024**3, 3)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
