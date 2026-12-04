"""Write the auditable Phase-13 execution checkpoint and resume commands."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load(path: str, default=None):
    target = ROOT / path
    return json.loads(target.read_text(encoding="utf-8")) if target.exists() else default


def main() -> int:
    manifest = load("data/outputs/phase13_full_city_manifest.json", {"tasks": [], "expected_rows": 1342176})
    state = load("data/outputs/phase13_scheduler_state.json", {})
    static = load("reports/phase13_static_coverage.json", {})
    roads = load("reports/phase13_roads_validation.json", {"status": "PROCESSING_OR_PENDING"})
    landcover = load("reports/landcover_review_summary.json", {})
    holdout = load("reports/phase13_2026_holdout_availability.json", {})
    master = load("reports/phase13_master_dataset_status.json", {})
    statuses: dict[str, int] = {}
    for task in manifest["tasks"]:
        statuses[task["status"]] = statuses.get(task["status"], 0) + 1
    covered = [task for task in manifest["tasks"] if task["status"] in {"QC_PASSED", "MERGED"}]
    attempts = [attempt for task in manifest["tasks"] for attempt in task.get("attempt_history", [])]
    successful_eecu = sum(float(item.get("batch_eecu_usage_seconds") or 0) for item in attempts if item.get("remote_state") == "COMPLETED")
    failed_eecu = sum(float(item.get("batch_eecu_usage_seconds") or 0) for item in attempts if item.get("remote_state") != "COMPLETED")
    obs_path = ROOT / "data/full_city/master/grid_month_observations.parquet"
    missing = {}
    if obs_path.exists():
        obs = pd.read_parquet(obs_path)
        for name, column in {"lst": "lst_missing", "sr": "sr_missing", "dynamic_world": "dw_missing", "climate": "climate_missing", "population": "population_missing"}.items():
            if column in obs:
                missing[name] = int(obs[column].astype(str).str.lower().eq("true").sum())
    full_complete = len(covered) == 1872 and sum(int(task["expected_rows"]) for task in covered) == 1342176
    checkpoint = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "full_city_complete": full_complete, "scheduler_status": state.get("scheduler_status"),
        "task_statuses": statuses, "covered_tasks": len(covered), "expected_tasks": 1872,
        "covered_rows": sum(int(task["expected_rows"]) for task in covered), "expected_rows": 1342176,
        "successful_eecu_seconds": successful_eecu, "failed_eecu_seconds": failed_eecu,
        "missing_in_current_master_staging": missing, "static": static, "roads": roads,
        "landcover_review": landcover, "holdout_2026": holdout, "master_staging": master,
        "models_retrained": False,
    }
    (ROOT / "reports/phase13_execution_checkpoint.json").write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
    decision = "FULL_CITY_COMPLETED" if full_complete else "FULL_CITY_PARTIAL; SAFE RESUME REQUIRED"
    markdown = f"""# Phase 13 execution checkpoint

Updated: {checkpoint['generated_at_utc']}

Decision: **{decision}**. No model was retrained and no existing checkpoint was overwritten.

## Temporal full-city export

- Scheduler: `{state.get('scheduler_status')}`; completed waves: {len(state.get('completed_waves', []))}.
- QC-covered tasks: {len(covered):,}/1,872; QC-covered rows: {checkpoint['covered_rows']:,}/1,342,176.
- Task states: `{json.dumps(statuses, ensure_ascii=False)}`.
- Successful EECU-s: {successful_eecu:.6f}; failed EECU-s: {failed_eecu:.6f}.
- Missing counts in the most recently assembled staging master: `{json.dumps(missing, ensure_ascii=False)}`.
- Coverage is awarded only after download, SHA-256, required schema, exact cell set, exact period, uniqueness, missing-policy and range QC.

## Static, roads, validation and holdout

- Static verified/pending cells: {static.get('verified_cells', 'n/a')}/{static.get('pending_cells', 'n/a')}; static tasks {static.get('tasks_completed', 0)}/{static.get('tasks_total', 'n/a')}.
- Roads: `{roads.get('status')}`.
- Land-cover review: {landcover.get('rows', 'n/a')} queued, {landcover.get('independently_reviewed', 0)} independently reviewed; metrics allowed = `{landcover.get('metrics_allowed', False)}`.
- 2026 ended core-source months: `{holdout.get('ended_core_source_months', [])}`; WorldPop 2026 images = {holdout.get('worldpop_2026_images', 'n/a')}; strict-as-of rows = {holdout.get('strict_asof_rows', 0)}.
- Master staging status: `{master.get('dataset_status')}`. Phase-12 sample canonical paths remain untouched until the full-city promotion gate passes.

## Exact commands

```powershell
# Preview the next official wave
.\\.venv\\Scripts\\python.exe -m scripts.manage_phase13_full_city dry-run --wave-size 24

# Resume continuous temporal waves; concurrency remains 2
.\\.venv\\Scripts\\python.exe -m scripts.manage_phase13_full_city resume --wave-size 24 --max-waves 0 --poll-seconds 30

# Inspect / safely pause / safely stop without cancelling or losing remote results
.\\.venv\\Scripts\\python.exe -m scripts.manage_phase13_full_city status
.\\.venv\\Scripts\\python.exe -m scripts.manage_phase13_full_city pause
.\\.venv\\Scripts\\python.exe -m scripts.manage_phase13_full_city stop

# Resume full-city static extraction
.\\.venv\\Scripts\\python.exe -m scripts.manage_phase13_static resume --max-tasks 0

# Rebuild master staging and checkpoint after new QC partitions
.\\.venv\\Scripts\\python.exe -m scripts.build_phase13_master_artifacts
.\\.venv\\Scripts\\python.exe -m scripts.write_phase13_report

# Launch the independent land-cover review UI
.\\.venv\\Scripts\\streamlit.exe run scripts\\landcover_review_app.py
```

## Scientific guards still in force

- Strict-as-of remains zero unless asset-level availability before each issue cutoff is evidenced.
- Dynamic World sampling strata are not independent labels.
- LCZ 2018 is static context, not monthly land cover.
- Protected 2026 records must never enter training.
- `FULL_CITY_COMPLETED` is forbidden until all 1,872 partitions and exactly 1,342,176 unique cell-month rows pass QC.
"""
    (ROOT / "reports/phase13_execution_checkpoint.md").write_text(markdown, encoding="utf-8")
    print(json.dumps(checkpoint, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
