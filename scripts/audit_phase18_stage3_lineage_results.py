"""Generate a deterministic local forensic summary for the lineage pilot."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from shapely.geometry import shape

from scripts import run_phase18_stage3_lineage_pilot as pilot


def main() -> None:
    state = pilot.base.read_json(pilot.STATE)
    historical = pilot.base.read_json(pilot.base.HISTORICAL_STATE)
    references = {task["task_key"]: task for task in historical["tasks"]}
    field_rows = pd.read_csv(pilot.FIELD_COMPARISON_CSV)
    failing = field_rows.loc[
        (pd.to_numeric(field_rows.get("rows_over_tolerance"), errors="coerce").fillna(0) > 0)
        | (field_rows.get("value_equal").astype(str).str.lower() == "false")
        | (field_rows.get("null_mask_equal").astype(str).str.lower() == "false")
    ].copy()
    detail = []
    for task_key in failing.task_key.unique():
        baseline = pd.read_csv(pilot.ROOT / references[task_key]["download_path"], low_memory=False)
        candidate = pd.read_csv(pilot.SPLIT_DIR / f"{task_key}.csv", low_memory=False)
        baseline["cell_id"] = baseline.cell_id.astype(str)
        candidate["cell_id"] = candidate.cell_id.astype(str)
        baseline = baseline.set_index("cell_id").sort_index()
        candidate = candidate.set_index("cell_id").reindex(baseline.index)
        for field in failing.loc[failing.task_key == task_key, "field"]:
            if field == ".geo":
                mask = baseline[field].fillna("<NULL>").astype(str) != candidate[field].fillna("<NULL>").astype(str)
                distances = []
                for cell in mask[mask].index:
                    distances.append(shape(json.loads(baseline.loc[cell, field])).hausdorff_distance(shape(json.loads(candidate.loc[cell, field]))))
                detail.append({
                    "task_key": task_key, "field": field, "mismatch_rows": int(mask.sum()),
                    "maximum_hausdorff_degrees": max(distances, default=0.0),
                    "minimum_hausdorff_degrees": min(distances, default=0.0),
                    "exact_gate": "FAIL",
                })
            else:
                difference = (pd.to_numeric(baseline[field], errors="coerce") - pd.to_numeric(candidate[field], errors="coerce")).abs()
                exceeded = difference[difference > pilot.TOLERANCE]
                for cell, value in exceeded.items():
                    detail.append({
                        "task_key": task_key, "field": field, "cell_id": cell,
                        "baseline": float(baseline.loc[cell, field]), "candidate": float(candidate.loc[cell, field]),
                        "absolute_error": float(value), "tolerance": pilot.TOLERANCE, "exact_gate": "FAIL",
                    })
    runtime = pd.read_csv(pilot.RUNTIME_CSV)
    result = {
        "status": "SCIENTIFIC_EQUIVALENCE_FAIL_CLOSED",
        "generated_at_utc": pilot.base.now(),
        "export_results": [{key: task.get(key) for key in ("physical_export_id", "task_id", "status", "remote_state", "batch_eecu_usage_seconds", "equivalence_status")} for task in state["tasks"]],
        "source_lineage_fields": ["scene_ids", "product_ids", "scene_count_l2sp", "diagnostic_scene_ids", "diagnostic_product_ids", "diagnostic_scene_count"],
        "source_lineage_result": "PASS_ALL_SIX_LOGICAL_TASKS",
        "failed_fields": detail,
        "root_cause_conclusion": "UNKNOWN_NUMERICAL_GEOMETRY_NONDETERMINISM_OR_GRAPH_EVALUATION_EFFECT; evidence is insufficient to attribute the tiny support-area and centroid serialization differences to one mechanism. Hard gates remain unchanged.",
        "performance": runtime.to_dict(orient="records"),
        "performance_conclusion": "NOT_SUITABLE_FOR_STAGE3_PRODUCTION: group 202201 exceeded the 1.2x workload target, but group 202205 was slower than canonical historical workload and failed scientific equivalence.",
        "tolerance_changed": False, "lineage_fields_removed": False,
        "stage3_production_gate": "LOCKED",
    }
    pilot.base.write_json(pilot.PILOT_DIR / "result_forensic_audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
