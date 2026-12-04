"""Audit the historical roadmap and freeze the authorized 12-task canary."""
from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MASTER = ROOT / "data/full_city/master/grid_month_features.parquet"
GRID = ROOT / "data/spatial/hcm_2025_grid_500m.parquet"
BOUNDARY = ROOT / "data/spatial/hcm_2025_boundary.parquet"
ROADMAP = OUT / "historical_36_month_manifest.json"
ANNUAL = OUT / "full_city_2025_observed_lst.parquet"
ANNUAL_REGISTRY = OUT / "full_city_2025_task_registry.json"
ANNUAL_USAGE = OUT / "full_city_2025_resource_usage.json"
MANIFEST = OUT / "historical_canary_manifest.json"
PROTOCOL = OUT / "historical_canary_protocol.json"
ESTIMATE = OUT / "corrected_48_month_resource_estimate.json"

EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_GRID = "B49C70F10D360B2EAB36AF32C20D33CAD6CFE8036D8563CBD065E1D66BEE21F4"
EXPECTED_BOUNDARY = "5B4752502B387B1808989ED729CACDA745511AFBD8C45F985995D998336E6272"
EXPECTED_ROADMAP = "CE671880EC2AD6F1364A23A9FCA20FFDC33F0BDC64922658A25C0D1EC965E3CA"
REGION_RULES = {
    "HCM_old": 0.50,
    "Binh_Duong_old": 0.50,
    "Ba_Ria_Vung_Tau_old": 0.90,
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def hash_values(values) -> str:
    return hashlib.sha256("\n".join(str(value) for value in values).encode("utf-8")).hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def audit_roadmap(roadmap: dict, official_ids: list[str]) -> dict:
    tasks = roadmap["tasks"]
    keys = [task["task_key"] for task in tasks]
    expected_pairs = {(year, month) for year in (2022, 2023, 2024) for month in range(1, 13)}
    grouped: dict[tuple[int, int], list[dict]] = {}
    hash_mismatches = []
    for task in tasks:
        pair = (int(task["year"]), int(task["month"]))
        grouped.setdefault(pair, []).append(task)
        if hash_values(task["cell_ids"]) != task["cell_ids_sha256"]:
            hash_mismatches.append(task["task_key"])
    partition_failures = []
    duplicate_cell_months = 0
    for pair, items in grouped.items():
        cells = [str(cell) for task in items for cell in task["cell_ids"]]
        duplicate_cell_months += len(cells) - len(set(cells))
        if sorted(cells) != official_ids:
            partition_failures.append(f"{pair[0]}-{pair[1]:02d}")
    checks = {
        "master_sha256": sha256(MASTER) == EXPECTED_MASTER,
        "grid_sha256": sha256(GRID) == EXPECTED_GRID,
        "boundary_sha256": sha256(BOUNDARY) == EXPECTED_BOUNDARY,
        "roadmap_sha256": sha256(ROADMAP) == EXPECTED_ROADMAP,
        "official_cells_27962": len(official_ids) == len(set(official_ids)) == 27962,
        "tasks_2016": len(tasks) == 2016,
        "unique_task_keys_2016": len(set(keys)) == 2016,
        "month_year_pairs_36": set(grouped) == expected_pairs and all(len(value) == 56 for value in grouped.values()),
        "maximum_500_cells": all(0 < len(task["cell_ids"]) <= 500 and len(task["cell_ids"]) == int(task["cell_count_contract"]) for task in tasks),
        "task_cell_hashes": not hash_mismatches,
        "exact_monthly_partitions": not partition_failures and duplicate_cell_months == 0,
        "expected_unique_cell_months_1006632": sum(len(task["cell_ids"]) for task in tasks) == 1_006_632,
        "qa5_unchanged": roadmap.get("qa_profile") == "qa_5",
        "no_blind_2026": all(int(task["year"]) < 2026 for task in tasks),
        "historical_separate_from_annual": ROADMAP != ANNUAL_REGISTRY,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "hash_mismatches": hash_mismatches,
        "partition_failures": partition_failures,
        "duplicate_cell_months": duplicate_cell_months,
        "task_count_by_year": dict(Counter(int(task["year"]) for task in tasks)),
        "task_count_by_month": dict(Counter(int(task["month"]) for task in tasks)),
    }


def chunk_profiles(grid: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    official_ids = sorted(grid.cell_id.astype(str).unique())
    chunk_of = {cell_id: index // 500 for index, cell_id in enumerate(official_ids)}
    grid = grid.copy()
    grid["cell_id"] = grid.cell_id.astype(str)
    grid["chunk_index"] = grid.cell_id.map(chunk_of)
    annual = annual.copy()
    annual["cell_id"] = annual.cell_id.astype(str)
    support = annual.groupby("cell_id", as_index=False).agg(
        expected_support=("valid_fraction_analysis_geometry", "mean"),
        expected_accepted_rate=("accepted_qa5", "mean"),
    )
    merged = grid.merge(support, on="cell_id", how="left", validate="one_to_one")
    rows = []
    for chunk, frame in merged.groupby("chunk_index"):
        shares = frame.former_region.value_counts(normalize=True)
        rows.append({
            "chunk_index": int(chunk),
            "cell_count": len(frame),
            "expected_support": float(frame.expected_support.mean()),
            "expected_accepted_rate": float(frame.expected_accepted_rate.mean()),
            "boundary_fraction": float(frame.is_boundary_cell.mean()),
            "dominant_region": str(shares.index[0]),
            "dominant_region_fraction": float(shares.iloc[0]),
            **{f"region_fraction_{region}": float(shares.get(region, 0.0)) for region in REGION_RULES},
        })
    return pd.DataFrame(rows).sort_values("chunk_index")


def select_chunk(profiles: pd.DataFrame, region: str, support_tier: str) -> dict:
    threshold = REGION_RULES[region]
    candidates = profiles[profiles[f"region_fraction_{region}"] >= threshold].copy()
    if candidates.empty:
        raise RuntimeError(f"No chunk satisfies frozen region rule for {region}")
    if support_tier == "LOW_BOUNDARY":
        candidates = candidates.sort_values(
            ["expected_support", "boundary_fraction", f"region_fraction_{region}", "chunk_index"],
            ascending=[True, False, False, True],
        )
    elif support_tier == "HIGH_INTERIOR":
        candidates = candidates.sort_values(
            ["expected_support", "boundary_fraction", f"region_fraction_{region}", "chunk_index"],
            ascending=[False, True, False, True],
        )
    else:
        raise ValueError(support_tier)
    return candidates.iloc[0].to_dict()


def freeze_selection(roadmap: dict, profiles: pd.DataFrame) -> tuple[list[dict], list[str]]:
    low = {region: select_chunk(profiles, region, "LOW_BOUNDARY") for region in REGION_RULES}
    high = {region: select_chunk(profiles, region, "HIGH_INTERIOR") for region in REGION_RULES}
    slots = [
        (2022, 1, "HCM_old", "LOW_BOUNDARY"),
        (2022, 1, "Binh_Duong_old", "LOW_BOUNDARY"),
        (2022, 7, "HCM_old", "HIGH_INTERIOR"),
        (2022, 7, "Binh_Duong_old", "HIGH_INTERIOR"),
        (2023, 1, "Ba_Ria_Vung_Tau_old", "LOW_BOUNDARY"),
        (2023, 1, "HCM_old", "LOW_BOUNDARY"),
        (2023, 7, "Ba_Ria_Vung_Tau_old", "HIGH_INTERIOR"),
        (2023, 7, "HCM_old", "HIGH_INTERIOR"),
        (2024, 1, "Binh_Duong_old", "LOW_BOUNDARY"),
        (2024, 1, "Ba_Ria_Vung_Tau_old", "LOW_BOUNDARY"),
        (2024, 7, "Binh_Duong_old", "HIGH_INTERIOR"),
        (2024, 7, "Ba_Ria_Vung_Tau_old", "HIGH_INTERIOR"),
    ]
    lookup = {task["task_key"]: task for task in roadmap["tasks"]}
    frozen = []
    for year, month, region, tier in slots:
        profile = low[region] if tier == "LOW_BOUNDARY" else high[region]
        chunk = int(profile["chunk_index"])
        key = f"P18HIST_OBS_{year}{month:02d}_C{chunk:03d}"
        source = dict(lookup[key])
        source.update({
            "authorized_canary": True,
            "attempt_limit": 1,
            "selection_region": region,
            "selection_support_tier": tier,
            "selection_season": "DRY" if month == 1 else "WET",
            "expected_support_basis": "MEAN_2025_QA5_VALID_FRACTION_NOT_HISTORICAL_LST_OUTCOME",
            "expected_support": profile["expected_support"],
            "expected_accepted_rate": profile["expected_accepted_rate"],
            "boundary_fraction": profile["boundary_fraction"],
            "selection_region_fraction": profile[f"region_fraction_{region}"],
        })
        frozen.append(source)
    initial = [
        f"P18HIST_OBS_202201_C{int(low['HCM_old']['chunk_index']):03d}",
        f"P18HIST_OBS_202307_C{int(high['Ba_Ria_Vung_Tau_old']['chunk_index']):03d}",
        f"P18HIST_OBS_202401_C{int(low['Binh_Duong_old']['chunk_index']):03d}",
    ]
    if len({task["task_key"] for task in frozen}) != 12 or not set(initial).issubset({task["task_key"] for task in frozen}):
        raise RuntimeError("Historical canary selection is not exactly 12 unique roadmap tasks")
    return frozen, initial


def resource_estimate(roadmap_audit: dict) -> dict:
    registry = read_json(ANNUAL_REGISTRY)
    usage = read_json(ANNUAL_USAGE)
    attempts = [attempt for task in registry["tasks"] for attempt in task.get("attempt_history", [])]
    values = np.asarray([float(item["batch_eecu_usage_seconds"]) for item in attempts if item.get("batch_eecu_usage_seconds") is not None])
    annual = pd.read_parquet(ANNUAL, columns=["annual_row_source"])
    source_counts = annual.annual_row_source.value_counts(dropna=False).to_dict()
    annual_new = sum(int(task.get("row_count") or 0) for task in registry["tasks"])
    annual_reused = len(annual) - annual_new
    tasks = {"historical_2022_2024": 2016, "annual_2025_changed_policy": 672, "complete_48_month_changed_policy": 2688}
    unit = {"low": float(np.quantile(values, .10)), "central": float(np.quantile(values, .50)), "high": float(np.quantile(values, .90))}
    scenarios = {scope: {name: count * value for name, value in unit.items()} for scope, count in tasks.items()}
    return {
        "status": "PLANNING_SCENARIOS_PENDING_CANARY_MEASUREMENT",
        "generated_at_utc": now(),
        "roadmap_audit_status": roadmap_audit["status"],
        "exact_reuse_audit": {
            "annual_2025_total_rows": len(annual),
            "annual_2025_new_rows_from_520_tasks": annual_new,
            "annual_2025_reused_rows": annual_reused,
            "annual_row_source_counts": source_counts,
            "c0_existing_annual_product_reusable_without_policy_change": True,
            "changed_pixel_level_qa_exact_reuse_rows": 0,
            "reason_changed_policy_reuse_zero": "Existing aggregate rows do not preserve all source-pixel masks and raw QA bands needed to recompute C1/C2 exactly.",
        },
        "task_counts_if_changed_policy_reprocessed": tasks,
        "chunks_per_month": 56,
        "maximum_cells_per_task": 500,
        "annual_actual_reference": {
            "tasks": 520,
            "attempts": len(attempts),
            "reported_eecu_s": usage["reported_additional_eecu_s"],
            "unit_eecu_quantiles": unit,
        },
        "pre_canary_eecu_scenarios_from_non_equivalent_annual_graph": scenarios,
        "scenario_warning": "These are planning extrapolations from the simpler annual C0 graph, not predictions for the compact C0+C1+C2 diagnostic graph. Replace only after measured canaries.",
        "authorized_canary_budget_eecu_s": 120.0,
        "authorized_per_attempt_ceiling_eecu_s": 10.0,
    }


def main() -> None:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master checksum changed")
    grid = pd.read_parquet(GRID)
    grid["cell_id"] = grid.cell_id.astype(str)
    official_ids = sorted(grid.cell_id.unique())
    roadmap = read_json(ROADMAP)
    audit = audit_roadmap(roadmap, official_ids)
    if audit["status"] != "PASS":
        raise RuntimeError(f"Historical roadmap audit failed: {audit}")
    annual = pd.read_parquet(ANNUAL, columns=["cell_id", "valid_fraction_analysis_geometry", "accepted_qa5"])
    profiles = chunk_profiles(grid, annual)
    tasks, initial = freeze_selection(roadmap, profiles)
    manifest = {
        "status": "FROZEN_BEFORE_SUBMISSION",
        "generated_at_utc": now(),
        "phase": 18,
        "project": "urbancool-ai-huit-2026",
        "workstream": "HISTORICAL_2022_2024_BOUNDED_CANARY",
        "source_roadmap": str(ROADMAP.relative_to(ROOT)),
        "source_roadmap_sha256": sha256(ROADMAP),
        "master_sha256": sha256(MASTER),
        "grid_sha256": sha256(GRID),
        "boundary_sha256": sha256(BOUNDARY),
        "qa_profile": "qa_5",
        "research_policies": ["C1_OFFICIAL_VALIDITY", "C2_QA_POSITIVE_SENSITIVITY"],
        "task_count": 12,
        "maximum_rows": 6000,
        "concurrency": 1,
        "maximum_attempts_per_logical_task": 1,
        "total_budget_eecu_s": 120.0,
        "per_attempt_planning_ceiling_eecu_s": 10.0,
        "initial_gate_task_keys": initial,
        "remaining_task_keys": [task["task_key"] for task in tasks if task["task_key"] not in initial],
        "tasks": tasks,
        "selection_contract": {
            "dry_month": 1,
            "wet_month": 7,
            "historical_lst_outcomes_used_for_selection": False,
            "support_proxy": "2025 mean qa_5 valid_fraction_analysis_geometry",
            "low_boundary_sort": ["expected_support ASC", "boundary_fraction DESC", "region_fraction DESC", "chunk_index ASC"],
            "high_interior_sort": ["expected_support DESC", "boundary_fraction ASC", "region_fraction DESC", "chunk_index ASC"],
            "region_minimum_fractions": REGION_RULES,
        },
        "roadmap_audit": audit,
        "asset_folder": "projects/urbancool-ai-huit-2026/assets/phase18_historical_canary_20261128",
        "blind_2026_accessed": False,
        "submitted": False,
    }
    write_json(MANIFEST, manifest)
    protocol = {
        "status": "FROZEN_BEFORE_SUBMISSION",
        "generated_at_utc": now(),
        "manifest_sha256": sha256(MANIFEST),
        "execution_order": ["three sequential initial tasks (one per year)", "validate gate", "nine sequential remaining tasks if gate PASS"],
        "no_retry": True,
        "output_contract": {
            "row_kind": "HISTORICAL_CANARY_MONTHLY_QA",
            "one_row_per_cell_month": True,
            "c0_implementation": "literal observed_monthly_task qa_5 collection joined to independent diagnostics",
            "research_estimands": ["C1 monthly pixel temporal median then area-weighted spatial mean", "C2 monthly pixel temporal median then area-weighted spatial mean"],
            "diagnostics": ["official-invalid observation count/area", "ST_QA=0 valid observation count/area", "emissivity summaries", "source scene lineage", "raster/vector support"],
            "mass_pixel_export": False,
        },
        "initial_gate": ["all 3 QC_COMPLETED", "C0 compatibility PASS", "geometry and lineage PASS", "all terminal EECU reported", "projected total <=120", "no collision/duplicate/systemic defect"],
        "stop_conditions": ["attempt >10 EECU-s", "projected total >120 EECU-s", "missing EECU", "QC/schema/scientific failure", "asset/operation collision", "authentication or quota failure"],
        "restrictions": ["no task outside frozen 12", "no retry", "no annual 2025 reprocessing", "no blind 2026", "no model training", "no Phase 19"],
    }
    write_json(PROTOCOL, protocol)
    estimate = resource_estimate(audit)
    estimate["historical_canary_manifest_sha256"] = sha256(MANIFEST)
    write_json(ESTIMATE, estimate)
    print(json.dumps({
        "roadmap_audit": audit,
        "manifest_sha256": sha256(MANIFEST),
        "protocol_sha256": sha256(PROTOCOL),
        "tasks": [{key: task[key] for key in ("task_key", "year", "month", "chunk_index", "selection_region", "selection_support_tier", "expected_support", "boundary_fraction")} for task in tasks],
        "initial_gate_task_keys": initial,
        "resource_task_counts": estimate["task_counts_if_changed_policy_reprocessed"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
