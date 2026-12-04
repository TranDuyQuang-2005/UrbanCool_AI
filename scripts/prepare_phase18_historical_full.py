"""Freeze the authorized 2,004-task Phase 18 historical execution manifest.

This module performs local-only preparation.  It never initializes Earth
Engine and cannot submit an export.  The twelve completed historical canaries
are excluded by exact logical key and retained as immutable reuse evidence.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd

from scripts.prepare_phase18_historical_canary import REGION_RULES, chunk_profiles


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
GRID = ROOT / "data" / "spatial" / "hcm_2025_grid_500m.parquet"
BOUNDARY = ROOT / "data" / "spatial" / "hcm_2025_boundary.parquet"
ANNUAL = OUT / "full_city_2025_observed_lst.parquet"
ROADMAP = OUT / "historical_36_month_manifest.json"
CANARY_MANIFEST = OUT / "historical_canary_manifest.json"
CANARY_STATE = OUT / "historical_canary_execution_state.json"
CANARY_PARQUET = OUT / "historical_canary_observed_lst.parquet"
CANARY_CSV = OUT / "historical_canary_observed_lst.csv.gz"
CANARY_DIAGNOSTICS = OUT / "historical_canary_qa_diagnostics.csv"
MANIFEST = OUT / "historical_full_execution_manifest.json"
PROTOCOL = OUT / "historical_full_execution_protocol.json"

EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_GRID = "B49C70F10D360B2EAB36AF32C20D33CAD6CFE8036D8563CBD065E1D66BEE21F4"
EXPECTED_BOUNDARY = "5B4752502B387B1808989ED729CACDA745511AFBD8C45F985995D998336E6272"
EXPECTED_ROADMAP = "CE671880EC2AD6F1364A23A9FCA20FFDC33F0BDC64922658A25C0D1EC965E3CA"
EXPECTED_CANARY_MANIFEST = "4E61A1A551A0A0F996DB0E01DED50866B9D5EB45BD6B5B81B5A2E705FC494638"
PROJECT = "urbancool-ai-huit-2026"
ASSET_FOLDER = f"projects/{PROJECT}/assets/phase18_historical_full_20261129"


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


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def geometry_contract() -> tuple[dict[str, str], dict[str, float]]:
    grid = gpd.read_parquet(GRID).to_crs(32648)
    grid["cell_id"] = grid.cell_id.astype(str)
    boundary = gpd.read_parquet(BOUNDARY).to_crs(32648).geometry.union_all()
    grid["geometry"] = grid.geometry.intersection(boundary)
    if len(grid) != grid.cell_id.nunique() or len(grid) != 27962:
        raise RuntimeError("Official grid identity changed")
    if grid.geometry.is_empty.any() or not grid.geometry.is_valid.all():
        raise RuntimeError("Clipped official grid has empty or invalid geometry")
    hashes = dict(zip(grid.cell_id, grid.geometry.apply(lambda g: hashlib.sha256(g.wkb).hexdigest().upper())))
    areas = dict(zip(grid.cell_id, grid.geometry.area.astype(float)))
    return hashes, areas


def pick_stage_tasks(remaining: list[dict], profiles: pd.DataFrame) -> tuple[list[str], list[str]]:
    by_period: dict[tuple[int, int], list[dict]] = {}
    for task in remaining:
        by_period.setdefault((int(task["year"]), int(task["month"])), []).append(task)
    regions = list(REGION_RULES)
    stage1, stage2 = [], []
    for slot, period in enumerate(sorted(by_period)):
        candidates = by_period[period]
        used: set[str] = set()

        def choose(region: str, tier: str) -> str:
            threshold = REGION_RULES[region]
            ranked = profiles[profiles[f"region_fraction_{region}"] >= threshold].copy()
            ranked = ranked.sort_values(
                ["expected_support", "boundary_fraction", f"region_fraction_{region}", "chunk_index"],
                ascending=[tier == "LOW_BOUNDARY", tier != "LOW_BOUNDARY", False, True],
            )
            allowed = {int(item["chunk_index"]): item["task_key"] for item in candidates if item["task_key"] not in used}
            for chunk in ranked.chunk_index.astype(int):
                if chunk in allowed:
                    used.add(allowed[chunk])
                    return allowed[chunk]
            raise RuntimeError(f"No staged task candidate for {period} {region} {tier}")

        primary_region = regions[slot % len(regions)]
        primary_tier = "LOW_BOUNDARY" if slot % 2 == 0 else "HIGH_INTERIOR"
        stage1.append(choose(primary_region, primary_tier))
        for offset in (1, 2):
            region = regions[(slot + offset) % len(regions)]
            tier = "HIGH_INTERIOR" if (slot + offset) % 2 == 0 else "LOW_BOUNDARY"
            stage2.append(choose(region, tier))
    if len(stage1) != 36 or len(stage2) != 72 or set(stage1) & set(stage2):
        raise RuntimeError("Stage 1/2 deterministic selection contract failed")
    return stage1, stage2


def main() -> None:
    hashes = {
        "master": sha256(MASTER), "grid": sha256(GRID), "boundary": sha256(BOUNDARY),
        "roadmap": sha256(ROADMAP), "canary_manifest": sha256(CANARY_MANIFEST),
        "canary_parquet": sha256(CANARY_PARQUET), "canary_csv_gz": sha256(CANARY_CSV),
        "canary_diagnostics": sha256(CANARY_DIAGNOSTICS),
    }
    expected = {
        "master": EXPECTED_MASTER, "grid": EXPECTED_GRID, "boundary": EXPECTED_BOUNDARY,
        "roadmap": EXPECTED_ROADMAP, "canary_manifest": EXPECTED_CANARY_MANIFEST,
    }
    if any(hashes[key] != value for key, value in expected.items()):
        raise RuntimeError(f"Frozen input checksum mismatch: {hashes}")
    roadmap = read_json(ROADMAP)
    canary = read_json(CANARY_MANIFEST)
    canary_state = read_json(CANARY_STATE)
    canary_keys = [task["task_key"] for task in canary["tasks"]]
    canary_lookup = {task["task_key"]: task for task in canary_state["tasks"]}
    if len(canary_keys) != 12 or len(set(canary_keys)) != 12:
        raise RuntimeError("Canary manifest is not exactly twelve unique tasks")
    if any(canary_lookup[key]["status"] != "QC_COMPLETED" for key in canary_keys):
        raise RuntimeError("All twelve canary tasks must be QC_COMPLETED before full expansion")
    roadmap_keys = [task["task_key"] for task in roadmap["tasks"]]
    if len(roadmap_keys) != len(set(roadmap_keys)) or len(roadmap_keys) != 2016:
        raise RuntimeError("Source roadmap must contain 2,016 unique tasks")
    if not set(canary_keys).issubset(roadmap_keys):
        raise RuntimeError("Canary is not an exact roadmap subset")
    remaining_source = [dict(task) for task in roadmap["tasks"] if task["task_key"] not in set(canary_keys)]
    if len(remaining_source) != 2004 or sum(int(task["cell_count_contract"]) for task in remaining_source) != 1_000_632:
        raise RuntimeError("Remaining historical scope is not exactly 2,004 tasks / 1,000,632 rows")

    grid = pd.read_parquet(GRID)
    annual = pd.read_parquet(ANNUAL, columns=["cell_id", "valid_fraction_analysis_geometry", "accepted_qa5"])
    profiles = chunk_profiles(grid, annual)
    stage1_keys, stage2_keys = pick_stage_tasks(remaining_source, profiles)
    stage1_set, stage2_set = set(stage1_keys), set(stage2_keys)
    geom_hashes, geom_areas = geometry_contract()
    profile_lookup = profiles.set_index("chunk_index").to_dict(orient="index")
    ordered = []
    for task in remaining_source:
        task["cell_ids"] = [str(value) for value in task["cell_ids"]]
        if hash_values(task["cell_ids"]) != task["cell_ids_sha256"]:
            raise RuntimeError(f"Roadmap cell hash changed: {task['task_key']}")
        task["analysis_geometry_hashes_sha256"] = hash_values([geom_hashes[cell] for cell in task["cell_ids"]])
        task["analysis_geometry_areas_sha256"] = hash_values([f"{geom_areas[cell]:.9f}" for cell in task["cell_ids"]])
        task["selection_profile"] = profile_lookup[int(task["chunk_index"])]
        if task["task_key"] in stage1_set:
            task.update(stage=1, stage_name="STAGE1_ONE_PER_MONTH", batch_index=1)
        elif task["task_key"] in stage2_set:
            task.update(stage=2, stage_name="STAGE2_STRATIFIED", batch_index=2)
        else:
            task.update(stage=3, stage_name="STAGE3_BULK", batch_index=None)
        task["destination_asset_id"] = f"{ASSET_FOLDER}/{task['task_key'].lower()}"
        task["description"] = task["task_key"]
        task["qa_contracts"] = ["C0_LITERAL_PRODUCTION_QA5", "C1_RESEARCH_OFFICIAL_DN", "C2_RESEARCH_ST_QA_POSITIVE"]
        ordered.append(task)
    ordered.sort(key=lambda item: (int(item["stage"]), int(item["year"]), int(item["month"]), int(item["chunk_index"])))
    bulk = [task for task in ordered if int(task["stage"]) == 3]
    for index, task in enumerate(bulk):
        task["batch_index"] = 3 + index // 100
    for order, task in enumerate(ordered, start=1):
        task["execution_order"] = order
        task["status"] = "AUTHORIZED_NOT_SUBMITTED"
    if Counter(task["stage"] for task in ordered) != Counter({1: 36, 2: 72, 3: 1896}):
        raise RuntimeError("Full historical stage cardinality failed")
    if max(Counter(task["batch_index"] for task in ordered).values()) > 100:
        raise RuntimeError("A historical execution batch exceeds 100 logical tasks")
    manifest = {
        "status": "FROZEN_BEFORE_SUBMISSION", "generated_at_utc": now(), "phase": 18,
        "workstream": "FULL_HISTORICAL_2022_2024_OBSERVED_LST", "project": PROJECT,
        "master_sha256": hashes["master"], "grid_sha256": hashes["grid"], "boundary_sha256": hashes["boundary"],
        "source_roadmap": str(ROADMAP.relative_to(ROOT)), "source_roadmap_sha256": hashes["roadmap"],
        "canary_manifest_sha256": hashes["canary_manifest"], "canary_output_hashes": {
            "parquet": hashes["canary_parquet"], "csv_gz": hashes["canary_csv_gz"], "diagnostics": hashes["canary_diagnostics"],
        },
        "completed_canary_task_keys": canary_keys, "completed_canary_rows": 6000,
        "authorized_remaining_tasks": 2004, "authorized_new_rows": 1_000_632,
        "historical_total_tasks": 2016, "historical_total_rows": 1_006_632,
        "asset_folder": ASSET_FOLDER, "qa_profile": "qa_5", "maximum_attempts_per_logical_task": 1,
        "maximum_concurrency_by_stage": {"1": 1, "2": 2, "3": 3},
        "additional_budget_eecu_s": 4000.0, "per_attempt_planning_ceiling_eecu_s": 10.0,
        "stage_task_counts": {"1": 36, "2": 72, "3": 1896}, "maximum_batch_size": 100,
        "tasks": ordered, "blind_2026_accessed": False, "submitted": False,
    }
    write_json(MANIFEST, manifest)
    protocol = {
        "status": "FROZEN_BEFORE_SUBMISSION", "generated_at_utc": now(), "manifest_sha256": sha256(MANIFEST),
        "stages": {"1": "36 sequential, validate each", "2": "72 at concurrency <=2 after Stage 1 PASS", "3": "1896 at concurrency <=3 in batches <=100 after Stage 2 PASS"},
        "retry_policy": {"remote_exports": "NO_AUTOMATIC_RETRY", "read_only_transport": "BOUNDED_EXPONENTIAL_BACKOFF"},
        "science": {"c0": "literal production qa_5", "c1": "C0 plus official DN validity", "c2": "C1 plus ST_QA > 0", "aggregation": "monthly pixel median then explicit pixel-area-weighted spatial mean"},
        "stop_conditions": ["missing terminal EECU", "attempt >10 EECU-s", "conservative projection >4000 EECU-s", "QC or schema failure", "asset/operation collision", "ambiguous submission", "invalid auth/quota/registration"],
    }
    write_json(PROTOCOL, protocol)
    print(json.dumps({
        "status": manifest["status"], "manifest": str(MANIFEST), "manifest_sha256": sha256(MANIFEST),
        "tasks": len(ordered), "rows": sum(int(task["cell_count_contract"]) for task in ordered),
        "stage_counts": dict(Counter(str(task["stage"]) for task in ordered)),
        "batch_counts": dict(Counter(str(task["batch_index"]) for task in ordered)),
        "canary_reused": len(canary_keys), "canary_rows": 6000,
    }, indent=2))


if __name__ == "__main__":
    main()
