"""Execute the frozen Phase 18 historical canary, and nothing else.

The authorized scope is exactly twelve logical Earth Engine exports.  Three
tasks (one per year) form a sequential gate; the other nine can run only after
that gate passes.  Every task has one attempt, concurrency is one, and a
durable intent is written before ``start()``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import msvcrt
import os
import shutil
import socket
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import ee
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from run_phase18_continuation import ee_grids
from run_phase18_controlled import landsat_collection, observed_monthly_task


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
PROJECT = "urbancool-ai-huit-2026"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
MANIFEST = OUT / "historical_canary_manifest.json"
PROTOCOL = OUT / "historical_canary_protocol.json"
STATE = OUT / "historical_canary_execution_state.json"
REGISTRY = OUT / "historical_canary_task_registry.json"
USAGE = OUT / "historical_canary_resource_usage.json"
PREFLIGHT = OUT / "historical_canary_remote_preflight.json"
RAW_DIR = OUT / "historical_canary_raw"
LOCK = OUT / "historical_canary_execution.lock"
LOCK_OWNER = OUT / "historical_canary_execution_lock_owner.json"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
TOTAL_EECU = 120.0
PER_ATTEMPT_EECU = 10.0
MAX_ATTEMPTS = 1
CONCURRENCY = 1
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED"}
ACTIVE = {"READY", "RUNNING"}
REQUIRED_BANDS = ["ST_B10", "ST_QA", "ST_EMIS", "ST_EMSD", "ST_CDIST", "QA_PIXEL", "QA_RADSAT"]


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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def initialize() -> None:
    ee.Initialize(project=PROJECT)


def asset_exists(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except ee.EEException as exc:
        if "not found" in str(exc).lower() or "does not exist" in str(exc).lower():
            return False
        raise


def frozen_inputs() -> tuple[dict, dict, str]:
    if sha256(MASTER) != EXPECTED_MASTER:
        raise RuntimeError("Master SHA-256 changed")
    manifest = read_json(MANIFEST)
    protocol = read_json(PROTOCOL)
    manifest_hash = sha256(MANIFEST)
    checks = {
        "manifest_hash_matches_protocol": manifest_hash == protocol["manifest_sha256"],
        "task_count": manifest.get("task_count") == 12 and len(manifest.get("tasks", [])) == 12,
        "maximum_rows": manifest.get("maximum_rows") == 6000,
        "qa5": manifest.get("qa_profile") == "qa_5",
        "one_attempt": manifest.get("maximum_attempts_per_logical_task") == 1,
        "concurrency": manifest.get("concurrency") == 1,
        "budget": float(manifest.get("total_budget_eecu_s")) == TOTAL_EECU,
        "per_attempt": float(manifest.get("per_attempt_planning_ceiling_eecu_s")) == PER_ATTEMPT_EECU,
        "unique": len({x["task_key"] for x in manifest["tasks"]}) == 12,
        "years": {int(x["year"]) for x in manifest["tasks"]} == {2022, 2023, 2024},
        "no_blind": all(int(x["year"]) < 2026 for x in manifest["tasks"]),
        "initial_three": len(manifest.get("initial_gate_task_keys", [])) == 3,
        "remaining_nine": len(manifest.get("remaining_task_keys", [])) == 9,
        "roadmap_pass": manifest.get("roadmap_audit", {}).get("status") == "PASS",
    }
    if not all(checks.values()):
        raise RuntimeError(f"Frozen historical-canary contract failed: {checks}")
    return manifest, protocol, manifest_hash


def task_asset(manifest: dict, task: dict) -> str:
    return f"{manifest['asset_folder']}/{task['task_key'].lower()}"


def prepare_state() -> dict:
    manifest, _, manifest_hash = frozen_inputs()
    if STATE.exists():
        state = read_json(STATE)
        if state.get("manifest_sha256") != manifest_hash:
            raise RuntimeError("Existing historical-canary state belongs to another manifest")
        return state
    tasks = []
    for source in manifest["tasks"]:
        item = {key: source[key] for key in (
            "task_key", "year", "month", "chunk_index", "cell_ids", "cell_ids_sha256",
            "selection_region", "selection_support_tier", "selection_season",
            "expected_support", "boundary_fraction",
        )}
        item.update({
            "asset_id": task_asset(manifest, source), "description": source["task_key"],
            "status": "PENDING", "attempts": 0, "task_id": None, "remote_state": None,
            "batch_eecu_usage_seconds": None, "attempt_history": [], "error": None,
            "download_path": None, "download_sha256": None, "row_count": None,
        })
        tasks.append(item)
    state = {
        "status": "PREPARED_NOT_SUBMITTED", "created_at_utc": now(), "updated_at_utc": now(),
        "project": PROJECT, "manifest_sha256": manifest_hash, "master_sha256": EXPECTED_MASTER,
        "tasks": tasks, "initial_gate": "NOT_RUN", "blind_2026_accessed": False,
    }
    save(state)
    return state


def terminal_eecu(task: dict) -> float | None:
    if task.get("remote_state") not in TERMINAL:
        return None
    value = task.get("batch_eecu_usage_seconds")
    return None if value is None else float(value)


def usage_summary(state: dict) -> dict:
    terminal = [x for x in state["tasks"] if x.get("remote_state") in TERMINAL]
    values = [terminal_eecu(x) for x in terminal if terminal_eecu(x) is not None]
    submitted = [x for x in state["tasks"] if x.get("attempts")]
    return {
        "status": "HISTORICAL_CANARY_RESOURCE_ACCOUNTING", "updated_at_utc": now(),
        "logical_tasks_authorized": 12, "attempt_limit_per_task": 1, "concurrency": 1,
        "attempts_submitted": sum(len(x.get("attempt_history", [])) for x in state["tasks"]),
        "logical_tasks_submitted": len(submitted), "terminal_attempts": len(terminal),
        "cumulative_terminal_eecu_s": float(sum(values)), "remaining_eecu_s": TOTAL_EECU - float(sum(values)),
        "maximum_attempt_eecu_s": float(max(values)) if values else 0.0,
        "missing_terminal_eecu_attempts": sum(terminal_eecu(x) is None for x in terminal),
        "total_authorized_eecu_s": TOTAL_EECU, "per_attempt_planning_ceiling_eecu_s": PER_ATTEMPT_EECU,
        "hard_runtime_cutoff_available": False,
        "resource_note": "Earth Engine reports batch EECU during/after execution; the runner stops before any next submission when a measured gate fails.",
    }


def counts(state: dict) -> dict:
    values: dict[str, int] = {}
    for task in state["tasks"]:
        values[task["status"]] = values.get(task["status"], 0) + 1
    return values


def save(state: dict) -> None:
    state["updated_at_utc"] = now()
    write_json(STATE, state)
    write_json(REGISTRY, {
        "status": state["status"], "updated_at_utc": state["updated_at_utc"],
        "manifest_sha256": state["manifest_sha256"], "tasks": state["tasks"],
    })
    write_json(USAGE, usage_summary(state))


@contextmanager
def execution_lock(command: str):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    stream = LOCK.open("a+b")
    acquired = False
    try:
        stream.seek(0)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            acquired = True
        except OSError as exc:
            owner = read_json(LOCK_OWNER) if LOCK_OWNER.exists() else {"owner": "UNKNOWN"}
            raise RuntimeError(f"Another historical-canary runner owns the execution lock: {owner}") from exc
        write_json(LOCK_OWNER, {"pid": os.getpid(), "host": socket.gethostname(), "command": command, "acquired_at_utc": now()})
        yield
    finally:
        if acquired:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            if LOCK_OWNER.exists():
                LOCK_OWNER.unlink()
        stream.close()


def local_policy_flags(row: dict) -> dict[str, bool]:
    """Pure-Python mirror of C0/C1/C2 for regression and downloaded evidence."""
    finite = lambda name: row.get(name) is not None and np.isfinite(float(row[name]))
    c0 = (
        finite("QA_PIXEL") and int(row["QA_PIXEL"]) & 63 == 0
        and finite("QA_RADSAT") and float(row["QA_RADSAT"]) == 0
        and finite("ST_B10") and float(row["ST_B10"]) > 0
        and finite("ST_QA") and float(row["ST_QA"]) * .01 <= 5
    )
    ranges = {"ST_B10": (293, 61440), "ST_QA": (0, 32767), "ST_EMIS": (0, 10000), "ST_EMSD": (0, 10000), "ST_CDIST": (0, 24000)}
    official = all(finite(name) and low <= float(row[name]) <= high for name, (low, high) in ranges.items())
    c1 = c0 and official
    c2 = c1 and float(row["ST_QA"]) > 0
    return {"C0_QA5_BASELINE": c0, "C1_OFFICIAL_VALIDITY": c1, "C2_QA_POSITIVE_SENSITIVITY": c2}


def research_masked_image(image: ee.Image) -> ee.Image:
    qa = image.select("QA_PIXEL")
    c0 = qa.bitwiseAnd(63).eq(0).And(image.select("QA_RADSAT").eq(0)).And(image.select("ST_B10").gt(0)).And(image.select("ST_QA").multiply(.01).lte(5)).unmask(0)
    official = ee.Image(1)
    ranges = {"ST_B10": (293, 61440), "ST_QA": (0, 32767), "ST_EMIS": (0, 10000), "ST_EMSD": (0, 10000), "ST_CDIST": (0, 24000)}
    for band, (low, high) in ranges.items():
        value = image.select(band)
        official = official.And(value.mask().gt(0)).And(value.gte(low)).And(value.lte(high))
    c1 = c0.And(official).unmask(0)
    c2 = c1.And(image.select("ST_QA").gt(0)).unmask(0)
    lst = image.select("ST_B10").multiply(.00341802).add(149).subtract(273.15)
    return ee.Image.cat([
        lst.updateMask(c0).rename("c0_lst_c"), lst.updateMask(c1).rename("c1_lst_c"), lst.updateMask(c2).rename("c2_lst_c"),
        c0.rename("c0_valid"), c1.rename("c1_valid"), c2.rename("c2_valid"),
        c0.And(official.Not()).rename("c0_official_invalid"), c0.And(image.select("ST_QA").eq(0)).rename("c0_stqa_zero"),
        image.select("ST_EMIS").updateMask(c0).rename("c0_emis_dn"), image.select("ST_EMSD").updateMask(c0).rename("c0_emsd_dn"),
        image.select("ST_B10").mask().unmask(0).rename("source_coverage"),
    ]).copyProperties(image, ["system:id", "LANDSAT_PRODUCT_ID", "PROCESSING_SOFTWARE_VERSION"])


def research_feature(feature: ee.Feature, raw: ee.ImageCollection, year: int, month: int) -> ee.Feature:
    feature = ee.Feature(feature)
    prepared = raw.map(research_masked_image)
    area = ee.Image.pixelArea()
    bands = []
    for policy in ("c0", "c1", "c2"):
        median = prepared.select(f"{policy}_lst_c").median()
        valid = median.mask()
        count = prepared.select(f"{policy}_lst_c").count()
        bands.extend([
            median.multiply(area).rename(f"{policy}_weighted_lst_area_c_m2"),
            area.updateMask(valid).rename(f"{policy}_valid_area_m2"),
            count.multiply(area).rename(f"{policy}_observation_area_count_m2"),
        ])
    bands.extend([
        prepared.select("c0_official_invalid").sum().multiply(area).rename("c0_official_invalid_observation_area_m2"),
        prepared.select("c0_stqa_zero").sum().multiply(area).rename("c0_stqa_zero_observation_area_m2"),
        prepared.select("source_coverage").max().gt(0).multiply(area).rename("diagnostic_scene_covered_area_m2"),
        area.rename("diagnostic_raster_support_area_m2"),
    ])
    sums = ee.Image.cat(bands).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=feature.geometry(), crs="EPSG:32648", scale=30,
        maxPixels=1_000_000, bestEffort=False, tileScale=4,
    )
    props = {
        "cell_id": feature.get("cell_id"), "year": year, "month": month,
        "analysis_geometry_hash": feature.get("analysis_geometry_hash"),
        "diagnostic_scene_ids": raw.aggregate_array("system:id").join("|"),
        "diagnostic_product_ids": raw.aggregate_array("LANDSAT_PRODUCT_ID").join("|"),
        "diagnostic_scene_count": raw.size(),
        "c0_official_invalid_observation_area_m2": sums.get("c0_official_invalid_observation_area_m2"),
        "c0_stqa_zero_observation_area_m2": sums.get("c0_stqa_zero_observation_area_m2"),
        "diagnostic_scene_covered_area_m2": sums.get("diagnostic_scene_covered_area_m2"),
        "diagnostic_raster_support_area_m2": sums.get("diagnostic_raster_support_area_m2"),
    }
    analysis_area = ee.Number(feature.get("analysis_geometry_area_m2"))
    for policy in ("c0", "c1", "c2"):
        valid_area = ee.Number(ee.Algorithms.If(sums.get(f"{policy}_valid_area_m2"), sums.get(f"{policy}_valid_area_m2"), 0))
        weighted = ee.Number(ee.Algorithms.If(sums.get(f"{policy}_weighted_lst_area_c_m2"), sums.get(f"{policy}_weighted_lst_area_c_m2"), 0))
        obs_area = ee.Number(ee.Algorithms.If(sums.get(f"{policy}_observation_area_count_m2"), sums.get(f"{policy}_observation_area_count_m2"), 0))
        props.update({
            f"research_{policy}_lst_c": ee.Algorithms.If(valid_area.gt(0), weighted.divide(valid_area), None),
            f"research_{policy}_valid_area_m2": valid_area,
            f"research_{policy}_valid_fraction": ee.Algorithms.If(analysis_area.gt(0), valid_area.divide(analysis_area), None),
            f"research_{policy}_observation_count_area_mean": ee.Algorithms.If(valid_area.gt(0), obs_area.divide(valid_area), None),
        })
    emis = prepared.select(["c0_emis_dn", "c0_emsd_dn"]).mean().reduceRegion(
        reducer=ee.Reducer.mean(), geometry=feature.geometry(), crs="EPSG:32648", scale=30,
        maxPixels=1_000_000, bestEffort=False, tileScale=4,
    )
    props.update({"research_c0_emis_dn_mean": emis.get("c0_emis_dn"), "research_c0_emsd_dn_mean": emis.get("c0_emsd_dn")})
    return ee.Feature(feature.geometry().centroid(1), props)


def collection_for_task(
    task: dict,
    *,
    row_kind: str = "HISTORICAL_CANARY_MONTHLY_QA",
    research_status: str = "UNAPPROVED_DIAGNOSTIC",
) -> ee.FeatureCollection:
    polygons, _ = ee_grids([str(x) for x in task["cell_ids"]])
    year, month = int(task["year"]), int(task["month"])
    raw = landsat_collection(polygons, year, month, "L2SP")
    c0 = observed_monthly_task(polygons, year, month)
    diagnostics = polygons.map(lambda feature: research_feature(feature, raw, year, month))
    joined = ee.Join.saveFirst("_diagnostic").apply(
        c0, diagnostics, ee.Filter.equals(leftField="cell_id", rightField="cell_id")
    )
    def merge(item):
        item = ee.Feature(item)
        diagnostic = ee.Feature(item.get("_diagnostic"))
        return ee.Feature(item.geometry(), item.toDictionary().remove(["_diagnostic"])).setMulti(diagnostic.toDictionary()).set({
            "row_kind": row_kind, "research_status": research_status,
            "c0_contract": "EXACT_PRODUCTION_QA5_FUNCTION", "c1_contract": "C0_AND_OFFICIAL_DN_VALIDITY",
            "c2_contract": "C1_AND_ST_QA_GT_0", "task_key": task["task_key"],
        })
    return ee.FeatureCollection(joined).map(merge)


def matching_remote(description: str) -> list[dict]:
    return [x for x in ee.data.getTaskList() if str(x.get("description") or "") == description]


def status_with_retry(task_id: str, maximum_calls: int = 5) -> dict:
    error = None
    for attempt in range(maximum_calls):
        try:
            values = ee.data.getTaskStatus(task_id)
            if values:
                return values[0]
        except Exception as exc:
            error = exc
        time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"Unable to query Earth Engine task {task_id}: {error}")


def preflight() -> dict:
    manifest, _, manifest_hash = frozen_inputs()
    state = prepare_state()
    initialize()
    all_tasks = ee.data.getTaskList()
    active = [x for x in all_tasks if x.get("state") in ACTIVE]
    # Earth Engine assigns a table-export operation ID during start().  A
    # durable pre-start intent can therefore legitimately have a null attempt
    # ID while the logical-task record is reconciled to the real operation.
    # Treat both ledgers as authoritative and backfill the attempt ledger below.
    recorded = {task.get("task_id") for task in state["tasks"] if task.get("task_id")}
    recorded.update(x.get("task_id") for task in state["tasks"] for x in task.get("attempt_history", []) if x.get("task_id"))
    descriptions = {x["task_key"] for x in manifest["tasks"]}
    matching = [x for x in all_tasks if x.get("description") in descriptions]
    hidden = [x for x in matching if x.get("id") not in recorded]
    collisions = [task_asset(manifest, task) for task in manifest["tasks"] if asset_exists(task_asset(manifest, task)) and not any(x.get("asset_id") == task_asset(manifest, task) for x in state["tasks"] if x.get("remote_state") == "COMPLETED")]
    first = manifest["tasks"][0]
    polygons, _ = ee_grids([str(x) for x in first["cell_ids"]])
    image = ee.Image(landsat_collection(polygons, int(first["year"]), int(first["month"]), "L2SP").first())
    available = image.bandNames().getInfo()
    project_config = ee.data.getProjectConfig()
    checks = {
        "manifest_hash": manifest_hash == state["manifest_sha256"], "roadmap_audit": manifest["roadmap_audit"]["status"] == "PASS",
        "auth_project": PROJECT == "urbancool-ai-huit-2026", "required_bands": set(REQUIRED_BANDS).issubset(available),
        "noncommercial_registration": project_config.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY",
        "no_hidden_duplicate": not hidden, "no_asset_collision": not collisions,
        "concurrency_slot": len(active) == 0, "attempt_scope": all(int(x["attempts"]) <= 1 for x in state["tasks"]),
        "no_blind_2026": all(int(x["year"]) < 2026 for x in manifest["tasks"]),
    }
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL", "checked_at_utc": now(), "checks": checks,
        "project_config": project_config, "quota_status": {"numeric_eecu_quota_not_exposed_by_api": True, "active_ready_or_running_tasks": len(active)},
        "matching_remote_tasks": matching, "hidden_remote_tasks": hidden, "asset_collisions": collisions,
        "required_bands": REQUIRED_BANDS, "available_bands_first_scene": available,
    }
    write_json(PREFLIGHT, result)
    if result["status"] != "PASS":
        raise RuntimeError(f"Historical-canary remote preflight failed: {result}")
    return result


def reconcile_task(state: dict, task: dict) -> None:
    if not task.get("task_id"):
        matches = matching_remote(task["description"])
        if len(matches) > 1:
            task.update(status="FAILED_BLOCKED", error="Duplicate remote descriptions")
            return
        if matches:
            task["task_id"] = matches[0].get("id")
    if not task.get("task_id"):
        return
    remote = status_with_retry(task["task_id"])
    remote_state = remote.get("state")
    task.update(remote_state=remote_state, batch_eecu_usage_seconds=remote.get("batch_eecu_usage_seconds"), error=remote.get("error_message"))
    if task.get("attempt_history"):
        task["attempt_history"][-1].update(task_id=task["task_id"], remote_state=remote_state, batch_eecu_usage_seconds=remote.get("batch_eecu_usage_seconds"), error=remote.get("error_message"), reconciled_at_utc=now())
    if remote_state in ACTIVE:
        task["status"] = remote_state
    elif remote_state == "COMPLETED":
        task["status"] = "REMOTE_COMPLETED"
    elif remote_state in {"FAILED", "CANCELLED"}:
        task["status"] = "FAILED_BLOCKED"


def validate_download(
    task: dict,
    path: Path,
    *,
    expected_row_kind: str = "HISTORICAL_CANARY_MONTHLY_QA",
) -> list[str]:
    frame = pd.read_csv(path, low_memory=False)
    failures = []
    required = {
        "cell_id", "year", "month", "row_kind", "task_key", "observed_lst_qa5_c", "valid_pixel_area_m2",
        "research_c0_lst_c", "research_c0_valid_area_m2", "research_c1_valid_area_m2", "research_c2_valid_area_m2",
        "analysis_geometry_hash", "scene_ids", "diagnostic_scene_ids",
    }
    if not required.issubset(frame.columns):
        failures.append(f"missing columns: {sorted(required - set(frame.columns))}")
        return failures
    expected = {str(x) for x in task["cell_ids"]}
    actual = set(frame.cell_id.astype(str))
    if len(frame) != len(expected) or actual != expected or frame.cell_id.astype(str).duplicated().any():
        failures.append("cell identity/count mismatch")
    if set(frame.year.astype(int)) != {int(task["year"])} or set(frame.month.astype(int)) != {int(task["month"])}:
        failures.append("period identity mismatch")
    if set(frame.task_key.astype(str)) != {task["task_key"]} or set(frame.row_kind.astype(str)) != {expected_row_kind}:
        failures.append("task/row-kind identity mismatch")
    for left, right, name in (
        ("valid_pixel_area_m2", "research_c0_valid_area_m2", "C0 valid area"),
        ("observed_lst_qa5_c", "research_c0_lst_c", "C0 LST"),
    ):
        a, b = pd.to_numeric(frame[left], errors="coerce"), pd.to_numeric(frame[right], errors="coerce")
        if not np.array_equal(a.isna().to_numpy(), b.isna().to_numpy()) or (a.notna() & ((a-b).abs() > 1e-6)).any():
            failures.append(f"independent {name} mismatch")
    c0 = pd.to_numeric(frame.research_c0_valid_area_m2, errors="coerce").fillna(0)
    c1 = pd.to_numeric(frame.research_c1_valid_area_m2, errors="coerce").fillna(0)
    c2 = pd.to_numeric(frame.research_c2_valid_area_m2, errors="coerce").fillna(0)
    if (c1 > c0 + 1e-6).any() or (c2 > c1 + 1e-6).any() or (c2 < -1e-6).any():
        failures.append("C0/C1/C2 nesting violated")
    if frame.analysis_geometry_hash.isna().any() or frame.scene_ids.fillna("").ne(frame.diagnostic_scene_ids.fillna("")).any():
        failures.append("geometry or scene lineage mismatch")
    fractions = frame[[x for x in frame.columns if x.startswith("research_") and x.endswith("_valid_fraction")]].apply(pd.to_numeric, errors="coerce")
    # C0 deliberately preserves the existing reducer semantics: boundary pixels
    # selected by reduceRegion contribute their full geodesic pixelArea.  The
    # rasterized support can therefore be slightly larger than vector area and
    # valid_fraction_analysis_geometry can exceed one.  The scientifically
    # relevant bound is policy-valid area <= the identically rasterized support,
    # not an artificial clamp to vector-area fraction 1.0.
    raster = pd.to_numeric(frame.diagnostic_raster_support_area_m2, errors="coerce")
    covered = pd.to_numeric(frame.diagnostic_scene_covered_area_m2, errors="coerce")
    if fractions.lt(-1e-9).any().any() or raster.isna().any() or raster.lt(0).any() or covered.isna().any() or covered.lt(0).any():
        failures.append("invalid negative fraction or missing raster/scene support")
    for policy in ("c0", "c1", "c2"):
        valid_area = pd.to_numeric(frame[f"research_{policy}_valid_area_m2"], errors="coerce").fillna(0)
        if (valid_area > raster + np.maximum(1e-6, raster.abs() * 1e-9)).any():
            failures.append(f"{policy.upper()} valid area exceeds rasterized support")
    zero_support = raster.eq(0)
    if zero_support.any():
        valid_sum = sum(pd.to_numeric(frame[f"research_{policy}_valid_area_m2"], errors="coerce").fillna(0) for policy in ("c0", "c1", "c2"))
        if (covered[zero_support] > 1e-6).any() or (valid_sum[zero_support] > 1e-6).any():
            failures.append("zero raster support contradicts scene or policy support")
    return failures


def download_and_qc(state: dict, task: dict) -> None:
    if task.get("remote_state") != "COMPLETED":
        return
    if task.get("batch_eecu_usage_seconds") is None:
        task.update(status="FAILED_BLOCKED", error="Terminal EECU accounting unavailable")
        save(state)
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{task['task_key']}.csv"
    if not path.exists():
        url = ee.FeatureCollection(task["asset_id"]).getDownloadURL(filetype="CSV")
        partial = path.with_suffix(".csv.part")
        with urlopen(url, timeout=900) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        os.replace(partial, path)
    failures = validate_download(task, path)
    if failures:
        task.update(status="FAILED_BLOCKED", error="; ".join(failures))
    else:
        frame = pd.read_csv(path, low_memory=False)
        task.update(status="QC_COMPLETED", error=None, download_path=str(path.relative_to(ROOT)), download_sha256=sha256(path), row_count=len(frame))
    save(state)


def reconcile_all(state: dict) -> dict:
    initialize()
    for task in state["tasks"]:
        if task.get("task_id") and task.get("status") != "QC_COMPLETED":
            reconcile_task(state, task)
            if task.get("remote_state") == "COMPLETED":
                download_and_qc(state, task)
    state["status"] = "RECONCILED"
    save(state)
    return state


def measured_gate(state: dict, keys: list[str], require_complete: bool) -> tuple[bool, list[str], dict]:
    tasks = [x for x in state["tasks"] if x["task_key"] in set(keys)]
    reasons = []
    if require_complete and any(x["status"] != "QC_COMPLETED" for x in tasks):
        reasons.append("not all gate tasks are QC_COMPLETED")
    terminal = [x for x in state["tasks"] if x.get("remote_state") in TERMINAL]
    values = [terminal_eecu(x) for x in terminal if terminal_eecu(x) is not None]
    if any(terminal_eecu(x) is None for x in terminal):
        reasons.append("terminal EECU is missing")
    if values and max(values) > PER_ATTEMPT_EECU:
        reasons.append("measured attempt exceeds 10 EECU-s planning ceiling")
    conservative = max(values + [0.0])
    if len(values) > 1:
        conservative = max(conservative, float(np.mean(values) + 2 * np.std(values, ddof=1)))
    projected = float(sum(values) + conservative * (12 - len(terminal)))
    if projected > TOTAL_EECU:
        reasons.append("projected total exceeds 120 EECU-s")
    if any(x["status"] == "FAILED_BLOCKED" for x in state["tasks"]):
        reasons.append("a logical task is blocked")
    details = {"measured_attempts": len(values), "measured_eecu_s": values, "conservative_next_task_eecu_s": conservative, "projected_total_eecu_s": projected}
    return not reasons, reasons, details


def submit_one(state: dict, task: dict) -> None:
    manifest, _, _ = frozen_inputs()
    if task["status"] != "PENDING" or task["attempts"] >= MAX_ATTEMPTS:
        raise RuntimeError(f"Task is not eligible for its one authorized attempt: {task['task_key']}")
    ok, reasons, _ = measured_gate(state, [], False)
    if not ok:
        raise RuntimeError(f"Resource/science gate blocks submission: {reasons}")
    if matching_remote(task["description"]):
        raise RuntimeError(f"Matching remote task blocks duplicate: {task['task_key']}")
    if asset_exists(task["asset_id"]):
        raise RuntimeError(f"Destination asset collision: {task['asset_id']}")
    if not asset_exists(manifest["asset_folder"]):
        ee.data.createAsset({"type": "FOLDER"}, manifest["asset_folder"])
    export = ee.batch.Export.table.toAsset(collection=collection_for_task(task), description=task["description"], assetId=task["asset_id"])
    task["attempts"] = 1
    task["task_id"] = export.id
    task["status"] = "SUBMISSION_INTENT"
    task["attempt_history"].append({
        "attempt_number": 1, "task_id": export.id, "description": task["description"], "asset_id": task["asset_id"],
        "intent_at_utc": now(), "remote_state": "INTENT_NOT_YET_STARTED", "batch_eecu_usage_seconds": None,
    })
    save(state)
    export.start()
    task["task_id"] = export.id
    task["status"] = "SUBMITTED"
    task["remote_state"] = "READY"
    task["attempt_history"][-1].update(task_id=export.id, remote_state="SUBMITTED", started_at_utc=now())
    save(state)


def wait_for_task(state: dict, task: dict, deadline: float, poll_seconds: int) -> None:
    while time.time() < deadline:
        reconcile_task(state, task)
        save(state)
        if task["status"] == "REMOTE_COMPLETED":
            download_and_qc(state, task)
            return
        if task["status"] == "FAILED_BLOCKED":
            return
        time.sleep(poll_seconds)
    raise TimeoutError(f"Watch timeout for {task['task_key']}; no retry was attempted")


def run_scope(scope: str, timeout_minutes: int, poll_seconds: int) -> dict:
    manifest, _, _ = frozen_inputs()
    preflight()
    state = prepare_state()
    initialize()
    keys = manifest["initial_gate_task_keys"] if scope == "initial" else manifest["remaining_task_keys"]
    if scope == "remaining":
        ok, reasons, details = measured_gate(state, manifest["initial_gate_task_keys"], True)
        state["initial_gate"] = "PASS" if ok else "FAIL"
        state["initial_gate_details"] = details
        save(state)
        if not ok:
            raise RuntimeError(f"Initial three-task gate failed: {reasons}")
    deadline = time.time() + timeout_minutes * 60
    for key in keys:
        task = next(x for x in state["tasks"] if x["task_key"] == key)
        if task["status"] == "QC_COMPLETED":
            continue
        if task.get("task_id"):
            reconcile_task(state, task)
            if task["status"] == "REMOTE_COMPLETED":
                download_and_qc(state, task)
            elif task["status"] in ACTIVE or task["status"] == "SUBMITTED":
                wait_for_task(state, task, deadline, poll_seconds)
        else:
            if any(x.get("remote_state") in ACTIVE for x in state["tasks"]):
                raise RuntimeError("Concurrency gate: another historical canary task is active")
            submit_one(state, task)
            wait_for_task(state, task, deadline, poll_seconds)
        if task["status"] != "QC_COMPLETED":
            state["status"] = "PAUSED_BLOCKED"
            save(state)
            return status_payload(state)
        ok, reasons, details = measured_gate(state, [], False)
        state["latest_resource_projection"] = details
        if not ok:
            state.update(status="PAUSED_RESOURCE_OR_QC_GATE", blocker=reasons)
            save(state)
            return status_payload(state)
    if scope == "initial":
        ok, reasons, details = measured_gate(state, keys, True)
        state["initial_gate"] = "PASS" if ok else "FAIL"
        state["initial_gate_details"] = details
        state["status"] = "INITIAL_GATE_PASS" if ok else "INITIAL_GATE_FAIL"
        state["blocker"] = reasons or None
    else:
        state["status"] = "CANARY_12_OF_12_QC_COMPLETED" if all(x["status"] == "QC_COMPLETED" for x in state["tasks"]) else "PARTIAL"
    save(state)
    return status_payload(state)


def status_payload(state: dict) -> dict:
    return {
        "status": state["status"], "updated_at_utc": state["updated_at_utc"], "initial_gate": state.get("initial_gate"),
        "counts": counts(state), "usage": usage_summary(state),
        "tasks": [{key: task.get(key) for key in ("task_key", "status", "task_id", "remote_state", "attempts", "batch_eecu_usage_seconds", "error", "row_count")} for task in state["tasks"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "preflight", "reconcile", "status", "run-initial", "run-remaining"])
    parser.add_argument("--timeout-minutes", type=int, default=240)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    if args.command == "prepare":
        result = status_payload(prepare_state())
    elif args.command == "preflight":
        result = preflight()
    elif args.command == "status":
        result = status_payload(prepare_state())
    else:
        with execution_lock(args.command):
            if args.command == "reconcile":
                result = status_payload(reconcile_all(prepare_state()))
            elif args.command == "run-initial":
                result = run_scope("initial", args.timeout_minutes, args.poll_seconds)
            else:
                result = run_scope("remaining", args.timeout_minutes, args.poll_seconds)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
