"""Execute the single authorized Phase 18 representative QA pilot.

The runner is intentionally isolated from annual and source-forensic ledgers.
It may submit exactly one frozen multi-policy task, with no retry and no 2026
access.  A durable submission intent is atomically persisted before start().
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import ee
import numpy as np
import pandas as pd

SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0,str(SCRIPT_DIR))
from run_phase18_continuation import clipped_grid


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
PROJECT = "urbancool-ai-huit-2026"
MANIFEST = OUT / "representative_qa_pilot_manifest.json"
CONTRACTS = OUT / "qa_candidate_contracts.json"
STATE = OUT / "representative_qa_pilot_execution_state.json"
USAGE = OUT / "representative_qa_pilot_resource_usage.json"
PREFLIGHT = OUT / "representative_qa_pilot_remote_preflight.json"
RAW_DIR = OUT / "representative_qa_pilot_raw"
RAW_CSV = RAW_DIR / "P18_FINAL_QA_REPRESENTATIVE_SINGLE_EXPORT.csv"
RAW_GZ = OUT / "representative_qa_pilot_raw_evidence.csv.gz"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
EXPECTED_MASTER = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
EXPECTED_MANIFEST = "53D66698C1B7565F1067757336F533D0C2C8EE3C529A40D4DCC45F21EC2CE40F"
EXPECTED_CONTRACTS = "7C4D909533483C5B4538D8E8AC111CAD763A430B1A99E2AD3863E784695456B8"
TASK_KEY = "P18_FINAL_QA_REPRESENTATIVE_SINGLE_EXPORT"
DESCRIPTION = TASK_KEY
ASSET_FOLDER = f"projects/{PROJECT}/assets/phase18_final_qa_representative_20261128"
ASSET_ID = f"{ASSET_FOLDER}/policy_comparison_single_export"
POLICIES = [
    "C0_QA5_BASELINE", "C1_OFFICIAL_VALIDITY", "C2_QA_POSITIVE_SENSITIVITY",
    "C3_EMISSIVITY_QUALITY_SENSITIVITY", "C4_COMBINED_RETRIEVAL_QUALITY",
]
BANDS = ["ST_B10", "ST_QA", "ST_EMIS", "ST_EMSD", "ST_CDIST", "QA_PIXEL", "QA_RADSAT"]
TOTAL_EECU = 25.0
PER_ATTEMPT_EECU = 25.0
MAX_ATTEMPTS = 1
MAX_ACTIVE = 1
FILL = -999999
TERMINAL_REMOTE = {"COMPLETED", "FAILED", "CANCELLED"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding="utf-8")
    os.replace(temp,path)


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


def frozen_inputs() -> tuple[dict, dict]:
    if sha256(MASTER)!=EXPECTED_MASTER: raise RuntimeError("Master SHA-256 changed")
    if sha256(MANIFEST)!=EXPECTED_MANIFEST: raise RuntimeError("Representative manifest hash changed")
    if sha256(CONTRACTS)!=EXPECTED_CONTRACTS: raise RuntimeError("Candidate contract hash changed")
    manifest=read_json(MANIFEST); contracts=read_json(CONTRACTS)
    task=manifest["task"]
    if manifest["logical_task_count"]!=1 or task["task_key"]!=TASK_KEY or task["asset_id"]!=ASSET_ID:
        raise RuntimeError("Frozen one-task identity changed")
    if task["sample_count"]!=30 or len(task["samples"])!=30 or task["policy_ids"]!=POLICIES:
        raise RuntimeError("Frozen sample/policy scope changed")
    if len({(x["cell_id"],x["year"],x["month"]) for x in task["samples"]})!=30:
        raise RuntimeError("Frozen samples are not unique")
    if any(int(x["year"])>=2026 for x in task["samples"]): raise RuntimeError("Blind 2026 scope rejected")
    return manifest,contracts


def prepare_state() -> dict:
    manifest,_=frozen_inputs()
    if STATE.exists():
        state=read_json(STATE)
        if state["manifest_sha256"]!=EXPECTED_MANIFEST or state["contracts_sha256"]!=EXPECTED_CONTRACTS:
            raise RuntimeError("Existing state belongs to another frozen contract")
        return state
    state={
        "status":"PREPARED_NOT_SUBMITTED","created_at_utc":now(),"updated_at_utc":now(),
        "project":PROJECT,"task_key":TASK_KEY,"description":DESCRIPTION,"asset_id":ASSET_ID,
        "manifest_sha256":EXPECTED_MANIFEST,"contracts_sha256":EXPECTED_CONTRACTS,
        "master_sha256":EXPECTED_MASTER,"sample_count":30,"policy_count":5,
        "attempts":0,"task_id":None,"remote_state":None,"batch_eecu_usage_seconds":None,
        "attempt_history":[],"error":None,"download_path":None,"download_sha256":None,
        "row_count":None,"blind_2026_accessed":False,
    }
    write_json(STATE,state); save_usage(state)
    return state


def usage_summary(state: dict) -> dict:
    terminal=[x for x in state.get("attempt_history",[]) if x.get("remote_state") in TERMINAL_REMOTE]
    values=[float(x["batch_eecu_usage_seconds"]) for x in terminal if x.get("batch_eecu_usage_seconds") is not None]
    current=float(state.get("batch_eecu_usage_seconds") or 0)
    accounted=max(sum(values),current)
    return {
        "status":"REPRESENTATIVE_QA_PILOT_RESOURCE_ACCOUNTING","updated_at_utc":now(),
        "logical_tasks_authorized":1,"attempt_limit":MAX_ATTEMPTS,"concurrency":MAX_ACTIVE,
        "attempts_submitted":len(state.get("attempt_history",[])),"terminal_attempts":len(terminal),
        "current_status":state.get("status"),"cumulative_terminal_eecu_s":sum(values),
        "current_attempt_reported_eecu_s":current,"accounted_eecu_s":accounted,
        "remaining_eecu_s":TOTAL_EECU-accounted,"maximum_attempt_eecu_s":max(values+[current]) if values or current else 0.0,
        "missing_terminal_eecu_attempts":sum(x.get("batch_eecu_usage_seconds") is None for x in terminal),
        "total_authorized_eecu_s":TOTAL_EECU,"per_attempt_authorized_eecu_s":PER_ATTEMPT_EECU,
        "hard_runtime_cutoff_available":False,
        "resource_note":"Earth Engine reports batch EECU after/while running but does not expose an enforceable pre-completion EECU hard stop for this export.",
    }


def save_usage(state: dict) -> dict:
    state["updated_at_utc"]=now(); write_json(STATE,state)
    usage=usage_summary(state); write_json(USAGE,usage); return usage


def local_candidate_flags(row: dict) -> dict[str,bool]:
    """Pure-Python mirror used by independent tests and downloaded-row QC."""
    finite=lambda name: row.get(name) is not None and np.isfinite(float(row[name]))
    c0=(finite("QA_PIXEL") and int(row["QA_PIXEL"]) & 63 == 0 and finite("QA_RADSAT")
        and float(row["QA_RADSAT"])==0 and finite("ST_B10") and float(row["ST_B10"])>0
        and finite("ST_QA") and float(row["ST_QA"])*.01<=5)
    ranges={"ST_B10":(293,61440),"ST_QA":(0,32767),"ST_EMIS":(0,10000),"ST_EMSD":(0,10000),"ST_CDIST":(0,24000)}
    official=all(finite(k) and lo<=float(row[k])<=hi for k,(lo,hi) in ranges.items())
    c1=c0 and official
    c2=c1 and float(row["ST_QA"])>0
    c3=c1 and float(row["ST_EMIS"])>=8000 and float(row["ST_EMSD"])<=1000
    return {POLICIES[0]:c0,POLICIES[1]:c1,POLICIES[2]:c2,POLICIES[3]:c3,POLICIES[4]:c2 and c3}


def geometry_for(sample: dict) -> ee.Feature:
    row=clipped_grid([str(sample["cell_id"])]).to_crs(32648).iloc[0]
    actual=hashlib.sha256(row.geometry.wkb).hexdigest().upper()
    if actual!=sample["analysis_geometry_hash"] or not math.isclose(float(row.geometry.area),float(sample["analysis_geometry_area_m2"]),abs_tol=.05):
        raise RuntimeError(f"Geometry identity changed for {sample['cell_id']}")
    wgs=row.geometry
    feature=ee.Feature(ee.Geometry(wgs.__geo_interface__,proj="EPSG:32648",geodesic=False),{
        "cell_id":str(sample["cell_id"]),"analysis_geometry_hash":actual,
        "analysis_geometry_area_m2":float(row.geometry.area),
    })
    return feature


def candidate_masks(image: ee.Image) -> dict[str,ee.Image]:
    qa=image.select("QA_PIXEL"); qrad=image.select("QA_RADSAT"); b10=image.select("ST_B10"); stqa=image.select("ST_QA")
    c0=qa.bitwiseAnd(63).eq(0).And(qrad.eq(0)).And(b10.gt(0)).And(stqa.multiply(.01).lte(5)).unmask(0)
    official=ee.Image(1)
    ranges={"ST_B10":(293,61440),"ST_QA":(0,32767),"ST_EMIS":(0,10000),"ST_EMSD":(0,10000),"ST_CDIST":(0,24000)}
    for band,(lo,hi) in ranges.items():
        value=image.select(band)
        official=official.And(value.mask().gt(0)).And(value.gte(lo)).And(value.lte(hi))
    c1=c0.And(official).unmask(0)
    c2=c1.And(stqa.gt(0)).unmask(0)
    c3=c1.And(image.select("ST_EMIS").gte(8000)).And(image.select("ST_EMSD").lte(1000)).unmask(0)
    c4=c2.And(c3).unmask(0)
    return dict(zip(POLICIES,[c0,c1,c2,c3,c4]))


def source_rows(sample: dict, feature: ee.Feature) -> ee.FeatureCollection:
    region=feature.geometry().bounds(1).buffer(50)
    rows=ee.FeatureCollection([])
    for scene_id in sample["scene_ids"]:
        image=ee.Image(scene_id); projection=image.select("ST_B10").projection(); masks=candidate_masks(image)
        raw=image.select(BANDS).unmask(FILL,False)
        source_masks=image.select(BANDS).mask().unmask(0,False).rename([f"source_mask_{x}" for x in BANDS])
        candidates=ee.Image.cat([masks[p].rename(f"valid_{p}") for p in POLICIES])
        invalid_official=masks[POLICIES[0]].And(masks[POLICIES[1]].Not()).rename("c0_accepted_official_invalid")
        rejection=ee.Image.cat([
            masks[POLICIES[0]].Not().rename("reject_C0"),
            masks[POLICIES[1]].Not().rename("reject_C1"),
            masks[POLICIES[2]].Not().rename("reject_C2"),
            masks[POLICIES[3]].Not().rename("reject_C3"),
            masks[POLICIES[4]].Not().rename("reject_C4"),invalid_official,
        ])
        coords=ee.Image.pixelCoordinates(projection).rename(["pixel_x","pixel_y"])
        stack=ee.Image.cat([
            raw,source_masks,candidates,rejection,
            image.select("ST_B10").multiply(.00341802).add(149).subtract(273.15).unmask(FILL).rename("lst_c"),
            ee.Image.pixelArea().rename("pixel_area_m2"),coords,
        ])
        sampled=stack.sample(region=region,projection=projection,scale=30,geometries=True,tileScale=4)
        def tag(item,sid=scene_id,img=image,proj=projection):
            return ee.Feature(item).set({
                "row_kind":"SOURCE_PIXEL","cell_id":str(sample["cell_id"]),"year":int(sample["year"]),"month":int(sample["month"]),
                "group":sample["group"],"scene_id":sid,"product_id":img.get("LANDSAT_PRODUCT_ID"),
                "acquisition_time_ms":img.get("system:time_start"),"processing_level":img.get("PROCESSING_LEVEL"),
                "projection_crs":proj.crs(),"projection_transform":proj.transform(),
                "analysis_geometry_hash":sample["analysis_geometry_hash"],"fill_value":FILL,
            })
        rows=rows.merge(sampled.map(tag))
    return rows


def policy_image(image: ee.Image, policy: str) -> ee.Image:
    valid=candidate_masks(image)[policy]
    lst=image.select("ST_B10").multiply(.00341802).add(149).subtract(273.15)
    return lst.updateMask(valid).rename("lst_c").addBands(valid.rename("valid"))


def monthly_rows(sample: dict, feature: ee.Feature) -> ee.FeatureCollection:
    region=feature.geometry().bounds(1).buffer(50); projection=ee.Projection("EPSG:32648").atScale(30)
    rows=ee.FeatureCollection([])
    for policy in POLICIES:
        images=ee.ImageCollection.fromImages([policy_image(ee.Image(x),policy) for x in sample["scene_ids"]])
        median=images.select("lst_c").median(); count=images.select("lst_c").count().rename("valid_observation_count")
        coords=ee.Image.pixelCoordinates(projection).rename(["pixel_x","pixel_y"])
        stack=ee.Image.cat([
            median.unmask(FILL).rename("monthly_median_lst_c"),median.mask().unmask(0).rename("monthly_valid"),
            count.unmask(0),ee.Image.pixelArea().rename("pixel_area_m2"),coords,
        ])
        sampled=stack.sample(region=region,projection=projection,scale=30,geometries=True,tileScale=4)
        def tag(item,pid=policy):
            return ee.Feature(item).set({
                "row_kind":"POLICY_MONTHLY_PIXEL","policy_id":pid,"cell_id":str(sample["cell_id"]),
                "year":int(sample["year"]),"month":int(sample["month"]),"group":sample["group"],
                "scene_ids":"|".join(sample["scene_ids"]),"scene_count":len(sample["scene_ids"]),
                "projection_crs":"EPSG:32648","projection_transform":projection.transform(),
                "analysis_geometry_hash":sample["analysis_geometry_hash"],"fill_value":FILL,
            })
        rows=rows.merge(sampled.map(tag))
    return rows


def aggregate_rows(sample: dict, feature: ee.Feature) -> ee.FeatureCollection:
    outputs=[]; area=ee.Image.pixelArea(); analysis_area=ee.Number(feature.get("analysis_geometry_area_m2"))
    for policy in POLICIES:
        images=ee.ImageCollection.fromImages([policy_image(ee.Image(x),policy) for x in sample["scene_ids"]])
        median=images.select("lst_c").median(); valid=median.mask(); count=images.select("lst_c").count()
        sums=ee.Image.cat([
            median.multiply(area).rename("weighted_lst_area_c_m2"),area.updateMask(valid).rename("valid_area_m2"),
            count.multiply(area).rename("observation_area_count_m2"),
        ]).reduceRegion(reducer=ee.Reducer.sum(),geometry=feature.geometry(),crs="EPSG:32648",scale=30,
            maxPixels=1_000_000,bestEffort=False,tileScale=4)
        valid_area=ee.Number(ee.Algorithms.If(sums.get("valid_area_m2"),sums.get("valid_area_m2"),0))
        weighted=ee.Number(ee.Algorithms.If(sums.get("weighted_lst_area_c_m2"),sums.get("weighted_lst_area_c_m2"),0))
        outputs.append(ee.Feature(feature.geometry().centroid(1),{
            "row_kind":"POLICY_CELL_MONTH_AGGREGATE","policy_id":policy,"cell_id":str(sample["cell_id"]),
            "year":int(sample["year"]),"month":int(sample["month"]),"group":sample["group"],
            "remote_weighted_lst_c":ee.Algorithms.If(valid_area.gt(0),weighted.divide(valid_area),None),
            "remote_valid_area_m2":valid_area,"remote_valid_fraction_analysis_geometry":valid_area.divide(analysis_area),
            "remote_observation_area_count_m2":sums.get("observation_area_count_m2"),
            "analysis_geometry_hash":sample["analysis_geometry_hash"],"scene_count":len(sample["scene_ids"]),
        }))
    return ee.FeatureCollection(outputs)


def lineage_rows(sample: dict, feature: ee.Feature) -> ee.FeatureCollection:
    outputs=[]
    for scene_id in sample["scene_ids"]:
        image=ee.Image(scene_id)
        outputs.append(ee.Feature(feature.geometry().centroid(1),{
            "row_kind":"SCENE_LINEAGE","cell_id":str(sample["cell_id"]),"year":int(sample["year"]),"month":int(sample["month"]),
            "group":sample["group"],"scene_id":scene_id,"product_id":image.get("LANDSAT_PRODUCT_ID"),
            "acquisition_time_ms":image.get("system:time_start"),"processing_level":image.get("PROCESSING_LEVEL"),
            "spacecraft":image.get("SPACECRAFT_ID"),"source_intersects_cell":image.geometry().intersects(feature.geometry(),1),
            "analysis_geometry_hash":sample["analysis_geometry_hash"],
        }))
    return ee.FeatureCollection(outputs)


def collection_for_export() -> ee.FeatureCollection:
    manifest,_=frozen_inputs(); rows=ee.FeatureCollection([])
    for sample in manifest["task"]["samples"]:
        feature=geometry_for(sample)
        rows=rows.merge(source_rows(sample,feature)).merge(monthly_rows(sample,feature)).merge(aggregate_rows(sample,feature)).merge(lineage_rows(sample,feature))
    return rows


def remote_matches() -> list[dict]:
    return [x for x in ee.data.getTaskList() if str(x.get("description") or "")==DESCRIPTION]


def preflight() -> dict:
    manifest,_=frozen_inputs(); state=prepare_state(); initialize()
    task=manifest["task"]; samples=task["samples"]
    geometry_checks=[]
    for sample in samples:
        row=clipped_grid([str(sample["cell_id"])]).to_crs(32648).iloc[0]
        geometry_checks.append(hashlib.sha256(row.geometry.wkb).hexdigest().upper()==sample["analysis_geometry_hash"] and math.isclose(float(row.geometry.area),float(sample["analysis_geometry_area_m2"]),abs_tol=.05))
    unique_scenes=sorted({x for sample in samples for x in sample["scene_ids"]})
    scene_fc=ee.FeatureCollection([
        ee.Feature(None,{"scene_id":sid,"system_id":ee.Image(sid).get("system:id"),"product_id":ee.Image(sid).get("LANDSAT_PRODUCT_ID"),
            "processing_level":ee.Image(sid).get("PROCESSING_LEVEL"),"time":ee.Image(sid).get("system:time_start"),
            "required_band_count":ee.Image(sid).bandNames().filter(ee.Filter.inList("item",BANDS)).size()})
        for sid in unique_scenes
    ]).getInfo()["features"]
    scene_records=[x["properties"] for x in scene_fc]
    subset_checks=[]
    for sample in samples:
        feature=geometry_for(sample); start=ee.Date.fromYMD(int(sample["year"]),int(sample["month"]),1); end=start.advance(1,"month")
        complete=set(ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
            .filterDate(start,end).filterBounds(feature.geometry()).filter(ee.Filter.eq("PROCESSING_LEVEL","L2SP")).aggregate_array("system:id").getInfo())
        frozen=set(sample["scene_ids"])
        subset_checks.append({"cell_id":sample["cell_id"],"year":sample["year"],"month":sample["month"],"complete_intersecting_scene_count":len(complete),
            "frozen_scene_count":len(frozen),"missing_from_frozen":sorted(complete-frozen),"frozen_contains_complete_intersecting_set":complete.issubset(frozen),
            "comparability":"FULL_MONTH" if complete.issubset(frozen) else "SCENE_SUBSET_DIAGNOSTIC_ONLY"})
    all_remote_tasks=ee.data.getTaskList()
    remotes=[x for x in all_remote_tasks if str(x.get("description") or "")==DESCRIPTION]
    active_remote=[x for x in all_remote_tasks if x.get("state") in {"READY","RUNNING"}]
    recorded_ids={x.get("task_id") for x in state.get("attempt_history",[])}
    hidden=[x for x in remotes if x.get("id") not in recorded_ids]
    project_config=ee.data.getProjectConfig()
    checks={
        "project":PROJECT=="urbancool-ai-huit-2026","master_sha":sha256(MASTER)==EXPECTED_MASTER,
        "manifest_hash":sha256(MANIFEST)==EXPECTED_MANIFEST,"contracts_hash":sha256(CONTRACTS)==EXPECTED_CONTRACTS,
        "exact_scope":len(samples)==30 and len(POLICIES)==5,"geometry_identity":all(geometry_checks),
        "scene_lineage":len(scene_records)==len(unique_scenes) and all(x.get("system_id") and x.get("processing_level")=="L2SP" and int(x.get("required_band_count") or 0)==len(BANDS) for x in scene_records),
        "no_asset_collision":not asset_exists(ASSET_ID) or state.get("remote_state")=="COMPLETED",
        "no_hidden_duplicate_task":not hidden,"no_blind_2026":all(int(x["year"])<2026 for x in samples),
        "attempt_available":int(state["attempts"])<MAX_ATTEMPTS or state.get("task_id") is not None,
        "noncommercial_registration":project_config.get("registrationState")=="REGISTERED_NOT_COMMERCIALLY",
        "single_task_concurrency_available":len(active_remote)==0,
    }
    result={"status":"PASS" if all(checks.values()) else "FAIL","checked_at_utc":now(),"checks":checks,
        "project_config":project_config,"noncommercial_registration":project_config.get("registrationState"),
        "quota_status":{"numeric_eecu_quota_not_exposed_by_api":True,"active_ready_or_running_tasks":len(active_remote),
            "single_authorized_export_slot_available":len(active_remote)==0},
        "unique_scene_count":len(unique_scenes),"scene_records":scene_records,"monthly_scene_completeness":subset_checks,
        "incomplete_frozen_scene_samples":[x for x in subset_checks if x["missing_from_frozen"]],
        "matching_remote_tasks":remotes,"hidden_remote_tasks":hidden,"asset_exists":asset_exists(ASSET_ID),
        "manifest_sha256":EXPECTED_MANIFEST,"contracts_sha256":EXPECTED_CONTRACTS}
    write_json(PREFLIGHT,result)
    if result["status"]!="PASS": raise RuntimeError(f"Representative pilot preflight failed: {result}")
    return result


def reconcile(state: dict) -> dict:
    initialize(); matches=remote_matches()
    if not state.get("task_id") and matches:
        if len(matches)>1: raise RuntimeError("Duplicate remote task descriptions detected")
        state["task_id"]=matches[0].get("id")
    if state.get("task_id"):
        status=ee.data.getTaskStatus(state["task_id"])[0]; remote=status.get("state")
        state.update(remote_state=remote,batch_eecu_usage_seconds=status.get("batch_eecu_usage_seconds"),error=status.get("error_message"))
        if state.get("attempt_history"):
            state["attempt_history"][-1].update(task_id=state["task_id"],remote_state=remote,batch_eecu_usage_seconds=status.get("batch_eecu_usage_seconds"),
                error=status.get("error_message"),reconciled_at_utc=now())
        if remote in {"READY","RUNNING"} and status.get("batch_eecu_usage_seconds") is not None and float(status["batch_eecu_usage_seconds"])>TOTAL_EECU:
            ee.data.cancelTask(state["task_id"])
            state.update(status="FAILED_BLOCKED",error="Reported running EECU exceeded the authorized 25 EECU-s ceiling; cancellation requested")
            save_usage(state)
            return state
        if remote in {"READY","RUNNING"}: state["status"]=remote
        elif remote=="COMPLETED": state["status"]="REMOTE_COMPLETED"
        elif remote in {"FAILED","CANCELLED"}: state["status"]="FAILED_BLOCKED"
    save_usage(state); return state


def submit() -> dict:
    preflight(); state=prepare_state(); initialize(); reconcile(state)
    if state.get("task_id") or state["attempts"]>=MAX_ATTEMPTS: raise RuntimeError("Authorized attempt is already consumed or reconciled")
    if remote_matches(): raise RuntimeError("Existing matching remote task blocks duplicate submission")
    if asset_exists(ASSET_ID): raise RuntimeError("Destination asset collision")
    if not asset_exists(ASSET_FOLDER): ee.data.createAsset({"type":"FOLDER"},ASSET_FOLDER)
    export=ee.batch.Export.table.toAsset(collection=collection_for_export(),description=DESCRIPTION,assetId=ASSET_ID)
    state["attempts"]=1; state["task_id"]=export.id; state["status"]="SUBMISSION_INTENT"
    state["attempt_history"].append({"attempt_number":1,"task_id":export.id,"description":DESCRIPTION,"asset_id":ASSET_ID,
        "intent_at_utc":now(),"remote_state":"INTENT_NOT_YET_STARTED","batch_eecu_usage_seconds":None})
    save_usage(state)
    export.start()
    state["status"]="SUBMITTED"; state["remote_state"]="READY"; state["attempt_history"][-1].update(remote_state="SUBMITTED",started_at_utc=now())
    save_usage(state); return state


def download_and_qc(state: dict) -> dict:
    if state.get("remote_state")!="COMPLETED": raise RuntimeError("Remote task is not completed")
    eecu=state.get("batch_eecu_usage_seconds")
    if eecu is None: raise RuntimeError("Terminal EECU accounting unavailable")
    RAW_DIR.mkdir(parents=True,exist_ok=True)
    if not RAW_CSV.exists():
        url=ee.FeatureCollection(ASSET_ID).getDownloadURL(filetype="CSV")
        part=RAW_CSV.with_suffix(".csv.part")
        with urlopen(url,timeout=900) as response,part.open("wb") as stream: shutil.copyfileobj(response,stream)
        os.replace(part,RAW_CSV)
    frame=pd.read_csv(RAW_CSV,low_memory=False)
    required={"row_kind","cell_id","year","month","analysis_geometry_hash"}
    counts=frame.row_kind.value_counts().to_dict(); failures=[]
    if not required.issubset(frame): failures.append(f"missing columns {sorted(required-set(frame.columns))}")
    if set(counts)!={"SOURCE_PIXEL","POLICY_MONTHLY_PIXEL","POLICY_CELL_MONTH_AGGREGATE","SCENE_LINEAGE"}: failures.append(f"row kinds {counts}")
    manifest,_=frozen_inputs(); keys={(str(x["cell_id"]),int(x["year"]),int(x["month"])) for x in manifest["task"]["samples"]}
    actual=set(zip(frame.cell_id.astype(str),frame.year.astype(int),frame.month.astype(int)))
    if actual!=keys: failures.append("cell-month identity mismatch")
    aggregates=frame[frame.row_kind.eq("POLICY_CELL_MONTH_AGGREGATE")]
    if len(aggregates)!=150 or aggregates.groupby(["cell_id","year","month","policy_id"]).size().max()!=1: failures.append("aggregate identity mismatch")
    lineage=frame[frame.row_kind.eq("SCENE_LINEAGE")]
    if lineage.duplicated(["cell_id","year","month","scene_id"]).any(): failures.append("duplicate lineage identity")
    if failures:
        state.update(status="FAILED_BLOCKED",error="; ".join(failures)); save_usage(state); return state
    with RAW_CSV.open("rb") as source,gzip.open(RAW_GZ,"wb",compresslevel=9) as target: shutil.copyfileobj(source,target)
    state.update(status="QC_COMPLETED",download_path=str(RAW_GZ.relative_to(ROOT)),download_sha256=sha256(RAW_GZ),
        row_count=len(frame),row_kind_counts={str(k):int(v) for k,v in counts.items()},error=None)
    save_usage(state); return state


def watch(timeout_minutes: int=180,poll_seconds: int=20) -> dict:
    state=prepare_state(); initialize(); deadline=time.time()+timeout_minutes*60
    while time.time()<deadline:
        reconcile(state)
        if state["status"]=="REMOTE_COMPLETED": return download_and_qc(state)
        if state["status"]=="FAILED_BLOCKED": return state
        time.sleep(poll_seconds)
    raise TimeoutError("Representative pilot watch timeout; no retry was attempted")


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("command",choices=["prepare","preflight","submit","reconcile","watch"])
    parser.add_argument("--timeout-minutes",type=int,default=180); parser.add_argument("--poll-seconds",type=int,default=20)
    args=parser.parse_args()
    if args.command=="prepare": result=prepare_state()
    elif args.command=="preflight": result=preflight()
    elif args.command=="submit": result=submit()
    elif args.command=="reconcile": result=reconcile(prepare_state())
    else: result=watch(args.timeout_minutes,args.poll_seconds)
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str))


if __name__=="__main__":
    main()
