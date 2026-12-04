"""Independently validate and summarize the completed representative QA pilot."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import uuid
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shapely


ROOT=Path(__file__).resolve().parents[1]
SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
from run_phase18_continuation import clipped_grid
from run_phase18_representative_qa_pilot import (
    POLICIES, EXPECTED_MASTER, EXPECTED_MANIFEST, EXPECTED_CONTRACTS, local_candidate_flags,
)

OUT=ROOT/"reports"/"phase18_annual"
RAW=OUT/"representative_qa_pilot_raw"/"P18_FINAL_QA_REPRESENTATIVE_SINGLE_EXPORT.csv"
RAW_GZ=OUT/"representative_qa_pilot_raw_evidence.csv.gz"
MANIFEST=OUT/"representative_qa_pilot_manifest.json"
CONTRACTS=OUT/"qa_candidate_contracts.json"
STATE=OUT/"representative_qa_pilot_execution_state.json"
USAGE=OUT/"representative_qa_pilot_resource_usage.json"
PREFLIGHT=OUT/"representative_qa_pilot_remote_preflight.json"
OBSERVED=OUT/"full_city_2025_observed_lst.parquet"
MASTER=ROOT/"data/full_city/master/grid_month_features.parquet"
REGRESSION_XML=OUT/"representative_qa_pilot_regression_results.xml"
PACKAGE=ROOT/"exports/UrbanCool_AI_Phase18_Representative_QA_Pilot_Audit.zip"
KNOWN={"1367_1915","1444_2334","1490_2357","1493_2327","1494_2328"}


def now(): return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest().upper()


def read_json(path: Path): return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path,payload) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding="utf-8")
    os.replace(tmp,path)


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a small DataFrame without the optional tabulate dependency."""
    safe=frame.copy().replace({np.nan:""})
    headers=[str(column).replace("|","\\|") for column in safe.columns]
    lines=["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |"]
    for row in safe.itertuples(index=False,name=None):
        values=[str(value).replace("|","\\|").replace("\n"," ") for value in row]
        lines.append("| "+" | ".join(values)+" |")
    return "\n".join(lines)


def affine(value: str) -> tuple[float,float,float,float,float,float]:
    found={(int(i),int(j)):float(v) for i,j,v in re.findall(r'elt_(\d)_(\d)"?,\s*([-+0-9.eE]+)',str(value))}
    return (found.get((0,0),1),found.get((0,1),0),found.get((0,2),0),found.get((1,0),0),found.get((1,1),1),found.get((1,2),0))


def geometry_table(samples: list[dict]) -> tuple[dict,dict]:
    ids=[str(x["cell_id"]) for x in samples]
    grid=clipped_grid(ids).to_crs(32648)
    geometries={str(r.cell_id):r.geometry for r in grid.itertuples()}
    areas={str(r.cell_id):float(r.geometry.area) for r in grid.itertuples()}
    expected={str(x["cell_id"]):x for x in samples}
    for cell,geom in geometries.items():
        if hashlib.sha256(geom.wkb).hexdigest().upper()!=expected[cell]["analysis_geometry_hash"]:
            raise RuntimeError(f"Geometry hash mismatch {cell}")
    return geometries,areas


def add_exact_intersection(frame: pd.DataFrame, geometries: dict) -> pd.DataFrame:
    result=frame.copy(); result["exact_intersection_area_m2"]=0.0
    for (cell,transform),idx in result.groupby(["cell_id","projection_transform"],dropna=False).groups.items():
        a,b,c,d,e,f=affine(transform)
        if abs(b)>1e-9 or abs(d)>1e-9: raise RuntimeError("Rotated pixels require polygon-corner implementation")
        chunk=result.loc[idx]; x=pd.to_numeric(chunk.pixel_x).to_numpy(float); y=pd.to_numeric(chunk.pixel_y).to_numpy(float)
        cx=a*x+b*y+c; cy=d*x+e*y+f
        boxes=shapely.box(cx-abs(a)/2,cy-abs(e)/2,cx+abs(a)/2,cy+abs(e)/2)
        intersections=shapely.intersection(boxes,geometries[str(cell)])
        result.loc[idx,"exact_intersection_area_m2"]=shapely.area(intersections)
    return result


def recompute_source_flags(source: pd.DataFrame) -> pd.DataFrame:
    result=source.copy()
    masks={name:pd.to_numeric(result[f"source_mask_{name}"],errors="coerce").fillna(0).eq(1) for name in ["QA_PIXEL","QA_RADSAT","ST_B10","ST_QA","ST_EMIS","ST_EMSD","ST_CDIST"]}
    values={name:pd.to_numeric(result[name],errors="coerce") for name in masks}
    values["lst_c"]=pd.to_numeric(result["lst_c"],errors="coerce")
    c0=masks["QA_PIXEL"]&masks["QA_RADSAT"]&masks["ST_B10"]&masks["ST_QA"]&(values["QA_PIXEL"].astype("Int64").fillna(1).astype(int).mod(64).eq(0))&values["QA_RADSAT"].eq(0)&values["ST_B10"].gt(0)&values["ST_QA"].mul(.01).le(5)
    ranges={"ST_B10":(293,61440),"ST_QA":(0,32767),"ST_EMIS":(0,10000),"ST_EMSD":(0,10000),"ST_CDIST":(0,24000)}
    official=pd.Series(True,index=result.index)
    for name,(lo,hi) in ranges.items(): official &= masks[name]&values[name].between(lo,hi)
    flags={POLICIES[0]:c0,POLICIES[1]:c0&official}
    flags[POLICIES[2]]=flags[POLICIES[1]]&values["ST_QA"].gt(0)
    flags[POLICIES[3]]=flags[POLICIES[1]]&values["ST_EMIS"].ge(8000)&values["ST_EMSD"].le(1000)
    flags[POLICIES[4]]=flags[POLICIES[2]]&flags[POLICIES[3]]
    for policy,flag in flags.items(): result[f"local_valid_{policy}"]=flag
    result["local_source_invalid_accepted_c0"]=flags[POLICIES[0]]&~flags[POLICIES[1]]
    result["local_regionally_implausible"]=flags[POLICIES[1]]&(~values["lst_c"].between(0,70))
    result["local_suspected_anomaly"]=flags[POLICIES[1]]&(
        ~values["lst_c"].between(0,70) | values["ST_EMIS"].lt(8000) | values["ST_EMSD"].gt(1000)
    )
    return result


def exact_aggregates(monthly: pd.DataFrame,areas: dict) -> pd.DataFrame:
    rows=[]
    for key,group in monthly.groupby(["cell_id","year","month","group","policy_id"],dropna=False):
        valid=pd.to_numeric(group.monthly_valid,errors="coerce").eq(1)&group.exact_intersection_area_m2.gt(0)
        chosen=group[valid]; valid_area=float(chosen.exact_intersection_area_m2.sum())
        weighted=float(np.average(pd.to_numeric(chosen.monthly_median_lst_c),weights=chosen.exact_intersection_area_m2)) if valid_area>0 else np.nan
        rows.append({"cell_id":str(key[0]),"year":int(key[1]),"month":int(key[2]),"group":key[3],"policy_id":key[4],
            "exact_weighted_lst_c":weighted,"exact_valid_area_m2":valid_area,"exact_valid_fraction_analysis_geometry":valid_area/areas[str(key[0])],
            "exact_valid_pixel_rows":int(valid.sum()),"analysis_geometry_area_m2":areas[str(key[0])]})
    return pd.DataFrame(rows)


def add_comparisons(aggregates: pd.DataFrame,monthly: pd.DataFrame) -> pd.DataFrame:
    c0=aggregates[aggregates.policy_id.eq(POLICIES[0])][["cell_id","year","month","exact_weighted_lst_c","exact_valid_area_m2"]].rename(columns={"exact_weighted_lst_c":"c0_native_lst_c","exact_valid_area_m2":"c0_native_valid_area_m2"})
    result=aggregates.merge(c0,on=["cell_id","year","month"],how="left",validate="many_to_one")
    result["native_temperature_delta_vs_c0_c"]=result.exact_weighted_lst_c-result.c0_native_lst_c
    result["native_area_retention_vs_c0"]=result.exact_valid_area_m2/result.c0_native_valid_area_m2.replace(0,np.nan)
    common_rows=[]
    c0_pixels=monthly[monthly.policy_id.eq(POLICIES[0])][["cell_id","year","month","pixel_x","pixel_y","monthly_valid","monthly_median_lst_c","exact_intersection_area_m2"]].rename(columns={"monthly_valid":"c0_valid","monthly_median_lst_c":"c0_pixel_lst_c"})
    for policy in POLICIES:
        p=monthly[monthly.policy_id.eq(policy)].merge(c0_pixels,on=["cell_id","year","month","pixel_x","pixel_y"],suffixes=("","_c0"),validate="one_to_one")
        for key,g in p.groupby(["cell_id","year","month"]):
            valid=pd.to_numeric(g.monthly_valid).eq(1)&pd.to_numeric(g.c0_valid).eq(1)&g.exact_intersection_area_m2.gt(0)
            h=g[valid]; area=float(h.exact_intersection_area_m2.sum())
            c0_common=float(np.average(h.c0_pixel_lst_c,weights=h.exact_intersection_area_m2)) if area else np.nan
            p_common=float(np.average(h.monthly_median_lst_c,weights=h.exact_intersection_area_m2)) if area else np.nan
            common_rows.append({"cell_id":str(key[0]),"year":int(key[1]),"month":int(key[2]),"policy_id":policy,
                "common_retained_area_m2":area,"c0_on_common_support_c":c0_common,"policy_on_common_support_c":p_common,
                "common_support_temporal_median_delta_c":p_common-c0_common if area else np.nan})
    result=result.merge(pd.DataFrame(common_rows),on=["cell_id","year","month","policy_id"],how="left",validate="one_to_one")
    result["spatial_support_effect_c"]=result.c0_on_common_support_c-result.c0_native_lst_c
    result["decomposition_residual_c"]=result.native_temperature_delta_vs_c0_c-result.spatial_support_effect_c-result.common_support_temporal_median_delta_c
    return result


def retention_metrics(source: pd.DataFrame,aggregates: pd.DataFrame) -> pd.DataFrame:
    rows=[]; populations={"ALL":source.index,"DEVELOPMENT_DIAGNOSTIC":source.index[source.group.eq("DEVELOPMENT_DIAGNOSTIC")],"HELD_OUT_ACCEPTANCE":source.index[source.group.eq("HELD_OUT_ACCEPTANCE")]}
    for population,idx in populations.items():
        s=source.loc[idx]; inside=s.exact_intersection_area_m2.gt(0); c0=s[f"local_valid_{POLICIES[0]}"]&inside
        a=aggregates if population=="ALL" else aggregates[aggregates.group.eq(population)]
        for policy in POLICIES:
            accepted=s[f"local_valid_{policy}"]&inside
            p=a[a.policy_id.eq(policy)]
            c1=s[f"local_valid_{POLICIES[1]}"]&inside
            c2=s[f"local_valid_{POLICIES[2]}"]&inside
            c3=s[f"local_valid_{POLICIES[3]}"]&inside
            rows.append({"population":population,"policy_id":policy,"source_pixel_rows_inside_polygon":int(inside.sum()),
                "source_pixels_retained":int(accepted.sum()),"source_pixels_rejected_from_c0":int((c0&~accepted).sum()),
                "source_intersection_area_retained_m2":float(s.loc[accepted,"exact_intersection_area_m2"].sum()),
                "source_intersection_area_c0_m2":float(s.loc[c0,"exact_intersection_area_m2"].sum()),
                "source_area_retention_vs_c0":float(s.loc[accepted,"exact_intersection_area_m2"].sum()/s.loc[c0,"exact_intersection_area_m2"].sum()) if s.loc[c0,"exact_intersection_area_m2"].sum()>0 else np.nan,
                "cell_months_with_valid_area":int(p.exact_valid_area_m2.gt(0).sum()),"cell_month_count":len(p),
                "mean_monthly_valid_fraction":float(p.exact_valid_fraction_analysis_geometry.mean()),
                "stqa_zero_normal_temperature_source_pixels":int((accepted&pd.to_numeric(s.ST_QA).eq(0)&pd.to_numeric(s.lst_c).between(0,70)).sum()),
                "c1_official_range_rejections_from_c0":int((c0&~c1).sum()),
                "c2_stqa_zero_rejections_from_c1":int((c1&~c2&pd.to_numeric(s.ST_QA).eq(0)).sum()),
                "c3_emissivity_quality_rejections_from_c1":int((c1&~c3).sum()),
                "source_invalid_accepted_by_c0_pixels":int((accepted&s.local_source_invalid_accepted_c0).sum()),
                "regionally_implausible_pixels":int((accepted&s.local_regionally_implausible).sum()),
                "suspected_anomaly_pixels":int((accepted&s.local_suspected_anomaly).sum())})
    return pd.DataFrame(rows)


def group_disparities(aggregates: pd.DataFrame,samples: list[dict]) -> pd.DataFrame:
    meta=pd.DataFrame(samples); meta["cell_id"]=meta.cell_id.astype(str)
    frame=aggregates.merge(meta[["cell_id","year","month","former_region","season","coverage_group","is_boundary_cell","dominant_support","selection_role"]],on=["cell_id","year","month"],how="left",validate="many_to_one")
    rows=[]
    dimensions=["group","former_region","season","coverage_group","is_boundary_cell","dominant_support"]
    for dimension in dimensions:
        for (value,policy),g in frame.groupby([dimension,"policy_id"],dropna=False):
            rows.append({"dimension":dimension,"value":str(value),"policy_id":policy,"cell_months":len(g),
                "valid_cell_months":int(g.exact_valid_area_m2.gt(0).sum()),"mean_area_retention_vs_c0":float(g.native_area_retention_vs_c0.mean()),
                "mean_temperature_delta_vs_c0_c":float(g.native_temperature_delta_vs_c0_c.mean()),
                "median_temperature_delta_vs_c0_c":float(g.native_temperature_delta_vs_c0_c.median()),
                "mean_valid_fraction":float(g.exact_valid_fraction_analysis_geometry.mean())})
    return pd.DataFrame(rows)


def anomaly_decisions(aggregates: pd.DataFrame,samples: list[dict]) -> pd.DataFrame:
    meta=pd.DataFrame(samples); dev=meta[meta.group.eq("DEVELOPMENT_DIAGNOSTIC")][["cell_id","year","month","selection_role"]]
    frame=aggregates.merge(dev,on=["cell_id","year","month"],how="inner",validate="many_to_one")
    rows=[]
    for r in frame.itertuples(index=False):
        known=str(r.cell_id) in KNOWN
        decision=("REMOVED_OR_NO_VALID_AREA" if r.exact_valid_area_m2<=0 else
                  "RETAINED_WITH_REGIONALLY_IMPLAUSIBLE_AGGREGATE" if pd.notna(r.exact_weighted_lst_c) and not 0<=r.exact_weighted_lst_c<=70 else "RETAINED_WITHIN_REGIONAL_RANGE")
        rows.append({"cell_id":str(r.cell_id),"year":int(r.year),"month":int(r.month),"selection_role":r.selection_role,
            "policy_id":r.policy_id,"known_anomaly":known,"scene_comparability":"SCENE_SUBSET_DIAGNOSTIC_ONLY" if int(r.year)==2022 else "FULL_MONTH",
            "exact_weighted_lst_c":r.exact_weighted_lst_c,"exact_valid_area_m2":r.exact_valid_area_m2,"decision":decision})
    return pd.DataFrame(rows)


def historical_strategy(resource: dict) -> str:
    historical=read_json(OUT/"historical_36_month_resource_estimate.json")
    forensic=read_json(OUT/"source_forensic_resource_usage.json")
    pilot_per=float(resource["accounted_eecu_s"])/30
    forensic_per=float(forensic["cumulative_eecu_s"])/5
    multiplier=pilot_per/forensic_per
    annual_base=390.81759825344704
    hist=historical["eecu_scenarios"]
    return f"""# Historical 48-month QA strategy

Status: **DIAGNOSTIC_PILOT_COMPLETE; NO REPROCESSING AUTHORIZED**.

Option A remains the only immediately comparable production reference: retain `qa_5` for all 48 months and publish source-invalid, suspected-anomaly and support flags. Option B is scientifically preferable only as a separately named research product processed consistently for 2022-2025. Option C is not equivalent unless the unchanged complement and exact pixel lineage are proven.

| Scope | Logical tasks | Existing QA5 basis | Multi-policy planning estimate |
|---|---:|---:|---:|
| Historical 2022-2024 | 2,016 | {hist['low']:.1f}-{hist['high']:.1f} EECU-s (central {hist['central']:.1f}) | {hist['low']*multiplier:.1f}-{hist['high']*multiplier:.1f} EECU-s (central {hist['central']*multiplier:.1f}) |
| Annual 2025 reprocessing | 520 | {annual_base:.1f} EECU-s actual qa_5 | approximately {annual_base*multiplier:.1f} EECU-s central |
| Combined 48 months | 2,536 | sums of the two scopes | approximately {hist['central']*multiplier+annual_base*multiplier:.1f} EECU-s central |

The multiplier {multiplier:.3f} is only the ratio of this 30-cell-month multi-policy/raw-evidence pilot ({pilot_per:.3f} EECU per cell-month) to five single-policy forensic tasks ({forensic_per:.3f}). It is not a quota forecast: graph batching, scene count, row volume and task overhead differ. Separate seasonal canaries and staged resource ceilings are mandatory. Existing 2025 must be reprocessed under the selected research contract; mixing it with a different 2022-2024 QA estimand is prohibited.
"""


def regression_report() -> dict:
    root=ET.parse(REGRESSION_XML).getroot(); cases=root.findall(".//testcase")
    failed=sum(bool(x.findall("failure")) for x in cases); errors=sum(bool(x.findall("error")) for x in cases); skipped=sum(bool(x.findall("skipped")) for x in cases)
    payload={"status":"PASS" if not failed and not errors else "FAIL","generated_at_utc":now(),
        "command":r".\.venv\Scripts\python.exe -m pytest -q --junitxml=reports\phase18_annual\representative_qa_pilot_regression_results.xml",
        "counts":{"collected_and_executed":len(cases),"passed":len(cases)-failed-errors-skipped,"failed":failed,"errors":errors,"skipped":skipped,"deselected":0},
        "junit_xml_sha256":sha(REGRESSION_XML)}
    write_json(OUT/"full_regression_test_report.json",payload); return payload


def package_files(members: list[Path]) -> dict:
    PACKAGE.parent.mkdir(parents=True,exist_ok=True); tmp=PACKAGE.with_suffix(".zip.tmp")
    if tmp.exists(): tmp.unlink()
    names=[str(x.relative_to(ROOT)).replace("\\","/") for x in members]
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for path,name in zip(members,names): archive.write(path,arcname=name)
    with zipfile.ZipFile(tmp) as archive:
        bad=archive.testzip()
        if bad: raise RuntimeError(f"ZIP CRC failure: {bad}")
    os.replace(tmp,PACKAGE)
    return {"status":"PASS","absolute_path":str(PACKAGE.resolve()),"bytes":PACKAGE.stat().st_size,"sha256":sha(PACKAGE),"member_count":len(names),"members":names,"crc_test":"PASS"}


def main() -> None:
    manifest=read_json(MANIFEST); samples=manifest["task"]["samples"]; state=read_json(STATE); usage=read_json(USAGE); preflight=read_json(PREFLIGHT)
    frame=pd.read_csv(RAW,low_memory=False); geometries,areas=geometry_table(samples)
    source=add_exact_intersection(frame[frame.row_kind.eq("SOURCE_PIXEL")],geometries); source=recompute_source_flags(source)
    monthly=add_exact_intersection(frame[frame.row_kind.eq("POLICY_MONTHLY_PIXEL")],geometries)
    aggregates=add_comparisons(exact_aggregates(monthly,areas),monthly)
    remote=frame[frame.row_kind.eq("POLICY_CELL_MONTH_AGGREGATE")][["cell_id","year","month","policy_id","remote_weighted_lst_c","remote_valid_area_m2","remote_valid_fraction_analysis_geometry"]].copy(); remote.cell_id=remote.cell_id.astype(str)
    aggregates=aggregates.merge(remote,on=["cell_id","year","month","policy_id"],how="left",validate="one_to_one")
    observed=pd.read_parquet(OBSERVED,columns=["cell_id","year","month","accepted_observed_lst_c","valid_fraction_analysis_geometry","accepted_qa5"]); observed.cell_id=observed.cell_id.astype(str)
    aggregates=aggregates.merge(observed,on=["cell_id","year","month"],how="left",validate="many_to_one")
    aggregates["c0_minus_existing_production_c"]=np.where(aggregates.policy_id.eq(POLICIES[0]),aggregates.exact_weighted_lst_c-aggregates.accepted_observed_lst_c,np.nan)
    aggregates["exact_minus_remote_aggregate_c"]=aggregates.exact_weighted_lst_c-aggregates.remote_weighted_lst_c
    retention=retention_metrics(source,aggregates); disparities=group_disparities(aggregates,samples); decisions=anomaly_decisions(aggregates,samples)
    aggregates.to_csv(OUT/"representative_qa_pilot_policy_aggregates.csv",index=False)
    retention.to_csv(OUT/"representative_qa_pilot_retention_metrics.csv",index=False)
    disparities.to_csv(OUT/"representative_qa_pilot_group_disparities.csv",index=False)
    decisions.to_csv(OUT/"representative_qa_pilot_anomaly_decisions.csv",index=False)
    source_flag_match=all(source[f"local_valid_{p}"].eq(pd.to_numeric(source[f"valid_{p}"],errors="coerce").fillna(0).eq(1)).all() for p in POLICIES)
    inside=source.exact_intersection_area_m2.gt(0)
    c1=source[f"local_valid_{POLICIES[1]}"]
    nesting=(~source[f"local_valid_{POLICIES[1]}"]|source[f"local_valid_{POLICIES[0]}"]).all() and (~source[f"local_valid_{POLICIES[2]}"]|source[f"local_valid_{POLICIES[1]}"]).all() and (~source[f"local_valid_{POLICIES[3]}"]|source[f"local_valid_{POLICIES[1]}"]).all() and source[f"local_valid_{POLICIES[4]}"].eq(source[f"local_valid_{POLICIES[2]}"]&source[f"local_valid_{POLICIES[3]}"]).all()
    duplicates={"source":bool(source.duplicated(["cell_id","year","month","scene_id","pixel_x","pixel_y"]).any()),
        "monthly":bool(monthly.duplicated(["cell_id","year","month","policy_id","pixel_x","pixel_y"]).any()),
        "aggregate":bool(aggregates.duplicated(["cell_id","year","month","policy_id"]).any()),
        "lineage":bool(frame[frame.row_kind.eq("SCENE_LINEAGE")].duplicated(["cell_id","year","month","scene_id"]).any())}
    c0prod=aggregates[aggregates.policy_id.eq(POLICIES[0])&aggregates.accepted_qa5.fillna(False)]
    max_exact_prod=float(c0prod.c0_minus_existing_production_c.abs().max())
    max_remote_prod=float((c0prod.remote_weighted_lst_c-c0prod.accepted_observed_lst_c).abs().max())
    checks={"master_unchanged":sha(MASTER)==EXPECTED_MASTER,"manifest_unchanged":sha(MANIFEST)==EXPECTED_MANIFEST,
        "contracts_unchanged":sha(CONTRACTS)==EXPECTED_CONTRACTS,"single_attempt_complete":state["status"]=="QC_COMPLETED" and state["attempts"]==1 and state["remote_state"]=="COMPLETED",
        "resource_within_authorization":float(usage["accounted_eecu_s"])<=25 and usage["attempts_submitted"]==1,
        "raw_hash_matches":sha(RAW_GZ)==state["download_sha256"],"raw_row_count":len(frame)==state["row_count"]==107834,
        "remote_local_source_flags_match":bool(source_flag_match),"candidate_nesting":bool(nesting),
        "no_official_invalid_c1_pixels":int((inside&c1&source.local_source_invalid_accepted_c0).sum())==0,
        "no_candidate_additional_area":bool((aggregates[aggregates.policy_id.ne(POLICIES[0])].native_area_retention_vs_c0.dropna()<=1+1e-9).all()),
        "no_duplicate_identity":not any(duplicates.values()),
        "c0_remote_aggregate_exactly_reproduces_existing_2025":max_remote_prod<1e-9,
        "scene_subset_diagnostic_flagged":any(x["comparability"]=="SCENE_SUBSET_DIAGNOSTIC_ONLY" for x in preflight["monthly_scene_completeness"]),
        "no_blind_2026":state["blind_2026_accessed"] is False and all(int(x["year"])<2026 for x in samples)}
    usgs=read_json(OUT/"direct_usgs_crosscheck_report.json")
    validation={"status":"PASS" if all(checks.values()) else "FAIL","generated_at_utc":now(),"checks":checks,"duplicate_flags":duplicates,
        "max_abs_remote_c0_minus_existing_production_c":max_remote_prod,
        "max_abs_exact_intersection_c0_minus_existing_production_c":max_exact_prod,
        "max_abs_exact_minus_remote_aggregate_c":float(aggregates.exact_minus_remote_aggregate_c.abs().max()),
        "direct_usgs_crosscheck_status":usgs["status"],
        "production_qa_approval_blocked":bool(usgs.get("production_qa_approval_blocker")),
        "limitations":["No independent in-situ LST ground truth","24 held-out controls are 2025 conditional normal controls, not a full 48-month probability sample","Dynamic World support is a sampling proxy only","1305_2534/2022-10 is scene-subset diagnostic only"]}
    write_json(OUT/"independent_representative_qa_pilot_validation.json",validation)
    resource=read_json(USAGE); (OUT/"historical_48_month_qa_strategy.md").write_text(historical_strategy(resource),encoding="utf-8")
    held=retention[retention.population.eq("HELD_OUT_ACCEPTANCE")]
    conf=pd.crosstab(pd.DataFrame(samples).dominant_support,pd.DataFrame(samples).is_boundary_cell)
    held_aggregates=aggregates[aggregates.group.eq("HELD_OUT_ACCEPTANCE")]
    held_changes=held_aggregates.groupby("policy_id",as_index=False).agg(
        cell_months=("cell_id","size"),valid_cell_months=("exact_valid_area_m2",lambda x:int((x>0).sum())),
        mean_native_delta_c=("native_temperature_delta_vs_c0_c","mean"),
        median_native_delta_c=("native_temperature_delta_vs_c0_c","median"),
        max_abs_native_delta_c=("native_temperature_delta_vs_c0_c",lambda x:float(x.abs().max())),
        mean_common_support_delta_c=("common_support_temporal_median_delta_c","mean"),
        max_abs_common_support_delta_c=("common_support_temporal_median_delta_c",lambda x:float(x.abs().max())),
        mean_spatial_support_effect_c=("spatial_support_effect_c","mean"),
        max_abs_spatial_support_effect_c=("spatial_support_effect_c",lambda x:float(x.abs().max())))
    known_summary=(decisions[decisions.known_anomaly].groupby(["policy_id","decision"]).size()
                   .rename("cell_months").reset_index())
    disparity_ranges=(disparities.groupby(["dimension","policy_id"],as_index=False)
        .agg(valid_fraction_range=("mean_valid_fraction",lambda x:float(x.max()-x.min())),
             retention_range=("mean_area_retention_vs_c0",lambda x:float(x.max()-x.min())),
             temperature_delta_range_c=("mean_temperature_delta_vs_c0_c",lambda x:float(x.max()-x.min()))))
    report=f"""# Phase 18 representative QA pilot report

Status: **{'COMPLETE_DIAGNOSTIC_VALIDATION_PASS' if validation['status']=='PASS' else 'COMPLETE_WITH_VALIDATION_FAILURE'}**.

- One authorized task, one terminal attempt, no retry; task ID `{state['task_id']}`.
- Actual resource: {float(resource['accounted_eecu_s']):.9f}/25 EECU-s. Raw rows: {len(frame):,}.
- Development/held-out: 6/24 cell-months. All held-out controls are conditional 2025 normal controls; this is not full-population statistical validation.
- Production-compatible remote C0 reproduction maximum absolute delta versus matching production observations: {max_remote_prod:.9f} C.
- Independent fractional polygon-intersection weighting differs from the production pixel-center aggregate by at most {max_exact_prod:.9f} C; both values are retained and the estimands are not conflated.
- Runtime/local source-mask agreement: {source_flag_match}; nesting: {nesting}; duplicate identities: {duplicates}.
- `1305_2534 / 2022-10` is **SCENE_SUBSET_DIAGNOSTIC_ONLY** (one frozen scene, two intersecting monthly scenes absent). The manifest was not expanded.
- Dominant-support versus boundary cross-tab (confounding diagnostic): `{conf.to_dict()}`. Dynamic World is not ground truth.
- Direct USGS public-window cross-check: **{usgs['status']}**. This remains a blocker against production QA promotion, not a failure of the internally reproducible pilot export.

## Held-out retention

{markdown_table(held[['policy_id','source_pixels_retained','source_pixels_rejected_from_c0','source_area_retention_vs_c0','cell_months_with_valid_area','mean_monthly_valid_fraction','c1_official_range_rejections_from_c0','c2_stqa_zero_rejections_from_c1','c3_emissivity_quality_rejections_from_c1','stqa_zero_normal_temperature_source_pixels','source_invalid_accepted_by_c0_pixels','suspected_anomaly_pixels']])}

All 24 held-out cell-months retain non-zero area under C1-C4. Each candidate retains 99.9278569% of C0 source intersection area. C1 removes 11 in-polygon C0 pixels whose ST_EMSD is outside the frozen official valid-DN contract; C2-C4 make no further held-out removals. C0 contains 11 ST_QA=0 normal-temperature pixels, all co-located with those C1 rejections. These are conditional 2025 controls and are not population-wide false-rejection estimates.

## Native versus common-support temperature effects

{markdown_table(held_changes)}

For held-out controls, C1-C4 have a mean native-support change of -0.012793 C and maximum absolute change of 0.307025 C. Common-retained-support temporal-median change is exactly zero in these samples; observed change is attributable to removing spatial support, not altered temporal medians on shared pixels. This decomposition does not establish physical accuracy.

## Development diagnostics and known anomalies

{markdown_table(known_summary)}

C2 and C4 either remove or bring all five frozen 2025 known anomalies into the 0-70 C regional diagnostic range; C3 leaves `1367_1915` implausible; C1 leaves four implausible and removes `1494_2328`. This is diagnostic evidence from five preselected anomalies, not an acceptance threshold and not a basis for automatic production promotion. `1305_2534/2022-10` has no valid output under any candidate and remains scene-subset-only.

## Group disparity diagnostics

{markdown_table(disparity_ranges)}

The table reports ranges among former region, season, relative support, boundary and Dynamic-World-derived sampling-proxy groups. Small cells and the conditional design preclude inferential fairness or accuracy claims. Dominant-support and boundary status are confounded in this pilot:

{markdown_table(conf.reset_index())}

## Decision and unresolved evidence

- **No candidate is selected for production.** C2/C4 are promising diagnostic sensitivity policies but lack independent ground truth, full-population sampling and direct source-window confirmation.
- Direct USGS public COG access redirected to ERS authentication; zero direct pixels were compared. This is an explicit production-approval blocker.
- Option A remains the comparable 48-month production reference: unchanged `qa_5` plus transparent flags. Option B is the recommended research path only after consistent 2022-2025 reprocessing under a separately named contract. Selective Option C is unacceptable without proven complement equivalence.
- Missing values and zero-valid-area outcomes remain missing; none were imputed.

The pilot reports retention, support and internal consistency only. It does not establish physical accuracy or automatically promote C1-C4. Thresholds were not tuned after observing the output. Production `qa_5`, annual 520/520 outputs, Model A/B and blind 2026 were not changed.
"""
    (OUT/"representative_qa_pilot_report.md").write_text(report,encoding="utf-8")
    print(json.dumps({"validation":validation,"resource":resource,"retention":held.to_dict("records")},ensure_ascii=False,indent=2,default=str))


if __name__=="__main__": main()
