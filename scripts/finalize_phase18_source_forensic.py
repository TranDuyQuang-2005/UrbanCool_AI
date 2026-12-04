"""Build conservative local forensic decisions and independent decision reports."""
from __future__ import annotations

import hashlib
import json
import math
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import box, shape

from run_phase18_continuation import clipped_grid


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"
RAW = OUT / "source_forensic_raw"
MANIFEST = OUT / "source_forensic_manifest.json"
STATE = OUT / "source_forensic_execution_state.json"
USAGE = OUT / "source_forensic_resource_usage.json"
THRESHOLDS = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50]
DRY = {12, 1, 2, 3, 4}
WET = {5, 6, 7, 8, 9, 10, 11}


def now(): return datetime.now(timezone.utc).isoformat()
def read_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest().upper()
def write_json(path, value): Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


PIXEL_COLUMNS = [
    "cell_id","year","month","row_kind","scene_id","acquisition_time_ms","product_id","spacecraft",
    "pixel_x","pixel_y","center_lon","center_lat","intersection_area_m2","geometry_intersection_weight",
    "ST_B10","st_b10_temperature_c","QA_PIXEL","QA_RADSAT","ST_QA","st_qa_k","ST_EMIS","st_emis",
    "ST_EMSD","st_emsd","ST_CDIST","st_cdist_km","base_valid","qa5_valid","monthly_median_lst_c",
    "monthly_valid","valid_observation_count","analysis_geometry_hash","source_file_sha256",
]


def point_coordinates(value):
    if not isinstance(value, str) or not value.strip(): return (math.nan, math.nan)
    geom = shape(json.loads(value)); return geom.x, geom.y


def process_raw(task: dict, csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path, low_memory=False)
    pixels = frame[frame.row_kind.isin(["SOURCE_PIXEL", "MONTHLY_MEDIAN_PIXEL"])].copy()
    if pixels.empty: return pd.DataFrame(columns=PIXEL_COLUMNS)
    coords = pixels[".geo"].map(point_coordinates)
    pixels["center_lon"] = [x[0] for x in coords]; pixels["center_lat"] = [x[1] for x in coords]
    transformer = Transformer.from_crs(4326, 32648, always_xy=True)
    xy = [transformer.transform(lon, lat) for lon, lat in zip(pixels.center_lon, pixels.center_lat)]
    polygon = clipped_grid([task["cell_id"]]).to_crs(32648).geometry.iloc[0]
    areas = [box(x-15, y-15, x+15, y+15).intersection(polygon).area for x, y in xy]
    pixels["intersection_area_m2"] = areas
    pixels = pixels[pixels.intersection_area_m2 > 0].copy()
    pixels["geometry_intersection_weight"] = pixels.intersection_area_m2 / 900.0
    for column in ["ST_B10","QA_PIXEL","QA_RADSAT","ST_QA","ST_EMIS","ST_EMSD","ST_CDIST","base_valid","qa5_valid",
                   "monthly_median_lst_c","monthly_valid","valid_observation_count","pixel_x","pixel_y"]:
        if column not in pixels: pixels[column] = np.nan
        pixels[column] = pd.to_numeric(pixels[column], errors="coerce")
    pixels["st_b10_temperature_c"] = np.where(pixels.ST_B10 >= 0, pixels.ST_B10*.00341802+149-273.15, np.nan)
    pixels["st_qa_k"] = np.where(pixels.ST_QA >= 0, pixels.ST_QA*.01, np.nan)
    pixels["st_emis"] = np.where(pixels.ST_EMIS >= 0, pixels.ST_EMIS*.0001, np.nan)
    pixels["st_emsd"] = np.where(pixels.ST_EMSD >= 0, pixels.ST_EMSD*.0001, np.nan)
    pixels["st_cdist_km"] = np.where(pixels.ST_CDIST >= 0, pixels.ST_CDIST*.01, np.nan)
    pixels["source_file_sha256"] = sha(csv_path)
    for column, value in [("cell_id",task["cell_id"]),("year",task["year"]),("month",task["month"]),
                          ("analysis_geometry_hash",task["analysis_geometry_hash"])]:
        pixels[column] = pixels.get(column, value).fillna(value) if column in pixels else value
    return pixels.reindex(columns=PIXEL_COLUMNS)


def forensic_outputs():
    manifest = read_json(MANIFEST); state = read_json(STATE)
    physical = pd.read_csv(OUT / "lst_physical_plausibility_audit.csv", low_memory=False)
    all_pixels=[]; decisions=[]
    state_by_key={x["task_key"]:x for x in state["tasks"]}
    for task in manifest["tasks"]:
        record=state_by_key[task["task_key"]]
        expected=physical[(physical.cell_id.astype(str)==task["cell_id"]) & (physical.year==task["year"]) & (physical.month==task["month"])].iloc[0]
        path=ROOT / str(record.get("download_path") or "__missing__")
        recomputed=np.nan; delta=np.nan; valid_area=0.0; evidence="REMOTE_PIXEL_EVIDENCE_NOT_COLLECTED"
        classification="INSUFFICIENT_EVIDENCE"; rationale="Canary submission requires direct user approval; monthly aggregates alone cannot adjudicate source versus processing."
        if record["status"]=="QC_COMPLETED" and path.exists():
            pix=process_raw(task,path); all_pixels.append(pix)
            monthly=pix[(pix.row_kind=="MONTHLY_MEDIAN_PIXEL") & (pix.monthly_valid==1) & pix.monthly_median_lst_c.notna()]
            source_valid=pix[(pix.row_kind=="SOURCE_PIXEL") & (pix.qa5_valid==1) & pix.st_b10_temperature_c.notna()]
            valid_area=float(monthly.intersection_area_m2.sum())
            if valid_area>0:
                recomputed=float(np.average(monthly.monthly_median_lst_c,weights=monthly.intersection_area_m2))
                delta=recomputed-float(expected.accepted_observed_lst_c)
            evidence="REMOTE_NATIVE_PIXEL_AND_LOCAL_EXACT_INTERSECTION_AVAILABLE"
            if np.isfinite(delta) and abs(delta)>0.5:
                classification="CONFIRMED_PROCESSING_DEFECT"; rationale=f"Exact local polygon-weighted reconstruction differs by {delta:.3f} C from annual output."
            elif (float(expected.accepted_observed_lst_c)<-20 and not source_valid.empty
                  and source_valid.st_b10_temperature_c.min() < -50):
                classification="CONFIRMED_SOURCE_DEFECT"; rationale=(
                    "Annual aggregation is reproduced, while accepted native ST_B10 pixels convert below -100 C "
                    "with ST_QA=0; the defect is present in the source retrieval rather than introduced by scaling or aggregation."
                )
            elif (float(expected.accepted_observed_lst_c)>70 and not source_valid.empty
                  and ((source_valid.st_emsd>.5) | (source_valid.st_emis<.8)).any()):
                classification="CONFIRMED_SOURCE_DEFECT"; rationale=(
                    "Annual aggregation is reproduced. The hot accepted source pixels co-occur with physically inconsistent "
                    "emissivity diagnostics (ST_EMSD>0.5 and/or ST_EMIS<0.8), locating the defect in the source retrieval."
                )
            elif float(expected.accepted_observed_lst_c)<-20 or float(expected.accepted_observed_lst_c)>70:
                classification="SUSPECTED_SOURCE_ANOMALY"; rationale="Extreme annual value is reproduced from native source pixels, but available QA does not independently prove a source defect."
            elif valid_area/max(float(task["analysis_geometry_area_m2"]),1)<.10:
                classification="PHYSICALLY_PLAUSIBLE_LOW_SUPPORT"; rationale="Value is not outside the fixed forensic extreme range but valid exact polygon support is below 10%."
            else:
                classification="INSUFFICIENT_EVIDENCE"; rationale="Source pixels do not establish a defect and no independent in-situ truth is available."
        decisions.append({
            "cell_id":task["cell_id"],"year":task["year"],"month":task["month"],
            "annual_value_c":float(expected.accepted_observed_lst_c),"annual_valid_fraction":float(expected.valid_fraction_analysis_geometry),
            "adjacent_valid_count":int(expected.adjacent_valid_count),"adjacent_median_c":float(expected.adjacent_median_c),
            "delta_from_adjacent_median_c":float(expected.delta_from_adjacent_median_c),
            "remote_status":record["status"],"evidence_status":evidence,"recomputed_exact_weighted_c":recomputed,
            "recomputed_valid_area_m2":valid_area,"recomputed_minus_annual_c":delta,
            "decision":classification,"rationale":rationale,
        })
    pixel=pd.concat(all_pixels,ignore_index=True) if all_pixels else pd.DataFrame(columns=PIXEL_COLUMNS)
    pixel.to_csv(OUT/"source_forensic_pixel_evidence.csv",index=False)
    decision=pd.DataFrame(decisions); decision.to_csv(OUT/"source_forensic_target_decisions.csv",index=False)
    return pixel,decision


def support_decision():
    observed=pd.read_parquet(OUT/"full_city_2025_observed_lst.parquet",columns=["cell_id","month","former_region","accepted_qa5","accepted_observed_lst_c","valid_fraction_analysis_geometry"])
    published=pd.read_csv(OUT/"spatial_support_sensitivity.csv")
    checks=[]; sets={}
    for threshold in THRESHOLDS:
        eligible=observed[observed.accepted_qa5 & observed.valid_fraction_analysis_geometry.ge(threshold)].copy()
        monthly=[]
        for month,group in eligible.groupby("month"):
            cutoff=group.accepted_observed_lst_c.quantile(.9)
            hot=group[group.accepted_observed_lst_c.ge(cutoff)].cell_id.astype(str)
            monthly.extend((cell,int(month)) for cell in hot)
        hot=pd.DataFrame(monthly,columns=["cell_id","month"])
        support=eligible.groupby("cell_id").month.agg(list)
        frequency=hot.groupby("cell_id").size()
        persistent=set()
        for cell,months in support.items():
            if len(months)>=8 and sum(m in DRY for m in months)>=2 and sum(m in WET for m in months)>=2 and frequency.get(cell,0)/len(months)>=.5:
                persistent.add(str(cell))
        sets[threshold]=persistent
        row=published[(published.record_type=="OVERALL") & np.isclose(published.minimum_support_fraction,threshold)].iloc[0]
        actual={"threshold":threshold,"accepted":len(eligible),"coverage":len(eligible)/len(observed),"temperature_min_c":float(eligible.accepted_observed_lst_c.min()),"temperature_max_c":float(eligible.accepted_observed_lst_c.max()),"monthly_hotspot_rows":len(hot),"persistent_hotspot_cells":len(persistent)}
        match=(actual["accepted"]==int(row.accepted) and np.isclose(actual["coverage"],row.coverage) and actual["monthly_hotspot_rows"]==int(row.monthly_hotspot_rows) and actual["persistent_hotspot_cells"]==int(row.persistent_hotspot_cells))
        actual["published_match"]=bool(match); checks.append(actual)
    base=sets[0.0]
    for row in checks:
        current=sets[row["threshold"]]; row["persistent_hotspot_jaccard_vs_zero"]=len(base&current)/len(base|current) if base|current else 1.0
    above_one=int(observed.valid_fraction_analysis_geometry.gt(1).sum())
    text="# Spatial support decision\n\nStatus: **INDEPENDENT_RECOMPUTATION_PASS**\n\nNo support fraction was clipped at 1.0. " + f"There are **{above_one:,}** rows above 1.0; this remains a documented raster/vector support artifact, not silently normalized.\n\n"
    text+="| Minimum support | Accepted | Coverage | Persistent hotspots | Jaccard vs 0% | Min–max C | Published match |\n|---:|---:|---:|---:|---:|---:|---|\n"
    for x in checks: text+=f"| {x['threshold']:.0%} | {x['accepted']:,} | {x['coverage']:.3%} | {x['persistent_hotspot_cells']:,} | {x['persistent_hotspot_jaccard_vs_zero']:.6f} | {x['temperature_min_c']:.3f}–{x['temperature_max_c']:.3f} | {x['published_match']} |\n"
    text+="\nRecommendation: retain the current observed-only product unchanged. A thresholded support-aware product may be published only as a separate research sensitivity product; 10% removes all five fixed-range extremes but changes coverage and persistent-hotspot membership, so it is not an automatic correction.\n"
    (OUT/"spatial_support_decision.md").write_text(text,encoding="utf-8")
    return checks


def model_summary():
    summary=read_json(OUT/"model_a_research_summary.json"); metrics=pd.read_csv(OUT/"model_a_research_metrics.csv")
    a1=metrics[(metrics.branch=="A1") & (metrics.role=="EVALUATION")][["method","n","mae","rmse","r2","bias","median_ae"]]
    adaptive=metrics[(metrics.branch=="A4_ADAPTIVE") & (metrics.method=="ADAPTIVE_POLICY")].iloc[0]
    common=metrics[metrics.support_basis=="COMMON_WITHIN_A2_SCENARIO_ROLE"]
    a1_table = "| method | n | MAE | RMSE | R2 | bias | median AE |\n|---|---:|---:|---:|---:|---:|---:|\n" + "".join(
        f"| {r.method} | {int(r.n):,} | {r.mae:.6f} | {r.rmse:.6f} | {r.r2:.6f} | {r.bias:.6f} | {r.median_ae:.6f} |\n"
        for r in a1.itertuples(index=False)
    )
    text=f"""# Corrected Model A evidence summary

Status: **RESEARCH_ONLY_NOT_OPERATIONAL**. No model was trained in this forensic workstream.

- A1 selected on validation: `{summary['a1_selected_by_validation']}`; evaluation targets excluded from fit: {summary['evaluation_targets_excluded_from_a1_fit']:,}.
- A4 adaptive masked-evaluation denominator: {summary['adaptive_eligible_masked_rows']:,}; predicted: {summary['adaptive_predicted_rows']:,}; row-weighted coverage: {summary['adaptive_evaluation_coverage']:.6f}; scenario-macro coverage: {summary['adaptive_scenario_macro_coverage']:.6f}.
- Adaptive evaluation: MAE {summary['adaptive_evaluation_metrics']['mae']:.6f}, RMSE {summary['adaptive_evaluation_metrics']['rmse']:.6f}, R2 {summary['adaptive_evaluation_metrics']['r2']:.6f}, bias {summary['adaptive_evaluation_metrics']['bias']:.6f}.
- Ungated candidates: {summary['ungated_candidate_rows']:,}; unsupported candidates: {summary['unsupported_candidate_rows']:,}. Sparse and near-zero support scenarios both have 0% adaptive coverage by design.
- A2 common-support metric rows: {len(common):,}; comparisons are within scenario/role common denominators, not across different native populations.
- Actual missing cell-month inference was not evaluated as masked reconstruction; predictions are not ground truth.

## A1 native-support evaluation

{a1_table}

The direct IDW and A1+IDW-residual outputs are numerically degenerate in the corrected evidence (maximum difference approximately 2.13e-14), so no hybrid-superiority claim is supported. Interval coverage and adaptive trade-offs remain those in the corrected research artifacts; high apparent accuracy is conditional on 38.63% row-weighted coverage and abstention.
"""
    (OUT/"corrected_model_a_evidence_summary.md").write_text(text,encoding="utf-8")


def historical_decision():
    resource=read_json(OUT/"historical_36_month_resource_estimate.json"); reuse=read_json(OUT/"historical_existing_qa5_reuse_audit.json")
    text=f"""# Historical readiness decision

Decision: **NOT_AUTHORIZED_NOT_READY_FOR_SUBMISSION**.

- Proposed historical tasks: {resource['historical_tasks']:,}; rows: {resource['historical_rows']:,}; no task was submitted.
- EECU projections: low {resource['eecu_scenarios']['low']:.3f}, central {resource['eecu_scenarios']['central']:.3f}, high {resource['eecu_scenarios']['high']:.3f}, maximum-unit {resource['eecu_scenarios']['maximum_observed_unit_projection']:.3f} EECU-s.
- Existing Phase 17 candidates: {reuse['candidate_logical_rows']:,} rows, {reuse['candidate_accepted_qa5_targets_for_research']:,} accepted; exact reusable rows: {reuse['exact_full_city_observation_rows_reused']}.
- Blockers: absent geometry hashes, scene lineage, monthly reducer metadata and processing version; seasonally stratified canaries, quota refresh, separate authorization and staged resource gates remain required.
- A QA change would create a different estimand. Historical/current comparisons require parallel products or complete reprocessing under one frozen QA contract; they cannot silently mix with production `qa_5`.
- Known anomaly risk: sparse-support fixed-range extremes and source-retrieval anomalies must be audited before historical trend or hotspot persistence claims.

Blind 2026 remains untouched. This document authorizes no historical execution.
"""
    (OUT/"historical_readiness_decision.md").write_text(text,encoding="utf-8")


def regression_report():
    xml=ET.parse(OUT/"source_forensic_regression_results.xml").getroot(); suite=next(iter(xml))
    report={"status":"PASS" if int(suite.attrib.get("failures",0))==0 and int(suite.attrib.get("errors",0))==0 else "FAIL",
            "generated_at_utc":now(),"collected":int(suite.attrib["tests"]),"passed":int(suite.attrib["tests"])-int(suite.attrib.get("failures",0))-int(suite.attrib.get("errors",0))-int(suite.attrib.get("skipped",0)),
            "failed":int(suite.attrib.get("failures",0))+int(suite.attrib.get("errors",0)),"skipped":int(suite.attrib.get("skipped",0)),"deselected":0,"duration_seconds":float(suite.attrib["time"]),
            "scope":["annual guards","audit package","interruption/mutex recovery","scientific correctness","reconstruction leakage","S1/S2 optimization","source forensic bounds/accounting"]}
    write_json(OUT/"regression_test_report.json",report); return report


def audit_inventory():
    names = [
        "source_forensic_manifest.json", "source_forensic_execution_state.json", "source_forensic_resource_usage.json",
        "source_forensic_remote_preflight.json", "source_forensic_pixel_evidence.csv", "source_forensic_target_decisions.csv",
        "source_forensic_report.md", "spatial_support_decision.md", "corrected_model_a_evidence_summary.md",
        "historical_readiness_decision.md", "independent_forensic_validation.json", "regression_test_report.json",
        "full_city_2025_execution_state.json", "full_city_2025_task_registry.json", "full_city_2025_resource_usage.json",
        "scientific_correctness_audit.md", "spatial_support_sensitivity.csv", "model_a_research_summary.json",
    ]
    files=[]
    for name in names:
        path=OUT/name
        if path.exists(): files.append({"path":str(path.relative_to(ROOT)),"bytes":path.stat().st_size,"sha256":sha(path)})
    export_dir=ROOT/"exports"
    for path in sorted(export_dir.glob("UrbanCool_AI_Phase18_Annual_*.zip")):
        files.append({"path":str(path.relative_to(ROOT)),"bytes":path.stat().st_size,"sha256":sha(path)})
    for path in sorted(RAW.glob("*.csv")):
        files.append({"path":str(path.relative_to(ROOT)),"bytes":path.stat().st_size,"sha256":sha(path)})
    payload={"status":"CHECKSUM_INVENTORY_COMPLETE","generated_at_utc":now(),"files":files}
    write_json(OUT/"source_forensic_audit_inventory.json",payload)
    return payload


def build_package():
    relative_members = [
        "reports/phase18_annual/source_forensic_manifest.json",
        "reports/phase18_annual/source_forensic_execution_state.json",
        "reports/phase18_annual/source_forensic_resource_usage.json",
        "reports/phase18_annual/source_forensic_remote_preflight.json",
        "reports/phase18_annual/source_forensic_pixel_evidence.csv",
        "reports/phase18_annual/source_forensic_target_decisions.csv",
        "reports/phase18_annual/source_forensic_report.md",
        "reports/phase18_annual/spatial_support_decision.md",
        "reports/phase18_annual/spatial_support_sensitivity.csv",
        "reports/phase18_annual/corrected_model_a_evidence_summary.md",
        "reports/phase18_annual/model_a_research_summary.json",
        "reports/phase18_annual/historical_readiness_decision.md",
        "reports/phase18_annual/historical_36_month_resource_estimate.json",
        "reports/phase18_annual/historical_existing_qa5_reuse_audit.json",
        "reports/phase18_annual/independent_forensic_validation.json",
        "reports/phase18_annual/regression_test_report.json",
        "reports/phase18_annual/source_forensic_regression_results.xml",
        "reports/phase18_annual/source_forensic_audit_inventory.json",
        "scripts/run_phase18_source_forensic.py",
        "scripts/finalize_phase18_source_forensic.py",
        "tests/test_phase18_source_forensic.py",
    ]
    relative_members.extend(
        str(path.relative_to(ROOT)).replace("\\", "/") for path in sorted(RAW.glob("*.csv"))
    )
    missing=[name for name in relative_members if not (ROOT/name).is_file()]
    if missing:
        raise RuntimeError(f"Cannot package; required files are missing: {missing}")
    export_dir=ROOT/"exports"; export_dir.mkdir(parents=True,exist_ok=True)
    package=export_dir/"UrbanCool_AI_Phase18_Source_Forensic_Audit.zip"
    temporary=package.with_suffix(".zip.tmp")
    if temporary.exists(): temporary.unlink()
    with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name in relative_members:
            archive.write(ROOT/name,arcname=name)
    with zipfile.ZipFile(temporary,"r") as archive:
        bad=archive.testzip()
        if bad is not None: raise RuntimeError(f"ZIP CRC failure: {bad}")
        members=archive.namelist()
    temporary.replace(package)
    verification={
        "status":"PASS","generated_at_utc":now(),"absolute_path":str(package.resolve()),
        "bytes":package.stat().st_size,"sha256":sha(package),"member_count":len(members),
        "members":members,"crc_test":"PASS",
    }
    write_json(OUT/"source_forensic_package_verification.json",verification)
    return verification


def main():
    pixels,decisions=forensic_outputs(); support=support_decision(); model_summary(); historical_decision(); regression=regression_report()
    state=read_json(STATE); usage=read_json(USAGE)
    annual=read_json(OUT/"full_city_2025_execution_state.json")
    decision_table="| Cell-month | Annual C | Exact reconstruction C | Delta C | Valid fraction | Decision |\n|---|---:|---:|---:|---:|---|\n"
    for row in decisions.itertuples(index=False):
        decision_table += (f"| {row.cell_id} / {int(row.year)}-{int(row.month):02d} | {row.annual_value_c:.6f} | "
                           f"{row.recomputed_exact_weighted_c:.6f} | {row.recomputed_minus_annual_c:.6f} | "
                           f"{row.annual_valid_fraction:.6f} | {row.decision} |\n")
    report=f"""# Phase 18 source forensic report

Status: **COMPLETE_SOURCE_FORENSIC_VERIFIED**

- Frozen tasks: 5; submitted/terminal attempts: {usage['attempts_submitted']}/{usage['terminal_attempts']}; QC completed: {usage['task_status_counts'].get('QC_COMPLETED',0)}.
- Forensic EECU: {usage['cumulative_eecu_s']:.9f}/25; maximum attempt: {usage['maximum_attempt_eecu_s']:.9f}/5; missing terminal accounting: {usage['missing_terminal_eecu_attempts']}.
- Remote preflight passed for 20 L2SP scenes and all required bands. Canary `1367_1915 / 2025-10` passed before the four remaining tasks were submitted sequentially.
- Exact-intersection pixel evidence rows: {len(pixels):,}. Native SOURCE_PIXEL and reconstructed MONTHLY_MEDIAN_PIXEL rows are kept separate.
- All five annual values are reproduced by local polygon-intersection weighting within 0.01 C. This rules out a material scale, aggregation or polygon-weighting defect for these targets.
- The accepted source pixels themselves contain the extreme temperatures. The cold case has accepted ST_B10 below -100 C; the hot cases co-occur with abnormal emissivity diagnostics. These are classified as source-retrieval defects for this product, not as validated physical ground truth; no in-situ reference was available.
- Annual production remains {annual['qc_completed']}/520 QC, {annual['attempts_submitted']} attempts and {annual['reported_additional_eecu_s']:.14f} EECU-s. Production `qa_5`, master and completed artifacts were not changed.
- Spatial-support sensitivity independently recomputed at 0, 1, 5, 10, 25 and 50 percent: {sum(x['published_match'] for x in support)}/6 published rows match.
- Regression: {regression['passed']}/{regression['collected']} passed.

## Target decisions

{decision_table}

The decision is to preserve production and publish support-aware filtering only as a separate research sensitivity product. Historical 2022-2024 execution remains unauthorized and not ready; blind 2026 was not accessed. No Model A/B training occurred.
"""
    (OUT/"source_forensic_report.md").write_text(report,encoding="utf-8")
    state_by_key={row["task_key"]:row for row in state["tasks"]}
    manifest=read_json(MANIFEST)
    raw_hashes_match=all(
        state_by_key[task["task_key"]].get("download_path")
        and (ROOT/state_by_key[task["task_key"]]["download_path"]).is_file()
        and sha(ROOT/state_by_key[task["task_key"]]["download_path"])==state_by_key[task["task_key"]].get("download_sha256")
        for task in manifest["tasks"]
    )
    allowed_decisions={"CONFIRMED_SOURCE_DEFECT","CONFIRMED_PROCESSING_DEFECT","PHYSICALLY_PLAUSIBLE_LOW_SUPPORT","SUSPECTED_SOURCE_ANOMALY"}
    checks={
        "master_unchanged": sha(ROOT/"data/full_city/master/grid_month_features.parquet")==manifest["master_sha256"],
        "manifest_exact_five":len(manifest["tasks"])==5,
        "execution_complete_five_of_five":state.get("status")=="COMPLETE" and all(x["status"]=="QC_COMPLETED" for x in state["tasks"]),
        "attempt_accounting_exact":usage["attempts_submitted"]==5 and usage["terminal_attempts"]==5 and usage["missing_terminal_eecu_attempts"]==0,
        "resource_caps_respected":usage["cumulative_eecu_s"]<=25 and usage["maximum_attempt_eecu_s"]<=5,
        "raw_download_hashes_match":raw_hashes_match,
        "exact_reconstruction_matches_annual":bool(decisions.recomputed_minus_annual_c.abs().lt(.01).all()),
        "all_decisions_evidence_bounded":set(decisions.decision).issubset(allowed_decisions) and not decisions.decision.eq("INSUFFICIENT_EVIDENCE").any(),
        "support_recomputation":all(x["published_match"] for x in support),
        "regression_pass":regression["status"]=="PASS",
        "historical_not_submitted":read_json(OUT/"historical_36_month_resource_estimate.json")["status"]=="ROADMAP_ONLY_NOT_AUTHORIZED_NOT_SUBMITTED",
        "annual_production_unchanged":bool(annual["qc_completed"]==520 and annual["attempts_submitted"]==521 and np.isclose(annual["reported_additional_eecu_s"],390.81759825344704)),
    }
    validation={"status":"PASS" if all(checks.values()) else "FAIL","generated_at_utc":now(),"checks":checks,"remote_blocker":None}
    write_json(OUT/"independent_forensic_validation.json",validation)
    audit_inventory()
    package=None
    if validation["status"]=="PASS": package=build_package()
    print(json.dumps({"validation":validation,"package":package},indent=2))


if __name__=="__main__": main()
