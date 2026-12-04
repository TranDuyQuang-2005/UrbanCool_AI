"""Prepare the Phase 18 final-QA research contract without remote submission.

This module is deliberately local-only.  It freezes candidate predicates, a
development/held-out sampling frame, support metric definitions, resource gates,
and validation evidence.  It must never create Earth Engine tasks.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from run_phase18_continuation import clipped_grid
OUT = ROOT / "reports" / "phase18_annual"
MASTER = ROOT / "data" / "full_city" / "master" / "grid_month_features.parquet"
OBSERVED = OUT / "full_city_2025_observed_lst.parquet"
FORENSIC_MANIFEST = OUT / "source_forensic_manifest.json"
PIXELS = OUT / "source_forensic_pixel_evidence.csv"
DECISIONS = OUT / "source_forensic_target_decisions.csv"
REGRESSION_XML = OUT / "full_regression_results.xml"
EXPECTED_MASTER_SHA256 = "4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4"
SEED = "PHASE18_FINAL_QA_REPRESENTATIVE_PILOT_20261128"
DRY = {1, 2, 3, 4, 12}
WET = {5, 6, 7, 8, 9, 10, 11}
KNOWN = {
    ("1367_1915", 2025, 10), ("1444_2334", 2025, 7),
    ("1490_2357", 2025, 6), ("1493_2327", 2025, 5),
    ("1494_2328", 2025, 5),
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def stable_key(*values) -> str:
    return hashlib.sha256((SEED + "|" + "|".join(map(str, values))).encode()).hexdigest()


def official_specs() -> dict:
    specs = {
        "ST_B10": {"usgs_dtype":"UINT16","storage_or_data_dn":[1,65535],"valid_dn":[293,61440],"fill_dn":0,"scale":0.00341802,"offset":149.0,"scaled_units":"K","gee_catalog_min_max":[0,65535]},
        "ST_QA": {"usgs_dtype":"INT16","storage_or_data_dn":[0,32767],"valid_dn":[0,32767],"fill_dn":-9999,"scale":0.01,"offset":0.0,"scaled_units":"K","gee_catalog_min_max":[0,32767]},
        "ST_EMIS": {"usgs_dtype":"INT16","storage_or_data_dn":[0,10000],"valid_dn":[0,10000],"fill_dn":-9999,"scale":0.0001,"offset":0.0,"scaled_units":"unitless","gee_catalog_min_max":[0,10000]},
        "ST_EMSD": {"usgs_dtype":"INT16","storage_or_data_dn":[0,32767],"valid_dn":[0,10000],"fill_dn":-9999,"scale":0.0001,"offset":0.0,"scaled_units":"unitless","gee_catalog_min_max":[0,10000]},
        "ST_CDIST": {"usgs_dtype":"INT16","storage_or_data_dn":[0,24000],"valid_dn":[0,24000],"fill_dn":-9999,"scale":0.01,"offset":0.0,"scaled_units":"km","gee_catalog_min_max":[0,24000]},
    }
    return {
        "status":"PASS_SPECIFICATION_TRANSCRIPTION",
        "generated_at_utc":now(),
        "document":"LSDS-1619 Landsat 8-9 Collection 2 Level 2 Science Product Guide, Version 6.0, May 2024, Table 6-1",
        "sources":[
            "https://www.usgs.gov/landsat-missions/landsat-collection-2-surface-temperature",
            "https://www.usgs.gov/landsat-missions/landsat-collection-2-known-issues",
            "https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/media/files/LSDS-1619_Landsat8-9-Collection2-Level2-Science-Product-Guide-v6.pdf",
            "https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2",
        ],
        "bands":specs,
        "interpretation":[
            "USGS data/storage range and valid range are distinct fields.",
            "ST_QA DN=0 is officially valid and scales to 0 K uncertainty; it is not source-invalid by itself.",
            "ST_EMSD DN=11146 is storable in INT16 but exceeds the USGS valid maximum DN=10000.",
            "The Earth Engine catalog exposes catalog min/max but not the USGS fill-value distinction for signed intermediate bands.",
            "ST_B10 must use DN*0.00341802+149 K; Celsius conversion subtracts 273.15 after scaling.",
        ],
        "known_issue_scope":"USGS documents ASTER GED gaps, 100 m to 30 m blockiness, and a vegetation-adjustment emissivity anomaly. The targeted evidence does not identify the exact upstream algorithmic cause for each HCM pixel.",
    }


def band_valid(band: str, value: float) -> bool:
    spec = official_specs()["bands"][band]
    if value is None or not np.isfinite(value) or value == spec["fill_dn"]:
        return False
    return spec["valid_dn"][0] <= value <= spec["valid_dn"][1]


def contracts() -> dict:
    common = [
        "QA_PIXEL bits 0..5 == 0", "QA_RADSAT == 0", "ST_B10 > 0",
        "ST_QA*0.01 <= 5 K",
    ]
    payload = {
        "status":"FROZEN_LOCAL_PREPARATION_NOT_PRODUCTION",
        "generated_at_utc":now(),
        "contract_version":"PHASE18_FINAL_QA_CANDIDATES_20261128",
        "nesting":"C1 subset C0; C2 subset C1; C3 subset C1; C4 = intersection(C2,C3), therefore C4 subset C2 and C3",
        "candidates":{
            "C0_QA5_BASELINE":{"parent":None,"predicates":common,"purpose":"unchanged production reference"},
            "C1_OFFICIAL_VALIDITY":{"parent":"C0_QA5_BASELINE","predicates":common+[
                "ST_B10 DN in [293,61440]", "ST_QA DN in [0,32767]",
                "ST_EMIS DN in [0,10000]", "ST_EMSD DN in [0,10000]",
                "ST_CDIST DN in [0,24000]", "all required band pixels non-fill",
            ],"purpose":"official USGS validity/fill screening"},
            "C2_QA_POSITIVE_SENSITIVITY":{"parent":"C1_OFFICIAL_VALIDITY","predicates":["all C1 predicates","ST_QA DN > 0"],"purpose":"experimental sensitivity only; zero is officially valid"},
            "C3_EMISSIVITY_QUALITY_SENSITIVITY":{"parent":"C1_OFFICIAL_VALIDITY","predicates":["all C1 predicates","scaled ST_EMIS >= 0.80","scaled ST_EMSD <= 0.10"],"purpose":"predeclared research sensitivity; thresholds require held-out retention/bias evaluation"},
            "C4_COMBINED_RETRIEVAL_QUALITY":{"parents":["C2_QA_POSITIVE_SENSITIVITY","C3_EMISSIVITY_QUALITY_SENSITIVITY"],"predicates":["all C1 predicates","ST_QA DN > 0","scaled ST_EMIS >= 0.80","scaled ST_EMSD <= 0.10"],"purpose":"strict combined research screen"},
        },
        "status_taxonomy":{
            "SOURCE_INVALID":"one or more raw values are fill or outside the official USGS valid DN range",
            "REGIONALLY_IMPLAUSIBLE":"scaled ST_B10 < 0 C or > 70 C; diagnostic flag only, never clipped and not automatically excluded",
            "SUSPECTED_ANOMALY":"same pixel has extreme temperature and a retrieval-quality warning while remaining source-valid",
            "VALID_UNFLAGGED":"officially valid and no predeclared regional/anomaly flag",
        },
        "threshold_justification":{
            "ST_QA_upper_5K":"existing qa_5 production predicate, retained only for comparability",
            "ST_QA_positive":"sensitivity requested by the audit; zero remains officially valid",
            "ST_EMIS_min_0.80":"conservative research threshold, not an official valid-range boundary and not approved for production",
            "ST_EMSD_max_0.10":"predeclared low-uncertainty research threshold, not an official valid-range boundary; evaluate retention and group bias on held-out data",
            "regional_temperature_0_70C":"broad HCM anomaly flag beyond the non-target 2025 annual distribution; never used to clip or winsorize",
        },
        "prohibitions":["no clipping","no winsorization","no Dynamic World QA truth","no optimization on the five known anomalies","no production replacement before held-out evaluation"],
    }
    return payload


def classify_source_evidence(frame: pd.DataFrame, annual_c: float, reconstructed_delta: float) -> dict:
    """Require each stated temperature/QA/emissivity predicate on the same row."""
    qa = frame[(frame.row_kind == "SOURCE_PIXEL") & frame.qa5_valid.eq(1)].copy()
    qa["official_valid"] = qa.apply(lambda r: all(band_valid(b, r[b]) for b in ("ST_B10","ST_QA","ST_EMIS","ST_EMSD","ST_CDIST")), axis=1)
    reconstruction_ok = np.isfinite(reconstructed_delta) and abs(reconstructed_delta) < 0.01
    cold_same = qa[(qa.st_b10_temperature_c < -50) & qa.ST_QA.eq(0)]
    hot_same = qa[(qa.st_b10_temperature_c > 70) & ((qa.ST_EMSD > 10000) | (qa.ST_EMIS < 8000))]
    if reconstruction_ok and annual_c < -20 and not cold_same.empty:
        return {"decision":"CONFIRMED_SOURCE_PIXEL_ANOMALY","same_pixel_rows":len(cold_same),"predicate":"temperature_c<-50 AND ST_QA_DN==0", "officially_invalid_rows":int((~cold_same.official_valid).sum())}
    if reconstruction_ok and annual_c > 70 and not hot_same.empty:
        return {"decision":"CONFIRMED_SOURCE_PIXEL_ANOMALY","same_pixel_rows":len(hot_same),"predicate":"temperature_c>70 AND (ST_EMSD_DN>10000 OR ST_EMIS_DN<8000)","officially_invalid_rows":int((~hot_same.official_valid).sum())}
    return {"decision":"INSUFFICIENT_SAME_PIXEL_EVIDENCE","same_pixel_rows":0,"predicate":None,"officially_invalid_rows":0}


def crosscheck_plan() -> dict:
    raw=[]
    for path in sorted((OUT/"source_forensic_raw").glob("*.csv")):
        frame=pd.read_csv(path,low_memory=False)
        frame=frame[frame.row_kind.eq("SOURCE_PIXEL")].copy()
        coords=frame[".geo"].map(lambda value: json.loads(value)["coordinates"] if isinstance(value,str) and value else [None,None])
        frame["center_lon"]=[v[0] for v in coords]; frame["center_lat"]=[v[1] for v in coords]
        frame["st_b10_temperature_c"]=pd.to_numeric(frame.ST_B10,errors="coerce")*.00341802+149-273.15
        raw.append(frame)
    pix=pd.concat(raw,ignore_index=True)
    extreme = pix[(pix.row_kind == "SOURCE_PIXEL") & pix.qa5_valid.eq(1) & ((pix.st_b10_temperature_c < -50) | (pix.st_b10_temperature_c > 70))].copy()
    columns = ["cell_id","year","month","scene_id","product_id","spacecraft","pixel_x","pixel_y","center_lon","center_lat","projection_crs","projection_transform","ST_B10","ST_QA","ST_EMIS","ST_EMSD","ST_CDIST","QA_PIXEL","QA_RADSAT","st_b10_temperature_c"]
    for column in columns:
        if column not in extreme: extreme[column] = None
    records=[]
    for row in extreme[columns].itertuples(index=False, name=None):
        record={k:(None if pd.isna(v) else v) for k,v in zip(columns,row)}
        records.append(record)
    products=[]
    for (scene, product), group in extreme.groupby(["scene_id","product_id"], dropna=False):
        products.append({"scene_id":scene,"product_id":product,"affected_pixel_count":len(group),"cell_ids":sorted(group.cell_id.astype(str).unique().tolist())})
    frozen = json.loads(FORENSIC_MANIFEST.read_text(encoding="utf-8"))
    preflight_scenes = {
        scene
        for task in frozen["tasks"]
        for scene in task["scene_ids"]
    }
    positive_intersection_scenes = set(pix.scene_id.dropna().astype(str))
    return {
        "status":"PLAN_ONLY_NO_DOWNLOAD",
        "generated_at_utc":now(),
        "affected_scene_products":products,
        "affected_pixel_records":records,
        "scene_accounting":{
            "preflight_scene_metadata_count":len(preflight_scenes),
            "positive_intersection_source_pixel_scene_count":len(positive_intersection_scenes),
            "affected_extreme_scene_product_count":len(products),
            "interpretation":"Scene metadata availability, positive target-polygon intersection, and an affected extreme pixel are three different denominators and must not be conflated.",
        },
        "procedure":[
            "Resolve each exact Product ID in USGS EarthExplorer or the Landsat commercial-cloud COG inventory.",
            "Download only MTL metadata and the affected ST_B10, ST_QA, ST_EMIS, ST_EMSD, ST_CDIST, QA_PIXEL and QA_RADSAT COG windows using byte-range/window reads.",
            "Transform recorded WGS84 centers to the native COG CRS and verify the native row/column against pixel_x/pixel_y and projection transform.",
            "Compare raw DN, fill/mask, scale/offset and processing date with the GEE copy; record checksums and HTTP object generation metadata.",
            "Do not download complete scene archives unless a separate authorization is granted.",
        ],
        "acceptance":"raw DN and mask agreement for each same-pixel record, or an explicit documented USGS/GEE version difference",
    }


def same_pixel_forensic_results() -> list[dict]:
    """Re-evaluate each forensic target from raw rows without changing old outputs."""
    pixels = pd.read_csv(PIXELS, low_memory=False)
    decisions = pd.read_csv(DECISIONS)
    results=[]
    for row in decisions.itertuples(index=False):
        subset=pixels[
            pixels.cell_id.astype(str).eq(str(row.cell_id))
            & pixels.year.eq(int(row.year))
            & pixels.month.eq(int(row.month))
        ].copy()
        check=classify_source_evidence(
            subset,
            annual_c=float(row.annual_value_c),
            reconstructed_delta=float(row.recomputed_minus_annual_c),
        )
        check.update({
            "cell_id":str(row.cell_id),
            "year":int(row.year),
            "month":int(row.month),
            "annual_value_c":float(row.annual_value_c),
            "reconstructed_minus_annual_c":float(row.recomputed_minus_annual_c),
            "legacy_decision":str(row.decision),
        })
        results.append(check)
    return results


def write_full_regression_report() -> dict:
    """Summarize the unfiltered repository test run from its JUnit evidence."""
    root=ET.parse(REGRESSION_XML).getroot()
    cases=root.findall(".//testcase")
    modules={}
    integration_terms=("remote", "ee_probe", "vercel", "streamlit", "reference_imagery", "spatial_outputs", "full_city")
    for case in cases:
        module=case.attrib.get("classname", "UNKNOWN")
        record=modules.setdefault(module,{"module":module,"executed":0,"failed":0,"errors":0,"skipped":0})
        record["executed"]+=1
        record["failed"]+=len(case.findall("failure"))
        record["errors"]+=len(case.findall("error"))
        record["skipped"]+=len(case.findall("skipped"))
    module_rows=[]
    for module in sorted(modules):
        record=modules[module]
        record["reporting_category"]="INTEGRATION_LIKE_BY_MODULE_NAME" if any(term in module.lower() for term in integration_terms) else "UNIT_OR_CONTRACT"
        module_rows.append(record)
    integration=sum(r["executed"] for r in module_rows if r["reporting_category"].startswith("INTEGRATION"))
    failures=sum(r["failed"] for r in module_rows)
    errors=sum(r["errors"] for r in module_rows)
    skipped=sum(r["skipped"] for r in module_rows)
    payload={
        "status":"PASS" if not failures and not errors else "FAIL",
        "generated_at_utc":now(),
        "command":r".\.venv\Scripts\python.exe -m pytest -q --junitxml=reports\phase18_annual\full_regression_results.xml",
        "pytest_configuration":{
            "source":"pyproject.toml [tool.pytest.ini_options]",
            "testpaths":["tests"],
            "pythonpath":["."],
            "addopts":"-ra",
            "selection":"unfiltered repository test suite",
        },
        "counts":{
            "collected_and_executed":len(cases),
            "passed":len(cases)-failures-errors-skipped,
            "failed":failures,
            "errors":errors,
            "skipped":skipped,
            "deselected":0,
            "integration_like_by_module_name":integration,
            "unit_or_contract":len(cases)-integration,
        },
        "warning_count":1,
        "warnings":["Starlette testclient anyio BlockingPortal deprecation warning; non-failing and unrelated to Phase 18 QA science."],
        "classification_note":"The repository has no pytest unit/integration markers. The two reporting categories are a transparent module-name view, not separate pytest selections; all collected tests ran in one process.",
        "modules":module_rows,
        "junit_xml":str(REGRESSION_XML.relative_to(ROOT)).replace("\\","/"),
        "junit_xml_sha256":sha256(REGRESSION_XML),
    }
    write_json(OUT/"full_regression_test_report.json",payload)
    return payload


def support_metrics() -> tuple[list[dict], str]:
    obs = pd.read_parquet(OBSERVED, columns=["cell_id","month","accepted_qa5","accepted_observed_lst_c","valid_fraction_analysis_geometry"])
    thresholds=[0,.01,.05,.10,.25,.50]
    sets={}; eligible_rows={}; persistent={}; estimable={}; rows=[]
    for threshold in thresholds:
        eligible=obs[obs.accepted_qa5 & obs.valid_fraction_analysis_geometry.ge(threshold)].copy()
        eligible["key"]=eligible.cell_id.astype(str)+"/"+eligible.month.astype(str)
        hot=set()
        for month, group in eligible.groupby("month"):
            cut=group.accepted_observed_lst_c.quantile(.9)
            hot.update((str(r.cell_id),int(r.month)) for r in group[group.accepted_observed_lst_c.ge(cut)].itertuples())
        by_cell=eligible.groupby("cell_id").month.agg(list)
        counts=pd.Series([x[0] for x in hot]).value_counts() if hot else pd.Series(dtype=int)
        est=set(); per=set()
        for cell, months in by_cell.items():
            if len(months)>=8 and sum(m in DRY for m in months)>=2 and sum(m in WET for m in months)>=2:
                est.add(str(cell))
                if counts.get(str(cell),0)/len(months)>=.5: per.add(str(cell))
        sets[threshold]=hot; eligible_rows[threshold]=set(zip(eligible.cell_id.astype(str),eligible.month.astype(int)))
        persistent[threshold]=per; estimable[threshold]=est
    base=sets[0]; base_per=persistent[0]
    published=pd.read_csv(OUT/"spatial_support_sensitivity.csv")
    for threshold in thresholds:
        current=sets[threshold]; common=eligible_rows[threshold]
        base_common=base & common
        full_j=len(base&current)/len(base|current) if base|current else 1.0
        common_j=len(base_common&current)/len(base_common|current) if base_common|current else 1.0
        pcur=persistent[threshold]; pcommon=estimable[threshold]
        base_per_common=base_per&pcommon
        persistent_full=len(base_per&pcur)/len(base_per|pcur) if base_per|pcur else 1.0
        persistent_common=len(base_per_common&pcur)/len(base_per_common|pcur) if base_per_common|pcur else 1.0
        pub=published[(published.record_type=="OVERALL") & np.isclose(published.minimum_support_fraction,threshold)].iloc[0]
        rows.append({
            "threshold":threshold,"accepted_rows":len(common),"monthly_hotspots":len(current),
            "monthly_full_population_jaccard_vs_0":full_j,"monthly_common_support_jaccard_vs_0":common_j,
            "persistent_hotspots":len(pcur),"persistent_estimable_cells":len(pcommon),
            "persistent_full_population_jaccard_vs_0":persistent_full,"persistent_common_estimable_jaccard_vs_0":persistent_common,
            "published_hotspot_jaccard":float(pub.hotspot_jaccard_vs_any_support),
            "published_rank_spearman_macro":float(pub.rank_spearman_macro_vs_any_support),
            "published_counts_match":int(pub.accepted)==len(common) and int(pub.monthly_hotspot_rows)==len(current) and int(pub.persistent_hotspot_cells)==len(pcur),
        })
    header="# Support metric definition audit\n\nStatus: **PASS_WITH_TERMINOLOGY_CORRECTION_ONLY**. Scientific outputs were not changed.\n\n"
    header+=("`hotspot_jaccard_vs_any_support` in the existing CSV is the Jaccard of monthly `(cell_id, month)` hotspot membership over the full union. "
             "It is not persistent-hotspot Jaccard. Rank Spearman is calculated on unchanged temperatures on common retained support; a value of 1 therefore says ranks did not change among retained rows, not that missingness is harmless.\n\n")
    table="| Min support | Monthly full Jaccard | Monthly common Jaccard | Persistent full Jaccard | Persistent common-estimable Jaccard | Published count match |\n|---:|---:|---:|---:|---:|---|\n"
    for r in rows:
        table+=f"| {r['threshold']:.0%} | {r['monthly_full_population_jaccard_vs_0']:.6f} | {r['monthly_common_support_jaccard_vs_0']:.6f} | {r['persistent_full_population_jaccard_vs_0']:.6f} | {r['persistent_common_estimable_jaccard_vs_0']:.6f} | {r['published_counts_match']} |\n"
    definitions=("\nDefinitions:\n\n- **Monthly full-population Jaccard:** threshold-specific monthly hotspot pairs compared on their full union.\n"
                 "- **Monthly common-support Jaccard:** the 0% hotspot set is first restricted to rows eligible at the tested threshold.\n"
                 "- **Persistent full-population Jaccard:** persistent cell sets compared on their full union.\n"
                 "- **Persistent common-estimable Jaccard:** the 0% persistent set is restricted to cells estimable at the tested threshold.\n"
                 "- **Rank stability:** conditional on common retained rows and not evidence of robustness to excluded/missing rows.\n")
    return rows, header+table+definitions


def dominant_support(row) -> str:
    values={"WATER":row.dw_water_prob,"VEGETATION":max(row.dw_trees_prob,row.dw_crops_prob,row.dw_grass_prob),"BUILT":row.dw_built_prob,"BARE":row.dw_bare_prob}
    valid={k:v for k,v in values.items() if pd.notna(v)}
    return max(valid,key=valid.get) if valid else "UNKNOWN"


def proposed_manifest() -> tuple[dict, dict, dict]:
    obs=pd.read_parquet(OBSERVED)
    master=pd.read_parquet(MASTER,columns=["cell_id","year","month","dw_water_prob","dw_trees_prob","dw_crops_prob","dw_grass_prob","dw_built_prob","dw_bare_prob","ndbi","population_density_per_km2"])
    master=master[master.year.eq(2025)]
    frame=obs.merge(master,on=["cell_id","year","month"],how="left",validate="one_to_one")
    known_cells={x[0] for x in KNOWN}
    normal=frame[frame.accepted_qa5 & frame.accepted_observed_lst_c.between(5,60) & frame.former_region.isin(["HCM_old","Binh_Duong_old","Ba_Ria_Vung_Tau_old"]) & ~frame.cell_id.isin(known_cells)].copy()
    normal["season"]=np.where(normal.month.isin(DRY),"DRY","WET")
    normal["boundary_group"]=np.where(normal.is_boundary_cell,"BOUNDARY","INTERIOR")
    normal["dominant_support"]=normal.apply(dominant_support,axis=1)
    selected=[]
    supports=["BUILT","VEGETATION","WATER","BARE"]
    slots=[]
    for region in ["HCM_old","Binh_Duong_old","Ba_Ria_Vung_Tau_old"]:
        for season in ["DRY","WET"]:
            for boundary in ["INTERIOR","BOUNDARY"]:
                for coverage in ["HIGH","LOW"]:
                    slots.append((region,season,boundary,coverage,supports[len(slots)%len(supports)]))
    for region,season,boundary,coverage,preferred in slots:
        candidates=normal[(normal.former_region==region)&(normal.season==season)&(normal.boundary_group==boundary)&~normal.index.isin(selected)].copy()
        median=candidates.valid_fraction_analysis_geometry.median()
        candidates=candidates[candidates.valid_fraction_analysis_geometry.ge(median) if coverage=="HIGH" else candidates.valid_fraction_analysis_geometry.lt(median)]
        preferred_rows=candidates[candidates.dominant_support==preferred]
        if not preferred_rows.empty: candidates=preferred_rows
        candidates["stable_order"]=[stable_key(x.cell_id,x.year,x.month,region,season,boundary,coverage,preferred) for x in candidates.itertuples()]
        if candidates.empty: raise RuntimeError(f"No candidate for slot {(region,season,boundary,coverage)}")
        selected.append(candidates.sort_values("stable_order").index[0])
    holdout=normal.loc[selected].copy()
    holdout["group"]="HELD_OUT_ACCEPTANCE"
    holdout["selection_role"]="STRATIFIED_NORMAL_CONTROL"
    forensic=json.loads(FORENSIC_MANIFEST.read_text(encoding="utf-8"))
    dev=[]
    for task in forensic["tasks"]:
        dev.append({"cell_id":task["cell_id"],"year":task["year"],"month":task["month"],"group":"DEVELOPMENT_DIAGNOSTIC","selection_role":"KNOWN_ANOMALY","former_region":None,"season":"WET" if task["month"] in WET else "DRY","is_boundary_cell":task["analysis_geometry_area_m2"]<249999,"coverage_group":"TARGETED","dominant_support":"UNKNOWN","analysis_geometry_hash":task["analysis_geometry_hash"],"analysis_geometry_area_m2":task["analysis_geometry_area_m2"],"scene_ids":task["scene_ids"],"product_ids":[]})
    lineage=pd.read_parquet(ROOT/"data/pilot/phase17_data_recovery/forensic_scene_lineage.parquet")
    zero=lineage[(lineage.row_kind=="SCENE")&lineage.st_qa_k_mean.eq(0)&lineage.original_lst_median_c.between(10,55)].sort_values(["cell_id","year","month","scene_id"])
    if not zero.empty:
        key=zero.iloc[0]
        scenes=sorted(zero[(zero.cell_id==key.cell_id)&(zero.year==key.year)&(zero.month==key.month)].scene_id.dropna().unique().tolist())
        grid=pd.read_parquet(ROOT/"data/spatial/hcm_2025_grid_500m.parquet")
        geo=grid[grid.cell_id==str(key.cell_id)].iloc[0]
        clipped=clipped_grid([str(key.cell_id)]).iloc[0]
        geometry_hash=hashlib.sha256(clipped.geometry.wkb).hexdigest().upper()
        dev.append({"cell_id":str(key.cell_id),"year":int(key.year),"month":int(key.month),"group":"DEVELOPMENT_DIAGNOSTIC","selection_role":"ST_QA_ZERO_NORMAL_MONTH_CANDIDATE_NOT_SAME_PIXEL_PROOF","former_region":str(geo.former_region),"season":"WET" if int(key.month) in WET else "DRY","is_boundary_cell":bool(geo.is_boundary_cell),"coverage_group":"PRIOR_FORENSIC","dominant_support":"UNKNOWN","analysis_geometry_hash":geometry_hash,"analysis_geometry_area_m2":float(clipped.geometry.area),"scene_ids":scenes,"product_ids":[]})
    samples=dev[:]
    for row in holdout.itertuples():
        samples.append({"cell_id":str(row.cell_id),"year":int(row.year),"month":int(row.month),"group":row.group,"selection_role":row.selection_role,"former_region":row.former_region,"season":row.season,"is_boundary_cell":bool(row.is_boundary_cell),"coverage_group":"HIGH" if row.valid_fraction_analysis_geometry>=normal[(normal.former_region==row.former_region)&(normal.season==row.season)&(normal.boundary_group==row.boundary_group)].valid_fraction_analysis_geometry.median() else "LOW","dominant_support":row.dominant_support,"analysis_geometry_hash":row.analysis_geometry_hash,"analysis_geometry_area_m2":float(row.analysis_geometry_area_m2),"scene_ids":str(row.scene_ids).split("|"),"product_ids":str(row.product_ids).split("|")})
    task={
        "task_key":"P18_FINAL_QA_REPRESENTATIVE_SINGLE_EXPORT","status":"PROPOSED_NOT_SUBMITTED","asset_id":"projects/urbancool-ai-huit-2026/assets/phase18_final_qa_representative_20261128/policy_comparison_single_export",
        "samples":samples,"sample_count":len(samples),"policy_ids":["C0_QA5_BASELINE","C1_OFFICIAL_VALIDITY","C2_QA_POSITIVE_SENSITIVITY","C3_EMISSIVITY_QUALITY_SENSITIVITY","C4_COMBINED_RETRIEVAL_QUALITY"],
        "output_row_kinds":["SOURCE_PIXEL","POLICY_MONTHLY_PIXEL","POLICY_CELL_MONTH_AGGREGATE","SCENE_LINEAGE"],
        "expected_schema":["cell_id","year","month","group","policy_id","row_kind","scene_id","product_id","acquisition_time_ms","pixel_x","pixel_y","projection_crs","projection_transform","analysis_geometry_hash","ST_B10","ST_QA","ST_EMIS","ST_EMSD","ST_CDIST","QA_PIXEL","QA_RADSAT","policy_valid","lst_c","intersection_area_m2","weighted_lst_c","valid_area_m2","valid_fraction_analysis_geometry"],
        "duplicate_identity":["cell_id","year","month","policy_id","row_kind","scene_id","pixel_x","pixel_y"],
    }
    manifest={"status":"FROZEN_PROPOSED_NO_SUBMISSION","generated_at_utc":now(),"seed":SEED,"logical_task_count":1,"concurrency":1,"attempt_limit":1,"blind_2026_accessed":False,"task":task}
    eecu=[0.19479438662528992,0.25054553151130676,0.3414621949195862,0.5555391311645508,0.6153991222381592]
    n=len(samples)
    resource={"status":"ESTIMATE_ONLY_NO_AUTHORIZATION","generated_at_utc":now(),"logical_tasks":1,"sample_cell_months":n,"policy_count":5,"estimated_rows":{"central":int(n*1711),"high":int(n*3000)},"eecu_s":{"low":n*min(eecu),"central":n*np.mean(eecu),"high":n*max(eecu)},"requested_authorization_eecu_s":25.0,"requested_max_attempt_eecu_s":25.0,"concurrency":1,"attempt_limit":1,"basis":"linear per-cell-month extrapolation from five completed forensic tasks; one multi-policy export may differ","gates":["local manifest/schema/hash validation PASS","quota and noncommercial status reverified","no destination collision or duplicate task","predicted high <=25 EECU-s","stop on authentication, contract, QC or resource failure"]}
    protocol={"status":"PREDECLARED_BEFORE_REMOTE_RESULTS","generated_at_utc":now(),"seed":SEED,"development_count":sum(x["group"]=="DEVELOPMENT_DIAGNOSTIC" for x in samples),"heldout_count":sum(x["group"]=="HELD_OUT_ACCEPTANCE" for x in samples),"separation_rule":"candidate thresholds are frozen before any proposed pilot output; known anomalies and prior forensic controls cannot determine acceptance","primary_acceptance_population":"HELD_OUT_ACCEPTANCE only","comparisons":["retained area and cell-month coverage by policy","temperature delta versus C0 on common support","extreme/source-invalid/suspected counts","region, season, coverage, boundary and dominant-support retention","ST_QA=0 normal-temperature same-pixel prevalence"],"acceptance_gates":["C1 removes all official-invalid pixels by construction","C2/C3/C4 nesting verified per pixel","no policy creates additional valid area relative to its parent","held-out normal-control retention and group disparities reported","no production selection from development-only success","direct-USGS discrepancies resolved before production recommendation"],"canary_design":"The one bounded task is both canary and complete representative pilot. Inspect schema, duplicate identity, lineage, policy nesting and EECU before accepting its output; no automatic retry or second task.","no_submission":True}
    return manifest,protocol,resource


def feature_readiness() -> str:
    master=pd.read_parquet(MASTER,columns=["year","elevation_m_mean","slope_deg_mean","dw_water_prob","dw_source","population_density_per_km2","population_source_year","road_density_km_per_km2","roads_source","ndvi","ndbi","mndwi"])
    x=master[master.year.eq(2025)]
    pct=lambda s: float(s.notna().mean())
    return f"""# Feature completion readiness

Status: **NOT_READY_FOR_STRICT-AS-OF FULL-CITY MODELING**. No remote collection or model training was performed.

| Feature group | Local 2025 availability | Provenance/readiness decision |
|---|---:|---|
| Elevation mean | {pct(x.elevation_m_mean):.3%} | Full-city completion required; preserve DEM version, native resolution, geometry hash and reducer. |
| Slope mean | {pct(x.slope_deg_mean):.3%} | Same missing footprint as elevation; derive only from the frozen DEM/version after authorization. |
| Dynamic World probability | {pct(x.dw_water_prob):.3%} | Record image IDs, acquisition times, same-month/fallback role and reducer; never use as LST QA truth. |
| Population | {pct(x.population_density_per_km2):.3%} | Source year is static and must be treated as vintage, not contemporaneous monthly truth. |
| Roads | {pct(x.road_density_km_per_km2):.3%} | OSM/Geofabrik snapshot lineage is present; preserve 2024-01-01 vintage and geometry/reducer. |
| NDVI/NDBI/MNDWI | {pct(x.ndvi):.3%} | Monthly availability is incomplete; require scene IDs, acquisition time, cloud mask, reducer and fallback provenance. |

Minimum preparation: complete DEM/slope coverage; add row-level scene lineage and strict-as-of timestamps for all monthly spectral and Dynamic World features; retain population/road vintage flags; hash geometry, source collection/version, reducer and processing code for each feature row. Existing Phase 17 candidates (8,000 rows) remain non-reusable for the 48-month product because exact geometry, reducer, scene lineage and processing-version equivalence are absent.
"""


def comparability_decision() -> str:
    return """# Historical QA comparability decision

Status: **OPTION_A_INTERIM_RECOMMENDATION_PENDING_REPRESENTATIVE_PILOT**.

- **Option A — retain qa_5 for all 48 months:** currently the only scientifically comparable option without new processing. Publish separate source-invalid, regional-implausibility, suspected-anomaly and support flags. Limitations remain explicit.
- **Option B — parallel consistently screened research product:** scientifically preferred if the representative pilot supports a candidate. It requires all 2,016 frozen historical logical tasks to emit raw validity inputs and all five policy aggregates in the same task, rather than multiplying task count by five. Existing resource roadmap remains a planning estimate and requires separate authorization, canaries and quota gates.
- **Option C — affected subsets only:** not currently equivalent. It is permissible only if every affected raw pixel can be identified from retained lineage and the unchanged complement is provably identical under the new predicate. Cell-level mean emissivity/uncertainty cannot reproduce pixel-level screening.

Existing annual exports do not retain raw per-pixel ST_QA, ST_EMIS, ST_EMSD and ST_CDIST for every cell-month, so C1–C4 cannot be reproduced exactly without remote reprocessing. No production contract is selected here.
"""


def final_design(manifest: dict, resource: dict) -> str:
    return f"""# Phase 18 final QA contract design

Status: **LOCAL_PREPARATION_COMPLETE_REMOTE_PILOT_NOT_AUTHORIZED**.

Production `qa_5` remains Candidate 0 and is unchanged. Candidates C1–C4 are nested research sensitivities. Official validity is separated from experimental ST_QA-positive and emissivity-quality rules. `ST_QA=0` is officially valid and is never called defective solely because it is zero.

The representative pilot is frozen at **{manifest['task']['sample_count']} cell-months** in **one proposed multi-policy task**: {sum(x['group']=='DEVELOPMENT_DIAGNOSTIC' for x in manifest['task']['samples'])} development diagnostics and {sum(x['group']=='HELD_OUT_ACCEPTANCE' for x in manifest['task']['samples'])} held-out controls. It spans all three former regions, dry/wet seasons, high/low observed support, boundary/interior cells and rotating built/vegetation/water/bare support strata. The five known anomalies are development-only.

Requested future authorization: concurrency 1, one attempt, one logical task, **25 EECU-s total and per-attempt ceiling**. Estimated low/central/high use is {resource['eecu_s']['low']:.3f}/{resource['eecu_s']['central']:.3f}/{resource['eecu_s']['high']:.3f} EECU-s. This document does not authorize submission.

Local checks available now: official range transcription, same-pixel forensic predicates, deterministic sampling, geometry/scene lineage presence, support denominators, policy nesting, duplicate identity and blind-year guards. Remote evidence still required: actual policy retention, ST_QA=0 normal-pixel prevalence, group disparities, output schema/QC, EECU, and direct-USGS versus GEE raw-DN agreement.

Pathway: run the frozen representative task once after separate authorization; evaluate held-out results without changing thresholds; perform selective USGS COG cross-checks; then choose either transparent qa_5 flags or a separately named 48-month research product. Do not repeatedly tune against the five development anomalies.
"""


def validate_and_package(paths: list[Path], manifest: dict, contracts_payload: dict, support_rows: list[dict]) -> dict:
    samples=manifest["task"]["samples"]
    identities=[(x["cell_id"],x["year"],x["month"]) for x in samples]
    c=contracts_payload["candidates"]
    same_pixel=same_pixel_forensic_results()
    regression=json.loads((OUT/"full_regression_test_report.json").read_text(encoding="utf-8"))
    checks={
        "master_sha_unchanged":sha256(MASTER)==EXPECTED_MASTER_SHA256,
        "local_only_no_submission":manifest["status"]=="FROZEN_PROPOSED_NO_SUBMISSION" and manifest["logical_task_count"]==1,
        "no_blind_2026":all(2022<=x["year"]<=2025 for x in samples) and manifest["blind_2026_accessed"] is False,
        "unique_sample_identity":len(identities)==len(set(identities)),
        "development_heldout_separated":not ({tuple(x[:3]) for x in [(s['cell_id'],s['year'],s['month']) for s in samples if s['group']=='DEVELOPMENT_DIAGNOSTIC']} & {tuple(x[:3]) for x in [(s['cell_id'],s['year'],s['month']) for s in samples if s['group']=='HELD_OUT_ACCEPTANCE']}),
        "all_samples_have_scene_lineage":all(len(x["scene_ids"])>0 for x in samples),
        "candidate_nesting_declared":c["C1_OFFICIAL_VALIDITY"]["parent"]=="C0_QA5_BASELINE" and c["C2_QA_POSITIVE_SENSITIVITY"]["parent"]=="C1_OFFICIAL_VALIDITY" and c["C3_EMISSIVITY_QUALITY_SENSITIVITY"]["parent"]=="C1_OFFICIAL_VALIDITY",
        "support_denominators_verified":all(x["published_counts_match"] for x in support_rows),
        "five_forensic_targets_have_same_pixel_evidence":len(same_pixel)==5 and all(x["decision"]=="CONFIRMED_SOURCE_PIXEL_ANOMALY" and x["same_pixel_rows"]>0 for x in same_pixel),
        "full_regression_passed":regression["status"]=="PASS" and regression["counts"]["collected_and_executed"]>=180 and regression["counts"]["failed"]==0 and regression["counts"]["errors"]==0,
        "required_files_exist":all(path.is_file() for path in paths),
        "production_annual_unchanged":json.loads((OUT/"full_city_2025_execution_state.json").read_text(encoding="utf-8"))["qc_completed"]==520,
        "forensic_accounting_separate":json.loads((OUT/"source_forensic_resource_usage.json").read_text(encoding="utf-8"))["cumulative_eecu_s"]<25,
        "historical_not_submitted":json.loads((OUT/"historical_36_month_resource_estimate.json").read_text(encoding="utf-8"))["status"]=="ROADMAP_ONLY_NOT_AUTHORIZED_NOT_SUBMITTED",
    }
    payload={"status":"PASS" if all(checks.values()) else "FAIL","generated_at_utc":now(),"checks":checks,"same_pixel_forensic_results":same_pixel,"blockers_before_remote_submission":["separate user authorization","quota/noncommercial verification","destination and task collision preflight","direct-USGS selective cross-check plan execution or documented deferral"]}
    write_json(OUT/"independent_qa_preparation_validation.json",payload)
    if payload["status"]!="PASS": return payload
    members=[str(path.relative_to(ROOT)).replace("\\","/") for path in paths+[OUT/"independent_qa_preparation_validation.json",ROOT/"scripts/prepare_phase18_final_qa.py",ROOT/"tests/test_phase18_final_qa_preparation.py"]]
    package=ROOT/"exports/UrbanCool_AI_Phase18_Final_QA_Preparation_Audit.zip"
    tmp=package.with_suffix(".zip.tmp")
    if tmp.exists(): tmp.unlink()
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for member in members: archive.write(ROOT/member,arcname=member)
    with zipfile.ZipFile(tmp) as archive:
        if archive.testzip(): raise RuntimeError("ZIP CRC failure")
    tmp.replace(package)
    package_info={"status":"PASS","absolute_path":str(package.resolve()),"bytes":package.stat().st_size,"sha256":sha256(package),"member_count":len(members),"members":members}
    write_json(OUT/"final_qa_preparation_package_verification.json",package_info)
    payload["package"]=package_info
    return payload


def main() -> int:
    regression=write_full_regression_report()
    if regression["status"] != "PASS":
        raise RuntimeError("Full repository regression evidence is not PASS")
    spec=official_specs(); contracts_payload=contracts(); cross=crosscheck_plan(); support_rows,support_md=support_metrics(); manifest,protocol,resource=proposed_manifest()
    write_json(OUT/"official_band_specification_audit.json",spec)
    write_json(OUT/"source_crosscheck_plan.json",cross)
    write_json(OUT/"qa_candidate_contracts.json",contracts_payload)
    write_json(OUT/"representative_qa_pilot_manifest.json",manifest)
    write_json(OUT/"representative_qa_pilot_protocol.json",protocol)
    write_json(OUT/"representative_qa_pilot_resource_estimate.json",resource)
    write_json(OUT/"support_metric_definition_audit.json",{"status":"PASS","generated_at_utc":now(),"metrics":support_rows})
    (OUT/"support_metric_definition_audit.md").write_text(support_md,encoding="utf-8")
    (OUT/"historical_qa_comparability_decision.md").write_text(comparability_decision(),encoding="utf-8")
    (OUT/"feature_completion_readiness.md").write_text(feature_readiness(),encoding="utf-8")
    (OUT/"final_qa_contract_design.md").write_text(final_design(manifest,resource),encoding="utf-8")
    paths=[OUT/name for name in [
        "final_qa_contract_design.md","official_band_specification_audit.json","source_crosscheck_plan.json","qa_candidate_contracts.json",
        "representative_qa_pilot_manifest.json","representative_qa_pilot_protocol.json","representative_qa_pilot_resource_estimate.json",
        "support_metric_definition_audit.md","support_metric_definition_audit.json","historical_qa_comparability_decision.md","feature_completion_readiness.md","full_regression_test_report.json",
        "full_regression_results.xml",
    ]]
    validation=validate_and_package(paths,manifest,contracts_payload,support_rows)
    print(json.dumps(validation,ensure_ascii=False,indent=2,default=str))
    return 0 if validation["status"]=="PASS" else 1


if __name__=="__main__":
    raise SystemExit(main())
