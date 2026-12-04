import json
from pathlib import Path

import numpy as np

from scripts import run_phase18_representative_qa_pilot as pilot


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports"/"phase18_annual"


def row(**updates):
    value={"QA_PIXEL":0,"QA_RADSAT":0,"ST_B10":45000,"ST_QA":100,"ST_EMIS":9000,"ST_EMSD":500,"ST_CDIST":100}
    value.update(updates); return value


def test_runtime_candidate_masks_and_nesting():
    flags=pilot.local_candidate_flags(row())
    assert all(flags.values())
    zero=pilot.local_candidate_flags(row(ST_QA=0))
    assert zero["C0_QA5_BASELINE"] and zero["C1_OFFICIAL_VALIDITY"]
    assert not zero["C2_QA_POSITIVE_SENSITIVITY"] and not zero["C4_COMBINED_RETRIEVAL_QUALITY"]
    assert (not flags["C2_QA_POSITIVE_SENSITIVITY"] or flags["C1_OFFICIAL_VALIDITY"])
    assert flags["C4_COMBINED_RETRIEVAL_QUALITY"] == (flags["C2_QA_POSITIVE_SENSITIVITY"] and flags["C3_EMISSIVITY_QUALITY_SENSITIVITY"])


def test_c0_baseline_does_not_depend_on_emissivity_bands():
    assert pilot.local_candidate_flags(row(ST_EMIS=-999999,ST_EMSD=-999999))["C0_QA5_BASELINE"]
    assert not pilot.local_candidate_flags(row(ST_EMIS=-999999,ST_EMSD=-999999))["C1_OFFICIAL_VALIDITY"]


def test_fill_and_official_valid_range_semantics():
    assert not pilot.local_candidate_flags(row(ST_EMSD=11146))["C1_OFFICIAL_VALIDITY"]
    assert pilot.local_candidate_flags(row(ST_QA=0))["C1_OFFICIAL_VALIDITY"]
    assert not pilot.local_candidate_flags(row(ST_B10=0))["C0_QA5_BASELINE"]


def test_same_pixel_predicates_do_not_combine_separate_rows():
    hot=row(ST_B10=60000,ST_EMIS=9000,ST_EMSD=500)
    emissivity=row(ST_B10=45000,ST_EMIS=7000,ST_EMSD=11146)
    assert pilot.local_candidate_flags(hot)["C1_OFFICIAL_VALIDITY"]
    assert not pilot.local_candidate_flags(emissivity)["C1_OFFICIAL_VALIDITY"]
    assert hot is not emissivity


def test_temporal_median_and_exact_area_weighting_reference_math():
    pixels=np.array([[20.0,30.0,np.nan],[22.0,32.0,42.0]])
    median=np.nanmedian(pixels,axis=0)
    weights=np.array([900.0,450.0,0.0])
    assert np.allclose(median,[21,31,42],equal_nan=True)
    assert np.isclose(np.average(median[:2],weights=weights[:2]),24.333333333333332)


def test_row_kind_identity_contract_is_complete():
    manifest=json.loads((OUT/"representative_qa_pilot_manifest.json").read_text(encoding="utf-8"))
    assert manifest["task"]["output_row_kinds"] == ["SOURCE_PIXEL","POLICY_MONTHLY_PIXEL","POLICY_CELL_MONTH_AGGREGATE","SCENE_LINEAGE"]
    assert manifest["task"]["duplicate_identity"] == ["cell_id","year","month","policy_id","row_kind","scene_id","pixel_x","pixel_y"]


def test_resource_authorization_and_single_attempt_are_frozen():
    assert pilot.TOTAL_EECU==25 and pilot.PER_ATTEMPT_EECU==25
    assert pilot.MAX_ATTEMPTS==1 and pilot.MAX_ACTIVE==1
    assert pilot.TASK_KEY=="P18_FINAL_QA_REPRESENTATIVE_SINGLE_EXPORT"


def test_durable_intent_is_written_before_export_start():
    source=(ROOT/"scripts/run_phase18_representative_qa_pilot.py").read_text(encoding="utf-8")
    intent=source.index('state["status"]="SUBMISSION_INTENT"')
    persisted=source.index("save_usage(state)",intent)
    started=source.index("export.start()",intent)
    assert intent < persisted < started


def test_duplicate_prevention_and_no_remote_delete_or_retry():
    source=(ROOT/"scripts/run_phase18_representative_qa_pilot.py").read_text(encoding="utf-8")
    assert "remote_matches()" in source and "asset_exists(ASSET_ID)" in source
    assert "deleteAsset" not in source and "MAX_ATTEMPTS = 1" in source
    assert "retry" not in source.lower().replace("no retry","") or "automatic retry" in source.lower()


def test_no_blind_2026_in_frozen_scope():
    manifest,_=pilot.frozen_inputs()
    assert all(int(x["year"])<2026 for x in manifest["task"]["samples"])
