import json
from pathlib import Path

import pandas as pd

from scripts import prepare_phase18_final_qa as prep


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"


def pixel(temp, st_qa, st_emis, st_emsd):
    # Raw ST_B10 is chosen only to remain officially valid; the test temperature
    # is explicit because this test targets same-row predicate composition.
    return {
        "row_kind":"SOURCE_PIXEL", "qa5_valid":1,
        "ST_B10":45000, "ST_QA":st_qa, "ST_EMIS":st_emis,
        "ST_EMSD":st_emsd, "ST_CDIST":10,
        "st_b10_temperature_c":temp,
    }


def test_official_band_validity_distinguishes_valid_range_from_storage_range():
    assert prep.band_valid("ST_QA", 0)
    assert prep.band_valid("ST_EMSD", 10000)
    assert not prep.band_valid("ST_EMSD", 11146)
    assert not prep.band_valid("ST_B10", 0)
    assert prep.band_valid("ST_B10", 293)


def test_hot_confirmation_requires_temperature_and_emissivity_on_same_pixel():
    separate = pd.DataFrame([pixel(75, 10, 9000, 500), pixel(40, 10, 7000, 11146)])
    assert prep.classify_source_evidence(separate, 75, 0)["decision"] == "INSUFFICIENT_SAME_PIXEL_EVIDENCE"
    same = pd.DataFrame([pixel(75, 10, 7000, 11146)])
    result = prep.classify_source_evidence(same, 75, 0)
    assert result["decision"] == "CONFIRMED_SOURCE_PIXEL_ANOMALY"
    assert result["same_pixel_rows"] == 1


def test_cold_confirmation_checks_exact_temperature_and_stqa_on_same_pixel():
    separate = pd.DataFrame([pixel(-60, 5, 9000, 500), pixel(30, 0, 9000, 500)])
    assert prep.classify_source_evidence(separate, -60, 0)["decision"] == "INSUFFICIENT_SAME_PIXEL_EVIDENCE"
    same = pd.DataFrame([pixel(-60, 0, 9000, 500)])
    assert prep.classify_source_evidence(same, -60, 0)["decision"] == "CONFIRMED_SOURCE_PIXEL_ANOMALY"


def test_qa_candidate_nesting_is_explicit_and_production_baseline_unchanged():
    candidates = prep.contracts()["candidates"]
    assert candidates["C0_QA5_BASELINE"]["parent"] is None
    assert candidates["C1_OFFICIAL_VALIDITY"]["parent"] == "C0_QA5_BASELINE"
    assert candidates["C2_QA_POSITIVE_SENSITIVITY"]["parent"] == "C1_OFFICIAL_VALIDITY"
    assert candidates["C3_EMISSIVITY_QUALITY_SENSITIVITY"]["parent"] == "C1_OFFICIAL_VALIDITY"
    assert set(candidates["C4_COMBINED_RETRIEVAL_QUALITY"]["parents"]) == {
        "C2_QA_POSITIVE_SENSITIVITY", "C3_EMISSIVITY_QUALITY_SENSITIVITY"
    }


def test_support_metric_denominators_reproduce_published_counts_and_are_named_precisely():
    rows, _ = prep.support_metrics()
    assert len(rows) == 6
    assert all(row["published_counts_match"] for row in rows)
    ten = next(row for row in rows if row["threshold"] == 0.10)
    assert ten["accepted_rows"] == 206172
    assert ten["persistent_hotspots"] == 855
    assert ten["monthly_full_population_jaccard_vs_0"] != ten["persistent_full_population_jaccard_vs_0"]


def test_representative_manifest_is_deterministic_unique_bounded_and_blind_safe():
    manifest, protocol, resource = prep.proposed_manifest()
    samples = manifest["task"]["samples"]
    keys = {(x["cell_id"], x["year"], x["month"]) for x in samples}
    assert len(keys) == len(samples)
    assert manifest["logical_task_count"] == 1
    assert manifest["concurrency"] == 1
    assert manifest["attempt_limit"] == 1
    assert all(2022 <= x["year"] <= 2025 for x in samples)
    assert all(x["scene_ids"] for x in samples)
    assert all(x["analysis_geometry_hash"] for x in samples)
    assert protocol["no_submission"] is True
    assert resource["eecu_s"]["high"] <= resource["requested_authorization_eecu_s"]


def test_preparation_source_cannot_submit_or_delete_remote_assets():
    source = (ROOT / "scripts" / "prepare_phase18_final_qa.py").read_text(encoding="utf-8")
    assert "ee.batch" not in source
    assert "start()" not in source
    assert "deleteAsset" not in source
    assert "2026" not in {str(x["year"]) for x in prep.proposed_manifest()[0]["task"]["samples"]}
