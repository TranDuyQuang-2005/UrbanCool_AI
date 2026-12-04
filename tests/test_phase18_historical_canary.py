import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import run_phase18_historical_canary as runner


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"


def row(**updates):
    value = {"QA_PIXEL": 0, "QA_RADSAT": 0, "ST_B10": 45000, "ST_QA": 100, "ST_EMIS": 9000, "ST_EMSD": 500, "ST_CDIST": 100}
    value.update(updates)
    return value


def test_manifest_is_exact_authorized_subset():
    manifest, protocol, manifest_hash = runner.frozen_inputs()
    roadmap = json.loads((OUT / "historical_36_month_manifest.json").read_text(encoding="utf-8"))
    roadmap_keys = {x["task_key"] for x in roadmap["tasks"]}
    keys = [x["task_key"] for x in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 12
    assert set(keys).issubset(roadmap_keys)
    assert protocol["manifest_sha256"] == manifest_hash
    assert sum(len(x["cell_ids"]) for x in manifest["tasks"]) <= 6000


def test_manifest_covers_year_season_region_and_support_strata():
    manifest, _, _ = runner.frozen_inputs()
    tasks = manifest["tasks"]
    assert {x["year"] for x in tasks} == {2022, 2023, 2024}
    for year in (2022, 2023, 2024):
        assert {x["month"] for x in tasks if x["year"] == year} == {1, 7}
    assert {x["selection_region"] for x in tasks} == {"HCM_old", "Binh_Duong_old", "Ba_Ria_Vung_Tau_old"}
    assert {x["selection_support_tier"] for x in tasks} == {"LOW_BOUNDARY", "HIGH_INTERIOR"}
    assert all(x["boundary_fraction"] >= 0 for x in tasks)


def test_each_canary_task_preserves_roadmap_cell_identity():
    manifest, _, _ = runner.frozen_inputs()
    roadmap = json.loads((OUT / "historical_36_month_manifest.json").read_text(encoding="utf-8"))
    lookup = {x["task_key"]: x for x in roadmap["tasks"]}
    for task in manifest["tasks"]:
        source = lookup[task["task_key"]]
        assert task["cell_ids"] == source["cell_ids"]
        actual = hashlib.sha256("\n".join(task["cell_ids"]).encode()).hexdigest().upper()
        assert actual == task["cell_ids_sha256"]


def test_c0_c1_c2_pixel_contract_and_nesting():
    flags = runner.local_policy_flags(row())
    assert all(flags.values())
    zero = runner.local_policy_flags(row(ST_QA=0))
    assert zero["C0_QA5_BASELINE"] and zero["C1_OFFICIAL_VALIDITY"] and not zero["C2_QA_POSITIVE_SENSITIVITY"]
    invalid = runner.local_policy_flags(row(ST_EMSD=11146))
    assert invalid["C0_QA5_BASELINE"] and not invalid["C1_OFFICIAL_VALIDITY"] and not invalid["C2_QA_POSITIVE_SENSITIVITY"]


def test_c0_does_not_depend_on_research_only_bands():
    flags = runner.local_policy_flags(row(ST_EMIS=-999999, ST_EMSD=-999999, ST_CDIST=-999999))
    assert flags["C0_QA5_BASELINE"]
    assert not flags["C1_OFFICIAL_VALIDITY"]


def test_temporal_median_then_area_weighting_reference_math():
    scenes = np.array([[20.0, 30.0, np.nan], [22.0, 32.0, 42.0]])
    median = np.nanmedian(scenes, axis=0)
    weights = np.array([900.0, 450.0, 0.0])
    assert np.allclose(median, [21, 31, 42], equal_nan=True)
    assert np.isclose(np.average(median[:2], weights=weights[:2]), 24.333333333333332)


def test_resource_and_attempt_policy_is_frozen():
    assert runner.TOTAL_EECU == 120
    assert runner.PER_ATTEMPT_EECU == 10
    assert runner.MAX_ATTEMPTS == runner.CONCURRENCY == 1


def test_durable_intent_precedes_remote_start():
    source = (ROOT / "scripts/run_phase18_historical_canary.py").read_text(encoding="utf-8")
    intent = source.index('task["status"] = "SUBMISSION_INTENT"')
    persisted = source.index("save(state)", intent)
    started = source.index("export.start()", intent)
    assert intent < persisted < started


def test_duplicate_asset_and_remote_guards_remain_enabled():
    source = (ROOT / "scripts/run_phase18_historical_canary.py").read_text(encoding="utf-8")
    assert "matching_remote(task[\"description\"])" in source
    assert "asset_exists(task[\"asset_id\"])" in source
    assert "deleteAsset" not in source
    assert "MAX_ATTEMPTS = 1" in source


def test_changed_policy_resource_counts_are_corrected():
    estimate = json.loads((OUT / "corrected_48_month_resource_estimate.json").read_text(encoding="utf-8"))
    assert estimate["task_counts_if_changed_policy_reprocessed"] == {
        "historical_2022_2024": 2016,
        "annual_2025_changed_policy": 672,
        "complete_48_month_changed_policy": 2688,
    }
    assert estimate["exact_reuse_audit"]["changed_pixel_level_qa_exact_reuse_rows"] == 0


def test_no_blind_2026_and_no_scientific_scope_expansion():
    manifest, _, _ = runner.frozen_inputs()
    assert all(int(x["year"]) < 2026 for x in manifest["tasks"])
    source = (ROOT / "scripts/run_phase18_historical_canary.py").read_text(encoding="utf-8")
    assert "train" not in source.lower()
    assert "postgres" not in source.lower()


def test_boundary_raster_support_is_not_clamped_to_vector_area():
    # Earth Engine reduceRegion selects boundary pixels and pixelArea reports
    # their full geodesic area. Exact C0 may consequently have a vector-area
    # fraction above one; policy support is instead bounded by raster support.
    vector_area = 250000.0
    raster_support = 251100.8
    valid_area = 251000.0
    assert valid_area / vector_area > 1
    assert valid_area <= raster_support
    source = (ROOT / "scripts/run_phase18_historical_canary.py").read_text(encoding="utf-8")
    assert "valid area exceeds rasterized support" in source


def test_post_start_operation_id_is_backfilled_without_resubmission():
    source = (ROOT / "scripts/run_phase18_historical_canary.py").read_text(encoding="utf-8")
    started = source.index("export.start()")
    logical = source.index('task["task_id"] = export.id', started)
    attempt = source.index('task_id=export.id, remote_state="SUBMITTED"', started)
    assert started < logical < attempt
    assert 'recorded = {task.get("task_id")' in source


def test_zero_raster_support_is_valid_only_without_local_scene_support():
    # A monthly collection can exist globally for a 500-cell chunk while one
    # edge cell has no intersecting source pixels. That row is a valid explicit
    # no-local-coverage observation, not a geometry/QC failure.
    raster_support = 0.0
    local_scene_support = 0.0
    policy_valid_areas = [0.0, 0.0, 0.0]
    assert raster_support == local_scene_support == sum(policy_valid_areas) == 0
    source = (ROOT / "scripts/run_phase18_historical_canary.py").read_text(encoding="utf-8")
    assert "zero raster support contradicts scene or policy support" in source


def test_independent_validator_does_not_import_execution_modules():
    source = (ROOT / "scripts/validate_phase18_historical_canary.py").read_text(encoding="utf-8")
    assert "import run_phase18_historical_canary" not in source
    assert "import finalize_phase18_historical_canary" not in source
    assert "getTaskStatus" not in source
    assert "Export.table" not in source


def test_independent_validator_preserves_core_contract_checks():
    source = (ROOT / "scripts/validate_phase18_historical_canary.py").read_text(encoding="utf-8")
    for required in (
        "keys_exactly_frozen_manifest",
        "c0_exactly_matches_production_output",
        "c2_subset_c1_subset_c0_area",
        "each_attempt_within_10_eecu",
        "total_within_120_eecu",
        "no_blind_2026",
    ):
        assert required in source


def test_post_canary_estimate_is_measured_but_not_authorization():
    estimate = json.loads((OUT / "corrected_48_month_resource_estimate.json").read_text(encoding="utf-8"))
    assert estimate["status"] == "CANARY_MEASURED_SCENARIOS_NOT_AUTHORIZATION"
    assert estimate["measured_historical_canary"]["tasks"] == 12
    assert estimate["measured_historical_canary"]["rows"] == 6000
    assert "remaining_2004_tasks" in estimate["post_canary_historical_eecu_scenarios"]
