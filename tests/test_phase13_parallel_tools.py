import json
from pathlib import Path

import pandas as pd
import pytest

from src.evaluation.protection import ProtectedTargetError, assert_target_access, spatial_temporal_split
from src.monitoring.snapshot import build_dashboard_snapshot, safe_read_json
from src.validation.landcover_review import (
    ReviewRecord, ReviewStore, blind_sample, metrics_are_unlocked, validate_review,
)


ROOT = Path(__file__).resolve().parents[1]


def valid_review(**changes):
    values = dict(
        sample_id="LC-1", cell_id="1", review_type="DOMINANT_CELL",
        review_status="REVIEWED", reviewer_id="reviewer", confidence="HIGH",
        reference_status="VALID", reference_source="Sentinel-2 manual interpretation",
        reference_acquisition_date="2022-03-01", reference_license="Copernicus terms",
        image_quality="GOOD", image_coverage_percent=100, primary_label="BUILT",
    )
    values.update(changes)
    return ReviewRecord(**values)


def test_review_persistence_is_transactional_and_editable(tmp_path):
    store = ReviewStore(tmp_path / "reviews.sqlite3")
    store.save(valid_review())
    assert store.get("LC-1")["primary_label"] == "BUILT"
    store.save(valid_review(primary_label="TREES", notes="corrected after reinspection"))
    assert ReviewStore(tmp_path / "reviews.sqlite3").get("LC-1")["primary_label"] == "TREES"
    with store.connect() as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(reviews)")}
        assert "primary_label" in columns
        assert connection.execute("SELECT COUNT(*) FROM review_history").fetchone()[0] == 2


def test_reference_validation_and_fraction_semantics():
    with pytest.raises(ValueError, match="source and acquisition"):
        validate_review(valid_review(reference_source=""))
    with pytest.raises(ValueError, match="requires one valid primary label"):
        validate_review(valid_review(primary_label=None))
    with pytest.raises(ValueError, match="requires one valid primary label"):
        validate_review(valid_review(primary_label="NOT_A_DYNAMIC_WORLD_CLASS"))
    validate_review(valid_review(
        review_type="CELL_FRACTIONS", primary_label=None,
        class_fractions={"BUILT": 55, "TREES": 45}, mixed_cover=True,
    ))
    with pytest.raises(ValueError, match="sum to 100"):
        validate_review(valid_review(
            review_type="CELL_FRACTIONS", primary_label=None,
            class_fractions={"BUILT": 40, "TREES": 40},
        ))


def test_blind_label_payload_has_no_dynamic_world_hints():
    payload = blind_sample({
        "cell_id": "1", "sample_longitude": 106.7, "sample_latitude": 10.8,
        "stratification_class": "BUILT", "dw_built_prob": 0.99,
    })
    assert payload["sample_id"] == "LC-1"
    assert not any("dw_" in key or "stratification" in key for key in payload)


def test_metric_gate_requires_only_valid_completed_reference_records():
    assert metrics_are_unlocked([{"review_status": "REVIEWED", "reference_status": "VALID"}])
    assert not metrics_are_unlocked([])
    assert not metrics_are_unlocked([{"review_status": "UNSURE", "reference_status": "VALID"}])


def test_feature_audit_keeps_retrospective_and_verified_asof_distinct():
    audit = json.loads((ROOT / "configs/phase13_feature_availability_audit.json").read_text(encoding="utf-8"))
    assert audit["strict_asof_status"] == "UNVERIFIED"
    assert audit["verified_forecast_pairs"] == 0
    assert all(source["retrospective"] for source in audit["sources"])
    assert not any(source["strict_asof"] for source in audit["sources"])
    assert {source["source"].split()[0] for source in audit["sources"]} >= {"Landsat", "Dynamic", "ERA5-Land", "WorldPop", "Copernicus", "Global", "Geofabrik/OSM"}


def test_road_provenance_is_complete_and_snapshot_is_not_traffic():
    manifest = json.loads((ROOT / "data/raw/osm/vietnam-240101.manifest.json").read_text(encoding="utf-8"))
    report = json.loads((ROOT / "reports/phase13_roads_validation.json").read_text(encoding="utf-8"))
    assert manifest["snapshot_date"] == "2024-01-01"
    assert len(manifest["sha256"]) == 64 and "ODbL" in manifest["data_license"]
    assert report["feature_rows"] == 27962 and report["invalid_geometries_after_clip"] == 0


def test_final_test_isolation_blocks_fit_and_spatial_temporal_split():
    with pytest.raises(ProtectedTargetError):
        assert_target_access([2024, 2026], "feature_selection")
    frame = pd.DataFrame({"year": [2022, 2024, 2025, 2026, 2023], "spatial_block_id": ["a", "a", "a", "a", "held"]})
    labels = spatial_temporal_split(frame, heldout_blocks=["held"])
    assert labels.tolist() == ["TRAIN", "VALIDATION", "DEVELOPMENT_TEST", "PROTECTED_FINAL_TEST", "SPATIAL_HOLDOUT"]
    registry = json.loads((ROOT / "configs/final_test_registry.json").read_text(encoding="utf-8"))
    assert not registry["training_authorized"] and not registry["export_authorized"]


def test_safe_snapshot_reader_and_monitor_are_read_only(tmp_path):
    sample = tmp_path / "sample.json"
    sample.write_text('{"ok": true}', encoding="utf-8")
    before = sample.read_bytes()
    assert safe_read_json(sample) == {"ok": True}
    assert sample.read_bytes() == before
    tracked = [
        ROOT / "data/outputs/phase13_scheduler_state.json",
        ROOT / "data/outputs/phase13_full_city_manifest.json",
    ]
    signatures = [(path.stat().st_mtime_ns, path.stat().st_size) for path in tracked]
    snapshot = build_dashboard_snapshot(ROOT)
    assert snapshot["partitions_total"] == 1872
    assert [(path.stat().st_mtime_ns, path.stat().st_size) for path in tracked] == signatures
