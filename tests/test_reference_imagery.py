import hashlib
import json
from pathlib import Path

import pandas as pd

from src.validation.reference_imagery import audit_protocol, representative_sample_ids


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/validation/landcover_validation.parquet"
OBSERVATIONS = ROOT / "data/processed/grid_month_observations.parquet"
MANIFEST = ROOT / "data/validation/reference_imagery/manifest.json"


def test_target_period_is_reconstructed_without_changing_sampling_design():
    audit = audit_protocol(QUEUE, OBSERVATIONS)
    assert audit["status"] == "VERIFIED_TARGET_PERIOD"
    assert audit["target_period"] == "2024-01-01/2024-06-30"
    assert audit["observation_periods"] == [f"2024-{month:02d}" for month in range(1, 7)]
    assert audit["maximum_probability_reconstruction_difference"] == 0
    queue = pd.read_parquet(QUEUE)
    assert len(representative_sample_ids(queue, 10)) == 10


def test_real_reference_manifest_covers_all_samples_without_labels():
    queue = pd.read_parquet(QUEUE)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = set("LC-" + queue.cell_id.astype(str))
    actual = {sample["sample_id"] for sample in manifest["samples"]}
    assert actual == expected
    assert manifest["samples_total"] == manifest["samples_attempted"] == 400
    assert manifest["samples_ready"] == 397
    assert manifest["samples_pending_reference"] == 3
    assert manifest["full_scene_downloads"] == 0
    assert manifest["cache_bytes"] < manifest["cache_limit_bytes"]
    assert queue.verification_label.isna().all()


def test_cached_reference_images_and_verified_metadata():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    scenes = [scene for sample in manifest["samples"] for scene in sample["scenes"]]
    assert len(scenes) == 777
    required = {
        "reference_product", "reference_scene_id", "acquisition_timestamp",
        "source_item_url", "license", "attribution", "spatial_resolution_m",
        "valid_coverage_percent", "cloud_percent", "target_period",
        "temporal_difference_from_target_midpoint_days", "context_sha256", "cell_sha256",
    }
    for scene in scenes:
        assert required <= scene.keys()
        assert scene["target_period"] == "2024-01-01/2024-06-30"
        assert scene["rgb_assets_verified"] is True
        assert scene["windowed_cog_read"] is True and scene["full_scene_downloaded"] is False
        assert scene["valid_coverage_percent"] >= 95
        assert scene["cloud_percent"] <= 15
        for path_key, checksum_key in (("context_image", "context_sha256"), ("cell_image", "cell_sha256")):
            path = ROOT / "data" / scene[path_key]
            assert path.exists()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == scene[checksum_key]
