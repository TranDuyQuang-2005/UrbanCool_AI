"""Build the minimal, blind, static data bundle for the Vercel review app."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

from src.validation.landcover_review import blind_sample, sample_id


ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = ROOT / "data/validation/landcover_validation.parquet"
REFERENCE_MANIFEST_PATH = ROOT / "data/validation/reference_imagery/manifest.json"
PRIVATE_ROOT = ROOT / "vercel_review/private"
DATA_OUTPUT = PRIVATE_ROOT / "data/review_manifest.json"
REFERENCE_OUTPUT = PRIVATE_ROOT / "reference"
REPORT_OUTPUT = ROOT / "vercel_review/public/data/bundle_report.json"

SCENE_FIELDS = (
    "reference_product", "reference_scene_id", "acquisition_timestamp",
    "source_catalog", "source_item_url", "license", "license_url", "attribution",
    "spatial_resolution_m", "valid_coverage_percent", "cloud_percent",
    "cloud_shadow_percent", "nodata_percent", "target_period_status", "target_period",
    "temporal_difference_from_target_midpoint_days", "polygon_geojson",
    "context_width", "context_height", "cell_width", "cell_height",
    "context_sha256", "cell_sha256", "human_label_independence",
    "windowed_cog_read", "full_scene_downloaded",
)
FORBIDDEN_SAMPLE_KEYS = {
    "stratification_class", "stratification_confidence", "stratification_source",
    "dw_water_prob", "dw_trees_prob", "dw_grass_prob", "dw_flooded_vegetation_prob",
    "dw_crops_prob", "dw_shrub_and_scrub_prob", "dw_built_prob", "dw_bare_prob",
    "dw_snow_and_ice_prob", "verification_label", "review_confidence",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_image(relative_path: str) -> Path:
    return ROOT / "data" / Path(relative_path.replace("\\", "/"))


def build() -> dict[str, object]:
    queue = pd.read_parquet(QUEUE_PATH)
    source_manifest = json.loads(REFERENCE_MANIFEST_PATH.read_text(encoding="utf-8"))
    references = {item["sample_id"]: item for item in source_manifest["samples"]}
    samples: list[dict[str, object]] = []
    copied_images = 0
    copied_bytes = 0

    for row in queue.to_dict("records"):
        public = blind_sample(row)
        identifier = sample_id(row["cell_id"])
        reference = references.get(identifier, {"status": "PENDING_REFERENCE", "scenes": []})
        scenes: list[dict[str, object]] = []
        for source_scene in reference.get("scenes", []):
            scene = {field: source_scene.get(field) for field in SCENE_FIELDS}
            scene_id = str(scene["reference_scene_id"])
            image_root = REFERENCE_OUTPUT / identifier / scene_id
            image_root.mkdir(parents=True, exist_ok=True)
            for source_key, output_key, filename, checksum_key in (
                ("context_image", "context_image_url", "context.png", "context_sha256"),
                ("cell_image", "cell_image_url", "cell_500m.png", "cell_sha256"),
            ):
                source = source_image(str(source_scene[source_key]))
                if not source.is_file():
                    raise FileNotFoundError(source)
                if sha256(source) != source_scene[checksum_key]:
                    raise ValueError(f"Checksum mismatch: {source}")
                target = image_root / filename
                shutil.copy2(source, target)
                scene[output_key] = f"/reference/{identifier}/{scene_id}/{filename}"
                copied_images += 1
                copied_bytes += target.stat().st_size
            scenes.append(scene)

        sample = {
            **public,
            "reference_status": reference.get("status", "PENDING_REFERENCE"),
            "scenes": scenes,
        }
        if FORBIDDEN_SAMPLE_KEYS.intersection(sample):
            raise AssertionError(f"Blind-label leak in {identifier}")
        samples.append(sample)

    if len(samples) != 400 or len({item["sample_id"] for item in samples}) != 400:
        raise AssertionError("The deployment bundle must contain exactly 400 unique samples")

    payload = {
        "schema_version": "urbancool-vercel-review-v1",
        "generated_at_utc": source_manifest["generated_at_utc"],
        "target_period": source_manifest["target_period"],
        "samples_total": len(samples),
        "samples_ready": sum(bool(item["scenes"]) for item in samples),
        "samples_pending_reference": sum(not item["scenes"] for item in samples),
        "samples": samples,
    }
    DATA_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DATA_OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    report = {
        "samples": len(samples),
        "ready": payload["samples_ready"],
        "pending_reference": payload["samples_pending_reference"],
        "scenes": sum(len(item["scenes"]) for item in samples),
        "images": copied_images,
        "image_bytes": copied_bytes,
        "manifest_bytes": DATA_OUTPUT.stat().st_size,
        "blind_label_audit": "PASS",
    }
    REPORT_OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
