"""Build a deterministic, allowlisted offline review ZIP without credentials or predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "private"
SOURCE_MANIFEST = PRIVATE / "data/review_manifest.json"
OFFLINE = ROOT / "offline_bundle"
FORBIDDEN_KEYS = {
    "stratification_class", "stratification_confidence", "stratification_source",
    "verification_label", "review_confidence",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "exports/UrbanCool_AI_400_Offline_Reference.zip")
    return parser.parse_args()


def sanitize_manifest() -> dict:
    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    samples = []
    for sample in source["samples"]:
        if FORBIDDEN_KEYS.intersection(sample) or any(key.startswith("dw_") for key in sample):
            raise ValueError(f"Forbidden prediction field in {sample['sample_id']}")
        clean = dict(sample)
        clean["scenes"] = []
        for scene in sample["scenes"]:
            if FORBIDDEN_KEYS.intersection(scene) or any(key.startswith("dw_") for key in scene):
                raise ValueError(f"Forbidden prediction field in scene {scene['reference_scene_id']}")
            item = dict(scene)
            item["context_image_path"] = item.pop("context_image_url").lstrip("/")
            item["cell_image_path"] = item.pop("cell_image_url").lstrip("/")
            clean["scenes"].append(item)
        samples.append(clean)
    return {
        "schema_version": "urbancool-offline-reference-v1",
        "generated_from": source["schema_version"],
        "target_period": source["target_period"],
        "samples_total": source["samples_total"],
        "samples_ready": source["samples_ready"],
        "samples_pending_reference": source["samples_pending_reference"],
        "samples": samples,
    }


def add_bytes(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=(2024, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, data)


def main() -> None:
    args = parse_args()
    manifest = sanitize_manifest()
    image_paths = []
    for sample in manifest["samples"]:
        for scene in sample["scenes"]:
            for path_key, checksum_key in (("context_image_path", "context_sha256"), ("cell_image_path", "cell_sha256")):
                relative = Path(scene[path_key])
                path = PRIVATE / relative
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != scene[checksum_key]:
                    raise ValueError(f"Missing/checksum mismatch: {relative}")
                image_paths.append((path, relative.as_posix()))
    if len(manifest["samples"]) != 400 or len(image_paths) != 1554:
        raise ValueError("Unexpected sample/image count; refusing incomplete export.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", allowZip64=True) as archive:
        add_bytes(archive, "manifest/offline_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
        add_bytes(archive, "schema/ai_draft_offline.schema.json", (OFFLINE / "ai_draft_offline.schema.json").read_bytes())
        add_bytes(archive, "examples/ai_draft_blank_template.json", (OFFLINE / "ai_draft_blank_template.json").read_bytes())
        add_bytes(archive, "tools/import_ai_drafts.py", (OFFLINE / "import_ai_drafts.py").read_bytes())
        add_bytes(archive, "README_OFFLINE.md", (OFFLINE / "README_OFFLINE.md").read_bytes())
        for path, name in sorted(image_paths, key=lambda item: item[1]):
            archive.write(path, name)
    print(f"Created {args.output} with 400 samples, 777 scenes, {len(image_paths)} images")


if __name__ == "__main__":
    main()
