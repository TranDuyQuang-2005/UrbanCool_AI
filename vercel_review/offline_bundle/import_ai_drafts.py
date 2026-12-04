"""Validate and optionally import offline AI drafts; never writes official reviews."""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

LABELS = {"WATER", "TREES", "GRASS", "FLOODED_VEGETATION", "CROPS", "SHRUB_SCRUB", "BUILT", "BARE", "SNOW_ICE"}
CONFIDENCE = {"LOW", "MEDIUM", "HIGH"}
FIELDS = {"sample_id", "proposed_primary_label", "secondary_labels", "confidence", "mixed_cover", "needs_review", "notes", "scene_ids", "proposal_source"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate/import UrbanCool offline AI drafts")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1] / "manifest/offline_manifest.json")
    parser.add_argument("--config", type=Path, help="Local config outside ZIP containing AI_DRAFT_ACCESS_KEY")
    parser.add_argument("--base-url", default="https://urbancool-landcover-review.vercel.app")
    parser.add_argument("--commit", action="store_true", help="Actually POST validated drafts")
    parser.add_argument("--overwrite", action="store_true", help="PUT existing drafts; requires --commit")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9), metavar="1-8")
    return parser.parse_args()


def load_local_key(config: Path | None) -> str:
    value = os.getenv("AI_DRAFT_ACCESS_KEY", "").strip()
    if value:
        return value
    if config:
        if not config.is_file():
            raise ValueError(f"Không tìm thấy local config: {config}")
        for raw in config.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                name, candidate = line.split("=", 1)
                if name.strip() == "AI_DRAFT_ACCESS_KEY":
                    return candidate.strip().strip("\"'")
    raise ValueError("Thiếu AI_DRAFT_ACCESS_KEY trong biến môi trường hoặc --config local.")


def request_json(base_url: str, key: str, path: str, method: str = "GET", payload: dict[str, Any] | None = None) -> Any:
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=body,
        method=method,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API {method} {path} trả HTTP {exc.code}: {detail[:500]}") from exc


def validate_batch(payload: Any, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "drafts"}:
        raise ValueError("Root JSON chỉ được có schema_version và drafts.")
    if payload["schema_version"] != "urbancool-ai-drafts-offline-v1" or not isinstance(payload["drafts"], list):
        raise ValueError("Sai schema_version hoặc drafts không phải array.")
    samples = {item["sample_id"]: item for item in manifest["samples"]}
    seen: set[str] = set()
    validated = []
    for index, item in enumerate(payload["drafts"]):
        prefix = f"drafts[{index}]"
        if not isinstance(item, dict) or set(item) != FIELDS:
            raise ValueError(f"{prefix}: thiếu/thừa field; cần đúng {sorted(FIELDS)}")
        sample_id = item["sample_id"]
        if sample_id not in samples or sample_id in seen:
            raise ValueError(f"{prefix}: sample_id không hợp lệ hoặc trùng: {sample_id!r}")
        seen.add(sample_id)
        sample = samples[sample_id]
        if sample["reference_status"] == "PENDING_REFERENCE" or not sample["scenes"]:
            raise ValueError(f"{prefix}: {sample_id} là PENDING_REFERENCE, không được tạo nháp.")
        primary = item["proposed_primary_label"]
        secondary = item["secondary_labels"]
        confidence = item["confidence"]
        if primary is not None and primary not in LABELS:
            raise ValueError(f"{prefix}: proposed_primary_label không hợp lệ.")
        if not isinstance(secondary, list) or len(secondary) != len(set(secondary)) or any(label not in LABELS or label == primary for label in secondary):
            raise ValueError(f"{prefix}: secondary_labels không hợp lệ/trùng lớp chính.")
        if confidence is not None and confidence not in CONFIDENCE:
            raise ValueError(f"{prefix}: confidence không hợp lệ.")
        for name in ("mixed_cover", "needs_review"):
            if type(item[name]) is not bool:
                raise ValueError(f"{prefix}: {name} phải là boolean.")
        if primary is None and item["needs_review"] is not True:
            raise ValueError(f"{prefix}: nhãn chính null bắt buộc needs_review=true.")
        if not isinstance(item["notes"], str) or len(item["notes"]) > 5000:
            raise ValueError(f"{prefix}: notes không hợp lệ.")
        if not isinstance(item["proposal_source"], str) or not item["proposal_source"].strip() or len(item["proposal_source"]) > 200:
            raise ValueError(f"{prefix}: proposal_source là bắt buộc.")
        allowed_scenes = {scene["reference_scene_id"] for scene in sample["scenes"]}
        scene_ids = item["scene_ids"]
        if not isinstance(scene_ids, list) or not scene_ids or len(scene_ids) != len(set(scene_ids)) or any(scene not in allowed_scenes for scene in scene_ids):
            raise ValueError(f"{prefix}: scene_ids không thuộc mẫu hoặc đang trống.")
        validated.append(item)
    return validated


def main() -> int:
    args = parse_args()
    if args.overwrite and not args.commit:
        raise ValueError("--overwrite chỉ được dùng cùng --commit.")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
    drafts = validate_batch(payload, manifest)
    print(f"VALID: {len(drafts)} nháp; 400 sample ID và Scene ID đã đối chiếu offline.")
    if not args.commit:
        print("DRY RUN: không gọi API ghi. Thêm --commit sau khi đã kiểm tra kết quả thật.")
        return 0
    key = load_local_key(args.config)
    existing_payload = request_json(args.base_url, key, "/api/ai/drafts")
    existing = {item["sample_id"]: item for item in existing_payload["drafts"]}
    created = updated = 0
    skipped = sum(1 for draft in drafts if draft["sample_id"] in existing and not args.overwrite)
    jobs = [draft for draft in drafts if draft["sample_id"] not in existing or args.overwrite]

    def import_one(draft: dict[str, Any]) -> str:
        sample_id = draft["sample_id"]
        outgoing = dict(draft)
        if sample_id in existing:
            outgoing["expected_updated_at"] = existing[sample_id]["updated_at_utc"]
            request_json(args.base_url, key, f"/api/ai/drafts/{sample_id}", "PUT", outgoing)
            return "updated"
        request_json(args.base_url, key, "/api/ai/drafts", "POST", outgoing)
        return "created"

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(import_one, draft): draft["sample_id"] for draft in jobs}
        for future in as_completed(futures):
            outcome = future.result()
            created += outcome == "created"
            updated += outcome == "updated"
            completed += 1
            if completed % 25 == 0 or completed == len(jobs):
                print(f"Progress: {completed}/{len(jobs)} requests completed.", flush=True)
    print(f"COMMITTED: created={created}, updated={updated}, skipped_existing={skipped}. Không gọi API review.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
