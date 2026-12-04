"""Audit protocol and prepare bounded real reference imagery without Earth Engine."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.validation.reference_imagery import (
    PreparationLimits,
    atomic_json,
    audit_protocol,
    prepare_samples,
    protocol_registry,
    representative_sample_ids,
    search_catalog,
)

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/validation/landcover_validation.parquet"
OBSERVATIONS = ROOT / "data/processed/grid_month_observations.parquet"
GRID = ROOT / "data/spatial/hcm_2025_grid_500m.parquet"
CACHE = ROOT / "data/validation/reference_imagery/cache"
CATALOG = ROOT / "data/validation/reference_imagery/catalog_search.json"
PROTOCOL = ROOT / "data/validation/reference_imagery/target_period_registry.json"
MANIFEST = ROOT / "data/validation/reference_imagery/manifest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true", help="prepare deterministic 10-sample pilot")
    group.add_argument("--all", action="store_true", help="prepare all 400 samples")
    group.add_argument("--sample-id", action="append", help="prepare explicit sample ID; repeatable")
    parser.add_argument("--max-scenes", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--max-cache-mb", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=50, help="controlled batch size for --all")
    parser.add_argument("--batch-index", type=int, default=0, help="zero-based batch index for --all")
    parser.add_argument("--refresh-catalog", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    queue = pd.read_parquet(QUEUE)
    protocol = audit_protocol(QUEUE, OBSERVATIONS)
    atomic_json(PROTOCOL, protocol_registry(queue, protocol))
    if CATALOG.exists() and not args.refresh_catalog:
        catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    else:
        catalog = search_catalog(queue)
        atomic_json(CATALOG, catalog)
    if args.pilot:
        identifiers = representative_sample_ids(queue, 10)
    elif args.all:
        all_identifiers = queue.cell_id.map(lambda value: f"LC-{value}").tolist()
        start = args.batch_index * args.batch_size
        identifiers = all_identifiers[start:start + args.batch_size]
        if not identifiers:
            raise ValueError("Batch index is outside the 400-sample queue")
    else:
        identifiers = args.sample_id
    existing = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {"samples": []}
    existing_by_id = {sample["sample_id"]: sample for sample in existing.get("samples", [])}
    identifiers = [
        identifier for identifier in identifiers
        if existing_by_id.get(identifier, {}).get("status") != "REFERENCE_READY"
    ]
    batch_manifest = prepare_samples(
        queue,
        GRID,
        catalog,
        CACHE,
        identifiers,
        protocol,
        PreparationLimits(
            max_scenes_per_sample=args.max_scenes,
            max_candidates_per_sample=args.max_candidates,
            max_cache_bytes=args.max_cache_mb * 1024 * 1024,
        ),
    ) if identifiers else {
        "schema_version": "phase13-reference-imagery-1",
        "generated_at_utc": protocol["generated_at_utc"],
        "source": "Earth Search STAC / Sentinel-2 L2A COG",
        "target_period": protocol["target_period"],
        "samples": [],
    }
    for sample in batch_manifest.get("samples", []):
        existing_by_id[sample["sample_id"]] = sample
    queue_order = queue.cell_id.map(lambda value: f"LC-{value}").tolist()
    samples = [existing_by_id[identifier] for identifier in queue_order if identifier in existing_by_id]
    ready = sum(sample["status"] == "REFERENCE_READY" for sample in samples)
    pending_attempted = sum(sample["status"] == "PENDING_REFERENCE" for sample in samples)
    from src.validation.reference_imagery import directory_size
    manifest = {
        "schema_version": "phase13-reference-imagery-1",
        "generated_at_utc": batch_manifest.get("generated_at_utc"),
        "source": "Earth Search STAC / Sentinel-2 L2A COG",
        "target_period": protocol["target_period"],
        "samples_total": len(queue_order),
        "samples_attempted": len(samples),
        "samples_ready": ready,
        "samples_pending_reference": pending_attempted,
        "samples_not_attempted": len(queue_order) - len(samples),
        "cache_bytes": directory_size(CACHE),
        "cache_limit_bytes": args.max_cache_mb * 1024 * 1024,
        "full_scene_downloads": 0,
        "last_batch": {
            "batch_index": args.batch_index if args.all else None,
            "batch_size": args.batch_size if args.all else len(identifiers),
            "samples_processed": len(batch_manifest.get("samples", [])),
        },
        "samples": samples,
    }
    atomic_json(MANIFEST, manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "samples"}, ensure_ascii=False, indent=2))
    return 0 if pending_attempted == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
