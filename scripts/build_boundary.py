"""Validate and publish the 2025 post-merger Ho Chi Minh City boundary."""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/boundary/cod_ab_2025/vnm_admin1.geojson"
RAW_ZIP = ROOT / "data/raw/boundary/vnm_admin_boundaries.geojson.zip"
OUT_DIR = ROOT / "data/spatial"
REPORT = ROOT / "reports/boundary_validation.md"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    source = gpd.read_file(RAW)
    selected = source[source["adm1_pcode"].eq("VN79")].copy()
    if len(source) != 34 or len(selected) != 1:
        raise RuntimeError(f"Expected 34 ADM1 rows and one VN79 row, got {len(source)} and {len(selected)}")
    selected = selected.to_crs("EPSG:4326")
    if selected.geometry.is_empty.any() or not selected.geometry.is_valid.all():
        raise RuntimeError("Boundary geometry is empty or invalid")

    metric = selected.to_crs("EPSG:32648")
    area_km2 = float(metric.geometry.area.iloc[0] / 1_000_000)
    source_area_km2 = float(selected["area_sqkm"].iloc[0])
    difference_pct = 100 * (area_km2 - source_area_km2) / source_area_km2
    geometry = selected.geometry.iloc[0]
    components = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
    component_areas = sorted(
        [gpd.GeoSeries([part], crs="EPSG:4326").to_crs("EPSG:32648").area.iloc[0] / 1_000_000 for part in components],
        reverse=True,
    )
    checkpoints = {
        "central_hcm": Point(106.7009, 10.7769),
        "thu_dau_mot": Point(106.6667, 10.9804),
        "vung_tau": Point(107.0843, 10.3460),
        "con_dao": Point(106.6090, 8.6864),
    }
    containment = {name: bool(geometry.covers(point)) for name, point in checkpoints.items()}
    if not all(containment.values()):
        raise RuntimeError(f"Boundary failed geographic checkpoints: {containment}")

    output = selected[["adm1_name", "adm1_name1", "adm1_pcode", "valid_on", "version", "geometry"]].copy()
    output["research_name"] = "Ho Chi Minh City after 2025 merger"
    output["source_area_sqkm"] = source_area_km2
    output["computed_area_sqkm_utm48n"] = area_km2
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output.to_file(OUT_DIR / "hcm_2025_boundary.geojson", driver="GeoJSON")
    output.to_file(OUT_DIR / "hcm_2025_boundary.gpkg", layer="hcm_2025_boundary", driver="GPKG")
    output.to_parquet(OUT_DIR / "hcm_2025_boundary.parquet", index=False)

    manifest = {
        "status": "VALIDATED_RESEARCH_BOUNDARY",
        "not_official_cadastral_data": True,
        "selected_record": {"adm1_pcode": "VN79", "adm1_name": str(selected.adm1_name.iloc[0])},
        "source": {
            "dataset": "Viet Nam - Subnational Administrative Boundaries (COD-AB), version 02",
            "publisher": "OCHA FISS / HDX",
            "upstream_source": "General Statistics Office of Vietnam (GSO)",
            "dataset_url": "https://data.humdata.org/dataset/cod-ab-vnm",
            "resource_url": "https://data.humdata.org/dataset/3cb544a9-9d04-4f54-94e2-93230efd8ceb/resource/048a6012-a8c2-4fa9-be87-cb6c01e9afbf/download/vnm_admin_boundaries.geojson.zip",
            "license": "CC BY-IGO 3.0",
            "license_url": "https://creativecommons.org/licenses/by/3.0/igo/legalcode",
            "dataset_date": "2025-09-25",
            "valid_from": "2025-07-01",
            "methodology_note": "Alignments based on official Vietnamese government updates and GSO API data, per HDX metadata.",
            "raw_zip_sha256": sha256(RAW_ZIP),
        },
        "crs_source": "EPSG:4326",
        "area_crs": "EPSG:32648",
        "geometry_type": geometry.geom_type,
        "geometry_valid": True,
        "component_count": len(components),
        "component_area_sqkm_largest_10": component_areas[:10],
        "computed_area_sqkm": area_km2,
        "source_area_sqkm": source_area_km2,
        "area_difference_pct": difference_pct,
        "geographic_checkpoints": containment,
        "validation_date": date.today().isoformat(),
    }
    (OUT_DIR / "boundary_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    REPORT.write_text(
        "# Boundary validation\n\n"
        f"- Status: `{manifest['status']}`\n"
        f"- Selected COD-AB record: VN79 — {selected.adm1_name1.iloc[0]}\n"
        f"- Valid on: {selected.valid_on.iloc[0]}\n"
        f"- Geometry: {geometry.geom_type}, {len(components)} components, valid=True\n"
        f"- Computed area in EPSG:32648: {area_km2:,.2f} km²\n"
        f"- Source-reported area: {source_area_km2:,.2f} km²\n"
        f"- Difference: {difference_pct:.4f}%\n"
        f"- Checkpoints covered: {json.dumps(containment, ensure_ascii=False)}\n\n"
        "The master geometry is the post-merger VN79 feature supplied by COD-AB 2025, not a fabricated buffer or pilot boundary. "
        "It is suitable as a documented research boundary but is not represented as cadastral/legal survey data.\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

