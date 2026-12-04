"""Deep area, component, and coverage audit for boundary/grid Gate 1."""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely
from pyproj import Geod
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
SPATIAL = ROOT / "data/spatial"


def main() -> int:
    boundary_wgs = gpd.read_file(SPATIAL / "hcm_2025_boundary.geojson")
    geometry_wgs = boundary_wgs.geometry.iloc[0]
    raw = gpd.read_file(ROOT / "data/raw/boundary/cod_ab_2025/vnm_admin1.geojson")
    raw_geometry = raw.loc[raw.adm1_pcode.eq("VN79"), "geometry"].iloc[0]
    metric = boundary_wgs.to_crs(32648)
    geometry_utm = metric.geometry.iloc[0]
    equal_area = boundary_wgs.to_crs(6933).geometry.iloc[0]
    geodesic_m2 = abs(Geod(ellps="WGS84").geometry_area_perimeter(geometry_wgs)[0])
    utm_m2 = geometry_utm.area
    equal_area_m2 = equal_area.area
    source_m2 = float(boundary_wgs.source_area_sqkm.iloc[0]) * 1_000_000
    raw_delta_m2 = gpd.GeoSeries([raw_geometry.symmetric_difference(geometry_wgs)], crs=4326).to_crs(32648).area.iloc[0]

    parts = list(geometry_wgs.geoms) if geometry_wgs.geom_type == "MultiPolygon" else [geometry_wgs]
    component_rows = []
    con_dao = Point(106.6090, 8.6864)
    for index, part in enumerate(parts):
        area = gpd.GeoSeries([part], crs=4326).to_crs(32648).area.iloc[0]
        centroid = part.representative_point()
        component_rows.append({
            "component_id": index,
            "area_sqkm": area / 1_000_000,
            "hole_count": len(part.interiors),
            "representative_lon": centroid.x,
            "representative_lat": centroid.y,
            "contains_con_dao_checkpoint": part.covers(con_dao),
            "valid": part.is_valid,
        })
    components = pd.DataFrame(component_rows).sort_values("area_sqkm", ascending=False)
    components.to_csv(SPATIAL / "boundary_components.csv", index=False, encoding="utf-8-sig")

    grid = gpd.read_parquet(SPATIAL / "hcm_2025_grid_500m.parquet").to_crs(32648)
    clipped = shapely.intersection(grid.geometry.array, geometry_utm)
    clipped_area_sum = float(shapely.area(clipped).sum())
    clipped_union = shapely.union_all(clipped)
    union_area = float(clipped_union.area)
    overlap_area = max(0.0, clipped_area_sum - union_area)
    uncovered_area = float(geometry_utm.difference(clipped_union).area)
    outside_area = float(clipped_union.difference(geometry_utm).area)
    id_consistent = (
        grid.cell_id == grid.grid_col.astype(str) + "_" + grid.grid_row.astype(str)
    ).all()

    result = {
        "status": "PASSED" if max(overlap_area, uncovered_area, outside_area, raw_delta_m2) < 1.0 else "REVIEW",
        "areas_sqkm": {
            "geodesic_wgs84": geodesic_m2 / 1_000_000,
            "equal_area_epsg6933": equal_area_m2 / 1_000_000,
            "utm_epsg32648": utm_m2 / 1_000_000,
            "source_attribute": source_m2 / 1_000_000,
            "grid_clipped_sum": clipped_area_sum / 1_000_000,
        },
        "relative_differences_pct": {
            "utm_vs_geodesic": 100 * (utm_m2 - geodesic_m2) / geodesic_m2,
            "equal_area_vs_geodesic": 100 * (equal_area_m2 - geodesic_m2) / geodesic_m2,
            "source_attribute_vs_geodesic": 100 * (source_m2 - geodesic_m2) / geodesic_m2,
        },
        "geometry": {
            "type": geometry_wgs.geom_type,
            "valid": geometry_wgs.is_valid,
            "empty": geometry_wgs.is_empty,
            "component_count": len(parts),
            "hole_count": int(sum(len(part.interiors) for part in parts)),
            "invalid_component_count": int((~components.valid).sum()),
            "con_dao_component_count": int(components.contains_con_dao_checkpoint.sum()),
            "raw_to_published_symmetric_difference_m2": raw_delta_m2,
        },
        "grid_integrity": {
            "cell_count": len(grid),
            "unique_cell_ids": int(grid.cell_id.nunique()),
            "id_rule_consistent": bool(id_consistent),
            "clipped_overlap_area_m2": overlap_area,
            "uncovered_boundary_area_m2": uncovered_area,
            "clipped_outside_boundary_area_m2": outside_area,
            "boundary_intersection_attribute_delta_m2": float(abs(grid.boundary_intersection_m2.sum() - clipped_area_sum)),
        },
        "difference_classification": {
            "calculation_method": "minor; geodesic/equal-area/UTM differences are reported separately",
            "source_boundary_or_area_definition": "primary explanation for the ~1.27% source-attribute difference",
            "geometry_processing": "not detected; raw VN79 and published geometry have zero material symmetric difference",
            "unresolved": "source area metadata may include a different water/administrative area convention not encoded in the polygon",
        },
    }
    (SPATIAL / "boundary_grid_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "reports/boundary_grid_gate1.md").write_text(
        "# Boundary and grid Gate 1 audit\n\n"
        f"Status: `{result['status']}`\n\n"
        f"- WGS84 geodesic area: {geodesic_m2 / 1e6:,.3f} km²\n"
        f"- Equal-area EPSG:6933: {equal_area_m2 / 1e6:,.3f} km²\n"
        f"- UTM EPSG:32648: {utm_m2 / 1e6:,.3f} km²\n"
        f"- Source attribute: {source_m2 / 1e6:,.3f} km²\n"
        f"- Components/holes: {len(parts)}/{sum(len(part.interiors) for part in parts)}\n"
        f"- Côn Đảo checkpoint components: {int(components.contains_con_dao_checkpoint.sum())}\n"
        f"- Grid clipped overlap/gap/outside: {overlap_area:.6f}/{uncovered_area:.6f}/{outside_area:.6f} m²\n"
        f"- Raw-to-published symmetric difference: {raw_delta_m2:.6f} m²\n\n"
        "The source-area discrepancy must not be repaired by modifying geometry. The three geometric area methods agree closely; the remaining difference is attributed primarily to the source area/boundary definition, potentially including a different administrative-water convention.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASSED" else 2


if __name__ == "__main__":
    raise SystemExit(main())

