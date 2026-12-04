import geopandas as gpd
from shapely.geometry import LineString, box

from src.data.osm_roads import road_features


def test_road_features_distinguish_measured_zero_from_missing_source():
    grid = gpd.GeoDataFrame(
        {"cell_id": ["a", "b"], "boundary_intersection_m2": [250000.0, 250000.0]},
        geometry=[box(0, 0, 500, 500), box(500, 0, 1000, 500)], crs="EPSG:32648",
    )
    roads = gpd.GeoDataFrame(
        {"highway": ["primary"]}, geometry=[LineString([(0, 250), (400, 250)])], crs=grid.crs,
    )
    result = road_features(grid, roads).set_index("cell_id")
    assert result.loc["a", "road_length_km"] == 0.4
    assert result.loc["a", "road_density_km_per_km2"] == 1.6
    assert result.loc["b", "road_length_km"] == 0.0
    assert result.loc["b", "distance_to_major_road_m"] > 0
