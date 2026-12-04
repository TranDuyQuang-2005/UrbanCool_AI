# Dataset and database

## Primary source inventory

| Source | Identifier | Native/nominal resolution | Variables/use | Actual status and limitation |
|---|---|---:|---|---|
| Landsat 8/9 C2 L2 | `LANDSAT/LC08/C02/T1_L2`, `LC09` | ST thermal product sampled on 30 m grid | ST_B10 LST, QA_PIXEL, QA_RADSAT, ST_QA, emissivity/cloud-distance diagnostics; SR indices | Main observed target; clear-sky/QA selection and support variation. |
| Sentinel-2 L2A | bounded Phase 17 source, 10–20 m bands | 10/20 m | optical indices/context | Pilot evidence only; absent from canonical 109-column master and no heldout absolute gain demonstrated. |
| Sentinel-1 GRD | bounded Phase 17 source | ~10 m | VV/VH SAR context | Pilot/feature-recovery evidence; not a final citywide predictor. |
| Dynamic World | `GOOGLE/DYNAMICWORLD/V1` | 10 m | nine class probabilities, same-month or historical fallback | 87.79% master probability coverage; covariate only, not truth/area fraction. |
| ERA5-Land | `ECMWF/ERA5_LAND/MONTHLY_AGGR` and hourly pilot | ~9 km | temperature, precipitation, skin/air background and weather fields | Nearly complete master coverage; coarse background, retrospective availability. |
| ERA5 fallback | ERA5 global hourly | ~0.25° | climate fallback | Operational fallback; not resolution-equivalent to ERA5-Land. |
| MODIS Terra/Aqua LST | Phase 17 multisource pilot collections | ~1 km | day/night LST consistency | Cross-source diagnostic, not 500 m truth. |
| WorldPop | `WorldPop/GP/100m/R2025A/v1/pop` | 100 m | population density | Complete locally; future-vintage concern for historical forecasting. |
| DEM/slope | `COPERNICUS/DEM/GLO30_2024_1` | 30 m | elevation, slope | Only 1,377 cells/50 blocks; not representative citywide. |
| LCZ | `RUB/RUBCLIM/LCZ/global_lcz_map/latest` | source product | static urban morphology | ~4.33% master coverage; latest alias/nominal 2018, provenance blocker. |
| Roads | Geofabrik Vietnam OSM 2024-01-01 | vector | road density/distance | Full grid coverage in Phase 13; ODbL attribution required. |

`DATA_DICTIONARY.csv` contains 112 fields. `tables/FEATURE_PROVENANCE_REGISTRY.csv` records 109 master columns with source, resolution, units, coverage and strict-as-of state.

## Dataset layers

- Phase 13 physical partition store: full row/key coverage but original canonical master was stale.
- Phase 14 master: canonical 1,342,176 × 109 analytical table.
- Annual 2025 observed reference: complete logical grid with observed/null semantics.
- Historical Full: frozen 2,004-task acquisition, partial at snapshot.
- Final 2022–2025 integrated research dataset: **not yet complete**.

## Database design

The local proposal separates `grid_cell`, `monthly_observation`, `source_scene`, `model_output` and `hotspot_output`, preventing observed values from being overwritten by estimates. The ERD and SQL proposal are in `architecture/`. They are design artifacts; PostgreSQL/PostGIS production migration was not executed.
