# Project overview

## Research problem

UrbanCool AI studies observed monthly land-surface temperature (LST), relative surface-hotspot persistence and the feasibility of retrospective estimation/forecasting over the authorized post-merger HCMC study geometry. The analysis uses a fixed-origin 500 m grid, remote-sensing observations and environmental covariates while explicitly retaining missing observations and source provenance.

## Objectives

1. Build a reproducible cell-month data foundation for 2022–2025.
2. Quantify observed LST support and missingness rather than fill absent targets silently.
3. Identify relative surface hotspots conditional on observed support.
4. Evaluate Model A contemporaneous estimation/reconstruction separately from Model B t+1 forecasting.
5. Deliver traceable scientific evidence and an offline decision-support prototype without converting research predictions into ground truth.

## Verified scope

- Grid: 27,962 cells, nominal 500 m, EPSG:32648 fixed-origin squares clipped analytically to the study boundary.
- Canonical Phase 14 master: 1,342,176 cell-month rows (27,962 × 48), 109 columns, 2022–2025, zero duplicate keys.
- Annual 2025 observation reference: 335,544 slots; 221,829 qa_5 observations; 113,715 missing/insufficient support.
- Historical 2022–2024 collection: partial at the frozen package snapshot; do not state final integrated coverage.

## Contributions

The work contributes (i) a null-preserving multi-source data contract, (ii) explicit QA/support semantics, (iii) temporal and spatial validation protocols, (iv) a one-year observed relative-hotspot product with abstention, (v) research-only reconstruction and forecasting evaluations, and (vi) a restartable Earth Engine acquisition architecture with accounting and scientific fail-closed gates.

## Limits

The boundary is project-authorized but not asserted here as an official licensed administrative boundary. LST is not air temperature. Observation support is cloud/QA selected. Current terrain/LCZ coverage is spatially limited, strict-as-of provenance is incomplete, and multi-year Historical Full integration is unfinished.
