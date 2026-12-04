# UrbanCool AI WebGIS — Annual 2025

Static research demo for the HUIT Data Science Challenge 2026. It presents verified Annual 2025 land-surface-temperature observations, observation support, monthly relative hotspots, and persistent annual hotspots on the 500 m UrbanCool AI research grid.

## Scope

- 27,962 grid cells and 335,544 cell-month keys.
- 221,829 valid observed-LST records; overall coverage 66.11%.
- 1,138 persistent annual relative-hotspot cells.
- 10,826 cells with insufficient annual evidence.
- Model A metrics are research-only. Model B has no published forecast.

Land surface temperature is not air temperature and is not a health-risk index. Missing observations are never replaced with zero or interpreted as non-hotspots. Annual 2025 is a one-year research result, not a completed multi-year hotspot claim.

## Use

Open `index.html` in a modern browser. The site is self-contained and requires no backend, database, Earth Engine session, or external JavaScript dependency.

## Data and attribution

See [NOTICE.md](NOTICE.md). The release contains compact derived display data only; it does not include raw satellite imagery, master datasets, credentials, runtime state, Historical Full artifacts, or blind-2026 data.

## Deployment

This repository is intended for static hosting. No install or build command is required.

