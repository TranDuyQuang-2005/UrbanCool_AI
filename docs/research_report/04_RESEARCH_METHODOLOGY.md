# Research methodology

## Target transformation and QA

Landsat Collection 2 Level-2 surface temperature is converted as:

`LST_C = ST_B10_DN × 0.00341802 + 149.0 − 273.15`.

The production C0/`qa_5` mask requires QA_PIXEL bits 0–5 equal zero, QA_RADSAT equal zero, ST_B10 > 0, and scaled ST_QA ≤ 5 K. C1 additionally applies official valid/fill ranges; C2 requires positive ST_QA; C3/C4 apply research-only emissivity screens. C1/C2/C3/C4 are sensitivity policies and were not promoted over production `qa_5`.

## Aggregation

Source scenes are filtered to the authorized month and geometry. Per-pixel temporal aggregation preserves valid observations and source lineage. Monthly cell values use pixel-area-weighted valid support within the analysis polygon; padding outside the polygon is excluded. `valid_pixel_area_m2`, rasterized support and vector polygon area are distinct quantities. Missing/all-null output remains null with explicit reason flags.

## Features and splits

Phase 14 defines A_CORE (6), A_WITHOUT_DW (9), A_WITH_DW (18) and A_EXTENDED (21) features. Model A temporal splits are train 2022–2023, validation 2024 and test 2025, with deterministic spatial blocks. Preprocessing is fit on training data only. Feature comparisons use both native and common coverage.

Model B targets month t+1 at an issue cutoff of 23:59:59 UTC on the final day of month t. Retrospective pairs exist, but strict-as-of publication/ingestion evidence does not; therefore B1/B2 remain blocked.

## Hotspot semantics

Annual observed hotspots are top 10% within each month among qa_5-observed cells; ties are retained. Persistence requires at least 8 eligible months, at least 2 dry and 2 wet months, and hotspot frequency ≥0.50. Missing observations are excluded from the denominator and never encoded as non-hotspot.
