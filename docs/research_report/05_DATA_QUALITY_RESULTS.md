# Data-quality and experimental data results

## Canonical master

Phase 14 verified 1,342,176 rows, 27,962 cells, 48 months and zero duplicate keys. Observed LST is available for 1,157,877 rows; 184,299 remain null. Dynamic World-complete A_WITH_DW eligibility is 1,023,671 rows, while low-coverage A_EXTENDED eligibility is 46,565.

## Annual 2025

Annual 2025 has 335,544 logical slots and 66.110% qa_5 coverage. Monthly coverage ranges from 16.372% (September) to 99.095% (December), demonstrating why logical completion and valid target coverage must not be conflated. Five extreme accepted values remain suspected anomalies; 15,657 accepted rows have below 10% vector support. No values were clipped or imputed.

## Historical evidence

Historical canary contributes 6,000 rows. Stage 1/2 contribute 54,000 rows with C0/C1/C2 coverage 0.7627/0.7612/0.7611, zero area-nesting violations and three all-null normalized tasks. Stage 3 tranche-1 completed 100 tasks; Historical Full was 208/2,004 at the package snapshot. Final multi-year coverage statistics must wait for completion.

## Cross-source interpretation

MODIS and ERA5 comparisons are consistency diagnostics only because spatial support and acquisition timing differ. Dynamic World and the 400-sample visual QC cannot be treated as mutually independent ground truth.
