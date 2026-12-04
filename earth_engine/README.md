# UrbanCool AI – Earth Engine sources

## Two standalone scripts

| File | Purpose | Status |
|---|---|---|
| `UrbanCool_EarthEngine_Stage01_04.js` | 2024, Jan-Apr, 5 km pilot: Landsat 8/9, Dynamic World, 500 m grid, WorldPop, integrated exports | Existing Stage 01-04 file supplied previously; JavaScript syntax checked |
| `UrbanCool_EarthEngine_Stage05.js` | 2022-2025, Jan-Apr, same pilot grid: annual WorldPop, per-month QC, four annual batch CSV exports plus WorldPop and scene inventory | Reconstructed from the Stage 05 conversation code and optimized for per-year exports; JavaScript syntax checked, Earth Engine runtime must be checked |

**Do not execute or paste these files together.** Each contains its own top-level variables (`aoi`, `grid`, etc.).

Earth Engine Code Editor: https://code.earthengine.google.com/
Cloud project: `urbancool-ai-huit-2026`.

## Stage 05 run

1. Select the correct Cloud project in Code Editor.
2. Paste/upload the contents of `UrbanCool_EarthEngine_Stage05.js` as a new script.
3. Click **Run**; inspect scene counts and `Grid cells (expected 308)`.
4. Open **Tasks** and start the yearly exports **one at a time**; wait for completion.
5. Start the two auxiliary tasks if needed. Outputs go to Google Drive folder `UrbanCool_AI`.
6. Verify every annual CSV contains 1,232 rows; use composite key (`cell_id`, `year`, `month`) and compare historical totals/QC.

These scripts **only cover the 5 km pilot**, NOT the official full HCMC boundary after the 2025 merger. They provide a tested design/reference for the full-city extraction pipeline Codex must still build.

## Important safeguards

- The Stage 05 code was reconstructed, not recovered byte-for-byte from the owner's Earth Engine Code Editor. It preserves the prior methodology and changes the execution strategy to per-year export.
- Syntax validation with `node --check` checks JavaScript grammar, **not** Earth Engine computation or output equivalence.
- No credentials are included. For automation, Codex must authenticate Earth Engine independently (`ee.Initialize(project='urbancool-ai-huit-2026')`).
- The model-training code under the project root starts from exported CSVs; these scripts close the pilot raw-data extraction provenance gap but do not yet create a fully automatic end-to-end pipeline.
- The WorldPop `reduceRegions` combined reducer returns fields `sum` and `count` in the previously observed workflow; the AOI-level reducer may use prefixed keys (`population_sum`, `population_count`).
- The pilot uses a 30 m aggregation scale even though Dynamic World has 10 m native resolution and Landsat thermal data have coarser independent thermal information. Validate scientific appropriateness before full-city release.
