# Earth Engine Stage 01-05 audit

Date: 2026-11-22

## Verified offline

- `node --check` passes independently for both standalone JavaScript files.
- Landsat assets are Collection 2 Level 2 (`LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2`).
- LST conversion is `ST_B10 * 0.00341802 + 149.0 - 273.15`, yielding Celsius.
- `QA_PIXEL` bits 0-5 and nonzero `QA_RADSAT` pixels are masked.
- Dynamic World uses `GOOGLE/DYNAMICWORLD/V1`; mean probabilities are not deterministic area fractions.
- WorldPop uses `WorldPop/GP/100m/R2025A/v1/pop` and is aggregated with sum.
- Grid IDs use the un-clipped covering-grid centroid in EPSG:32648 before intersection.
- Annual exports target 308 x 4 = 1,232 rows; the bundled CSV has 4,928 unique keys.

## Runtime findings and limitations

- Both scripts are pilot-only; neither contains a verified post-merger boundary.
- Python Earth Engine probe returned `BLOCKED_AUTH`; no runtime/export success is claimed.
- Stage 05 `qc_pass` covers LST only. Combined Dynamic World QC is added downstream.
- The 30 m reduction scale is a distribution grid, not native Landsat thermal resolution.
- Stage 05 is reconstructed and has not been compared with a fresh EE export this session.

Authenticate, then retry:

```powershell
earthengine authenticate
python scripts/check_earth_engine.py --project urbancool-ai-huit-2026
```

Never copy credentials into this repository.
