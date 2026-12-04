# Protected final test protocol (2026)

The registry is `configs/final_test_registry.json`; status is `PREPARED_NOT_EXPORTED`. Export and training remain unauthorized.

- The year 2026 is the protected final temporal test.
- Target fields matching `lst_*`, `target_*` and `hotspot_*` cannot be used for feature selection, imputer/scaler fitting, tuning, model selection, threshold calibration or ablation.
- Pre-lock technical QC is limited to schema, key uniqueness, ranges, missingness counts and checksums; it must not publish metrics.
- Final evaluation requires a model lock whose recorded SHA-256 matches the canonical final-test manifest.
- The manifest strategy hashes each immutable partition, sorts entries canonically and then hashes the manifest itself.
- `src.evaluation.protection.assert_target_access` fails closed on protected-target access; `verify_model_lock` verifies the registered manifest.

No 2026 export was started and no 2026 target was inspected during this work.

