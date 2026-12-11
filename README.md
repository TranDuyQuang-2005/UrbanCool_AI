# UrbanCool AI

## E-drive-first runtime policy

Storage revision approved 2026-12-04: rolling C depletion projection warns without blocking at C >= 15 GiB. Below 15 GiB it uses the existing sustained-drop and one-hour projection gate. C warning/safe/emergency levels remain 10/5/3 GiB and E minimum remains 20 GiB. Controlled paths, heartbeat, atomic writes and other gates stay active. This supersedes the older rolling-decline description below for C >= 15 GiB.

All controllable mutable storage must remain on `E:`. Before running Phase 18 Historical Full commands, load `scripts/set_urbancool_e_drive_env.ps1`; the runner launcher, reconciler, monitor, storage watcher, and their child processes do this automatically. The controlled runtime root is `E:\UrbanCool_AI\.runtime\phase18_historical_full`.

## Phase 18 Historical Full Stage 2 gate

The frozen 2,004-task manifest retains its original 4,000 EECU-s field and checksum. The user-authorized 10,000 EECU-s internal ceiling and the 325 EECU-s Stage 2 increment are applied through `reports/phase18_annual/historical_full_stage2_authorization.json`; they do not rewrite the manifest or reset accounting. `scripts/start_phase18_historical_full_runner.ps1` targets only the 72 Stage 2 tasks and limits remote concurrency to two through the canonical runner. It accepts either a fresh strict `PASS_QUOTA_VERIFIED`, or the separately pinned `historical_stage2_noncommercial_bounded_authorization.json` when Community Tier registration and the 540,000 EECU-s monthly quota are verified but current-month Monitoring usage remains unavailable because Billing is disabled. The latter path preserves strict quota status as unknown/locked, treats visible batch EECU only as a lower bound, stops on quota/restricted-mode evidence, and requires the first two Stage 2 tasks to reconcile and pass QC before any additional submission. Stage 3 remains locked.

The historical runner requires at least 20 GiB free on `E:`. Its storage watchdog samples `C:` every 20 seconds, warns below 10 GiB, safely pauses new submissions below 5 GiB, and uses an emergency pause below 3 GiB. At or above 15 GiB free on `C:`, depletion projection is warning-only; below 15 GiB, the canonical sustained-decline and one-hour risk gate applies. A one-off drop of at least 500 MiB is recorded as a warning. A confirmed controlled UrbanCool write to `C:` also stops submission. Runner and watcher share `configs/phase18_historical_storage_policy.json`. The watchdog does not delete data, change the pagefile, or cancel existing Earth Engine work. See `AGENTS.md` for the permanent project-wide policy.

## Historical Full reliability and recovery

The public source includes the reliability controls used by the canonical Historical Full runner. These controls are operational safeguards and do not constitute new scientific results:

- The runner preserves one logical task per physical export, explicit authorization scope, immutable runtime deadlines, atomic checkpoints, and fail-closed resource/quota gates.
- Read-only DNS/API/download probes use bounded retries. Export start operations are never retried automatically after an ambiguous or exhausted pre-submission read failure.
- The supervisor recovers only classified transient transport exits or stale quota evidence, after reconciliation and preflight. Recovery is bounded to three attempts with 60/120/300-second backoff; unknown, memory, deadline, quota-exhaustion, and authorization failures stop safely.
- The monitor discovers the active Stage 3 authorization/tranche from its signed local evidence, reports dynamic scope and checkpoint milestones, and exposes supervisor/watchdog freshness.
- Proactive quota refresh is read-only and does not query credentials, submit Earth Engine tasks, or rewrite quota/accounting state. Memory-headroom checks and exit classification are recorded as gates.

Runtime ledgers, task registries, checkpoints, raw/master data, blind 2026 data, credentials, logs, and caches are deliberately excluded from the public source snapshot. No claim of full-city scientific validation is made by these operational changes.

Urban surface-temperature analysis for HUIT Data Science Challenge 2026. The repository preserves the reproducible 5 km Stage 06 pilot and now separates two machine-learning tasks:

- Model A: same-period LST estimation from features observed in the same month.
- Model B: true t+1 LST forecasting from information available at the end of month t.

Current status: **`PILOT_COMPLETED / FULL_CITY_PENDING`**. The bundled data are 4,928 real pilot records (308 cells, January-April 2022-2025), not a post-merger full-city dataset. Model B is **`FORECASTING_IMPLEMENTED / NOT_YET_VALIDATED`** because May-December observations and a sufficiently large untouched temporal test are absent.

## Windows setup

```powershell
cd E:\UrbanCool_AI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,earth-engine]"
python scripts\check_environment.py
python -m pytest -q
```

Core packages are pinned in `pyproject.toml`; `requirements.txt` remains compatible with the original Stage 06 handoff.

## Reproduce the pilot

Verify bundled artifacts without retraining:

```powershell
python verify_stage06.py
```

Retrain Model A into an isolated output directory:

```powershell
python run_stage06.py `
  --input data\UrbanCool_2022_2025_Integrated_Audited.csv `
  --out results\stage06_reproduction
```

Build and evaluate the pilot t+1 pipeline:

```powershell
python scripts\train_forecasting.py
python scripts\evaluate_forecast_hotspots.py
```

The centralized settings are in `configs/project.json`; issue-time rules are in `configs/feature_availability.json`.

## Earth Engine

The two JavaScript files in `earth_engine/` are independent pilot workflows and must not be concatenated. Check Python access with:

```powershell
earthengine authenticate
python scripts\check_earth_engine.py --project urbancool-ai-huit-2026
```

No credentials belong in this repository. A successful syntax check is not evidence of Earth Engine runtime or export success.

## Key outputs

- Existing Model A manifest: `experiment_manifest.json`
- Model B manifest: `results/forecasting/forecast_manifest.json`
- Forecast hotspot metrics: `results/forecasting/forecast_hotspot_metrics.json`
- Earth Engine audit: `reports/earth_engine_audit.md`
- Exact phase status and commands: `reports/implementation_status.md`

## Scientific limits

- LST is land-surface temperature, not air temperature.
- Dynamic World mean class probability is not deterministic land-cover area fraction.
- The 72 persistent hotspot cells are observational screening candidates, not field-validated ground truth.
- No official/licensed 2025 post-merger HCMC boundary is bundled; full-city grid generation, exports, ranking and dashboard remain blocked on verified geometry and Earth Engine access.
