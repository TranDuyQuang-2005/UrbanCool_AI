from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "research_report_package"
ZIP_PATH = ROOT / "reports" / "UrbanCool_AI_Report_Evidence.zip"
SNAPSHOT_UTC = "2026-12-02T19:37:34.050826Z"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_text(relative: str, content: str) -> None:
    path = OUT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")


def copy_evidence(relative: str) -> None:
    source = ROOT / relative
    if not source.exists() or not source.is_file():
        raise FileNotFoundError(source)
    destination = OUT / "selected_source_evidence" / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


SELECTED_EVIDENCE = [
    "reports/implementation_status.md",
    "results/stage06_reproduction/Bao_cao_Stage06.md",
    "reports/phase10_validation_summary.json",
    "reports/phase11_tranche_validation.md",
    "reports/phase12_export_readiness.md",
    "reports/phase13_full_city_audit/phase13_full_city_audit.md",
    "reports/phase13_full_city_audit/audit_summary.json",
    "reports/phase14_data_preparation/phase14_data_preparation_report.md",
    "reports/phase14_data_preparation/readiness_summary.json",
    "reports/phase14_data_preparation/model_feature_contract.json",
    "reports/phase15_model_a/phase15_model_a_report.md",
    "reports/phase15_model_a/metrics.json",
    "reports/phase15_model_a/model_selection.json",
    "reports/phase16_model_a/phase16_model_a_report.md",
    "reports/phase16_model_a/tiered_model_evaluation.json",
    "reports/phase16_model_a/target_semantics_audit.json",
    "reports/phase17_data_recovery/final_experimental_report.md",
    "reports/phase17_data_recovery/independent_validation.json",
    "reports/phase17_data_recovery/landsat_lst_quality_contract.json",
    "reports/phase17_data_recovery/cross_source_consistency.csv",
    "reports/phase17_data_recovery/holdout_experiment/model_selection_report.json",
    "reports/phase17_data_recovery/holdout_experiment/relative_hotspot_gate.json",
    "reports/phase18_annual/phase18_annual_completion_report.md",
    "reports/phase18_annual/independent_annual_validation.json",
    "reports/phase18_annual/scientific_correctness_audit.md",
    "reports/phase18_annual/qa_candidate_contracts.json",
    "reports/phase18_annual/hotspot_support_audit.json",
    "reports/phase18_annual/model_a_research_summary.json",
    "reports/phase18_annual/historical_canary_report.md",
    "reports/phase18_annual/historical_post_stage1_audit_20261130.md",
    "reports/phase18_annual/historical_post_stage2_audit_20261201.md",
    "reports/phase18_annual/historical_stage3_post_tranche1_audit/post_tranche1_audit.md",
    "reports/phase18_annual/historical_stage3_post_tranche1_audit/post_tranche1_audit.json",
    "reports/phase18_annual/historical_stage3_acceleration_pilot/pilot_report.md",
    "reports/phase18_annual/historical_stage3_lineage_pilot/pilot_report.md",
    "reports/phase18_annual/historical_stage3_lineage_pilot/scientific_equivalence.json",
    "reports/phase18_parallel_development/final_parallel_development_report.md",
    "reports/phase18_parallel_development/implementation_audit_p1_p8.md",
    "reports/phase18_parallel_development/parallel_development_closure.md",
    "reports/phase18_parallel_development/model_b_readiness.json",
    "reports/phase18_parallel_development/model_b0_execution_protocol.json",
    "reports/phase18_parallel_development/terrain_acquisition_decision.json",
    "reports/phase18_parallel_development/annual_scientific_quality_summary.json",
    "reports/phase18_parallel_development/feature_provenance_registry.csv",
    "reports/phase18_parallel_development/feature_necessity_audit.csv",
    "reports/landcover_method_audit_2026-11-23/landcover_400_method_audit.csv",
    "reports/landcover_qc_final/landcover_qc_final_report.md",
    "reports/dynamic_world_validation/dynamic_world_validation_report.md",
    "reports/dynamic_world_validation/validation_summary.json",
    "results/forecasting/forecast_manifest.json",
    "results/forecasting/forecast_hotspot_metrics.json",
    "configs/phase13_source_registry.json",
    "configs/full_city_dataset_schema.json",
]


TABLE_COPIES = {
    "reports/phase18_parallel_development/data_dictionary.csv": "DATA_DICTIONARY.csv",
    "reports/phase18_parallel_development/database_data_dictionary.csv": "tables/DATABASE_DATA_DICTIONARY.csv",
    "reports/phase18_parallel_development/feature_provenance_registry.csv": "tables/FEATURE_PROVENANCE_REGISTRY.csv",
    "reports/phase14_data_preparation/feature_coverage.csv": "tables/PHASE14_FEATURE_COVERAGE.csv",
    "reports/phase15_model_a/metrics.csv": "tables/MODEL_A_PHASE15_METRICS.csv",
    "reports/phase16_model_a/monthly_model_metrics.csv": "tables/MODEL_A_PHASE16_MONTHLY_METRICS.csv",
    "reports/phase17_data_recovery/holdout_experiment/matched_calendar_model_metrics.csv": "tables/PHASE17_MATCHED_CALENDAR_METRICS.csv",
    "reports/phase18_annual/full_city_2025_missingness_audit.csv": "tables/ANNUAL_2025_MISSINGNESS.csv",
    "reports/phase18_annual/model_a_research_metrics.csv": "tables/ANNUAL_MODEL_A_RESEARCH_METRICS.csv",
    "reports/phase18_annual/historical_post_stage2_scientific_qc_20261201.csv": "tables/HISTORICAL_STAGE2_SCIENTIFIC_QC.csv",
    "reports/phase18_parallel_development/terrain_sensitivity_metrics.csv": "tables/TERRAIN_SENSITIVITY_METRICS.csv",
    "reports/phase18_parallel_development/annual_hotspot_transition_summary.csv": "tables/ANNUAL_HOTSPOT_SENSITIVITY_TRANSITIONS.csv",
    "reports/landcover_qc_final/final_qc_reviews.csv": "tables/LANDCOVER_QC_FINAL.csv",
}


FIGURE_COPIES = {
    "reports/phase14_data_preparation/charts/feature_coverage.png": "figures/phase14_feature_coverage.png",
    "results/phase15_model_a/actual_vs_predicted.png": "figures/phase15_actual_vs_predicted.png",
    "results/phase15_model_a/error_by_month.png": "figures/phase15_error_by_month.png",
    "reports/phase17_data_recovery/holdout_experiment/heldout_feature_ablation.png": "figures/phase17_heldout_ablation.png",
    "reports/phase17_data_recovery/holdout_experiment/monthly_hotspot_map.png": "figures/phase17_monthly_hotspot_map.png",
    "reports/phase18_annual/figures/observed_hotspot_support_2025.png": "figures/annual_2025_hotspot_support.png",
    "reports/phase18_annual/figures/observed_hotspot_uncertainty_2025.png": "figures/annual_2025_hotspot_uncertainty.png",
    "reports/phase18_annual/figures/observed_hotspot_202509_full_city.png": "figures/annual_2025_09_hotspot.png",
    "reports/phase18_annual/model_a_figures/model_a_actual_vs_predicted.png": "figures/annual_model_a_actual_vs_predicted.png",
    "reports/dynamic_world_validation/charts/per_class_metrics.png": "figures/dynamic_world_per_class_metrics.png",
    "reports/phase18_parallel_development/terrain_sample_distribution.png": "figures/terrain_sample_distribution.png",
    "reports/phase18_parallel_development/webgis_offline_edge.png": "figures/webgis_offline_edge.png",
}


ARCHITECTURE_COPIES = {
    "reports/phase18_parallel_development/database_erd.mmd": "architecture/database_erd.mmd",
    "reports/phase18_parallel_development/database_schema_proposal.sql": "architecture/database_schema_proposal.sql",
    "reports/phase18_parallel_development/database_migration_plan.md": "architecture/database_migration_plan.md",
    "reports/phase18_parallel_development/integrated_dataset_contract.json": "architecture/integrated_dataset_contract.json",
    "reports/phase18_parallel_development/webgis_readiness.json": "architecture/webgis_readiness.json",
}


def copy_map(mapping: dict[str, str]) -> None:
    for source_rel, destination_rel in mapping.items():
        source = ROOT / source_rel
        if not source.exists():
            raise FileNotFoundError(source)
        destination = OUT / destination_rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def evidence_location(path: str) -> str:
    suffix = Path(path).suffix.lower()
    return "whole artifact" if suffix in {".json", ".csv"} else "named section/table in artifact"


CLAIMS = [
    ("C001", "Project overview", "Canonical full-city grid contains 27,962 fixed-origin 500 m cells and 48 months for 2022-2025.", "grid_cells; months", "27962; 48", "cells; months", "full-city master", "PHASE14_MASTER", "reports/phase14_data_preparation/phase14_data_preparation_report.md", "VERIFIED", "Post-merger study boundary is project-authorized geometry, not claimed as an official licensed administrative boundary."),
    ("C002", "Dataset", "Phase 14 rebuilt the canonical 109-column master with complete cell-month key coverage.", "rows; columns; duplicates", "1342176; 109; 0", "rows; columns; duplicate keys", "2022-2025 master", "PHASE14_MASTER", "reports/phase14_data_preparation/phase14_data_preparation_report.md", "VERIFIED", "Phase 13's smaller master was stale and is superseded."),
    ("C003", "Target", "Observed Landsat LST exists for 1,157,877 master rows; 184,299 targets remain missing and were not imputed.", "observed; missing", "1157877; 184299", "cell-months", "Phase 14 master", "PHASE14_TARGET", "reports/phase14_data_preparation/readiness_summary.json", "VERIFIED_WITH_LIMITATIONS", "Clear-sky and QA selection bias remains."),
    ("C004", "Model A", "Phase 15 selected Ridge/A_EXTENDED by validation on common coverage.", "test MAE; RMSE; R2; n", "4.5139; 6.7135; 0.0616; 11308", "degC; degC; unitless; rows", "native A_EXTENDED test", "PHASE15_MODEL_A", "reports/phase15_model_a/phase15_model_a_report.md", "SUPERSEDED", "Controlled historical experiment; Phase 16/18 diagnostics supersede readiness and no operational promotion occurred."),
    ("C005", "Model A", "Phase 16 DW_CALENDAR diagnostic improved 2024-H1 validation metrics but remained data/feature limited.", "MAE; RMSE; R2; n", "2.6826; 3.8126; 0.5108; 164667", "degC; degC; unitless; rows", "2024-H1 validation", "PHASE16_MODEL_A", "reports/phase16_model_a/tiered_model_evaluation.json", "VERIFIED_WITH_LIMITATIONS", "Diagnostic, not final model selection; missing-target error is unobservable."),
    ("C006", "Phase 17", "Frozen S1_CORE heldout candidate did not meet absolute LST generalization requirements.", "MAE; RMSE; R2; bias; n", "6.6921; 7.9187; -0.4007; 5.8753; 510", "degC; degC; unitless; degC; rows", "2024 matched-calendar heldout", "PHASE17_HOLDOUT", "reports/phase17_data_recovery/holdout_experiment/model_selection_report.json", "VERIFIED_WITH_LIMITATIONS", "QA-seen/model-evaluation-heldout, not project-blind."),
    ("C007", "Hotspot", "Phase 17 monthly relative-hotspot ranking passed the frozen gate on common support.", "macro F1; macro Spearman; F1 gain", "0.5679; 0.5441; 0.1071", "unitless", "2024 Jan/Apr/Jul/Oct", "PHASE17_HOTSPOT", "reports/phase17_data_recovery/holdout_experiment/relative_hotspot_gate.json", "VERIFIED_WITH_LIMITATIONS", "July/October support only 9/12 rows; persistent validation underpowered."),
    ("C008", "Annual 2025", "Annual observed product has exactly 335,544 unique cell-month slots.", "rows; cells; months", "335544; 27962; 12", "rows; cells; months", "Annual 2025", "PHASE18_ANNUAL", "reports/phase18_annual/phase18_annual_completion_report.md", "VERIFIED", "Logical completeness does not mean every cell-month has valid LST."),
    ("C009", "Annual 2025", "Production qa_5 accepted 221,829 observations and retained 113,715 missing/insufficient-support targets.", "accepted; missing; coverage", "221829; 113715; 66.110", "cell-months; cell-months; percent", "Annual 2025", "PHASE18_ANNUAL", "reports/phase18_annual/phase18_annual_completion_report.md", "VERIFIED_WITH_LIMITATIONS", "No imputation; monthly coverage is highly uneven."),
    ("C010", "Annual validation", "Independent annual validation passed all recorded integrity checks.", "checks passed", "81/81", "checks", "Annual 2025 artifacts", "PHASE18_ANNUAL_VALIDATOR", "reports/phase18_annual/independent_annual_validation.json", "VERIFIED", "Artifact/protocol validity is not proof of external predictive accuracy."),
    ("C011", "Hotspot", "Observed Annual 2025 protocol produced 1,138 persistent relative-hotspot cells, 17,136 estimable cells and 10,826 not estimable.", "hotspot; estimable; not estimable", "1138; 17136; 10826", "cells", "Annual 2025", "PHASE18_ANNUAL_HOTSPOT", "reports/phase18_annual/hotspot_support_audit.json", "VERIFIED_WITH_LIMITATIONS", "One-year observed relative persistence only; not multi-year or health risk."),
    ("C012", "Model A", "Annual A4 adaptive reconstruction achieved MAE 1.6123 C on accepted gated predictions.", "MAE; RMSE; coverage; n", "1.6123; 2.3217; 38.628; 15082", "degC; degC; percent; rows", "masked evaluation scenarios", "PHASE18_ANNUAL_MODEL_A", "reports/phase18_annual/model_a_research_summary.json", "VERIFIED_WITH_LIMITATIONS", "Research-only; abstains on most masked evaluation rows and does not validate actual missing targets."),
    ("C013", "Model A", "A1 plus IDW residual was algebraically equivalent to direct IDW.", "max absolute difference", "2.132e-14", "degC", "51,659 matched predictions", "PHASE18_ANNUAL_MODEL_A", "reports/phase18_annual/phase18_annual_completion_report.md", "REJECTED", "No hybrid-outperformance claim is allowed."),
    ("C014", "Data quality", "Five Annual 2025 accepted LST values were flagged as suspected physical anomalies without clipping.", "suspected anomalies", "5", "cell-months", "Annual 2025 accepted observations", "PHASE18_FORENSIC", "reports/phase18_annual/scientific_correctness_audit.md", "VERIFIED_WITH_LIMITATIONS", "Not confirmed source defects; native-pixel follow-up was separately controlled."),
    ("C015", "Spatial support", "15,657 accepted Annual 2025 rows have below 10% vector-geometry support.", "support below 10 percent", "15657", "rows", "Annual 2025", "PHASE18_SUPPORT", "reports/phase18_annual/scientific_correctness_audit.md", "VERIFIED_WITH_LIMITATIONS", "Rasterized and vector area are different estimands."),
    ("C016", "Historical", "Historical canary completed 12 tasks and 6,000 rows.", "tasks; rows", "12; 6000", "tasks; rows", "2022-2024 canary", "P18_HIST_CANARY", "reports/phase18_annual/historical_canary_report.md", "VERIFIED", "Separate accounting from Historical Full."),
    ("C017", "Historical", "Historical Full Stage 1 and Stage 2 completed 108 tasks and 54,000 rows.", "tasks; rows", "108; 54000", "tasks; rows", "2022-2024 Historical Full", "P18_HIST_STAGE2", "reports/phase18_annual/historical_post_stage2_audit_20261201.md", "VERIFIED", "C1/C2 remain research sensitivity policies."),
    ("C018", "Historical", "Stage 3 tranche-1 completed 100/100 with independent QC across 103,962 rows.", "tasks; QC rows; EECU", "100; 103962; 140.868914", "tasks; rows; EECU-s", "Stage 3 tranche-1", "P18_HIST_STAGE3_T1", "reports/phase18_annual/historical_stage3_post_tranche1_audit/post_tranche1_audit.md", "VERIFIED", "Historical Full remained partial at 208/2004."),
    ("C019", "Historical", "At the frozen report snapshot, Historical Full had 208 QC-complete tasks, 1,794 pending tasks and 2 active operations.", "QC; pending; active", "208; 1794; 2", "tasks", "Historical Full snapshot", "P18_HIST_T2_SNAPSHOT", "selected_source_evidence/CURRENT_HISTORICAL_SNAPSHOT.json", "PRELIMINARY", "Point-in-time snapshot; tranche-2 continued independently afterward."),
    ("C020", "Resources", "Tranche-2 authorization covers 300 tasks with a 2,100 EECU-s incremental budget.", "authorized tasks; budget; projection", "300; 2100; 1892.886", "tasks; EECU-s; EECU-s", "Stage 3 tranche-2", "P18_HIST_T2_AUTH", "selected_source_evidence/CURRENT_HISTORICAL_SNAPSHOT.json", "PRELIMINARY", "Projection is conservative evidence, not final consumption."),
    ("C021", "Optimization", "The original grouped-export acceleration pilot failed scientific equivalence.", "new exports; equivalence", "1; FAIL", "exports; status", "Stage 3 grouping pilot", "P18_GROUPED_PILOT", "reports/phase18_annual/historical_stage3_acceleration_pilot/pilot_report.md", "REJECTED", "Changed scene lineage/counts despite key/numeric agreement elsewhere."),
    ("C022", "Optimization", "The lineage-preserving grouped pilot also failed full equivalence.", "exports; PASS; FAIL", "2; 1; 1", "exports", "Stage 3 lineage pilot", "P18_LINEAGE_PILOT", "reports/phase18_annual/historical_stage3_lineage_pilot/pilot_report.md", "REJECTED", "Geometry/support mismatches; not adopted for production."),
    ("C023", "Land cover", "The QC set contains 400 samples: 397 with imagery, 389 visually confirmed labels, 8 unresolved and 3 pending reference.", "samples; imagery; confirmed; unresolved; missing", "400; 397; 389; 8; 3", "samples", "land-cover QC", "LANDCOVER_QC_FINAL", "reports/landcover_qc_final/landcover_qc_final_report.md", "VERIFIED_WITH_LIMITATIONS", "Visual confirmation; area_measured=NO and not independent sensor ground truth."),
    ("C024", "Model B", "Model B strict-as-of B1/B2 has zero verified eligible pairs.", "verified pairs", "0", "pairs", "full master", "MODEL_B_READINESS", "reports/phase18_parallel_development/model_b_readiness.json", "BLOCKED", "Publication/ingestion evidence missing."),
    ("C025", "Model B", "B0 has 261,766 label-bearing candidate pairs but was not trained.", "candidate pairs", "261766", "pairs", "retrospective baseline candidates", "MODEL_B_B0", "reports/phase18_parallel_development/model_b0_execution_protocol.json", "IMPLEMENTED_NOT_VALIDATED", "Protocol-ready only; historical label availability not strict-as-of verified."),
    ("C026", "Model B pilot", "Legacy 5-km t+1 pilot reported test MAE 1.598 C over 47 rows.", "MAE; RMSE; R2; n", "1.5984; 2.1194; 0.4135; 47", "degC; degC; unitless; rows", "Jan-Apr 5-km pilot", "LEGACY_MODEL_B", "results/forecasting/forecast_manifest.json", "PRELIMINARY", "Too small and incomplete for a validated continuous forecasting system."),
    ("C027", "Terrain", "Terrain coverage exists for 1,377 cells across only 50/546 spatial blocks.", "cells; blocks; block coverage", "1377; 50/546; 0.0916", "cells; blocks; fraction", "terrain sensitivity sample", "P18_TERRAIN", "reports/phase18_parallel_development/terrain_acquisition_decision.json", "VERIFIED_WITH_LIMITATIONS", "Not representative of full study area; acquisition remains unapproved."),
    ("C028", "Engineering", "Canonical scheduler regression passed after removing repeated QC of terminal tasks.", "regression status", "PASS", "status", "Stage 3 scheduler", "P18_SCHEDULER", "reports/phase18_annual/historical_stage3_post_tranche1_audit/post_tranche1_audit.md", "VERIFIED", "Engineering result; not a scientific accuracy metric."),
]


CURRENT_SNAPSHOT = {
    "captured_at_utc": SNAPSHOT_UTC,
    "source_state_updated_at_utc": "2026-12-02T19:37:11.416691+00:00",
    "status": "CANONICAL_STAGE3_TRANCHE2_RUNNING",
    "historical_full": {"total": 2004, "qc_completed": 208, "pending": 1794, "remote_active": 2},
    "stages": {
        "1": {"total": 36, "qc_completed": 36},
        "2": {"total": 72, "qc_completed": 72},
        "3": {"total": 1896, "qc_completed": 100, "pending": 1794, "active": 2},
    },
    "stage3_tranche2": {
        "authorization_sha256": "72F6361BB4695D0FD7BBCD6EAF1F787CB2A9483560B5B1FA562E62598FFE4E87",
        "authorized_tasks": 300,
        "qc_completed_authorized_tasks": 0,
        "active_authorized_tasks": 2,
        "incremental_budget_eecu_s": 2100.0,
        "projected_tranche_eecu_s": 1892.8864002227783,
        "effective_internal_total_budget_eecu_s": 15000.0,
        "full_run_conservative_projection_all_evidence_eecu_s": 11642.007583081722,
    },
    "note": "Point-in-time local snapshot. The independently running canonical runner was not polled again for this package.",
}


DOCS = {
"00_README.md": f"""
# UrbanCool AI — research report evidence package

Snapshot: **{SNAPSHOT_UTC}**. This package condenses verified project evidence through Phase 18, Parallel Development P1–P8, Stage 3 tranche-1 completion and a point-in-time tranche-2 snapshot. It is designed so a report author can work without repository-wide access.

## Evidence rules

- `CLAIM_EVIDENCE.csv` is the quantitative claim registry. Status and limitations must travel with every number.
- `selected_source_evidence/` contains byte-identical selected artifacts; `evidence_manifest.json` records hashes.
- Annual 2025 observed products are complete with real missingness. Historical 2022–2024 integration is **in progress**, so no final multi-year hotspot result is claimed.
- Model A is research-only; Model B B1/B2 strict-as-of is blocked; blind 2026 remains sealed.
- LST is land-surface temperature, not air temperature or human heat exposure.
- Dynamic World probabilities are covariates, not ground truth or deterministic area fractions.

## Suggested report structure

Use `15_REPORT_UPDATE_RECOMMENDATIONS.md` to map this package to Phần I–III, four scientific chapters, references and appendices. Start with `01_PROJECT_OVERVIEW.md`, then consult evidence and conflicts before inserting metrics.
""",
"01_PROJECT_OVERVIEW.md": """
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
""",
"02_RESEARCH_TIMELINE.md": """
# Research timeline: Phase 1–18 and P1–P8

| Phase | Purpose and evidence | Current interpretation |
|---|---|---|
| 1–5 | Early project setup, source exploration, grid/QC/model scaffolding; surviving evidence is consolidated in Stage 06 and root validation reports. | Historical foundation; individual phase claims are not reconstructed where direct artifacts are absent. |
| 6 | Real 5-km pilot: 4,928 rows, 308 cells, Jan–Apr 2022–2025; Model A and hotspot prototypes. | Verified pilot only; not full-city. |
| 7–9 | Productization and forecasting scaffolding leading to Phase 10 source-validation contracts. | Superseded by later full-city contracts; retain only reproducibility context. |
| 10 | Twelve-cell/three-period source validation, fallback and null semantics. | Sample-level PASS, not scale evidence. |
| 11 | Controlled 1,066-cell Jan–Mar 2024 tranche; 12 canonical tasks. | Sample verified; retry/geometry defects discovered. |
| 12 | Apr–Jun expansion and limited core wave; 6,396 merged rows. | Controlled expansion complete; full city still pending. |
| 13 | Full-city acquisition/recovery and physical partition audit. | 1,342,176-row source store verified; stale master identified. |
| 14 | Streaming rebuild/promotion of the 109-column master; frozen feature contracts and splits. | Canonical dataset preparation PASS_WITH_WARNINGS. |
| 15 | Controlled Model A algorithm screen and ablations. | Valid historical experiment; selected result not operational. |
| 16 | Root-cause analysis, calendar features, tiered routing and target semantics. | DATA_FEATURE_LIMITATION; diagnostics supersede Phase 15 readiness. |
| 17 | Multisource pilot, forensic QA, matched-calendar holdout and hotspot ranking. | Absolute LST limitation remains; relative ranking promising but under-supported. |
| 18 Annual | Full 2025 observed reference, one-year hotspot, scientific-correctness recovery and Model A research. | Annual observation complete; models research-only. |
| 18 Historical | Canary, Stage 1/2 and Stage 3 acquisition of 2022–2024. | In progress at package snapshot; final integrated dataset unavailable. |

## Parallel Development P1–P8

| Workstream | Deliverable | Status |
|---|---|---|
| P1 | Integration adapters/contracts | Implemented and locally tested; final history blocked. |
| P2 | Provenance/availability registry | Partial; publication/ingestion evidence incomplete. |
| P3 | Annual hotspot plus proposed multi-year protocol | Annual verified; multi-year blocked. |
| P4 | Model A protocol/leakage guards | Design ready; no new production model. |
| P5 | Model B0/B1/B2 separation | B0 design ready; B1/B2 blocked. |
| P6 | Local database/API contracts | Design/synthetic-test only; no production migration. |
| P7 | Offline Annual 2025 WebGIS | Verified local demo. |
| P8 | Claim registry/report linkage | Partial until Historical Full completes. |
""",
"03_DATASET_AND_DATABASE.md": """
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
""",
"04_RESEARCH_METHODOLOGY.md": """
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
""",
"05_DATA_QUALITY_RESULTS.md": """
# Data-quality and experimental data results

## Canonical master

Phase 14 verified 1,342,176 rows, 27,962 cells, 48 months and zero duplicate keys. Observed LST is available for 1,157,877 rows; 184,299 remain null. Dynamic World-complete A_WITH_DW eligibility is 1,023,671 rows, while low-coverage A_EXTENDED eligibility is 46,565.

## Annual 2025

Annual 2025 has 335,544 logical slots and 66.110% qa_5 coverage. Monthly coverage ranges from 16.372% (September) to 99.095% (December), demonstrating why logical completion and valid target coverage must not be conflated. Five extreme accepted values remain suspected anomalies; 15,657 accepted rows have below 10% vector support. No values were clipped or imputed.

## Historical evidence

Historical canary contributes 6,000 rows. Stage 1/2 contribute 54,000 rows with C0/C1/C2 coverage 0.7627/0.7612/0.7611, zero area-nesting violations and three all-null normalized tasks. Stage 3 tranche-1 completed 100 tasks; Historical Full was 208/2,004 at the package snapshot. Final multi-year coverage statistics must wait for completion.

## Cross-source interpretation

MODIS and ERA5 comparisons are consistency diagnostics only because spatial support and acquisition timing differ. Dynamic World and the 400-sample visual QC cannot be treated as mutually independent ground truth.
""",
"06_HOTSPOT_RESULTS.md": """
# Persistent hotspot results

The primary Annual 2025 product is observation-only. Monthly thresholds are computed separately on observed qa_5 support; no model-filled LST is used. Of 27,962 cells, 17,136 meet persistence-support requirements, 10,826 are `NOT_ESTIMABLE`, and 1,138 satisfy the one-year relative persistence rule.

Support sensitivity is reported separately. The canonical S0 result remains 1,138 cells; stricter support definitions change eligible/reference populations and remain research-only. The Phase 17 heldout relative-ranking gate passed, but July and October support was only 9 and 12 rows, preventing a reliable persistent-hotspot evaluation.

This output is neither a multi-year persistence product nor a heat-health risk map. Missing cells are not classified as non-hotspot. Figures in `figures/` show monthly relative-hotspot support and uncertainty.
""",
"07_MODEL_A_RESULTS.md": """
# Model A results

## Controlled experiments

Phase 15 screened mean/climatology, Ridge, Random Forest, LightGBM, XGBoost and CatBoost under locked contracts. Ridge/A_EXTENDED was selected by validation on common coverage; native test MAE/RMSE/R² were 4.514/6.714/0.062 over 11,308 rows. Strong residual spatial autocorrelation and low extended-feature coverage prevented operational promotion.

Phase 16 found missing calendar features and target-support sensitivity. Its DW_CALENDAR diagnostic achieved 2024-H1 MAE 2.683 and R² 0.511, but the project decision remained `DATA_FEATURE_LIMITATION`.

Phase 17 matched-calendar heldout evaluation produced S1_CORE MAE 6.692, RMSE 7.919 and R² −0.401 over 510 rows. It showed that prior spatial CV did not generalize temporally; no checkpoint was promoted.

## Annual reconstruction research

Annual A4 adaptive reconstruction achieved MAE 1.612 and RMSE 2.322 on 15,082 accepted gated predictions, covering 38.628% of 39,044 masked evaluation rows. Sparse and near-zero support scenarios abstained completely. This is a masked reconstruction experiment, not validation on the 113,715 actually missing Annual targets.

A1 selected a train-mean baseline; therefore A1+IDW-residual is numerically equivalent to direct IDW. Any hybrid-superiority claim is rejected. All Model A results remain research-only.
""",
"08_MODEL_B_RESULTS.md": """
# Model B results

Model B is defined as true t+1 LST forecasting using information available by the end of month t. The legacy 5-km pilot used 716/579/47 train/validation/test pairs and reported test MAE 1.598 C, but only Jan–Apr data were available; this is preliminary, not a continuous forecasting validation.

The full-city Phase 14 retrospective contract contains 968,202 B_CORE eligible pairs, but zero pairs have complete strict-as-of publication/ingestion verification. Parallel Development identifies 261,766 label-bearing B0 candidates and a rolling-origin calendar/climatology protocol, but training was not executed.

Current status: B0 design ready but unvalidated; B1/B2 strict-as-of blocked. WorldPop R2025A, same-month reanalysis and unpinned source availability cannot be retroactively treated as information known at issue time.
""",
"09_SCIENTIFIC_SENSITIVITY.md": """
# Scientific forensic and sensitivity evidence

- LST forensic: five accepted Annual values are suspected anomalies; none was clipped. Official-invalid DN and ST_QA-zero are examined through C0–C4 candidate contracts.
- Spatial support: raster pixel support and vector intersection area are different estimands; ratios above one are not automatically errors.
- Support thresholds: Annual hotspot S0 is canonical; stricter S1–S3 variants are research-only and transition/Jaccard tables are included.
- Terrain: 1,377 cells and 50/546 spatial blocks are insufficiently representative (max |SMD| 0.837; categorical TVD 0.974).
- Dynamic World: agreement evidence is limited and not independent area-measured truth. The 389 confirmed land-cover labels were visual, `area_measured=NO`.
- Grouped exports: both original and lineage-preserving grouping pilots failed hard scientific-equivalence gates and were rejected.
""",
"10_SYSTEM_ARCHITECTURE_WEBGIS.md": """
# System architecture and WebGIS

The implemented research architecture separates Earth Engine acquisition, immutable raw/normalized artifacts, local QC/reconciliation, analytical integration and presentation. Durable intent, remote-operation identity, checksum validation, resource accounting and atomic checkpoint writes make long executions resumable without duplicate exports.

The local database design separates observations, source scenes, model outputs and hotspot products. SQL/ERD files are proposals only; production PostgreSQL/PostGIS was not modified. API contracts and adapters were locally/synthetically tested, not deployed.

The offline Annual 2025 WebGIS uses twelve real monthly shards, displays missingness/QA/provenance and the observed annual hotspot layer, and exposes corrected Model A research metrics. `figures/webgis_offline_edge.png` is the captured interface. Vercel production was not changed.
""",
"11_PARALLEL_DEVELOPMENT.md": """
# Parallel Development P1–P8

Parallel Development closed at the local preparation/evidence level. P1 created integration adapters but final integration waits for Historical Full. P2 made availability states explicit. P3 preserved the Annual hotspot and proposed, but did not execute, multi-year logic. P4 supplied Model A safeguards. P5 separated an executable-design B0 baseline from blocked B1/B2. P6 supplied database/API proposals. P7 delivered a verified offline Annual demo. P8 linked current evidence but cannot finalize multi-year claims.

Feature Recovery Optimization reduced a proposed 5,488-row acquisition plan to a minimal 54-task DEM/slope plan, but no canary was authorized. Sentinel-1/2 expansion and unpinned LCZ were rejected as insufficiently justified. Terrain sensitivity shows possible local value but not citywide representativeness.
""",
"12_PERFORMANCE_AND_REPRODUCIBILITY.md": """
# Performance, engineering and reproducibility

Canonical execution records task identity, attempt history, EECU, checksums, QC and remote state. Stage 1/2 evidence had mean 1.305, median 0.937 and maximum 6.133 EECU-s per task. Stage 3 tranche-1 used 140.869/750 EECU-s; the frozen full-run conservative projection at the package snapshot was 11,642.008/15,000 EECU-s including non-historical pilot evidence.

The scheduler was corrected so terminal QC-complete artifacts are not re-downloaded/revalidated on every loop. Independent explicit revalidation remains available. The post-tranche audit passed remote reconciliation, scientific QC and regression.

All controlled mutable paths use E-drive-first storage. The watchdog preserves remote work and pauses new submission only on absolute disk limits, sustained depletion risk or controlled writes to C:. Reproducibility artifacts include feature contracts, manifests, random seeds, split rules, hashes and independent validators.
""",
"13_CURRENT_PROJECT_STATUS.md": f"""
# Current project status

Frozen snapshot: **{SNAPSHOT_UTC}**.

| Component | Status |
|---|---|
| Phase 14 master | VERIFIED, 1,342,176 × 109 |
| Annual 2025 observed LST | COMPLETE_WITH_REAL_MISSINGNESS |
| Annual hotspot | COMPLETE one-year observed product |
| Historical canary | 12/12 complete |
| Historical Full | 208/2,004 QC-complete; Stage 3 tranche-2 running independently |
| Model A | RESEARCH_ONLY_NOT_OPERATIONAL |
| Model B B0 | DESIGN_READY_NOT_TRAINED |
| Model B B1/B2 | BLOCKED, zero strict-as-of pairs |
| Offline WebGIS | VERIFIED_ANNUAL_DEMO |
| PostgreSQL/Vercel | not changed/deployed by research workstream |
| Blind 2026 | untouched |
| Phase 19 | not started |

The current runner snapshot is point-in-time only; no later progress is inferred in this package.
""",
"14_RESEARCH_LIMITATIONS.md": """
# Research limitations

1. Landsat LST samples clear-sky/QA-valid surfaces and is not air temperature or direct exposure.
2. Annual observation coverage is 66.11% overall and strongly seasonal; missingness is informative.
3. Phase 14/15 model support differs across feature groups; native-coverage metrics cannot be ranked directly.
4. Model A residuals retain strong spatial structure and actual missing-target accuracy is unobservable.
5. Model B lacks strict-as-of publication/ingestion evidence.
6. Terrain and LCZ coverage are sparse and spatially selected.
7. Dynamic World and visual land-cover QC are not independent area-measured ground truth.
8. Annual hotspot persistence is one-year and conditional on observed support.
9. Historical Full is incomplete at snapshot; multi-year hotspot conclusions are premature.
10. The authorized study boundary is not presented here as a legally authoritative post-merger boundary.
11. Grouped-export optimizations failed exact scientific-equivalence gates.
12. No causal cooling effect, intervention benefit or health-risk reduction is established.
""",
"15_REPORT_UPDATE_RECOMMENDATIONS.md": """
# Recommendations for updating the HUIT scientific report

## Phần I — Mở đầu

Replace pilot-only scale statements with the verified 27,962-cell grid and clearly distinguish completed Annual 2025 work from in-progress Historical Full. State research questions as observation, reconstruction and forecasting questions—not as already achieved operational predictions.

## Phần II — Nội dung

### Chương 1: Cơ sở lý thuyết
Explain LST versus air temperature, Landsat QA, relative hotspots, missingness mechanisms, spatial support and strict-as-of forecasting.

### Chương 2: Mô hình và phương pháp
Use the actual ST_B10 equation, qa_5/C0–C4 hierarchy, 500 m pixel-area aggregation, frozen feature contracts, temporal/spatial splits and abstention rules. Include the data architecture/ERD as a proposed design.

### Chương 3: Thực nghiệm và thảo luận
Lead with Annual 2025 observation coverage and hotspot support. Present Phase 15/16/17/A4 results as separate experiments with their denominators. Discuss rejected grouped exports and evidence conflicts. Do not yet report final 2022–2025 multi-year results.

### Chương 4: Thiết kế sản phẩm
Describe the offline Annual WebGIS and local API/database contracts. Mark production deployment, PostgreSQL migration and forecasting integration as incomplete.

## Phần III — Kết luận

Conclude that the strongest completed contribution is a traceable observation/QC/hotspot evidence system and research prototype, not an operational forecasting service. Future work: finish Historical Full, perform final integration/validation, acquire representative terrain only if approved, and repair strict-as-of provenance before Model B.

## Appendices

Attach claim-evidence registry, data dictionary, QA contracts, split/model tables, hotspot thresholds, limitations, secret-scan result and evidence manifest.
""",
"REFERENCES.md": """
# References and source identifiers

## Provider documentation used by project artifacts

1. USGS. *Landsat 8–9 Collection 2 Level-2 Science Product Guide*. Cited by the frozen Landsat quality contract.
2. Google Earth Engine Data Catalog: `LANDSAT/LC08/C02/T1_L2` and `LANDSAT/LC09/C02/T1_L2`.
3. Google Earth Engine Data Catalog: `GOOGLE/DYNAMICWORLD/V1`.
4. Copernicus/ECMWF: `ECMWF/ERA5_LAND/MONTHLY_AGGR`; ERA5 global hourly fallback.
5. WorldPop: `WorldPop/GP/100m/R2025A/v1/pop`.
6. Copernicus DEM GLO-30: `COPERNICUS/DEM/GLO30_2024_1`.
7. RUB/RUBCLIM Global LCZ map, nominal 2018 context.
8. OpenStreetMap contributors and Geofabrik GmbH, Vietnam snapshot 2024-01-01, ODbL 1.0.

## Project evidence

Canonical project reports copied under `selected_source_evidence/` are the authoritative sources for numerical claims. Provider URLs should be checked at final publication, while dataset identifiers and project hashes are frozen here.
""",
"EVIDENCE_CONFLICTS.md": """
# Evidence conflicts and supersession decisions

| Conflict | Resolution |
|---|---|
| Phase 13 master had 31,161 rows while physical partitions had 1,342,176. | Phase 14 streaming rebuild is canonical; Phase 13 master status is superseded. |
| Root README still describes a 4,928-row pilot/current pending state. | Treat as legacy onboarding text; Phase 14/18 reports govern current research status. |
| Phase 15 selected Ridge/A_EXTENDED, Phase 16 selected a different diagnostic route, and Annual Phase 18 reports adaptive reconstruction. | These use different supports/tasks and must be reported separately; none is an operational final model. |
| Phase 17 said Phase 18 had not started; Annual 2025 is now complete. | Phase 17 statement is historically correct at generation time but superseded for current status. |
| Annual completion report said historical work was roadmap-only; Historical Full later executed. | Superseded by post-Stage-1/2/tranche-1 and current snapshot evidence. |
| Parallel-development snapshots recorded 115 or 183 Historical tasks; package snapshot records 208 plus active tranche-2 work. | Keep earlier snapshots for provenance; use the frozen package snapshot for current status only. |
| Phase 15 native metrics and common-coverage metrics can imply different rankings. | Never compare feature groups on different test supports; use the stated common-coverage contract. |
| 389 land-cover labels are marked human visual confirmed, while no area-measured independent labels exist. | Report confirmation status and `area_measured=NO`; do not call them independent ground truth. |
| Grouped export showed apparent cost/runtime gains but failed lineage; lineage-preserving pilot partly passed then failed geometry/support. | Both optimizations are rejected for production despite isolated performance signals. |
| Strict quota monthly usage is unavailable without Billing while bounded Community authorization is valid. | Preserve strict status as UNKNOWN; do not claim measured remaining monthly quota. |
""",
}


def build_claim_registry() -> None:
    fields = [
        "claim_id", "report_section", "research_claim", "metric_name", "metric_value",
        "unit", "dataset_scope", "experiment_id", "evidence_file", "evidence_location",
        "evidence_timestamp", "evidence_sha256", "status", "limitations",
    ]
    rows = []
    for claim in CLAIMS:
        (claim_id, section, text, metric, value, unit, scope, experiment, evidence, status, limit) = claim
        if evidence.startswith("selected_source_evidence/"):
            package_path = OUT / evidence
            evidence_file = evidence
        else:
            source = ROOT / evidence
            package_path = OUT / "selected_source_evidence" / evidence
            evidence_file = f"selected_source_evidence/{evidence}"
            if not source.exists():
                raise FileNotFoundError(source)
        timestamp = datetime.fromtimestamp(package_path.stat().st_mtime, timezone.utc).isoformat()
        rows.append({
            "claim_id": claim_id, "report_section": section, "research_claim": text,
            "metric_name": metric, "metric_value": value, "unit": unit,
            "dataset_scope": scope, "experiment_id": experiment,
            "evidence_file": evidence_file, "evidence_location": evidence_location(evidence_file),
            "evidence_timestamp": timestamp, "evidence_sha256": sha256(package_path),
            "status": status, "limitations": limit,
        })
    path = OUT / "CLAIM_EVIDENCE.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def secret_scan() -> dict:
    suspicious_names = re.compile(r"(^|[._-])(\.env|credentials?|secrets?|private[_-]?key|access[_-]?token|refresh[_-]?token)([._-]|$)", re.I)
    patterns = {
        "private_key": re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        "google_api_key": re.compile(rb"AIza[0-9A-Za-z_-]{30,}"),
        "oauth_access_token": re.compile(rb"ya29\.[0-9A-Za-z_-]{20,}"),
        "json_refresh_token": re.compile(rb'"refresh_token"\s*:\s*"[^"\s]{8,}"', re.I),
        "json_client_secret": re.compile(rb'"client_secret"\s*:\s*"[^"\s]{8,}"', re.I),
        "postgres_password_uri": re.compile(rb"postgres(?:ql)?://[^\s:/]+:[^\s@]+@", re.I),
    }
    findings = []
    scanned = 0
    for path in OUT.rglob("*"):
        if not path.is_file() or path.name == "SECRET_SCAN.json":
            continue
        rel = path.relative_to(OUT).as_posix()
        scanned += 1
        if suspicious_names.search(path.name):
            findings.append({"file": rel, "type": "suspicious_filename"})
        data = path.read_bytes()
        for name, pattern in patterns.items():
            if pattern.search(data):
                findings.append({"file": rel, "type": name})
    return {
        "status": "PASS" if not findings else "FAIL",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "files_scanned": scanned,
        "findings": findings,
        "excluded_by_design": [".env", "credentials", "tokens", "private keys", "raw imagery", "large master tables", ".venv", "cache", "node_modules", ".git"],
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for directory in ("tables", "figures", "architecture", "selected_source_evidence"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)

    for relative in SELECTED_EVIDENCE:
        copy_evidence(relative)
    write_text("selected_source_evidence/CURRENT_HISTORICAL_SNAPSHOT.json", json.dumps(CURRENT_SNAPSHOT, indent=2, ensure_ascii=False))
    copy_map(TABLE_COPIES)
    copy_map(FIGURE_COPIES)
    copy_map(ARCHITECTURE_COPIES)
    for relative, content in DOCS.items():
        write_text(relative, content)
    build_claim_registry()

    members = sorted(path.relative_to(OUT).as_posix() for path in OUT.rglob("*") if path.is_file())
    write_text("ZIP_CONTENTS.txt", "\n".join(members + ["evidence_manifest.json", "SECRET_SCAN.json", "PACKAGE_VALIDATION.json"]))
    scan = secret_scan()
    write_text("SECRET_SCAN.json", json.dumps(scan, indent=2, ensure_ascii=False))
    if scan["status"] != "PASS":
        raise RuntimeError(f"Secret scan failed: {scan['findings']}")

    required_markdown = [
        "00_README.md",
        "01_PROJECT_OVERVIEW.md",
        "02_RESEARCH_TIMELINE.md",
        "03_DATASET_AND_DATABASE.md",
        "04_RESEARCH_METHODOLOGY.md",
        "05_DATA_QUALITY_RESULTS.md",
        "06_HOTSPOT_RESULTS.md",
        "07_MODEL_A_RESULTS.md",
        "08_MODEL_B_RESULTS.md",
        "09_SCIENTIFIC_SENSITIVITY.md",
        "10_SYSTEM_ARCHITECTURE_WEBGIS.md",
        "11_PARALLEL_DEVELOPMENT.md",
        "12_PERFORMANCE_AND_REPRODUCIBILITY.md",
        "13_CURRENT_PROJECT_STATUS.md",
        "14_RESEARCH_LIMITATIONS.md",
        "15_REPORT_UPDATE_RECOMMENDATIONS.md",
    ]
    required_markdown_present = all((OUT / name).exists() for name in required_markdown)
    validation = {
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_utc": SNAPSHOT_UTC,
        "required_markdown_present": required_markdown_present,
        "required_markdown_count": len(required_markdown),
        "claim_count": len(CLAIMS),
        "data_dictionary_rows": sum(1 for _ in (OUT / "DATA_DICTIONARY.csv").open(encoding="utf-8-sig")) - 1,
        "secret_scan": "PASS",
        "pipeline_mutated": False,
        "earth_engine_submissions": 0,
        "runner_polled_continuously": False,
    }
    if not required_markdown_present:
        validation["status"] = "FAIL"
    write_text("PACKAGE_VALIDATION.json", json.dumps(validation, indent=2, ensure_ascii=False))

    manifest_entries = []
    for path in sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "evidence_manifest.json"):
        manifest_entries.append({
            "path": path.relative_to(OUT).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    evidence_manifest = {
        "package": "UrbanCool AI Research Report Evidence",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_utc": SNAPSHOT_UTC,
        "phase_scope": "Phase 1-18; Parallel Development P1-P8; Historical Full Stage 3 tranche-2 point-in-time snapshot",
        "artifact_count_excluding_manifest": len(manifest_entries),
        "artifacts": manifest_entries,
    }
    write_text("evidence_manifest.json", json.dumps(evidence_manifest, indent=2, ensure_ascii=False))

    temporary_zip = ZIP_PATH.with_suffix(".zip.tmp")
    if temporary_zip.exists():
        temporary_zip.unlink()
    with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(p for p in OUT.rglob("*") if p.is_file()):
            archive.write(path, Path("research_report_package") / path.relative_to(OUT))

    with zipfile.ZipFile(temporary_zip, "r") as archive:
        bad = archive.testzip()
        zip_members = archive.namelist()
    if bad is not None:
        raise RuntimeError(f"ZIP validation failed for member: {bad}")
    os.replace(temporary_zip, ZIP_PATH)
    sidecar = {
        "status": "PASS" if bad is None else "FAIL",
        "zip_path": str(ZIP_PATH),
        "size_bytes": ZIP_PATH.stat().st_size,
        "sha256": sha256(ZIP_PATH),
        "member_count": len(zip_members),
        "bad_member": bad,
        "members": zip_members,
        "secret_scan": scan,
    }
    sidecar_path = ZIP_PATH.with_suffix(".zip.manifest.json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: sidecar[k] for k in ("status", "zip_path", "size_bytes", "sha256", "member_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
