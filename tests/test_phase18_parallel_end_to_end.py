from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.parallel_development.annual_adapter import Annual2025Adapter
from src.parallel_development.integration import qc_completed_outputs


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_parallel_development"
WEB = OUT / "webgis_prototype"


def test_checksum_verification_can_be_explicitly_disabled(tmp_path: Path) -> None:
    payload = tmp_path / "task.csv"
    payload.write_text("a\n1\n", encoding="utf-8")
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_key": "x",
                        "status": "QC_COMPLETED",
                        "download_path": str(payload),
                        "download_sha256": "INTENTIONALLY_WRONG",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    outputs = qc_completed_outputs(registry, verify_checksums=False)
    assert [row["task_key"] for row in outputs] == ["x"]


def test_annual_adapter_preserves_full_month_and_missingness() -> None:
    adapter = Annual2025Adapter(ROOT)
    month = adapter.monthly_observations(9)
    assert len(month) == 27_962
    assert month["cell_id"].nunique() == 27_962
    assert set(month["month"]) == {9}
    assert month["accepted_observed_lst_c"].isna().any()
    assert month.loc[month["accepted_observed_lst_c"].isna(), "observed_status"].notna().all()


def test_annual_hotspot_denominator_keeps_not_estimable_explicit() -> None:
    hotspot = Annual2025Adapter(ROOT).annual_hotspots()
    assert len(hotspot) == 27_962
    assert "NOT_ESTIMABLE" in set(hotspot["status"])
    assert not hotspot.loc[
        hotspot["status"].eq("NOT_ESTIMABLE"), "persistent_relative_hotspot"
    ].fillna(False).any()


def test_model_b_readiness_separates_baseline_from_full_model() -> None:
    decision = json.loads((OUT / "model_b_recovery_decision.json").read_text(encoding="utf-8"))
    pairs = json.loads((OUT / "model_b_forecast_pair_eligibility.json").read_text(encoding="utf-8"))
    sets = pd.read_csv(OUT / "model_b_feature_set_readiness.csv")
    assert decision["decision"] == "BASELINE_READY_FULL_MODEL_BLOCKED"
    assert pairs["strict_verified_pairs"]["B0_BASELINE_DESIGN"] > 0
    assert pairs["strict_verified_pairs"]["B1_VERIFIED_LAGS"] == 0
    assert pairs["strict_verified_pairs"]["B2_VERIFIED_DYNAMIC"] == 0
    assert sets.set_index("feature_set").loc["B2", "status"] == "FULL_MODEL_BLOCKED"
    assert decision["historical_timestamps_fabricated"] is False


def test_feature_recovery_manifest_is_plan_only() -> None:
    plan = pd.read_csv(OUT / "feature_recovery_manifest_plan.csv")
    assert len(plan) == 5_488
    assert set(plan["status"]) == {"PLAN_ONLY_NOT_AUTHORIZED"}
    assert set(plan["source"]) == {
        "COPERNICUS_DEM_GLO30_2024_1",
        "LCZ_PINNED_VERSION_REQUIRED",
        "COPERNICUS_S1_GRD",
        "COPERNICUS_S2_SR_HARMONIZED",
    }


def test_offline_webgis_is_sharded_real_data() -> None:
    manifest = json.loads((WEB / "data" / "manifest.json").read_text(encoding="utf-8"))
    html = (WEB / "index.html").read_text(encoding="utf-8")
    app = (WEB / "app.js").read_text(encoding="utf-8")
    assert manifest["cell_count"] == 27_962
    assert len(manifest["months"]) == 12
    assert manifest["single_335544_row_json_created"] is False
    assert all((WEB / row["file"]).stat().st_size > 100_000 for row in manifest["months"])
    assert "RESEARCH_ONLY" in html
    assert "FULL MODEL BLOCKED" in html
    assert "forecast_c" not in app


def test_end_to_end_validation_and_scalability_scope_are_honest() -> None:
    validation = json.loads((OUT / "annual_2025_end_to_end_validation.json").read_text(encoding="utf-8"))
    benchmark = json.loads((OUT / "integration_scalability_benchmark.json").read_text(encoding="utf-8"))
    status = json.loads((OUT / "end_to_end_integration_status.json").read_text(encoding="utf-8"))
    assert validation["pass"] is True
    assert validation["checks_passed"] == validation["checks_total"]
    assert benchmark["annual_rows"] == 335_544
    assert benchmark["duplicate_keys"] == 0
    assert benchmark["full_1342176_row_final_integration_validated"] is False
    assert status["earth_engine_tasks_submitted"] == 0
    assert status["canonical_runner_modified"] is False
    assert status["blind_2026_accessed"] is False
