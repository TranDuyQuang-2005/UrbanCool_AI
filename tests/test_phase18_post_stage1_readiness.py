from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_phase18_post_stage1_readiness.py"


def test_post_stage1_audit_is_read_only_for_earth_engine_and_execution_state():
    source = SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("Export.table", "export.start", "submit_one(", "run-stage2", "run-stage3", "deleteAsset"):
        assert forbidden not in source
    assert "STATE_PATH" in source and "read_json(STATE_PATH)" in source
    assert "atomic_text(STATE_PATH" not in source
    assert "atomic_text(REGISTRY_PATH" not in source


def test_post_stage1_audit_keeps_canary_accounting_separate():
    source = SCRIPT.read_text(encoding="utf-8")
    assert '"canary_not_added_to_historical_full_accounting": True' in source
    assert '"historical_full_terminal_eecu_s"' in source
    assert '"historical_canary_terminal_eecu_s"' in source


def test_stage2_recommendation_remains_bounded_and_stage3_locked():
    source = SCRIPT.read_text(encoding="utf-8")
    assert '"scope": "EXACTLY_72_STAGE2_TASKS_ONLY"' in source
    assert '"concurrency": 2' in source
    assert '"automatic_export_retry": False' in source
    assert '"stage3_remains_locked": True' in source


def test_arrow_validation_is_sequential_and_uses_e_runtime():
    source = SCRIPT.read_text(encoding="utf-8")
    assert '"SEQUENTIAL_ONE_CSV_AND_ONE_PARQUET_AT_A_TIME"' in source
    assert '.runtime" / "phase18_historical_full" / "audit_temp"' in source
    assert "TemporaryDirectory" in source
