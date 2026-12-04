import json
import hashlib
from pathlib import Path

from scripts import run_phase18_source_forensic as forensic


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase18_annual"


def test_forensic_manifest_is_exactly_five_2025_targets_and_bounded():
    payload = json.loads((OUT / "source_forensic_manifest.json").read_text(encoding="utf-8"))
    actual = {(x["cell_id"], x["year"], x["month"]) for x in payload["tasks"]}
    assert actual == forensic.EXPECTED_TARGETS
    assert payload["logical_task_limit"] == 5
    assert payload["attempt_limit_per_task"] == 1
    assert payload["concurrency"] == 1
    assert payload["total_eecu_ceiling_s"] == 25.0
    assert payload["per_attempt_eecu_ceiling_s"] == 5.0
    assert all("ST_EMSD" in x["bands"] for x in payload["tasks"])
    assert all(x["year"] == 2025 for x in payload["tasks"])


def test_forensic_ledger_is_separate_from_completed_annual_registry():
    state = json.loads((OUT / "source_forensic_execution_state.json").read_text(encoding="utf-8"))
    annual = json.loads((OUT / "full_city_2025_execution_state.json").read_text(encoding="utf-8"))
    assert len(state["tasks"]) == 5
    assert annual["qc_completed"] == 520
    assert Path(forensic.STATE).name != "full_city_2025_execution_state.json"
    assert Path(forensic.USAGE).name != "full_city_2025_resource_usage.json"


def test_forensic_resource_accounting_counts_failed_attempts_once():
    state = {"tasks": [
        {"status": "QC_COMPLETED", "attempt_history": [{"remote_state": "COMPLETED", "batch_eecu_usage_seconds": 1.25}]},
        {"status": "FAILED_BLOCKED", "attempt_history": [{"remote_state": "FAILED", "batch_eecu_usage_seconds": 2.5}]},
    ]}
    usage = forensic.usage_summary(state)
    assert usage["attempts_submitted"] == 2
    assert usage["terminal_attempts"] == 2
    assert usage["cumulative_eecu_s"] == 3.75
    assert usage["remaining_eecu_s"] == 21.25


def test_forensic_source_has_no_asset_delete_or_blind_retry():
    source = (ROOT / "scripts" / "run_phase18_source_forensic.py").read_text(encoding="utf-8")
    assert "deleteAsset" not in source
    assert "MAX_ATTEMPTS = 1" in source
    assert "2026" not in {str(x["year"]) for x in json.loads((OUT / "source_forensic_manifest.json").read_text(encoding="utf-8"))["tasks"]}


def test_completed_forensic_execution_respects_attempt_and_resource_caps():
    state = json.loads((OUT / "source_forensic_execution_state.json").read_text(encoding="utf-8"))
    usage = json.loads((OUT / "source_forensic_resource_usage.json").read_text(encoding="utf-8"))
    assert state["status"] == "COMPLETE"
    assert len(state["tasks"]) == 5
    assert all(task["status"] == "QC_COMPLETED" for task in state["tasks"])
    assert all(task["attempts"] == 1 for task in state["tasks"])
    assert usage["attempts_submitted"] == 5
    assert usage["terminal_attempts"] == 5
    assert usage["missing_terminal_eecu_attempts"] == 0
    assert usage["cumulative_eecu_s"] <= usage["total_ceiling_eecu_s"] == 25.0
    assert usage["maximum_attempt_eecu_s"] <= usage["per_attempt_ceiling_eecu_s"] == 5.0


def test_completed_forensic_downloads_match_recorded_hashes_and_rows():
    state = json.loads((OUT / "source_forensic_execution_state.json").read_text(encoding="utf-8"))
    for task in state["tasks"]:
        path = ROOT / task["download_path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
        assert path.is_file()
        assert digest == task["download_sha256"]
        assert task["row_count"] > 0
