"""Validate the final QC baseline, audit invariants, and offline browsers."""
from __future__ import annotations

import html as html_module
import json
import re
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT / "UrbanCool_AI_Drafts_Review_Interactive" / "preview.html"
QC_JSON = ROOT / "reports" / "landcover_qc_final" / "final_qc_reviews.json"
AUDIT_JSON = ROOT / "reports" / "phase13_full_city_audit" / "audit_summary.json"
BROWSERS = {
    "Chrome": Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    "Edge": Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
}


def dump(browser: Path, uri: str, profile: Path) -> str:
    profile.mkdir(parents=True, exist_ok=True)
    run = subprocess.run(
        [str(browser), "--headless=new", "--no-sandbox", "--disable-gpu", "--disable-gpu-sandbox",
         "--disable-dev-shm-usage", "--no-first-run", "--disable-extensions", "--allow-file-access-from-files",
         f"--user-data-dir={profile}", "--dump-dom", uri],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=180, check=True,
    )
    return html_module.unescape(run.stdout)


def main() -> int:
    preview = PREVIEW.read_text(encoding="utf-8")
    qc = json.loads(QC_JSON.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))["physical"]
    match = re.search(
        r"const BUILTIN_FINAL_REVIEWS = (.*?); // BUILTIN_FINAL_REVIEWS_GENERATED",
        preview, re.S,
    )
    assert match, "missing embedded final reviews"
    embedded = json.loads(match.group(1))
    assert len(embedded) == 389
    assert all(v["status"] == "REVIEWED" for v in embedded.values())
    assert all(v["review_method"] == "HUMAN_VISUAL_CONFIRMED" for v in embedded.values())
    assert all(v["area_measured"] == "NO" and v["area_measurement"] is None for v in embedded.values())
    assert sum(v["proposal_source"] == "ORIGINAL_AI" for v in embedded.values()) == 322
    assert sum(v["proposal_source"] == "CODEX_SUPPLEMENTARY" for v in embedded.values()) == 67
    assert sum(bool(v["existing_official_review"]) for v in embedded.values()) == 9
    assert len(qc["reviews"]) == 400
    assert audit["physical_rows"] == audit["unique_cell_months"] == 1_342_176
    assert audit["partition_count"] == 1_872 and audit["unreadable_partitions"] == 0
    assert audit["duplicate_keys"] == audit["missing_cell_months"] == 0
    assert audit["source_unchanged_during_audit"] is True

    results = {}
    for name, browser in BROWSERS.items():
        assert browser.is_file(), f"{name} not installed at expected path"
        with tempfile.TemporaryDirectory(prefix=f"qc_{name.lower()}_", dir=ROOT) as temp:
            profile = Path(temp)
            default_dom = dump(browser, PREVIEW.as_uri(), profile / "default")
            assert "<strong>389</strong><small>Đã xác nhận</small>" in default_dom
            assert "<strong>8</strong><small>Chưa xác định</small>" in default_dom
            assert "<strong>3</strong><small>Thiếu ảnh</small>" in default_dom
            selftest = dump(browser, PREVIEW.as_uri() + "?qc_label_selftest=1", profile / "selftest")
            assert "LABEL SELFTEST PASS" in selftest
            results[name] = "PASS"

    print(json.dumps({
        "static_final_reviews": "PASS",
        "source_audit_invariants": "PASS",
        "offline_browsers": results,
        "counts": {"reviewed": 389, "unresolved": 8, "pending_reference": 3},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
