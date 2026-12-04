from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "reports" / "phase18_parallel_development" / "webgis_prototype"


def _js_payload(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return json.loads(text.split("=", 1)[1].strip().rstrip(";"))


def test_webgis_has_six_user_facing_workflows() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert len(re.findall(r'class="nav-button(?: active)?"', html)) == 6
    for view in ("overview", "map", "analysis", "priority", "models", "methods"):
        assert f'id="{view}"' in html
    assert "Bản đồ nhiệt đô thị" in html
    assert "Ưu tiên khảo sát" in html


def test_map_selection_does_not_require_cell_id_input() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    app = (WEB / "app.js").read_text(encoding="utf-8")
    assert 'id="mapCanvas"' in html
    assert 'id="resetMap"' in html
    assert 'id="zoomIn"' in html and 'id="zoomOut"' in html
    assert not re.search(r"<input[^>]+cell[_-]?id", html, flags=re.I)
    assert "pointerdown" in app and "wheel" in app and "selectCell" in app
    assert "new URLSearchParams(location.search).get('cell')" in app


def test_scientific_statuses_and_missing_gaps_remain_explicit() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    app = (WEB / "app.js").read_text(encoding="utf-8")
    assert "Đây không phải nhiệt độ không khí" in html
    assert "không nội suy và không thay bằng 0" in html
    assert "Không có risk score hay điểm tổng hợp tự tạo" in html
    assert "không phải bền vững đa năm" in html
    assert "forecast_c" not in app
    assert "if(value==null){open=false;return;}" in app


def test_summary_and_priority_use_verified_runtime_artifacts() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    app = (WEB / "app.js").read_text(encoding="utf-8")
    annual = _js_payload(WEB / "data" / "annual_hotspots.js")
    provenance = _js_payload(WEB / "data" / "provenance.js")
    assert 'id="summaryHotspots">—<' in html
    assert 'id="summaryCoverage">—<' in html
    assert "annual.records.filter" in app
    assert "provenance.annual_audit.coverage" in app
    assert sum(record[4] is True for record in annual["records"]) == 1_138
    assert sum(record[1] == "NOT_ESTIMABLE" for record in annual["records"]) == 10_826
    assert provenance["annual_audit"]["coverage"] == 0.6611025677705458


def test_offline_bundle_uses_only_local_assets() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    manifest = _js_payload(WEB / "data" / "manifest.js")
    asset_urls = re.findall(r'(?:src|href)="([^"]+)"', html)
    executable_assets = [url for url in asset_urls if url.endswith((".js", ".css"))]
    assert executable_assets and all(not url.startswith(("http://", "https://")) for url in executable_assets)
    assert manifest["offline_file_protocol_supported"] is True
    assert len(manifest["months"]) == 12
    assert all((WEB / row["file"]).is_file() for row in manifest["months"])


def test_public_release_has_required_attribution_and_static_config() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert "USGS Landsat 8–9 Collection 2 Level-2" in html
    assert "CC BY-IGO 3.0" in html
    assert (WEB / "README.md").is_file()
    assert (WEB / "NOTICE.md").is_file()
    assert (WEB / "vercel.json").is_file()
