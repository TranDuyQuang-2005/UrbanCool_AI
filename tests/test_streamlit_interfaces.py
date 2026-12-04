"""Smoke tests for the two local UIs using real local artifacts only."""
from pathlib import Path
import sqlite3

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "data/validation/landcover_reviews.sqlite3"


def review_count() -> int:
    connection = sqlite3.connect(STORE)
    try:
        return int(connection.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])
    finally:
        connection.close()


def element_with_label(elements, label):
    return next(element for element in elements if element.label == label)


def sample_ids(app: AppTest) -> list[str]:
    selector = element_with_label(app.selectbox, "Mẫu đang xem")
    return [option.split(" · ", 1)[0] for option in selector.options]


def test_landcover_review_ui_renders_without_creating_reviews():
    before = review_count()
    app = AppTest.from_file(str(ROOT / "scripts/landcover_review_app.py"), default_timeout=40).run()
    assert not app.exception
    assert review_count() == before
    assert any("Review lớp phủ đất độc lập" in title.value for title in app.title)
    selections = {widget.label: widget.value for widget in app.selectbox}
    assert selections["Mục tiêu kiểm chứng"] is None
    assert selections["Độ tin cậy"] is None
    assert "Kết quả review" not in selections
    assert "Tình trạng ảnh tham chiếu" not in selections
    assert "Chất lượng ảnh" not in selections
    labels = {button.label for button in app.button}
    assert {"💾 Lưu", "💾 Lưu và tiếp theo", "← Quay lại", "Bỏ qua →"} <= labels


def test_dominant_cell_shows_unselected_dynamic_world_label_list():
    before = review_count()
    app = AppTest.from_file(str(ROOT / "scripts/landcover_review_app.py"), default_timeout=40).run()
    review_type = next(widget for widget in app.selectbox if widget.label == "Mục tiêu kiểm chứng")
    review_type.set_value("DOMINANT_CELL")
    app.run()

    reference_label = next(widget for widget in app.selectbox if widget.label == "Lớp phủ tham chiếu")
    assert reference_label.value is None
    displayed_codes = [option.rsplit("(", 1)[-1].rstrip(")") for option in reference_label.options]
    assert displayed_codes == [
        "WATER", "TREES", "GRASS", "FLOODED_VEGETATION", "CROPS",
        "SHRUB_SCRUB", "BUILT", "BARE", "SNOW_ICE",
    ]
    assert not app.exception
    assert review_count() == before


def test_sample_navigation_boundaries_and_status_filter_do_not_write_reviews(tmp_path, monkeypatch):
    test_store = tmp_path / "navigation.sqlite3"
    monkeypatch.setenv("URBANCOOL_REVIEW_STORE_PATH", str(test_store))
    app = AppTest.from_file(str(ROOT / "scripts/landcover_review_app.py"), default_timeout=40).run()
    options = sample_ids(app)
    first, second, last = options[0], options[1], options[-1]

    element_with_label(app.button, "← Quay lại").click().run()
    assert app.session_state["selected_sample"] == first
    assert not app.exception

    element_with_label(app.button, "Bỏ qua →").click().run()
    assert app.session_state["selected_sample"] == second
    assert not app.exception

    element_with_label(app.selectbox, "Mẫu đang xem").set_value(last).run()
    element_with_label(app.button, "Bỏ qua →").click().run()
    assert app.session_state["selected_sample"] == last
    assert not app.exception

    element_with_label(app.selectbox, "Lọc trạng thái").set_value("Đã kiểm chứng").run()
    assert not app.exception
    assert any("Không còn mẫu phù hợp" in message.value for message in app.success)
    element_with_label(app.selectbox, "Lọc trạng thái").set_value("Chưa xử lý").run()
    assert app.session_state["selected_sample"] == last
    assert not app.exception

    connection = sqlite3.connect(test_store)
    try:
        assert connection.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
    finally:
        connection.close()


def test_failed_save_preserves_draft_and_successful_save_next_is_isolated(tmp_path, monkeypatch):
    test_store = tmp_path / "save-next.sqlite3"
    monkeypatch.setenv("URBANCOOL_REVIEW_STORE_PATH", str(test_store))
    app = AppTest.from_file(str(ROOT / "scripts/landcover_review_app.py"), default_timeout=40).run()
    options = sample_ids(app)
    first, second = options[:2]

    element_with_label(app.selectbox, "Lọc trạng thái").set_value("Tất cả mẫu").run()
    element_with_label(app.text_input, "Reviewer ID").set_value("regression-reviewer").run()
    element_with_label(app.selectbox, "Mục tiêu kiểm chứng").set_value("DOMINANT_CELL").run()
    element_with_label(app.selectbox, "Độ tin cậy").set_value("HIGH")
    element_with_label(app.selectbox, "Lớp phủ tham chiếu").set_value("BUILT")
    element_with_label(app.text_area, "Ghi chú").set_value("draft must survive")
    element_with_label(app.button, "💾 Lưu").click().run()

    assert app.session_state["selected_sample"] == first
    assert element_with_label(app.selectbox, "Độ tin cậy").value == "HIGH"
    assert element_with_label(app.selectbox, "Lớp phủ tham chiếu").value == "BUILT"
    assert element_with_label(app.text_area, "Ghi chú").value == "draft must survive"
    assert any("xác nhận chất lượng ảnh" in message.value for message in app.error)

    element_with_label(app.checkbox, "Tôi xác nhận ảnh đang chọn đủ rõ để gán nhãn").check()
    element_with_label(app.button, "💾 Lưu").click().run()
    assert app.session_state["selected_sample"] == first

    element_with_label(app.button, "💾 Lưu và tiếp theo").click().run()
    assert app.session_state["selected_sample"] == second
    assert element_with_label(app.selectbox, "Mục tiêu kiểm chứng").value is None
    assert element_with_label(app.selectbox, "Độ tin cậy").value is None
    element_with_label(app.selectbox, "Mục tiêu kiểm chứng").set_value("DOMINANT_CELL").run()
    assert element_with_label(app.selectbox, "Lớp phủ tham chiếu").value is None
    assert not app.exception

    connection = sqlite3.connect(test_store)
    try:
        row = connection.execute(
            "SELECT sample_id, primary_label, confidence FROM reviews"
        ).fetchone()
        assert row == (first, "BUILT", "HIGH")
        assert connection.execute("SELECT COUNT(*) FROM review_history").fetchone()[0] == 2
    finally:
        connection.close()


def test_monitoring_dashboard_renders_read_only_snapshot():
    app = AppTest.from_file(str(ROOT / "scripts/monitoring_dashboard.py"), default_timeout=40).run()
    assert not app.exception
    assert any("Theo dõi export toàn thành phố" in title.value for title in app.title)
