r"""Giao diện review lớp phủ độc lập.

Windows CMD: .venv\Scripts\streamlit.exe run scripts\landcover_review_app.py
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from src.validation.landcover_review import (
    CONFIDENCE_LEVELS,
    FINAL_STATUSES,
    LABELS,
    REFERENCE_STATUSES,
    REVIEW_TYPES,
    ReviewRecord,
    ReviewStore,
    blind_sample,
    sample_id,
)

ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = ROOT / "data/validation/landcover_validation.parquet"
GRID_PATH = ROOT / "data/spatial/hcm_2025_grid_500m.parquet"
STORE_PATH = Path(os.environ.get("URBANCOOL_REVIEW_STORE_PATH", ROOT / "data/validation/landcover_reviews.sqlite3"))
EXPORT_PATH = ROOT / "data/validation/exports/landcover_reviews.csv"
REFERENCE_MANIFEST_PATH = ROOT / "data/validation/reference_imagery/manifest.json"
TARGET_REGISTRY_PATH = ROOT / "data/validation/reference_imagery/target_period_registry.json"
TARGET_PERIOD = "2024-01-01/2024-06-30"
ESRI_TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"

CLASS_INFO = {
    "WATER": ("Nước", "Sông, hồ, biển và vùng nước bề mặt", "💧", "#419BDF"),
    "TREES": ("Cây gỗ", "Tán cây cao, rừng, vườn cây thân gỗ", "🌳", "#397D49"),
    "GRASS": ("Cỏ", "Thảm cỏ và cây thân thảo thấp", "🌱", "#88B053"),
    "FLOODED_VEGETATION": ("Thực vật ngập nước", "Thảm thực vật có nước ngập theo mùa hoặc thường xuyên", "🌾", "#7A87C6"),
    "CROPS": ("Cây trồng", "Ruộng và vùng canh tác nông nghiệp", "🚜", "#E49635"),
    "SHRUB_SCRUB": ("Cây bụi", "Bụi cây, cây thấp và thảm scrub", "🌿", "#DFC35A"),
    "BUILT": ("Xây dựng", "Nhà, công trình và bề mặt đô thị nhân tạo", "🏙️", "#C4281B"),
    "BARE": ("Đất trống", "Đất, cát hoặc đá ít/không có thảm phủ", "🟫", "#A59B8F"),
    "SNOW_ICE": ("Tuyết và băng", "Bề mặt tuyết hoặc băng", "❄️", "#B39FE1"),
}
REVIEW_TYPE_VI = {
    "POINT": "Điểm/pixel",
    "DOMINANT_CELL": "Lớp chiếm ưu thế trong ô 500 m",
    "CELL_FRACTIONS": "Tỷ lệ diện tích các lớp trong ô",
}
STATUS_VI = {
    "REVIEWED": "Đã kiểm chứng",
    "UNSURE": "Không chắc chắn",
    "UNOBSERVABLE": "Không quan sát được",
    "INVALID_REFERENCE": "Ảnh tham chiếu không hợp lệ",
}
REFERENCE_VI = {
    "VALID": "Hợp lệ cho kiểm chứng lịch sử",
    "PENDING_REFERENCE": "Chờ ảnh tham chiếu phù hợp",
    "INVALID_REFERENCE": "Ảnh tham chiếu không hợp lệ",
}
CONFIDENCE_VI = {"LOW": "Thấp", "MEDIUM": "Trung bình", "HIGH": "Cao"}


@st.cache_data(show_spinner=False)
def load_queue() -> pd.DataFrame:
    return pd.read_parquet(QUEUE_PATH)


@st.cache_data(show_spinner=False, ttl=30)
def load_reference_manifest() -> dict:
    if not REFERENCE_MANIFEST_PATH.exists():
        return {"samples": [], "samples_ready": 0, "samples_total": 400}
    return json.loads(REFERENCE_MANIFEST_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_boundary(cell_id: str) -> list[list[float]]:
    import geopandas as gpd

    grid = gpd.read_parquet(GRID_PATH, columns=["cell_id", "geometry"])
    selected = grid[grid.cell_id.astype(str).eq(str(cell_id))].to_crs(4326)
    if selected.empty:
        return []
    polygon = selected.geometry.iloc[0]
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda geometry: geometry.area)
    return [[float(x), float(y)] for x, y in polygon.exterior.coords]


def option_index(options: tuple[str, ...] | list[str], value: object) -> int | None:
    return options.index(value) if value in options else None


def next_sample(options: list[str], current: str, offset: int) -> str:
    position = options.index(current)
    return options[max(0, min(len(options) - 1, position + offset))]


def navigate_sample(options: tuple[str, ...], offset: int) -> None:
    """Move the selectbox state from a callback, before its next instantiation."""
    if not options:
        return
    current = st.session_state.get("selected_sample")
    if current not in options:
        st.session_state.selected_sample = options[0]
        return
    st.session_state.selected_sample = next_sample(list(options), current, offset)


def apply_pending_sample(options: list[str]) -> None:
    """Apply a post-save transition before creating the selected-sample widget."""
    pending = st.session_state.pop("_pending_selected_sample", None)
    if pending in options:
        st.session_state.selected_sample = pending
    if st.session_state.get("selected_sample") not in options:
        st.session_state.selected_sample = options[0]


def render_satellite_map(boundary: list[list[float]], latitude: float, longitude: float) -> None:
    layers = [
        pdk.Layer(
            "TileLayer",
            data=ESRI_TILE_URL,
            min_zoom=0,
            max_zoom=19,
            tile_size=256,
        ),
        pdk.Layer(
            "PolygonLayer",
            [{"polygon": boundary}],
            get_polygon="polygon",
            get_fill_color=[255, 215, 0, 35],
            get_line_color=[255, 215, 0, 255],
            line_width_min_pixels=4,
            stroked=True,
            filled=True,
        ),
    ]
    view = pdk.ViewState(latitude=latitude, longitude=longitude, zoom=16, pitch=0, bearing=0)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style=None), height=520)
    st.caption(
        "Nền ảnh: Esri World Imagery — Esri, Maxar, Earthstar Geographics và GIS User Community. "
        "Ngày thu nhận thay đổi theo vị trí và chưa được xác minh tại đây; chỉ dùng để định hướng, không phải bằng chứng lịch sử."
    )


def render_class_guide() -> None:
    st.subheader("Minh họa 9 lớp Dynamic World")
    st.caption("Màu và biểu tượng chỉ giúp nhận diện lớp; không phải nhãn gợi ý cho mẫu đang review.")
    columns = st.columns(3)
    for index, (code, (name, description, icon, color)) in enumerate(CLASS_INFO.items()):
        with columns[index % 3]:
            st.markdown(
                f"""<div style="border-left:8px solid {color};padding:.55rem .7rem;margin:.2rem 0 .7rem;
                background:rgba(127,127,127,.08);border-radius:.35rem">
                <div style="font-size:1.3rem">{icon} <b>{name}</b></div>
                <code>{code}</code><br><small>{description}</small></div>""",
                unsafe_allow_html=True,
            )


st.set_page_config(page_title="UrbanCool — Review lớp phủ", page_icon="🛰️", layout="wide")
st.title("🛰️ Review lớp phủ đất độc lập")
st.warning(
    "Nhãn Dynamic World của mẫu được ẩn trước khi lưu để tránh thiên lệch. Ảnh nền hiện tại không chứng minh "
    "lớp phủ năm 2022. Chỉ chọn reference HỢP LỆ khi đã xác minh nguồn, giấy phép và ngày thu nhận."
)

queue = load_queue()
store = ReviewStore(STORE_PATH)
reference_manifest = load_reference_manifest()
reference_by_sample = {sample["sample_id"]: sample for sample in reference_manifest.get("samples", [])}
saved = {row["sample_id"]: row for row in store.all()}
progress = store.progress(len(queue))
saved_count = int(progress["saved"])
reviewed_count = int(progress["status_counts"].get("REVIEWED", 0))
st.progress(saved_count / len(queue), text=f"Đã xử lý {saved_count}/{len(queue)} mẫu · Đã kiểm chứng hợp lệ: {reviewed_count}")

filter_options = {
    "Tất cả mẫu": "ALL",
    "Chưa xử lý": "PENDING",
    "Đã kiểm chứng": "REVIEWED",
    "Không chắc chắn": "UNSURE",
    "Không quan sát được": "UNOBSERVABLE",
    "Reference không hợp lệ": "INVALID_REFERENCE",
}
filter_label = st.sidebar.selectbox("Lọc trạng thái", list(filter_options), index=1)
status_filter = filter_options[filter_label]
reference_filter = st.sidebar.selectbox("Lọc ảnh tham chiếu", ["Tất cả", "Đã có ảnh", "PENDING_REFERENCE"])
rows = queue.copy()
rows["sample_id"] = rows.cell_id.map(sample_id)
rows["saved_status"] = rows.sample_id.map(lambda value: saved.get(value, {}).get("review_status", "PENDING"))
rows["reference_ready"] = rows.sample_id.map(
    lambda value: reference_by_sample.get(value, {}).get("status") == "REFERENCE_READY"
)
if status_filter != "ALL":
    rows = rows[rows.saved_status.eq(status_filter)]
if reference_filter == "Đã có ảnh":
    rows = rows[rows.reference_ready]
elif reference_filter == "PENDING_REFERENCE":
    rows = rows[~rows.reference_ready]
if rows.empty:
    st.success("Không còn mẫu phù hợp với bộ lọc này.")
    st.stop()

sample_options = rows.sample_id.tolist()
apply_pending_sample(sample_options)
selected = st.sidebar.selectbox(
    "Mẫu đang xem",
    sample_options,
    key="selected_sample",
    format_func=lambda value: f"{value} · {saved.get(value, {}).get('review_status', 'Chưa xử lý')}",
)
queue_row = queue.loc[rows.loc[rows.sample_id.eq(selected)].index[0]].to_dict()
public = blind_sample(queue_row)
existing = saved.get(selected)
reference_entry = reference_by_sample.get(selected, {"status": "PENDING_REFERENCE", "scenes": []})
reference_scenes = reference_entry.get("scenes", [])
selected_scene = None
if "reviewer_id" not in st.session_state:
    st.session_state.reviewer_id = existing.get("reviewer_id", "") if existing else ""

if message := st.session_state.pop("review_flash", None):
    st.success(message)

left, right = st.columns([1.18, 1], gap="large")
with left:
    st.subheader(f"Mẫu {public['sample_id']} · Ô {public['cell_id']}")
    info = pd.DataFrame(
        [
            ("Vùng", public.get("former_region") or "—"),
            ("Khối không gian", public.get("spatial_block_id") or "—"),
            ("Kinh độ", f"{float(public['sample_longitude']):.6f}"),
            ("Vĩ độ", f"{float(public['sample_latitude']):.6f}"),
            ("Kỳ mục tiêu", TARGET_PERIOD),
            ("Sản phẩm cần kiểm chứng", "Dynamic World: trung bình xác suất cell-month trong 01–06/2024"),
            ("Trạng thái hiện tại", STATUS_VI.get(existing.get("review_status"), existing.get("review_status")) if existing else "Chưa xử lý"),
        ],
        columns=["Thông tin", "Giá trị"],
    )
    st.dataframe(info, hide_index=True, width="stretch")
    st.subheader("Ảnh tham chiếu lịch sử đã chuẩn bị")
    if reference_scenes:
        scene_ids = [scene["reference_scene_id"] for scene in reference_scenes]
        selected_scene_id = st.selectbox(
            "Chọn cảnh hợp lệ",
            scene_ids,
            key=f"reference_scene_{selected}",
            format_func=lambda scene_id: next(
                f"{scene_id} · {scene['acquisition_timestamp'][:10]} · mây trong ô {scene['cloud_percent']:.1f}%"
                for scene in reference_scenes if scene["reference_scene_id"] == scene_id
            ),
        )
        selected_scene = next(scene for scene in reference_scenes if scene["reference_scene_id"] == selected_scene_id)
        context_path = ROOT / "data" / selected_scene["context_image"]
        cell_path = ROOT / "data" / selected_scene["cell_image"]
        image_columns = st.columns(2)
        image_columns[0].image(str(context_path), caption="Vùng ngữ cảnh (~1,5 km), polygon vàng là ô 500 m", width="stretch")
        image_columns[1].image(str(cell_path), caption="Crop ô 500 m", width="stretch")
        metadata_table = pd.DataFrame(
            [
                ("Sản phẩm", selected_scene["reference_product"]),
                ("Scene ID", selected_scene["reference_scene_id"]),
                ("Thu nhận (UTC)", selected_scene["acquisition_timestamp"]),
                ("Kỳ mục tiêu", selected_scene["target_period"]),
                ("Chênh midpoint", f"{selected_scene['temporal_difference_from_target_midpoint_days']:.1f} ngày"),
                ("Độ phân giải", f"{selected_scene['spatial_resolution_m']:.0f} m"),
                ("Coverage hợp lệ", f"{selected_scene['valid_coverage_percent']:.1f}%"),
                ("Mây trong ô", f"{selected_scene['cloud_percent']:.1f}%"),
                ("Bóng mây trong ô", f"{selected_scene['cloud_shadow_percent']:.1f}%"),
                ("Nguồn", selected_scene["source_catalog"]),
                ("Giấy phép", selected_scene["license"]),
                ("Attribution", selected_scene["attribution"]),
                ("Checksum context", selected_scene["context_sha256"]),
            ],
            columns=["Metadata đã xác minh", "Giá trị"],
        )
        st.dataframe(metadata_table, hide_index=True, width="stretch")
        st.info("Diễn giải nhãn bởi reviewer là độc lập; nguồn cảm biến không hoàn toàn độc lập vì Sentinel-2 cũng là đầu vào của Dynamic World.")
    else:
        st.warning("PENDING_REFERENCE — chưa có cảnh đạt QA trong cache. Không thể lưu nhãn REVIEWED cho mẫu này.")

    st.subheader("Bản đồ định vị (không dùng làm reference lịch sử)")
    boundary = load_boundary(str(public["cell_id"]))
    if boundary:
        render_satellite_map(boundary, float(public["sample_latitude"]), float(public["sample_longitude"]))
    else:
        st.error("Không tìm thấy polygon của ô trong grid 500 m.")

    google_earth = f"https://earth.google.com/web/search/{public['sample_latitude']},{public['sample_longitude']}"
    eo_browser = f"https://apps.sentinel-hub.com/eo-browser/?lat={public['sample_latitude']}&lng={public['sample_longitude']}&zoom=16"
    links = st.columns(4)
    links[0].link_button("Google Maps", str(public["google_satellite_url"]), width="stretch")
    links[1].link_button("Google Earth", google_earth, width="stretch")
    links[2].link_button("Bing Maps", str(public["bing_aerial_url"]), width="stretch")
    links[3].link_button("EO Browser", eo_browser, width="stretch")
    st.caption("Các liên kết chỉ để đối chiếu. Reviewer phải ghi lại đúng ảnh đã dùng, ngày thu nhận và điều kiện sử dụng.")

with right:
    st.subheader("Phiếu đánh giá")
    st.text_input("Reviewer ID", key="reviewer_id", placeholder="Nhập tên/mã reviewer")
    review_type = st.selectbox(
        "Mục tiêu kiểm chứng",
        REVIEW_TYPES,
        index=option_index(REVIEW_TYPES, existing.get("review_type") if existing else None),
        format_func=lambda value: REVIEW_TYPE_VI[value],
        placeholder="Chọn loại review",
        key=f"review_type_{selected}",
    )
    with st.form(f"review_form_{selected}", clear_on_submit=False):
        confidence = st.selectbox(
            "Độ tin cậy",
            CONFIDENCE_LEVELS,
            index=option_index(CONFIDENCE_LEVELS, existing.get("confidence") if existing else None),
            format_func=lambda value: CONFIDENCE_VI[value],
            placeholder="Chưa chọn",
            key=f"confidence_{selected}",
        )

        primary_label = None
        fractions: dict[str, float] = {}
        if review_type in ("POINT", "DOMINANT_CELL"):
            primary_label = st.selectbox(
                "Lớp phủ tham chiếu",
                LABELS,
                index=option_index(LABELS, existing.get("primary_label") if existing else None),
                format_func=lambda value: f"{CLASS_INFO[value][0]} ({value})",
                placeholder="Chưa chọn lớp",
                key=f"primary_label_{selected}",
            )
        elif review_type == "CELL_FRACTIONS":
            st.caption("Nhập tỷ lệ phần trăm; tổng phải bằng 100% ±0,5.")
            old_fractions = existing.get("class_fractions", {}) if existing else {}
            fraction_columns = st.columns(3)
            for index, label in enumerate(LABELS):
                with fraction_columns[index % 3]:
                    value = st.number_input(
                        f"{CLASS_INFO[label][0]} (%)",
                        0.0,
                        100.0,
                        float(old_fractions.get(label, 0.0)),
                        1.0,
                        key=f"fraction_{selected}_{label}",
                    )
                    if value:
                        fractions[label] = value
            st.metric("Tổng tỷ lệ", f"{sum(fractions.values()):.1f}%")

        quality_confirmed = st.checkbox(
            "Tôi xác nhận ảnh đang chọn đủ rõ để gán nhãn",
            value=False,
            help="Xác nhận này là đánh giá của reviewer; metadata mây/coverage đã được điền tự động từ SCL.",
            key=f"quality_confirmed_{selected}",
        )
        uncertain = st.checkbox(
            "Không chắc chắn",
            value=bool(existing.get("uncertain", False)) if existing else False,
            key=f"uncertain_{selected}",
        )
        mixed = st.checkbox(
            "Ô có lớp phủ hỗn hợp",
            value=bool(existing.get("mixed_cover", False)) if existing else False,
            key=f"mixed_{selected}",
        )
        notes = st.text_area(
            "Ghi chú",
            value=existing.get("notes", "") if existing else "",
            placeholder="Mô tả căn cứ hoặc lý do chưa thể kiểm chứng",
            key=f"notes_{selected}",
        )
        save_only = st.form_submit_button("💾 Lưu", type="primary", width="stretch")
        save_next = st.form_submit_button("💾 Lưu và tiếp theo", width="stretch")

    if save_only or save_next:
        try:
            if selected_scene is None:
                raise ValueError("PENDING_REFERENCE: mẫu chưa có ảnh tham chiếu đạt QA.")
            if not quality_confirmed:
                raise ValueError("Reviewer phải xác nhận chất lượng ảnh trước khi lưu nhãn.")
            store.save(
                ReviewRecord(
                    sample_id=selected,
                    cell_id=str(public["cell_id"]),
                    review_type=review_type or "",
                    review_status="REVIEWED",
                    reviewer_id=st.session_state.reviewer_id,
                    confidence=confidence or "",
                    reference_status="VALID",
                    reference_source=f"{selected_scene['reference_product']} | {selected_scene['reference_scene_id']} | {selected_scene['source_item_url']}",
                    reference_image_uri=str(ROOT / "data" / selected_scene["context_image"]),
                    reference_acquisition_date=selected_scene["acquisition_timestamp"][:10],
                    reference_license=f"{selected_scene['license']} | {selected_scene['license_url']}",
                    image_quality="GOOD",
                    image_coverage_percent=float(selected_scene["valid_coverage_percent"]),
                    primary_label=primary_label,
                    class_fractions=fractions,
                    uncertain=uncertain,
                    cloudy=bool(selected_scene["cloud_percent"] > 0),
                    mixed_cover=mixed,
                    notes=notes,
                )
            )
            if save_next:
                st.session_state.review_flash = f"Đã lưu {selected}. Lịch sử chỉnh sửa được giữ trong SQLite."
                st.session_state._pending_selected_sample = next_sample(sample_options, selected, 1)
                st.rerun()
            else:
                st.success(f"Đã lưu {selected}. Lịch sử chỉnh sửa được giữ trong SQLite.")
        except (ValueError, sqlite3.Error) as exc:
            st.error(str(exc))

navigation = st.columns([1, 1, 1, 2])
navigation[0].button(
    "← Quay lại",
    width="stretch",
    help="Có thể dùng Shift+Tab/Tab để di chuyển focus trong trình duyệt",
    on_click=navigate_sample,
    args=(tuple(sample_options), -1),
)
navigation[1].button(
    "Bỏ qua →",
    width="stretch",
    help="Chuyển mẫu mà không ghi dữ liệu",
    on_click=navigate_sample,
    args=(tuple(sample_options), 1),
)
if navigation[2].button("Xuất CSV", width="stretch"):
    st.success(f"Đã xuất: {store.export_csv(EXPORT_PATH)}")
navigation[3].caption("Phím tắt an toàn: Tab/Shift+Tab để chuyển điều khiển, Enter/Space để kích hoạt nút đang focus. Không cài JavaScript bắt phím toàn cục để tránh lưu nhầm.")

with st.expander("Xem hướng dẫn 9 lớp phủ", expanded=False):
    render_class_guide()
