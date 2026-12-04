"""Dashboard local chỉ đọc; không gọi Earth Engine và không ghi manifest."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.express as px
import streamlit as st

from src.monitoring.snapshot import build_dashboard_snapshot, safe_read_json

ROOT = Path(__file__).resolve().parents[1]
BANGKOK = ZoneInfo("Asia/Bangkok")
REFERENCE_MANIFEST = ROOT / "data/validation/reference_imagery/manifest.json"


def percent(value: float, total: float) -> float:
    return 0.0 if not total else max(0.0, min(float(value) / float(total), 1.0))


def format_duration(hours: float | None) -> str:
    if hours is None:
        return "Chưa đủ dữ liệu"
    days = int(hours // 24)
    remaining_hours = int(hours % 24)
    minutes = int(round((hours - int(hours)) * 60))
    if minutes == 60:
        remaining_hours += 1
        minutes = 0
    return f"{days} ngày {remaining_hours} giờ {minutes} phút"


def local_time(value: str | None) -> str:
    if not value:
        return "—"
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone(BANGKOK).strftime("%d/%m/%Y %H:%M:%S ICT")


def wall_clock_hours(state: dict) -> float | None:
    waves = state.get("completed_waves", [])
    start_value = waves[0].get("created_at_utc") if waves else state.get("created_at_utc")
    end_value = state.get("updated_at_utc")
    if not start_value or not end_value:
        return None
    start = datetime.fromisoformat(start_value)
    end = datetime.fromisoformat(end_value)
    return max((end - start).total_seconds() / 3600, 0.0)


def progress_block(label: str, value: int, total: int, detail: str = "") -> None:
    ratio = percent(value, total)
    st.markdown(f"**{label}** — {value:,}/{total:,} ({ratio * 100:.2f}%)")
    st.progress(ratio)
    if detail:
        st.caption(detail)


st.set_page_config(page_title="UrbanCool — Theo dõi export", page_icon="📡", layout="wide")
st.markdown(
    """<style>
    [data-testid="stMetricLabel"] {white-space: normal; overflow: visible; line-height: 1.15;}
    [data-testid="stMetricValue"] {white-space: normal; overflow: visible; font-size: 1.55rem;}
    </style>""",
    unsafe_allow_html=True,
)
st.title("📡 Theo dõi export toàn thành phố")
st.caption("Chế độ chỉ đọc · tự làm mới dữ liệu local mỗi 30 giây · không truy vấn Earth Engine")


@st.fragment(run_every="30s")
def render_dashboard() -> None:
    try:
        snapshot = build_dashboard_snapshot(ROOT)
        state = safe_read_json(ROOT / "data/outputs/phase13_scheduler_state.json")
        reference = safe_read_json(REFERENCE_MANIFEST) if REFERENCE_MANIFEST.exists() else {}
    except RuntimeError as exc:
        st.error(f"Chưa đọc được snapshot ổn định: {exc}")
        return

    generated = datetime.fromisoformat(snapshot["generated_at_utc"]).astimezone(BANGKOK)
    scheduler_updated = snapshot["source_updates"].get("scheduler")
    scheduler_age_seconds = None
    if scheduler_updated:
        scheduler_age_seconds = (datetime.now(timezone.utc) - datetime.fromisoformat(scheduler_updated)).total_seconds()
    stale = scheduler_age_seconds is None or scheduler_age_seconds > 180
    status_color = "🔴" if stale else "🟢"
    top = st.columns(7)
    top[0].metric("Trạng thái ghi trong file", f"{snapshot['scheduler_status']}")
    top[1].metric("Wave đang chạy", snapshot["active_wave"] or "—")
    top[2].metric("Wave hoàn tất", f"{snapshot['completed_waves']}")
    top[3].metric("Task đang chạy", f"{snapshot['running_tasks']:,}")
    top[4].metric("Task lỗi", f"{snapshot['failed_tasks']:,}")
    top[5].metric("Ổ đĩa trống", f"{snapshot['disk_free_gb']:.2f} GB")
    top[6].metric("Độ mới manifest", f"{status_color} {scheduler_age_seconds:.0f} giây" if scheduler_age_seconds is not None else "🔴 Không rõ")
    if stale:
        st.error("STALE MANIFEST: file scheduler không được cập nhật trong hơn 3 phút. Trạng thái RUNNING lưu trong file không chứng minh tiến trình còn sống.")
    else:
        st.info("Manifest local vừa được cập nhật, nhưng trạng thái RUNNING trong file vẫn không phải bằng chứng độc lập rằng process còn sống.")

    st.subheader("Tiến độ dữ liệu")
    core_left, core_right = st.columns(2)
    with core_left:
        progress_block(
            "Core partitions",
            snapshot["partitions_merged"],
            snapshot["partitions_total"],
            f"Đang chạy {snapshot['running_tasks']:,} · Chờ {snapshot['pending_tasks']:,} · Lỗi {snapshot['failed_tasks']:,}",
        )
    with core_right:
        progress_block(
            "Cell-month",
            snapshot["covered_rows"],
            snapshot["expected_rows"],
            "Tính từ partition đã MERGED/QC_PASSED trong manifest local.",
        )

    coverage = st.columns(4)
    coverage[0].metric("Static đã xác minh", f"{snapshot['static_verified_cells']:,}/27,962", f"{percent(snapshot['static_verified_cells'], 27962)*100:.2f}%")
    coverage[1].metric("DEM hợp lệ", f"{snapshot['dem_valid']:,}/27,962", f"{percent(snapshot['dem_valid'], 27962)*100:.2f}%")
    coverage[2].metric("LCZ hợp lệ", f"{snapshot['lcz_valid']:,}/27,962", f"{percent(snapshot['lcz_valid'], 27962)*100:.2f}%")
    coverage[3].metric("Road coverage", f"{snapshot['roads_cells']:,}/27,962", f"{percent(snapshot['roads_cells'], 27962)*100:.2f}%")
    reference_ready = int(reference.get("samples_ready", 0))
    reference_total = int(reference.get("samples_total", 400))
    reference_pending = int(reference.get("samples_pending_reference", 0))
    reference_not_attempted = int(reference.get("samples_not_attempted", reference_total - reference_ready))
    reference_columns = st.columns(2)
    with reference_columns[0]:
        progress_block(
            "Chuẩn bị ảnh tham chiếu",
            reference_ready,
            reference_total,
            f"Pending reference: {reference_pending} · Chưa chạy: {reference_not_attempted} · Cache {float(reference.get('cache_bytes', 0))/1024/1024:.2f} MB",
        )
    with reference_columns[1]:
        progress_block("Reviewer đã hoàn tất", snapshot["reviewed_samples"], snapshot["review_total"], "Đếm trực tiếp SQLite ở chế độ read-only.")

    st.subheader("Chi phí tính toán và thời gian thực tế")
    successful_eecu_hours = snapshot["successful_eecu_seconds"] / 3600
    failed_eecu_hours = snapshot["failed_eecu_seconds"] / 3600
    elapsed_hours = wall_clock_hours(state)
    timing = st.columns(5)
    timing[0].metric("EECU thành công", f"{successful_eecu_hours:.3f} EECU-giờ")
    timing[1].metric("EECU thất bại", f"{failed_eecu_hours:.3f} EECU-giờ")
    timing[2].metric("Thời gian thực tế", format_duration(elapsed_hours))
    rate = snapshot.get("observed_partitions_per_hour")
    timing[3].metric("Tốc độ quan sát", f"{rate:.2f} partition/giờ" if rate else "Chưa đủ dữ liệu")
    timing[4].metric("ETA ước lượng", format_duration(snapshot.get("eta_hours")))
    st.caption(f"ETA đầy đủ: {format_duration(snapshot.get('eta_hours'))}")
    st.warning("ETA có độ bất định cao và không phải cam kết hoàn tất. Queue từ xa, kích thước tile, retry và tốc độ tải có thể làm thay đổi đáng kể.")

    waves = state.get("completed_waves", [])
    if waves:
        wave_rows = []
        for wave in waves:
            started = datetime.fromisoformat(wave["created_at_utc"])
            completed = datetime.fromisoformat(wave["completed_at_utc"])
            wave_rows.append(
                {
                    "Wave": wave["wave_id"],
                    "Partitions": len(wave.get("task_keys", [])),
                    "Rows": int(wave.get("rows", 0)),
                    "Thời gian thực tế (phút)": (completed - started).total_seconds() / 60,
                    "EECU-giờ": float(wave.get("successful_eecu_seconds", 0)) / 3600,
                    "Hoàn tất": completed.astimezone(BANGKOK),
                }
            )
        wave_frame = pd.DataFrame(wave_rows)
        chart_left, chart_right = st.columns(2)
        with chart_left:
            figure = px.bar(wave_frame, x="Wave", y="Rows", color="Thời gian thực tế (phút)", title="Số hàng hoàn tất theo wave")
            st.plotly_chart(figure, width="stretch")
        with chart_right:
            figure = px.bar(wave_frame, x="Wave", y="EECU-giờ", title="Chi phí tính toán theo wave (EECU-giờ)")
            st.plotly_chart(figure, width="stretch")
        wall_figure = px.line(wave_frame, x="Wave", y="Thời gian thực tế (phút)", markers=True, title="Thời gian thực tế theo wave (phút)")
        st.plotly_chart(wall_figure, width="stretch")
        st.dataframe(wave_frame, hide_index=True, width="stretch")

    st.subheader("QC và lỗi gần đây")
    qc_frame = pd.DataFrame(
        [{"Trạng thái": key, "Số cell": value} for key, value in snapshot["qc_issues"].items()]
    ).sort_values("Số cell", ascending=False)
    qc_column, error_column = st.columns(2)
    with qc_column:
        st.markdown("**Phân bố trạng thái static**")
        st.dataframe(qc_frame, hide_index=True, width="stretch")
    with error_column:
        st.markdown("**Lỗi gần đây**")
        if snapshot["recent_errors"]:
            st.dataframe(pd.DataFrame(snapshot["recent_errors"]), hide_index=True, width="stretch")
        else:
            st.success("Không có lỗi gần đây trong manifest local.")

    source_rows = [
        {"Nguồn local": "Scheduler state", "Cập nhật cuối": local_time(snapshot["source_updates"].get("scheduler"))},
        {"Nguồn local": "Core manifest", "Cập nhật cuối": local_time(snapshot["source_updates"].get("core_manifest"))},
        {"Nguồn local": "Static report", "Cập nhật cuối": local_time(snapshot["source_updates"].get("static"))},
    ]
    with st.expander("Thời điểm cập nhật nguồn", expanded=False):
        st.dataframe(pd.DataFrame(source_rows), hide_index=True, width="stretch")
    st.caption(
        f"Dashboard cập nhật lúc {generated.strftime('%d/%m/%Y %H:%M:%S ICT')}. "
        "Lần làm mới tiếp theo sau khoảng 30 giây; chỉ đọc file local bằng cơ chế stable snapshot."
    )


render_dashboard()
