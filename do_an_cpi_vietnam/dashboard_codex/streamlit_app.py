"""Điểm vào duy nhất của dashboard CPI."""
from pathlib import Path

import streamlit as st

from core import APP

st.set_page_config(layout="wide", initial_sidebar_state="expanded", page_icon=":material/monitoring:")
st.logo(str(APP / "cpi.svg"), size=35, icon_image=":material/monitoring:")

groups = {
    "TỔNG QUAN": [("overview", "Tổng quan nghiên cứu", "space_dashboard")],
    "DỮ LIỆU": [
        ("exploration", "Khám phá dữ liệu", "dataset"),
        ("time_series", "Phân tích chuỗi thời gian", "timeline"),
    ],
    "THỰC NGHIỆM": [
        ("statistical", "Mô hình thống kê", "query_stats"),
        ("leakage", "Rò rỉ dữ liệu", "policy"),
        ("machine_learning", "Mô hình học máy", "account_tree"),
    ],
    "ỨNG DỤNG": [("forecast", "Demo dự báo", "online_prediction")],
}
page = st.navigation({
    group: [st.Page(APP / "app_pages" / f"{key}.py", title=title, icon=f":material/{icon}:",
                    url_path=key, default=key == "overview") for key, title, icon in items]
    for group, items in groups.items()
}, expanded=True)

try:
    page.run()
except FileNotFoundError as exc:
    if "artifacts" in str(exc):
        st.error("Thiếu bảng trung gian. Chạy `python prepare_artifacts.py` trong dashboard_codex rồi tải lại trang.")
    else:
        st.error(f"Thiếu tệp đầu vào **{Path(exc.filename).name}**. Kiểm tra dữ liệu của đồ án.")
except ImportError as exc:
    st.error(f"Không nạp được thư viện {exc.name}. Kiểm tra các gói trong requirements.txt của dashboard.")
except (KeyError, ValueError, OSError) as exc:
    st.error(f"Không thể hiển thị phần này. Kiểm tra dữ liệu và cấu hình của đồ án. {exc}")
