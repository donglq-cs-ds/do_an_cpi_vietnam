import streamlit as st

from components.tables import display_model
from core.data_loader import HORIZONS

VARIABLES = {"cpi_pct": "Thay đổi tháng (%)", "cpi_index": "Chỉ số tích lũy"}


def choose(label, options, key, fmt=str):
    return st.segmented_control(label, options, default=options[0], format_func=fmt,
                                key=key, required=True)


def horizon(key):
    return choose("Kỳ hạn dự báo", HORIZONS, key, lambda h: f"{h} tháng")


def variable(key):
    return choose("Chỉ tiêu", list(VARIABLES), key, VARIABLES.get)


def month_range(index, key):
    dates = index.strftime("%m/%Y").tolist()
    left, right = st.columns(2, gap="small")
    start = left.selectbox("Từ tháng", dates, key=f"{key}_start")
    end = right.selectbox("Đến tháng", dates, index=len(dates)-1, key=f"{key}_end")
    lo, hi = dates.index(start), dates.index(end)
    if lo > hi:
        st.warning("Tháng bắt đầu phải trước hoặc trùng với tháng kết thúc.")
        st.stop()
    return slice(lo, hi+1)


def models(key, options, default, label="Cấu hình", **kwargs):
    return st.multiselect(label, options, default=default, key=key, format_func=display_model,
                          select_all=False, placeholder="Chọn cấu hình để so sánh", **kwargs)


def set_selected(key, names):
    st.session_state[key] = names
