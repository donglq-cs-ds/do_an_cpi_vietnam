import re

import pandas as pd
import streamlit as st

STATS = {"count": "Số tháng", "mean": "Trung bình", "median": "Trung vị", "std": "Độ lệch chuẩn",
         "min": "Nhỏ nhất", "max": "Lớn nhất", "n_negative": "Số tháng âm",
         "q1": "Q1", "q3": "Q3", "iqr": "IQR"}
COLUMNS = {
    **STATS, "date": "Tháng", "year": "Năm", "month": "Tháng trong năm",
    "cpi_pct": "Thay đổi (%)", "cpi_index": "Chỉ số tích lũy", "cpi_prev100": "Tháng trước = 100",
    "model": "Mô hình", "horizon": "Kỳ hạn", "n": "Số tháng", "corr": "Pearson r",
    "std_pred": "ĐLC dự báo", "std_true": "ĐLC thực tế", "gain_vs_stat_pct": "Giảm RMSE so với Thống kê (%)",
    "target_date": "Tháng đích", "origin_date": "Tháng gốc", "error": "Sai số (điểm %)",
    "y_true": "Thực tế (%)", "y_pred": "Dự báo (%)", "lag": "Độ trễ", "acf": "ACF",
    "bound": "Ngưỡng", "exceeds": "Vượt ngưỡng", "tap": "Tập", "mean_t": "Thống kê t",
    "mean_p": "p của t", "lb_Q": "Ljung–Box Q", "lb_p": "p của Q", "n_lag_exceed": "Số trễ vượt ngưỡng",
    "white_noise": "Đạt cả 3 tiêu chí", "stat": "Thống kê", "p_value": "Giá trị p", "lags": "Độ trễ",
    "ket_luan": "Kết luận", "test": "Kiểm định", "giai đoạn": "Giai đoạn",
    "tháng đích": "Tháng đích", "Tầm h": "Kỳ hạn", "n (T1–T2)": "Số tháng 1–2",
    "n (tháng khác)": "Số tháng khác", "Giảm RMSE – Test (%)": "Giảm trên Test (%)",
}


def _window(value):
    return f"{value}T" if value.isdigit() else "mở rộng"


def display_model(name):
    if name == "RF":
        return "Random Forest"
    name = name.replace("TSLM_pure", "TSLM").replace("TSLM_seas", "TSLM mùa vụ")
    name = re.sub(r"^MA\((\d+|Expanding)\)", lambda m: f"MA · {_window(m.group(1))}", name)
    name = name.replace("SNaive (m=12)", "SNaive · 12T")
    name = name.replace("max_depth=", "sâu ").replace("min_samples_leaf=", "lá ≥ ")
    name = name.replace("alpha=", "α=").replace("epsilon=", "ε=")
    name = re.sub(r"\(w=(\d+|Expanding)(,.*)?\)$",
                  lambda m: f" · {_window(m.group(1))}{m.group(2) or ''}", name)
    return name.replace(",", ", ")


def descriptive_table(frame, alt):
    """Bảng dọc có cả số đếm và đại lượng liên tục trong một cột."""
    result = frame.copy()
    for col in frame:
        result[col] = [f"{v:.0f}" if k in ("count", "n_negative") else f"{v:.3f}"
                       for k, v in frame[col].items()]
    data_table(result.rename(index=STATS).rename_axis("Thống kê").reset_index(), alt)


def data_table(data, alt, digits=4, **kwargs):
    df = data.copy()
    for col in ("model", "Mô hình", "Cấu hình áp dụng"):
        if col in df:
            df[col] = df[col].map(display_model, na_action="ignore")
    df = df.rename(columns=COLUMNS)
    config = {}
    for col in df:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            config[col] = st.column_config.DateColumn(format="MM/YYYY")
        elif pd.api.types.is_float_dtype(s):
            places = 2 if "RMSE" in col and "%" in col else digits
            config[col] = st.column_config.NumberColumn(format=f"%.{places}f")
        elif pd.api.types.is_bool_dtype(s):
            df[col] = s.map({True: "Có", False: "Không"})
    if len(df) <= 14:
        kwargs["height"] = "content"
    st.dataframe(df, hide_index=True, column_config=config, alt=alt, placeholder="—", **kwargs)


def diagnostics(df, alt):
    cols = ["model", "tap", "n", "mean", "mean_t", "mean_p", "n_lag_exceed", "lb_Q", "lb_p", "white_noise"]
    data_table(df[[c for c in cols if c in df]], alt, digits=3)
    with st.expander("Cách đọc chẩn đoán một bước"):
        st.markdown("Sai số bằng thực tế trừ dự báo, tính bằng điểm phần trăm. "
                    "Nghiên cứu xem phần dư tương thích với nhiễu trắng khi kiểm định t cho trung bình "
                    "bằng 0 và Ljung–Box ở 12 độ trễ đều có p > 0,05, đồng thời tối đa một hệ số ACF vượt ngưỡng 95%.")
