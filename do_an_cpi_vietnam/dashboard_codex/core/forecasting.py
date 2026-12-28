"""Dự báo trực tiếp. Mỗi lần gọi chỉ nhận lịch sử đến tháng đã chọn."""
import numpy as np
import pandas as pd
import streamlit as st

from core.data_loader import FAMILIES, HORIZONS, ml_lock, require, stat_lock
from cpi_forecast.models import get_model

MODELS = ["Naive", "SNaive", "AR(1)", *FAMILIES]


def configuration(name, h):
    require(name in MODELS and h in HORIZONS, "Mô hình hoặc kỳ hạn không hợp lệ.")
    if name in FAMILIES:
        lock = ml_lock()[f"{name}_{h}"]
        return lock["model"], lock["spec"]["window"], lock["spec"]
    if name == "AR(1)":
        lock = stat_lock()[h]
        return lock["model"], lock["params"]["window"], {"key": lock["key"], "params": lock["params"]}
    if name == "SNaive":
        return "SNaive (m=12)", 12, {"key": "snaive", "params": {"m": 12}}
    return "Naive", 1, {"key": "naive", "params": {}}


@st.cache_data(show_spinner=False, max_entries=160)
def forecast(history, h, spec):
    require(h in HORIZONS and len(history) > 0 and np.isfinite(history).all(),
            "Lịch sử trống, thiếu giá trị hoặc kỳ hạn không hợp lệ.")
    if "family" in spec:
        from cpi_forecast.ml_models import get_ml_model
        fn = get_ml_model(spec, first_month=history.index[0].month)
    else:
        fn = get_model(spec["key"], **spec["params"])[0]
    dates = pd.date_range(history.index[-1], periods=h+1, freq="MS")[1:]
    return pd.Series(fn(history.to_numpy(copy=True), h), index=dates)


def run_demo(history, h, names):
    paths, configs, messages = {}, [], []
    for name in names:
        try:
            label, minimum, spec = configuration(name, h)
            if len(history) < minimum:
                messages.append(f"{label} cần {minimum} tháng, hiện có {len(history)}. Đã bỏ qua.")
                continue
            paths[name] = forecast(history, h, spec)
            configs.append({"model": name, "Cấu hình áp dụng": label, "Lịch sử tối thiểu (tháng)": minimum})
        except (ImportError, OSError, KeyError, ValueError) as exc:
            messages.append(f"Không thể chạy {name}. Kiểm tra thư viện và tệp cấu hình. {exc}")
    return pd.DataFrame(paths), pd.DataFrame(configs), messages
