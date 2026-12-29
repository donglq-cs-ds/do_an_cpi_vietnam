"""Trình bày thống nhất các so sánh cuốn chiếu."""
import pandas as pd
import streamlit as st

from components.charts import POINTS, bar, errors, forecast_chart, tracking_scatter
from components.filters import models
from components.layout import caption, section
from components.tables import data_table, display_model
from core.data_loader import dataset, split_data
from core.experiments import scores, supplementary


def tracking(summary, actual, label, *, validation_key=None, test_bars=False, r_label="Pearson r"):
    section(label)
    result = summary[["corr", "std_pred"]].copy()
    result["std_true"] = actual.std()
    if validation_key:
        tracking_scatter(summary, actual, validation_key)
        result["Đạt bộ lọc"] = result["corr"] > 0
    if test_bars:
        left, right = st.columns(2)
        with left:
            bar(result["corr"], r_label, "ml_corr", "Hệ số r")
        with right:
            bar(result.std_pred, "Độ lệch chuẩn dự báo", "ml_std", POINTS, reference=actual.std())
        caption(f"Đường đứt là độ lệch chuẩn thực tế của {len(actual)} tháng đích ({actual.std():.4f} điểm %).")
    details = st.expander("Bảng độ bám và độ lệch chuẩn") if validation_key or test_bars else st.container()
    with details:
        data_table(result.rename(columns={"corr": r_label}).rename_axis("model").reset_index(),
                   label + " và mức dao động thực tế.")
        caption(f"ĐLC là độ lệch chuẩn mẫu, tính bằng điểm phần trăm. {r_label} đo mức đồng biến với thực tế.")


def evaluation(fc, summary, names, h, key):
    section(f"Dự báo và thực tế · h = {h} tháng")
    forecast_chart(fc, names, h, key)
    errors(summary.loc[names], key)


def extra_test(options, h, ml=False):
    st.divider()
    section("Đánh giá bổ sung")
    caption("Tính riêng trên Test theo yêu cầu. Các kết quả dưới đây không tham gia lựa chọn hoặc bảng chính thức.")
    key = f"extra_{'ml' if ml else 'stat'}_{h}"
    extra = models(key, options, [], "Cấu hình bổ sung")
    if not extra:
        return
    if ml and not st.button("Tính đánh giá bổ sung", key=key+"_run"):
        return
    _, _, test = split_data()
    y = dataset().cpi_pct
    forecasts = []
    for name in extra:
        with st.spinner(f"Đang đánh giá {display_model(name)}…"):
            forecasts.append(supplementary(y, len(y)-len(test), name, h, ml))
    fc = pd.concat(forecasts, ignore_index=True)
    forecast_chart(fc, extra, h, key+"_lines")
    data_table(scores(fc, h).reset_index(), "Đánh giá bổ sung, RMSE, MAE và độ lệch chuẩn theo điểm phần trăm.")
    caption("Đánh giá bổ sung · RMSE, MAE và độ lệch chuẩn dự báo tính bằng điểm phần trăm.")
