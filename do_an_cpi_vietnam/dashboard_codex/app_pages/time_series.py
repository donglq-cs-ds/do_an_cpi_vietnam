import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from components.charts import BLUE, INK, TEAL, acf_plot, dates, line, show
from components.layout import caption, header, metrics, note, section, tabs
from components.tables import data_table
from core.data_loader import table
from cpi_forecast.decomposition import seasonal_indices, seasonal_strength, trend_strength
from cpi_forecast.eda import iqr_outliers

header("Phân tích chuỗi thời gian", "Chương 4 · Xu hướng, mùa vụ và sự phụ thuộc theo thời gian của mức thay đổi CPI hằng tháng.")
d = table("02_boc_tach").set_index("date")
acf = table("02_acf").set_index("lag")
TEST_LABELS = {"ADF": "nghiệm đơn vị", "KPSS": "tính dừng"}


def lag_ranges(lags):
    """Gộp các độ trễ liên tiếp thành chuỗi như 1–6, 12."""
    out, lags = [], sorted(lags)
    while lags:
        end = 0
        while end+1 < len(lags) and lags[end+1] == lags[end]+1:
            end += 1
        out.append(f"{lags[0]}–{lags[end]}" if end else str(lags[0]))
        lags = lags[end+1:]
    return ", ".join(out)


def verdicts(frame):
    """Tóm tắt kết luận ADF và KPSS ở mức 5% từ bảng 02 theo từng giai đoạn."""
    parts = []
    for test, meaning in TEST_LABELS.items():
        rows = frame[frame.test == test]
        rejected = rows.loc[rows.p_value < .05, "giai đoạn"].tolist()
        kept = rows.loc[rows.p_value >= .05, "giai đoạn"].tolist()
        text = f"{test} bác bỏ {meaning} ở {', '.join(rejected)}" if rejected else f"{test} không bác bỏ {meaning} ở mẫu nào"
        if rejected and kept:
            text += f" và chưa bác bỏ ở {', '.join(kept)}"
        parts.append(text)
    return ". ".join(parts) + "."


def decomposition():

    metrics([("Độ mạnh xu hướng", f"{trend_strength(d):.3f}", "trending_up"),
             ("Độ mạnh mùa vụ", f"{seasonal_strength(d):.3f}", "calendar_month")])
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=.035)
    for i, (col, label, hue) in enumerate([
        ("observed", "Quan sát", INK), ("trend", "Xu hướng", BLUE),
        ("seasonal", "Mùa vụ", TEAL), ("residual", "Nhiễu", "#7C3AED")], 1):
        fig.add_trace(line(d[col], label, hue=hue, unit="%" if i == 1 else "điểm %"), row=i, col=1)
        fig.update_yaxes(title=label, nticks=4, row=i, col=1)
    dates(fig, len(d))
    fig.update_layout(hoversubplots="axis")
    show(fig, "Phân rã cộng tính. Xu hướng và nhiễu bị khuyết sáu tháng ở mỗi đầu chuỗi.", 530, unified=True)
    caption("Quan sát tính bằng %. Các thành phần tính bằng điểm %. Trung bình trượt tâm làm khuyết sáu tháng ở mỗi đầu chuỗi.")
    section("Chỉ số mùa vụ theo tháng")
    idx = seasonal_indices(d)
    fig = go.Figure(go.Bar(x=idx.index, y=idx, marker_color=TEAL, texttemplate="%{y:.2f}",
                           textposition="outside", cliponaxis=False, hovertemplate="Tháng %{x} · %{y:.4f} điểm %<extra></extra>"))
    fig.update_xaxes(dtick=1, title="Tháng")
    pad = (idx.max()-idx.min())*.18
    fig.update_yaxes(title="Điểm phần trăm", range=[idx.min()-pad, idx.max()+pad])
    show(fig, f"Thành phần mùa vụ cao nhất ở tháng {idx.idxmax()}, thấp nhất ở tháng {idx.idxmin()}.", 270)
    note(f"Tháng {idx.idxmax()} có thành phần mùa vụ cao nhất ({idx.max():+.3f} điểm %), "
         f"tháng {idx.idxmin()} thấp nhất ({idx.min():+.3f} điểm %).")
    with st.expander("Phương pháp phân rã cộng tính"):
        st.markdown("Quan sát = xu hướng + mùa vụ + nhiễu. Nghiên cứu dùng trung bình trượt tâm 2 × 12 "
                    "và chuẩn hóa 12 chỉ số mùa vụ để tổng bằng 0. Độ mạnh của từng thành phần nằm trong [0, 1].")


def correlation():
    metrics([("ACF trễ 1 tháng", f"{acf.at[1, 'acf']:.4f}", "trending_up"),
             ("ACF trễ 12 tháng", f"{acf.at[12, 'acf']:.4f}", "calendar_month"),
             ("Ngưỡng 95%", f"±{acf.bound.iloc[0]:.4f}", "straighten"),
             ("Trễ vượt ngưỡng", f"{acf.exceeds.sum()}/{len(acf)}", "bar_chart")])
    acf_plot(acf.reset_index(), "series_acf", 320)
    with st.expander("Hệ số từng độ trễ và ngưỡng tham chiếu"):
        data_table(acf.reset_index(), f"Hệ số ACF và ngưỡng tin cậy ở các độ trễ từ {acf.index.min()} đến {acf.index.max()} tháng.")
        st.markdown(f"Hai giới hạn xấp xỉ bằng ±1,96 / √n, với n = {len(d)} là số quan sát của chuỗi.")


def stationarity():
    d = table("02_kiem_dinh_tinh_dung")
    section("Kiểm định ADF và KPSS")
    summary = verdicts(d)
    # KPSS trả về biên của bảng tra khi p nằm ngoài khoảng nội suy.
    kpss = d.test.eq("KPSS")
    limits = d.p_value
    d["p_value"] = limits.map(lambda p: "< 0,001" if p < .001 else f"{p:.3f}".replace(".", ","))
    d.loc[kpss & limits.eq(.1), "p_value"] = "≥ 0,10"
    d.loc[kpss & limits.eq(.01), "p_value"] = "≤ 0,01"
    data_table(d.drop(columns="H0"), f"Kết luận ADF và KPSS ở mức ý nghĩa 5% cho toàn mẫu và {len(d)//2-1} giai đoạn.", 3)
    caption("Giá trị p hiển thị đến ba chữ số thập phân. Với KPSS, 0,01 và 0,10 là các biên của bảng tra.")
    note(summary + " Kết luận có thể khác nhau giữa các giai đoạn vì mức trung bình và độ biến động thay đổi theo thời gian.")
    with st.expander("Giả thuyết và mức ý nghĩa"):
        st.markdown("ADF đặt giả thuyết gốc là chuỗi có nghiệm đơn vị. KPSS đặt giả thuyết gốc là chuỗi dừng "
                    "quanh một mức. Cả hai dùng hằng số và mức ý nghĩa 5%.")


tabs("series_tabs", {"Phân rã chuỗi": decomposition, "Tự tương quan": correlation, "Tính dừng": stationarity})
st.divider()
section("Từ đặc trưng chuỗi đến lựa chọn mô hình")
observed = d.observed
exceeding = acf.index[acf.exceeds.astype(bool)].tolist()
season = seasonal_indices(d)
adf = table("02_kiem_dinh_tinh_dung")
rows = [
    ("Phụ thuộc ngắn hạn", f"ACF trễ 1 bằng {acf.at[1, 'acf']:.4f}. Các trễ vượt ngưỡng: {lag_ranges(exceeding) or 'không có'}.",
     "Dùng Naive làm đối chứng, thử MA, SES và AR."),
    ("Mùa vụ", f"Độ mạnh {seasonal_strength(d):.3f}, ACF trễ 12 bằng {acf.at[12, 'acf']:.4f}. "
     f"Tháng {season.idxmax()} có chỉ số mùa vụ cao nhất ({season.max():+.2f} điểm %), "
     f"tháng {season.idxmin()} thấp nhất ({season.min():+.2f} điểm %).",
     "So sánh với SNaive, thử biến lịch hoặc độ trễ 12 tháng."),
    ("Mức thay đổi theo giai đoạn", f"Độ mạnh xu hướng {trend_strength(d):.3f}. {verdicts(adf)}",
     "Thử TSLM, SES, MA và AR với cửa sổ trượt 36, 60, 120 tháng hoặc cửa sổ mở rộng. Chọn độ dài trên Validation."),
    ("Giá trị âm và bằng 0", f"{(observed < 0).sum()} tháng giảm giá, {(observed == 0).sum()} tháng đi ngang.",
     "Phân rã cộng. Đánh giá bằng MAE và RMSE, tránh MAPE."),
    ("Ngoại lệ và nhiễu", f"{len(iqr_outliers(observed))} tháng vượt ngưỡng IQR. Độ lệch chuẩn nhiễu {d.residual.std():.2f} điểm %.",
     "Giữ các quan sát và đánh giá ngoài mẫu. Không coi độ lệch chuẩn nhiễu là ngưỡng RMSE."),
    ("Phân rã hai phía", f"Trung bình trượt tâm 2 × 12 cho {len(d.dropna())} tháng đủ thành phần.",
     "Chỉ dùng phân rã để mô tả. Loại thông tin tương lai khỏi đầu vào dự báo."),
]
st.table(pd.DataFrame(rows, columns=["Đặc trưng", "Bằng chứng thực nghiệm", "Hàm ý lựa chọn mô hình"]),
         hide_index=True, border="horizontal", alt="Sáu đặc trưng và hàm ý thiết kế theo mục 4.4.")
caption("Theo mục 4.4, phân tích toàn mẫu định hướng thiết kế và hạn chế tính độc lập của đánh giá sau đó.")
