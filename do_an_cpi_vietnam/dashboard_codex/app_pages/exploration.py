import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import BLUE, PCT, TEAL, show
from components.filters import month_range, variable
from components.layout import caption, SOURCE, header, metrics, note, section, tabs
from components.tables import STATS, data_table, descriptive_table
from core.data_loader import dataset, table
from cpi_forecast import eda

header("Khám phá dữ liệu", "Chương 3–4 · Kiểm tra chuỗi CPI, phân phối và các tháng có biến động bất thường.")
df = dataset()
PERIODS = [(1996, 2005), (2006, 2012), (2013, 2019), (2020, df.index[-1].year)]


def records():
    st.markdown(SOURCE)
    with st.expander("Quy trình tiền xử lý và từ điển dữ liệu"):
        st.markdown("Chuyển bảng rộng thành mỗi tháng một dòng, chuẩn hóa năm và tháng, ghép chuỗi IMF 1996–2005, bảng V1101 của NSO 2006–2025 và số liệu năm 2026, "
                    "sau đó sắp xếp và kiểm tra chuỗi liên tục. Giữ nguyên độ chính xác của dữ liệu gốc.")
        st.markdown("- **Tháng** được ghi theo ngày đầu tháng.\n"
                    "- **Chỉ số so với tháng trước** lấy tháng liền trước bằng 100.\n"
                    "- **Thay đổi (%)** bằng chỉ số này trừ 100, là đại lượng cần dự báo.\n"
                    "- **Chỉ số tích lũy** nhân dồn tỷ lệ giá qua các tháng, lấy tháng 12/1995 bằng 100.")
    sub = df.iloc[month_range(df.index, "records")]
    gaps = pd.date_range(sub.index[0], sub.index[-1], freq="MS").difference(sub.index)
    metrics([("Số tháng", len(sub), "calendar_month"), ("Ô thiếu", int(sub.isna().sum().sum()), "rule"),
             ("Tháng trùng", int(sub.index.duplicated().sum()), "content_copy"),
             ("Tháng bị thiếu", len(gaps), "event_busy")])
    data_table(sub.reset_index(), "Dữ liệu CPI gốc và hai biến phân tích trong kỳ đã chọn.", 2, height=350)
    st.download_button("Tải CSV đã lọc", sub.to_csv().encode("utf-8-sig"), "cpi_viet_nam.csv", "text/csv",
                       icon=":material/download:", on_click="ignore")


def outliers(s, unit):
    low, high = eda.iqr_bounds(s)
    extreme = eda.iqr_outliers(s)
    st.markdown(f"**{len(extreme)} tháng ngoài khoảng IQR mở rộng** · từ {low:.3f} đến {high:.3f} {unit}.")
    if len(extreme):
        data_table(extreme.to_frame().reset_index(), "Các tháng nằm ngoài hai ngưỡng IQR.", 2)
    with st.expander("Quy tắc nhận diện ngoại lệ"):
        st.markdown("IQR = Q3 − Q1. Hai ngưỡng là Q1 − 1,5 × IQR và Q3 + 1,5 × IQR. "
                    "Các tháng vượt ngưỡng vẫn được giữ trong mẫu nghiên cứu.")


def descriptive():
    var = variable("eda_var")
    s = df[var]
    unit = "%" if var == "cpi_pct" else "điểm"
    d = eda.describe_series(s)
    metrics([(STATS[k], f"{d[k]:.3f}", icon) for k, icon in
             [("mean", "functions"), ("std", "straighten"), ("min", "south"), ("max", "north")]])
    axis = PCT if unit == "%" else "Chỉ số (12/1995 = 100)"
    left, right = st.columns([3, 2])
    with left:
        section("Phân phối tần số")
        hist = go.Figure(go.Histogram(x=s, marker_color=BLUE, nbinsx=32,
                                     hovertemplate="%{x} · %{y} tháng<extra></extra>"))
        hist.update_layout(bargap=.07, xaxis_title=axis, yaxis_title="Số tháng")
        show(hist, f"Trung bình {d['mean']:.3f} {unit} trong {len(s)} tháng.", 270)
        caption(f"Trung bình {s.mean():.3f} {unit} và trung vị {s.median():.3f} {unit}.")
    with right:
        section("Khoảng tứ phân vị")
        box = go.Figure(go.Box(y=s, name=axis, marker_color=TEAL, quartilemethod="linear",
                               boxpoints="outliers", hoverinfo="y"))
        show(box, f"Nửa giữa của mẫu từ {d.q1:.3f} đến {d.q3:.3f} {unit}.", 270)
        caption(f"50% quan sát ở giữa nằm trong khoảng {d.q1:.3f}–{d.q3:.3f} {unit}.")
    section(f"Thống kê toàn mẫu ({unit})")
    descriptive_table(d.to_frame("Giá trị"), f"Các chỉ số toàn mẫu theo {unit}, trừ số tháng.")
    outliers(s, unit)


def periods():
    s = df.cpi_pct
    section("Thay đổi CPI theo năm (%)")
    annual = eda.yearly_summary(s)
    annual.insert(0, "count", s.groupby(s.index.year).size())
    mean, std = annual["mean"], annual["std"]
    band = go.Figure()
    band.add_scatter(x=annual.index, y=mean-std, mode="lines", line_width=0, hoverinfo="skip", showlegend=False)
    band.add_scatter(x=annual.index, y=mean+std, mode="lines", line_width=0, hoverinfo="skip",
                     fill="tonexty", fillcolor="rgba(29,78,216,0.15)", name="Trung bình ± 1 độ lệch chuẩn")
    band.add_scatter(x=annual.index, y=mean, mode="lines+markers", line_color=BLUE, name="Trung bình tháng",
                     customdata=annual[["count", "std"]], legendrank=1,
                     hovertemplate="%{x} · %{customdata[0]:.0f} tháng<br>Trung bình %{y:.3f}%"
                                   "<br>Độ lệch chuẩn %{customdata[1]:.3f} điểm %<extra></extra>")
    band.update_xaxes(dtick=1, tickformat="d")
    band.update_yaxes(title=PCT)
    show(band, "Trung bình tháng của từng năm và dải một độ lệch chuẩn mẫu.", 315, legend=True)
    caption(f"Vùng tô là dải biến động trong năm, không phải khoảng tin cậy. "
            f"Năm {annual.index[-1]} có {annual['count'].iloc[-1]} tháng quan sát.")
    with st.expander("Bảng thống kê theo năm"):
        data_table(annual.rename_axis("Năm").reset_index(), "Mức thay đổi CPI hàng tháng trong từng năm.", 3, height=240)
    section("Phân phối theo tháng trong năm")
    fig = go.Figure()
    for m, part in s.groupby(s.index.month):
        fig.add_trace(go.Box(y=part, name=f"T{m}", quartilemethod="linear",
                             marker_color=TEAL if m <= 2 else BLUE, hoverinfo="y+name"))
    fig.update_yaxes(title=PCT)
    show(fig, "Đối chiếu phân phối thay đổi CPI giữa 12 tháng trong năm.", 320)
    monthly = table("02_thong_ke_theo_thang").set_index("date")
    note(f"Tháng {monthly['mean'].idxmax()} có mức tăng trung bình cao nhất ({monthly['mean'].max():.3f}%). "
         f"Tháng {monthly['mean'].idxmin()} có mức thấp nhất ({monthly['mean'].min():.3f}%).")
    section("Thay đổi trung bình theo giai đoạn (%)")
    profile = eda.monthly_profile_by_period(s, PERIODS)
    profile.columns = [f"{a}–{b}" if b < df.index[-1].year else f"{a}–{df.index[-1]:%m/%Y}" for a, b in PERIODS]
    profile.insert(0, "Toàn mẫu", monthly["mean"])
    data_table(profile.rename_axis("Tháng").reset_index(), f"Trung bình từng tháng của {len(PERIODS)} giai đoạn.", 3)
    with st.expander("Thống kê chi tiết từng tháng"):
        data_table(monthly.rename_axis("Tháng").reset_index(), "Trung vị, độ phân tán và các tứ phân vị theo tháng.", 3)
    section("Tháng có biến động bất thường")
    outliers(s, "%")


tabs("eda_tabs", {"Dữ liệu": records, "Thống kê mô tả": descriptive, "Phân tích theo thời gian": periods})
