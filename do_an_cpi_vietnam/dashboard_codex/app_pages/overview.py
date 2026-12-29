import plotly.graph_objects as go
import streamlit as st

from components.charts import ACTUAL, BLUE, PCT, dates, line, show
from components.filters import month_range, variable
from components.layout import caption, SOURCE, header, metrics, note, section
from core.data_loader import dataset, table
from core.experiments import candidates

header("Phân tích và dự báo CPI Việt Nam",
       "Khảo sát diễn biến giá tiêu dùng và so sánh khả năng dự báo mức thay đổi CPI trước 1, 3 và 6 tháng.")
df = dataset()
try:
    published = table("05_validation_scores").model
    n_ml = published[published.str.startswith(("Ridge(", "SVR(", "RF("))].nunique()
except FileNotFoundError:
    from cpi_forecast.ml_models import candidate_grid
    n_ml = len(candidate_grid())

metrics([
    ("Số quan sát", len(df), "database"),
    ("Phạm vi thời gian", f"{df.index[0]:%m/%Y}–{df.index[-1]:%m/%Y}", "date_range"),
    ("Cấu hình thống kê", len(candidates()), "query_stats"),
    ("Cấu hình học máy", n_ml, "account_tree"),
], [0.88, 1.35, 1, 1])

with st.container(border=True, gap="small"):
    section("Diễn biến CPI Việt Nam")
    left, right = st.columns([1.25, 1])
    with left:
        var = variable("overview_var")
    with right:
        interval = month_range(df.index, "overview")
    s = df[var].iloc[interval]
    pct = var == "cpi_pct"
    unit = "%" if pct else "điểm"
    trace = line(s, ACTUAL, unit=unit, points=len(s) <= 36)
    trace.update(fill="tozeroy", fillcolor="rgba(37,99,235,0.075)", line_width=2.25,
                 hovertemplate="%{x|%m/%Y} · %{y:.2f} " + unit + "<extra></extra>")
    fig = go.Figure(trace)
    dates(fig, len(s))
    fig.update_yaxes(title=PCT if pct else "Chỉ số (12/1995 = 100)", nticks=6)
    if len(s) > 1 and s.max() != s.min():
        span = s.max() - s.min()
        fig.update_yaxes(range=[s.min()-.14*span, s.max()+.21*span])
        peak = s.idxmax()
        fig.add_scatter(x=[peak], y=[s.max()], mode="markers", marker=dict(size=9, color=BLUE),
                        showlegend=False, hoverinfo="skip")
        fig.add_annotation(x=peak, y=s.max(), showarrow=False, yshift=19, font_color=BLUE,
                           xanchor="left" if peak < s.index[len(s)//2] else "right",
                           text=f"<b>{s.max():.2f} {unit}</b> · {peak:%m/%Y}")
    show(fig, f"{len(s)} tháng, từ {s.min():.2f} đến {s.max():.2f} {unit}.", 315, key="cpi_history")
    if pct:
        note(f"Trong {len(s)} tháng đã chọn, CPI tăng {int((s>0).sum())} tháng, giảm {int((s<0).sum())} tháng "
             f"và đi ngang {int((s==0).sum())} tháng.")
    else:
        note(f"Chỉ số tích lũy từ {s.iloc[0]:.2f} điểm vào {s.index[0]:%m/%Y} đến "
             f"{s.iloc[-1]:.2f} điểm vào {s.index[-1]:%m/%Y}. Gốc tháng 12/1995 bằng 100.")

section("Quy trình nghiên cứu")
steps = [("Chuẩn hóa", "Ghép ba nguồn theo tháng"), ("Khám phá", "Phân rã và kiểm định"),
         ("Thực nghiệm", "So sánh và khóa cấu hình"), ("Dự báo", "Đối chiếu theo kỳ hạn")]
for i, (col, (title, desc)) in enumerate(zip(st.columns(4), steps), 1):
    with col.container(gap="xxsmall"):
        st.markdown(f":blue-badge[0{i}] **{title}**" + ("  :material/arrow_forward:" if i < 4 else ""))
        caption(desc)
caption(f"{SOURCE} Mỗi quan sát ghi mức thay đổi so với tháng trước (%) và chỉ số tích lũy (12/1995 = 100).")
