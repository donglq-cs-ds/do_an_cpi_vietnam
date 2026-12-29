"""Quy ước màu, trục và chú giải thống nhất cho Plotly."""
import re

import plotly.graph_objects as go
import streamlit as st

from components.layout import caption, note
from components.tables import display_model

INK, BLUE, GRID = "#0F172A", "#1D4ED8", "#E5E7EB"
RED, TEAL, MUTED = "#DC2626", "#087F8C", "#475569"
ACTUAL = "Thực tế"
PCT = "Thay đổi CPI (%)"
POINTS = "Điểm phần trăm"
COLORS = {
    ACTUAL: INK, "Thống kê": "#2563EB", "Ridge": "#059669", "SVR": "#EA580C",
    "Random Forest": "#7C3AED", "RF": "#7C3AED", "Naive": "#64748B", "SNaive": "#94A3B8",
    "Rò rỉ": RED, "Dự báo chuẩn": "#2563EB", "Chỉ quá khứ": TEAL, "Chuỗi mượt": "#A16207",
}
# Màu theo họ mô hình. Cửa sổ dài hơn được pha nhạt hơn để phân biệt cùng một họ.
FAMILY_COLORS = {
    "AR(1,12)": "#15803D", "AR(1)": "#2563EB", "TSLM_seas": "#BE185D", "TSLM_pure": "#6D28D9",
    "SES": "#C2410C", "MA": "#0D9488", "Ridge": "#059669", "SVR": "#EA580C", "RF": "#7C3AED",
}
WINDOW_TINT = {"36": 0, "60": .22, "120": .42, "Expanding": .6}


def _tint(hue, amount):
    rgb = [int(hue[i:i+2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255-c)*amount):02X}" for c in rgb)


def color(name):
    if name in COLORS:
        return COLORS[name]
    family = next((k for k in FAMILY_COLORS if name.startswith(k)), None)
    if family is None:
        return BLUE
    found = re.search(r"w=(\d+|Expanding)|^MA\((\d+|Expanding)\)", name)
    window = (found.group(1) or found.group(2)) if found else None
    return _tint(FAMILY_COLORS[family], WINDOW_TINT.get(window, 0))


def show(fig, alt, height=345, legend=False, unified=False, key=None):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=16, t=18, b=8),
        font=dict(family="Arial, sans-serif", color=INK, size=14), separators=",.",
        hovermode="x unified" if unified else "closest",
        hoverlabel=dict(bgcolor="white", font_size=14, namelength=-1),
        showlegend=legend, legend=dict(orientation="h", y=1.03, yanchor="bottom", x=0, font_size=14,
                                      traceorder="normal", groupclick="toggleitem"),
    )
    fig.update_xaxes(gridcolor=GRID, showgrid=False, automargin=True, tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#94A3B8", automargin=True, tickfont_color=MUTED)
    st.plotly_chart(fig, theme=None, width="stretch", height=height, key=key, alt=alt,
                    config={"displaylogo": False, "scrollZoom": False, "displayModeBar": False,
                            "doubleClick": "reset"})


def dates(fig, n):
    fig.update_xaxes(type="date", tickformat="%m/%Y" if n < 75 else "%Y",
                     hoverformat="%m/%Y", nticks=min(10, n) if n > 1 else 2)


def line(series, name, dash="solid", unit="%", points=False, hue=None):
    emphasis = name == ACTUAL
    return go.Scatter(x=series.index, y=series, name=display_model(name), connectgaps=False,
                      line=dict(color=hue or color(name), width=2.8 if emphasis else 1.9, dash=dash),
                      mode="lines+markers" if points or len(series) == 1 else "lines",
                      marker=dict(size=6 if emphasis else 5), legendrank=0 if emphasis else 100,
                      hovertemplate="%{fullData.name} · %{y:.3f} " + unit + "<extra></extra>")


def comparison(frame, alt, key, origin=None):
    fig = go.Figure()
    count = {}
    for name in frame:
        if name == ACTUAL:
            continue
        hue = color(name)
        i = count.get(hue, 0)
        count[hue] = i+1
        dashed = name in ("Naive", "Rò rỉ", "SNaive", "Chuỗi mượt")
        dash = ("dash", "dot", "dashdot")[i % 3] if dashed or i else "solid"
        if name == "SNaive":
            dash = "dot"
        s = frame[name]
        if origin is not None:
            s = s.loc[origin:].copy()
            s.loc[origin] = frame.loc[origin, ACTUAL]
        trace = line(s, name, dash=dash, points=origin is not None)
        if origin is not None:
            # Nối đường tại mốc quan sát, không coi mốc này là một dự báo.
            trace.hovertemplate = ["Mốc gốc · %{y:.3f}%<extra></extra>"] + [trace.hovertemplate]*(len(s)-1)
            trace.marker.size = [4] + [6]*(len(s)-2) + [10]
        fig.add_trace(trace)
    fig.add_trace(line(frame[ACTUAL], ACTUAL, points=len(frame) <= 50))
    if origin is not None:
        fig.add_vrect(x0=origin, x1=frame.index[-1], fillcolor=BLUE, opacity=.08, line_width=0, layer="below")
        fig.add_vline(x=origin, line_dash="dash", line_color=MUTED)
        fig.add_annotation(x=origin, y=1, yref="paper", text=f"Gốc {origin:%m/%Y}", showarrow=False,
                           bgcolor="white", font_color=MUTED, xanchor="right")
    fig.update_yaxes(title=PCT)
    dates(fig, len(frame))
    if len(frame.columns) > 9:
        fig.update_traces(hovertemplate="%{x|%m/%Y} · %{fullData.name} · %{y:.3f}%<extra></extra>")
    if len(frame) > 1:
        # Ghi rõ tháng đích cuối cùng kể cả khi kỳ cuối không tròn năm.
        intervals = 4 if origin is not None else 7
        step = max(1, (len(frame)-2)//intervals + 1)
        ticks = list(frame.index[:-step:step]) + [frame.index[-1]]
        fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=[t.strftime("%m/%Y") for t in ticks])
    show(fig, alt, min(550, 360 + 16 * (len(frame.columns)//3)), len(frame.columns) > 1,
         len(frame.columns) <= 9, key)


def forecast_chart(fc, names, h, key):
    part = fc[(fc.horizon == h) & fc.model.isin(names)]
    frame = part.pivot(index="target_date", columns="model", values="y_pred")[names]
    frame[ACTUAL] = part.groupby("target_date").y_true.first()
    comparison(frame, f"Thay đổi CPI thực tế và dự báo trước {h} tháng trên {len(frame)} tháng đích.", key)
    note(f"{len(frame)} tháng đích từ {frame.index.min():%m/%Y} đến {frame.index.max():%m/%Y}. "
         f"Mỗi điểm dự báo sử dụng lịch sử kết thúc trước tháng đích {h} tháng.")


def bar(series, title, key, unit=POINTS, digits=4, hues=None, reference=None, height=None, padding=.32):
    labels = [display_model(str(n)) for n in series.index]
    fig = go.Figure(go.Bar(x=series, y=labels, orientation="h",
                           marker_color=hues or [color(str(n)) for n in series.index],
                           texttemplate="%{x:." + str(digits) + "f}", textposition="outside",
                           cliponaxis=False, textfont_color=INK,
                           hovertemplate="%{y} · %{x:.6f} " + unit + "<extra></extra>"))
    fig.update_yaxes(autorange="reversed", type="category", showgrid=False, ticklabelstandoff=5)
    low, high = min(0, series.min()), max(0, series.max(), reference or 0)
    # Nhãn đặt ngoài cột cần khoảng trống ở cả hai đầu khi có giá trị âm.
    pad = max(high-low, .01)*padding
    fig.update_xaxes(title=unit, range=[low-pad if low < 0 else 0, high+pad],
                     zeroline=True, zerolinewidth=1.5)
    if reference is not None:
        fig.add_vline(x=reference, line_color=INK, line_dash="dash", line_width=1.6, layer="below")
        # Tách số liệu khỏi đường tham chiếu kể cả khi hai độ lệch chuẩn sát nhau.
        fig.update_traces(textposition="none")
        for label, value in zip(labels, series):
            fig.add_annotation(x=1, xref="paper", xanchor="right", y=label, showarrow=False,
                               text=f"{value:.{digits}f}".replace(".", ","))
    st.markdown(f"**{title}**")
    show(fig, f"{title} theo từng cấu hình, đơn vị {unit}.", height or max(216, 81+len(series)*30), key=key)


def errors(scores, key):
    for col, metric in zip(st.columns(2), ("RMSE", "MAE")):
        with col:
            s = scores[metric].sort_values()
            bar(s, metric, f"{key}_{metric}")
            caption(f"Thấp nhất trong nhóm hiển thị · {display_model(s.index[0])} ({s.iloc[0]:.4f} điểm %)")


def tracking_scatter(summary, actual, key):
    """Hiển thị điều kiện một bước trước khi so sánh sai số từng kỳ hạn."""
    std = actual.std()
    valid = summary.dropna(subset=["corr", "std_pred"])
    fig = go.Figure()
    passes = valid["corr"] > 0
    for mask, label, hue, symbol in [(passes, "Đạt · r > 0", TEAL, "circle"),
                                      (~passes, "Không đạt · r ≤ 0", RED, "diamond")]:
        group = valid.loc[mask]
        if group.empty:
            continue
        fig.add_scatter(x=group.std_pred, y=group["corr"], mode="markers", name=label,
                        text=[display_model(n) for n in group.index], customdata=group[["RMSE", "MAE"]],
                        marker=dict(color=hue, symbol=symbol, size=12, opacity=.85,
                                    line=dict(color="white", width=1)),
                        hovertemplate="<b>%{text}</b><br>Pearson r = %{y:.4f}<br>ĐLC dự báo %{x:.4f} điểm %"
                                      "<br>RMSE %{customdata[0]:.4f} · MAE %{customdata[1]:.4f} điểm %"
                                      "<extra>%{fullData.name}</extra>")
    fig.add_hline(y=0, line_color=MUTED, line_width=1.5, layer="below")
    fig.add_vline(x=std, line_color=BLUE, line_dash="dash", line_width=1.6, layer="below")
    fig.update_xaxes(title="Độ lệch chuẩn dự báo (điểm %)", range=[0, 1.08*max(std, valid.std_pred.max())])
    low, high = min(0, valid["corr"].min()), max(0, valid["corr"].max())
    pad = max(.03, (high-low)*.12)
    fig.update_yaxes(title="Pearson r", range=[low-pad, high+pad], zeroline=False)
    show(fig, "Độ bám một bước trên Validation. Chỉ các điểm có tương quan dương đạt bộ lọc.",
         325, legend=True, key=key)
    caption(f"Đường đứt là độ lệch chuẩn thực tế ({std:.4f} điểm %). "
            f"{passes.sum()}/{len(summary)} cấu hình hiển thị có r > 0 ở h = 1.")
    if len(valid) < len(summary):
        caption("Cấu hình có tương quan không xác định được loại khỏi biểu đồ và không đạt bộ lọc.")


def acf_plot(acf, key, height=295):
    bound = acf["bound"].iloc[0]
    fig = go.Figure(go.Bar(x=acf.lag, y=acf.acf, marker_color=acf.exceeds.map({True: BLUE, False: "#94A3B8"}), width=0.45,
                           hovertemplate="Trễ %{x} tháng · ACF %{y:.4f}<extra></extra>"))
    for b in (bound, -bound):
        fig.add_hline(y=b, line_color=RED, line_dash="dash", line_width=1.3)
    fig.update_xaxes(title="Độ trễ (tháng)", dtick=1)
    fig.update_yaxes(title="ACF")
    show(fig, f"{acf.exceeds.sum()} độ trễ có hệ số vượt ngưỡng ±{bound:.3f}.", height, key=key)
    caption(f"Cột xanh vượt ngưỡng 95% (±{bound:.4f}), cột xám nằm trong hai đường đứt.")
