import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import (BLUE, MUTED, PCT, POINTS, TEAL, acf_plot,
                               dates, line, show)
from components.evaluation import evaluation, extra_test, tracking
from components.filters import choose, horizon, models, set_selected
from components.layout import caption, header, note, section, tabs
from components.tables import data_table, descriptive_table, diagnostics, display_model
from core.data_loader import HORIZONS, read_json, require, split_data, stat_lock, table
from core.experiments import BENCH, baselines, candidates, experiment, scores, train_errors
from cpi_forecast.diagnostics import residual_acf_table
from cpi_forecast.eda import describe_series

header("Mô hình thống kê", "Chương 5–6 · Chọn cấu hình trên Validation và kiểm thử cuốn chiếu trên Test.")
train, val, test = split_data()
lock = stat_lock()
names = list(candidates())


def design():
    section("Phân chia chuỗi theo thời gian")
    fig = go.Figure()
    for label, part, hue in zip(["Train", "Validation", "Test"], [train, val, test], [BLUE, TEAL, "#7C3AED"]):
        name = f"{label} · {len(part)} tháng"
        fig.add_vrect(x0=part.index[0], x1=part.index[-1] + pd.offsets.MonthBegin(),
                      fillcolor=hue, opacity=.075, line_width=0)
        fig.add_trace(line(part, name, hue=hue))
    fig.update_yaxes(title=PCT)
    dates(fig, sum(map(len, [train, val, test])))
    show(fig, "Ba tập liên tiếp dùng để huấn luyện, xác thực và kiểm thử.", 300, legend=True, unified=True)
    caption(" · ".join(f"{label} {part.index[0]:%m/%Y}–{part.index[-1]:%m/%Y}"
                         for label, part in zip(["Train", "Validation", "Test"], [train, val, test])))
    with st.expander("So sánh đặc điểm Train và Validation"):
        d = pd.DataFrame({"Train": describe_series(train), "Validation": describe_series(val)})
        descriptive_table(d, "Phân phối mức thay đổi CPI của Train và Validation.")
    section("Sáu họ mô hình")
    info = {"naive": "Giá trị gần nhất", "snaive": "Cùng tháng năm trước", "ma": "Trung bình trượt",
            "ses": "San bằng mũ đơn", "tslm": "Hồi quy xu hướng, có hoặc không có biến giả T1–T2",
            "ar": "Tự hồi quy với trễ 1 hoặc trễ 1 và 12"}
    specs = candidates()
    rows = [{"Họ": {"naive": "Naive", "snaive": "SNaive"}.get(family, family.upper()), "Cách dự báo": text,
             "Cấu hình": " / ".join(display_model(name) for name, (key, _) in specs.items() if key == family)}
            for family, text in info.items()]
    st.table(pd.DataFrame(rows), hide_index=True, border="horizontal", alt="Sáu họ và 14 cấu hình thống kê.")
    caption("24T và 36T tương ứng với cửa sổ 24 và 36 tháng.")
    section("Minh họa dự báo cuốn chiếu")
    origins = [train.index[-1], *val.index[:2]]
    demo = {"Tháng gốc": origins}
    for h in HORIZONS:
        demo[f"Đích h={h}"] = [t + pd.offsets.MonthBegin(h) for t in origins]
    data_table(pd.DataFrame(demo), "Ba tháng gốc đầu tiên và các tháng đích trên Validation.")
    caption("Sau mỗi lượt, thêm một quan sát vừa công bố và dịch tháng gốc lên một tháng. Chỉ chấm đúng bước h.")
    with st.expander("Tiêu chí và quy tắc lựa chọn"):
        st.markdown("Giữ cấu hình có Pearson r ở h = 1 dương, kể cả hai đối chứng nếu đạt. "
                    "Loại tương quan không xác định. Chọn RMSE nhỏ nhất trong nhóm còn lại ở từng kỳ hạn, "
                    "đồng thời báo cáo MAE. Cả hai sai số đều tính bằng điểm phần trăm.")
        st.latex(r"e_t=y_t-\hat y_t,\quad \mathrm{RMSE}=\sqrt{\tfrac1n\sum_t e_t^2},\quad "
                 r"\mathrm{MAE}=\tfrac1n\sum_t|e_t|")


def validation():
    with st.container(horizontal=True, vertical_alignment="bottom"):
        h = horizon("stat_val_h")
        st.button("Chọn tất cả", key="stat_all", on_click=set_selected, args=("stat_val_models", names))
        for label, families in [("Đối chứng", ("naive", "snaive")), ("MA + SES", ("ma", "ses")),
                                ("TSLM", ("tslm",)), ("AR", ("ar",))]:
            group = [n for n, (family, _) in candidates().items() if family in families]
            st.button(label, key=f"stat_{families[0]}", on_click=set_selected, args=("stat_val_models", group))
        st.button("Bỏ chọn tất cả", key="stat_none", on_click=set_selected, args=("stat_val_models", []))
    chosen = models("stat_val_models", names, names, "Cấu hình thống kê")
    if not chosen:
        st.info("Chọn ít nhất một cấu hình để xem dự báo trên Validation.")
        return
    fc = experiment("validation")
    evaluation(fc, scores(fc, h), chosen, h, "stat_val")
    track = scores(fc, 1).loc[chosen]
    tracking(track, val, "Độ bám và điều kiện chọn · h = 1", validation_key="stat_tracking")
    caption("Quy tắc một bước áp dụng cho cả ba kỳ hạn. Bộ lọc hiển thị không thay đổi cấu hình đã khóa.")
    section("Ba kỳ hạn trên cùng tập tháng đích")
    shared = val.iloc[max(HORIZONS)-1:]
    caption(f"{len(shared)} tháng từ {shared.index[0]:%m/%Y} đến {shared.index[-1]:%m/%Y} · điểm phần trăm.")
    common = table("03a_rmse_cung_tap_thang_dich").merge(table("03a_mae_cung_tap_thang_dich"), on="model")
    common = common.set_index("model").loc[chosen]
    names_shown = [display_model(n) for n in chosen]
    ticks = [n.replace(" · ", "<br>").replace("TSLM mùa vụ", "TSLM<br>mùa vụ")
             .replace("AR(1, 12)", "AR<br>(1, 12)") for n in names_shown]
    fig = go.Figure()
    for k, hue in zip(HORIZONS, [BLUE, TEAL, "#7C3AED"]):
        fig.add_bar(x=names_shown, y=common[f"RMSE h={k}"], name=f"h = {k}", marker_color=hue,
                    hovertemplate="RMSE %{y:.4f} điểm %<extra>%{fullData.name}</extra>")
    fig.update_xaxes(type="category", tickmode="array", tickvals=names_shown, ticktext=ticks, tickangle=0)
    fig.update_yaxes(title="RMSE (điểm %)", rangemode="tozero")
    fig.update_layout(barmode="group", bargap=.24)
    show(fig, "RMSE của ba kỳ hạn trên cùng 31 tháng đích của Validation.", 340, True, True, "stat_common")
    with st.expander("Bảng RMSE và MAE trên cùng tập tháng đích"):
        data_table(common.reset_index(), "Sai số của ba kỳ hạn sau khi đồng nhất tháng đích.")


def phase_comparison(dev, test_fc):
    fig = go.Figure()
    for phase, fc, hue in [("Validation", dev, BLUE), ("Test", test_fc, TEAL)]:
        locked, benchmark = [], []
        for k in HORIZONS:
            rmse = scores(fc, k)["RMSE"]
            # Chỉ đối chiếu hai mốc cơ sở. Cấu hình dự báo lấy nguyên từ khóa Validation.
            locked.append((display_model(lock[k]["model"]), rmse.at[lock[k]["model"]]))
            best = rmse.loc[BENCH].idxmin()
            benchmark.append((best, rmse.at[best]))
        for label, values, pattern in [("Khóa", locked, ""), ("Đối chứng", benchmark, "/")]:
            fig.add_bar(x=[f"h = {k} tháng" for k in HORIZONS], y=[v for _, v in values],
                        customdata=[name for name, _ in values], name=f"{phase} · {label}",
                        marker_color=hue, marker_pattern_shape=pattern, texttemplate="%{y:.3f}",
                        textposition="outside", cliponaxis=False,
                        hovertemplate="%{customdata} · %{y:.4f} điểm %<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group", bargap=.2)
    fig.update_yaxes(title="RMSE (điểm %)", range=[0, max(max(t.y) for t in fig.data)*1.18])
    show(fig, "RMSE cấu hình đã khóa và đối chứng tốt nhất trong mỗi giai đoạn, theo kỳ hạn.",
         330, legend=True, unified=True, key="stat_phases")
    caption("Cột đặc là cấu hình đã khóa trên Validation. Cột sọc là RMSE thấp hơn giữa Naive và SNaive "
            "ở từng tập và kỳ hạn. Kết quả Test chỉ dùng để đối chiếu.")


def diagnosis():
    name = choose("Cấu hình chẩn đoán", [lock[1]["model"], "Naive", "SNaive"], "diagnostic_model", display_model)
    fc = experiment("validation")
    resid = fc[(fc.model == name) & (fc.horizon == 1)].set_index("target_date").error
    for col, label, series in zip(st.columns(2), ["Train", "Validation"], [train_errors(train, name), resid]):
        with col:
            section(f"Phần dư · {label}")
            fig = go.Figure(line(series, "Phần dư", unit="điểm %", hue=BLUE))
            dates(fig, len(series))
            fig.update_yaxes(title=POINTS)
            show(fig, f"Sai số dự báo một bước trên {label}.", 210, unified=True)
            caption(f"Trung bình {series.mean():+.3f} điểm % trên {len(series)} tháng.")
            acf_plot(residual_acf_table(series, 12).reset_index(), f"resid_{label}", 225)
    d = table("03a_chan_doan_phan_du")
    diagnostics(d[d.model == name], "Kiểm định phần dư Train và Validation của cấu hình đang chọn.")
    section("Cấu hình đã khóa theo kỳ hạn")
    rows = [{"horizon": h, "model": cfg["model"], "RMSE": cfg["val_RMSE"], "MAE": cfg["val_MAE"],
             "r (h=1)": cfg["val_corr_h1"]} for h, cfg in lock.items()]
    data_table(pd.DataFrame(rows), "Cấu hình khóa và sai số Validation theo điểm phần trăm.")
    note("Trên toàn lưới, AR(1) với cửa sổ 36 tháng được chọn ở cả ba kỳ hạn. "
         "Quy tắc lọc đã được điều chỉnh trên Validation 2020–2022. Dự báo còn thiếu biên độ.")


def testing():
    h = horizon("stat_test_h")
    official = baselines(h)
    selected = models("stat_test", official, official, "Mô hình chính thức")
    section("Đánh giá chính thức")
    dev = experiment("validation")
    rows = []
    for k, cfg in lock.items():
        value = scores(dev, k).at[cfg["model"], "RMSE"]
        rows.append({"horizon": k, "RMSE đã lưu": cfg["val_RMSE"], "RMSE tái lập": value,
                     "Chênh lệch tuyệt đối": abs(value-cfg["val_RMSE"])})
    check = pd.DataFrame(rows)
    require((check["Chênh lệch tuyệt đối"] < 1e-4).all(), "RMSE tái lập lệch quá ngưỡng 0,0001.")
    caption("RMSE tái lập trên Validation khớp cả ba kỳ hạn trong ngưỡng 0,0001 điểm phần trăm.")
    with st.expander("Đối chiếu RMSE đã lưu và tái lập"):
        data_table(check, "Đối chiếu với khóa 03a trước khi hiển thị Test.", 6)
    if selected:
        fc = experiment("test")
        s = scores(fc, h)
        published = read_json("03b_ket_qua_cuoi_cung")[str(h)]
        require(abs(s.at[published["model"], "RMSE"] - published["test_RMSE"]) < 1e-4,
                "RMSE Test tái tạo khác bảng 03b.")
        evaluation(fc, s, selected, h, "stat_test_lines")
        tracking(scores(fc, 1).loc[selected], test, "Độ bám một bước · h = 1")
        section("Validation và Test · cấu hình khóa")
        phase_comparison(dev, fc)
        comp = table("03b_doi_chieu_val_test")
        data_table(comp[["Tầm h", "Mô hình", "RMSE Val", "RMSE Test", "Test/Val", "Giảm RMSE – Test (%)"]],
                   "RMSE của cấu hình khóa và mức giảm so với đối chứng tốt nhất.", 3)
        caption("RMSE tính bằng điểm phần trăm. Mức giảm tính so với đối chứng tốt nhất trên Test tại từng kỳ hạn.")
        section("Biến động của hai giai đoạn")
        vals = [{"Giai đoạn": label, "ĐLC thực tế": part.std(), "RMSE Naive (h=1)": scores(frame, 1).at["Naive", "RMSE"]}
                for label, part, frame in [("Validation", val, dev), ("Test", test, fc)]]
        data_table(pd.DataFrame(vals), "Độ lệch chuẩn và sai số Naive, đơn vị điểm phần trăm.")
        note("Test ít biến động hơn Validation. Riêng mức giảm sai số chưa đủ để kết luận mô hình tổng quát hóa tốt hơn.")
    else:
        st.info("Chọn mô hình chính thức để xem kết quả Test.")
    extra_test([n for n in names if n not in official], h)


def error_analysis():
    h = horizon("stat_error_h")
    name = lock[h]["model"]
    section(f"Độ chệch của {display_model(name)} trên Test")
    bias = table("03b_do_chech")
    data_table(bias[["Tầm h", "n", "RMSE", "MAE", "Sai số TB (độ chệch)", "p (TB = 0)", "% tháng dự báo thấp"]],
               "Độ chệch tổng thể và kiểm định trung bình sai số.", 3)
    fc = experiment("test")
    err = fc[(fc.horizon == h) & (fc.model == name)].set_index("target_date").error
    fig = go.Figure(go.Bar(x=err.index, y=err, marker_color=np.where(err.index.month <= 2, TEAL, BLUE),
                           hovertemplate="%{x|%m/%Y} · %{y:+.4f} điểm %<extra></extra>"))
    dates(fig, len(err))
    fig.add_hline(y=err.mean(), line_dash="dash", line_color=MUTED)
    fig.update_yaxes(title=POINTS)
    show(fig, f"Sai số theo tháng ở h={h}. Sai số dương khi dự báo thấp hơn thực tế.", 292)
    note(f"Sai số bằng thực tế trừ dự báo. Đường đứt là trung bình {err.mean():+.3f} điểm %. "
         f"Tháng {err.abs().idxmax():%m/%Y} có sai số tuyệt đối lớn nhất.")
    section("Chẩn đoán một bước")
    d = table("03b_chan_doan_1_buoc")
    diagnostics(d[d.model == lock[1]["model"]], "Kiểm định một bước trên Validation và Test.")
    section("Tháng 1–2 và các tháng còn lại")
    data_table(table("03b_sai_so_tet").drop(columns="Mô hình"), "Sai số đầu năm so với các tháng khác, theo điểm phần trăm.", 3)
    section(f"Năm tháng sai số lớn nhất · h = {h}")
    top = table("03b_sai_so_lon_nhat")
    data_table(top[top["Tầm h"] == h], "Năm sai số lớn nhất theo trị tuyệt đối.", 3)
    caption("Trên toàn Test, AR(1) thường dự báo thấp trong tháng 1–2 và phản ứng yếu trước những tháng CPI tăng mạnh.")


tabs("stat_tabs", {"Thiết kế": design, "Validation": validation, "Chẩn đoán và lựa chọn": diagnosis,
                   "Kiểm thử trên Test": testing, "Phân tích sai số": error_analysis})
