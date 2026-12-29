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
locked_names = list(dict.fromkeys(lock[h]["model"] for h in HORIZONS))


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
    st.table(pd.DataFrame(rows), hide_index=True, border="horizontal", alt=f"Sáu họ và {len(names)} cấu hình thống kê, gồm hai đối chứng.")
    caption("36T, 60T và 120T là cửa sổ trượt 36, 60 và 120 tháng. Mở rộng dùng toàn bộ lịch sử đến tháng gốc.")
    section("Minh họa dự báo cuốn chiếu")
    origins = [train.index[-1], *val.index[:2]]
    demo = {"Tháng gốc": origins}
    for h in HORIZONS:
        demo[f"Đích h={h}"] = [t + pd.offsets.MonthBegin(h) for t in origins]
    data_table(pd.DataFrame(demo), "Ba tháng gốc đầu tiên và các tháng đích trên Validation.")
    caption("Sau mỗi lượt, thêm một quan sát vừa công bố và dịch tháng gốc lên một tháng. Chỉ chấm đúng bước h.")
    with st.expander("Tiêu chí và quy tắc lựa chọn"):
        st.markdown("**Bộ lọc r₁ > 0.** Chỉ giữ cấu hình có Pearson r ở h = 1 dương, kể cả hai đối chứng nếu đạt. "
                    "Loại tương quan không xác định. Cùng bộ lọc một bước này áp dụng cho cả ba kỳ hạn. "
                    "Chọn RMSE nhỏ nhất trong nhóm còn lại ở từng kỳ hạn, đồng thời báo cáo MAE. "
                    "Cả hai sai số đều tính bằng điểm phần trăm.")
        st.markdown("**Điều kiện thắng đối chứng.** Cấu hình thắng ở mỗi kỳ hạn phải có RMSE thấp hơn "
                    "đối chứng tốt nhất giữa Naive và SNaive trên Validation. Bảng ở thẻ Chẩn đoán và lựa chọn "
                    "ghi rõ điều kiện này cho từng kỳ hạn. Cấu hình khóa có thể khác nhau giữa các kỳ hạn.")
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
    chosen = models("stat_val_models", names, list(dict.fromkeys([*BENCH, *locked_names])), "Cấu hình thống kê")
    if not chosen:
        st.info("Chọn ít nhất một cấu hình để xem dự báo trên Validation.")
        return
    fc = experiment("validation")
    evaluation(fc, scores(fc, h), chosen, h, "stat_val")
    track = scores(fc, 1).loc[chosen]
    tracking(track, val, "Độ bám và điều kiện chọn · h = 1", validation_key="stat_tracking")
    caption("Pearson r ở đây là r₁ tại h = 1. Bộ lọc r₁ > 0 áp dụng cho cả ba kỳ hạn. "
            "Bộ lọc hiển thị không thay đổi cấu hình đã khóa.")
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
    fig.update_xaxes(type="category", tickmode="array", tickvals=names_shown, ticktext=ticks,
                     tickangle=-65 if len(ticks) > 9 else 0)
    fig.update_yaxes(title="RMSE (điểm %)", rangemode="tozero")
    fig.update_layout(barmode="group", bargap=.24)
    show(fig, f"RMSE của ba kỳ hạn trên cùng {len(shared)} tháng đích của Validation.", 340, True, True, "stat_common")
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
    name = choose("Cấu hình chẩn đoán", [*locked_names, *BENCH], "diagnostic_model", display_model)
    fc = experiment("validation")
    resid = fc[(fc.model == name) & (fc.horizon == 1)].set_index("target_date").error
    for col, label, series in zip(st.columns(2), ["Train", "Validation"], [train_errors(train, name), resid]):
        with col:
            section(f"Phần dư · {label}")
            fig = go.Figure(line(series, "Phần dư", unit="điểm %", hue=BLUE))
            dates(fig, len(series))
            fig.update_yaxes(title=POINTS)
            show(fig, f"Sai số dự báo một bước trên {label}.", 210, unified=True)
            caption(f"Trung bình {series.mean():+.3f} điểm % trên {len(series)} tháng "
                    f"({series.index[0]:%m/%Y}–{series.index[-1]:%m/%Y}).")
            acf_plot(residual_acf_table(series, 12).reset_index(), f"resid_{label}", 225)
    d = table("03a_chan_doan_phan_du")
    diagnostics(d[d.model == name], "Kiểm định phần dư Train và Validation của cấu hình đang chọn.")
    section("Cấu hình đã khóa theo kỳ hạn")
    rows = [{"horizon": h, "model": cfg["model"], "RMSE": cfg["val_RMSE"], "MAE": cfg["val_MAE"],
             "r (h=1)": cfg["val_corr_h1"], "Vượt đối chứng": cfg["beats_benchmarks"],
             "Giảm RMSE so với đối chứng (%)": cfg["giam_RMSE_so_voi_benchmark_%"]} for h, cfg in lock.items()]
    data_table(pd.DataFrame(rows), "Cấu hình khóa, sai số Validation, r₁ và mức vượt đối chứng tốt nhất.")
    choice = "; ".join(f"h = {h}: {display_model(cfg['model'])}" for h, cfg in lock.items())
    dev = experiment("validation")
    ratio = [scores(dev, h).at[lock[h]["model"], "std_pred"] / val.iloc[h-1:].std() for h in HORIZONS]
    note(f"Cấu hình khóa theo kỳ hạn: {choice}. Cấu hình được chọn trên Validation "
         f"{val.index[0]:%m/%Y}–{val.index[-1]:%m/%Y}. Độ lệch chuẩn dự báo bằng {min(ratio):.2f}–{max(ratio):.2f} lần "
         "độ lệch chuẩn thực tế, nên biên độ dự báo còn hẹp hơn thực tế.")


def testing():
    h = horizon("stat_test_h")
    official = baselines(h)
    selected = models(f"stat_test_{h}", official, official, "Mô hình chính thức")
    section("Đánh giá chính thức")
    dev = experiment("validation")
    rows = []
    for k, cfg in lock.items():
        value = scores(dev, k).at[cfg["model"], "RMSE"]
        rows.append({"horizon": k, "RMSE đã lưu": cfg["val_RMSE"], "RMSE tái lập": value,
                     "Chênh lệch tuyệt đối": abs(value-cfg["val_RMSE"])})
    check = pd.DataFrame(rows)
    require((check["Chênh lệch tuyệt đối"] <= 0.00005 + 1e-12).all(), "RMSE tái lập lệch quá ngưỡng làm tròn.")
    caption("RMSE tái lập trên Validation khớp cả ba kỳ hạn trong ngưỡng làm tròn 0,00005 điểm phần trăm.")
    with st.expander("Đối chiếu RMSE đã lưu và tái lập"):
        data_table(check, "Đối chiếu với khóa 03a trước khi hiển thị Test.", 6)
    if selected:
        fc = experiment("test")
        s = scores(fc, h)
        published = read_json("03b_ket_qua_cuoi_cung")[str(h)]
        require(abs(s.at[published["model"], "RMSE"] - published["test_RMSE"]) <= 0.00005 + 1e-12,
                "RMSE Test tái tạo khác bảng 03b.")
        evaluation(fc, s, selected, h, "stat_test_lines")
        tracking(scores(fc, 1).loc[selected], test, "Độ bám một bước · h = 1", r_label="Pearson r₁ (h = 1)")
        caption("Theo bảng 03b, r₁ luôn đo tương quan một bước của từng cấu hình, kể cả khi chọn h = 3 hoặc 6.")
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
        more = "ít" if test.std() < val.std() else "nhiều"
        note(f"Test {more} biến động hơn Validation (ĐLC {test.std():.3f} so với {val.std():.3f} điểm %). "
             "Riêng mức giảm sai số chưa đủ để kết luận mô hình tổng quát hóa tốt hơn.")
    else:
        st.info("Chọn mô hình chính thức để xem kết quả Test.")
    extra_test([n for n in names if n not in official], h)


def error_analysis():
    h = horizon("stat_error_h")
    name = lock[h]["model"]
    section("Độ chệch trên Test theo cấu hình đã khóa ở từng kỳ hạn")
    bias = table("03b_do_chech")
    data_table(bias[["Tầm h", "Mô hình", "n", "RMSE", "MAE", "Sai số TB (độ chệch)", "p (TB = 0)", "% tháng dự báo thấp"]],
               "Độ chệch tổng thể và kiểm định trung bình sai số.", 3)
    section(f"Sai số theo tháng của {display_model(name)} · h = {h}")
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
    diagnostics(d, "Kiểm định một bước (h = 1) trên Validation và Test cho các cấu hình khóa và đối chứng.")
    section("Tháng 1–2 và các tháng còn lại")
    early = table("03b_sai_so_tet")
    early = early[early["Tầm h"] == h]
    data_table(early, f"Sai số đầu năm so với các tháng khác ở h = {h}, theo điểm phần trăm.", 3)
    section(f"Năm tháng sai số lớn nhất · h = {h}")
    top = table("03b_sai_so_lon_nhat")
    data_table(top[top["Tầm h"] == h], "Năm sai số lớn nhất theo trị tuyệt đối.", 3)
    row = early.iloc[0]
    caption(f"Ở h = {h}, sai số trung bình của {display_model(name)} là {row['Sai số TB (T1–T2)']:+.3f} điểm % trong tháng 1–2 "
            f"và {row['Sai số TB (tháng khác)']:+.3f} điểm % ở các tháng còn lại. Sai số dương nghĩa là dự báo thấp hơn thực tế.")


tabs("stat_tabs", {"Thiết kế": design, "Validation": validation, "Chẩn đoán và lựa chọn": diagnosis,
                   "Kiểm thử trên Test": testing, "Phân tích sai số": error_analysis})
