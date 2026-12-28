import pandas as pd
import streamlit as st

from components.charts import bar
from components.evaluation import evaluation, extra_test, tracking
from components.filters import choose, horizon, models
from components.layout import caption, header, note, section, tabs
from components.tables import data_table, diagnostics, display_model
from core.data_loader import FAMILIES, HORIZONS, ml_lock, split_data, table
from core.experiments import baselines, experiment
from cpi_forecast.ml_features import feature_table
from cpi_forecast.ml_models import candidate_grid

header("Mô hình học máy", "Chương 8 · So sánh hồi cứu Ridge, SVR và Random Forest với AR(1) và hai mô hình đối chứng.")
grid = candidate_grid()
locked = ml_lock()
train, val, test = split_data()


def design():
    section("Dữ liệu và lượt dự báo mỗi cấu hình")
    rows = [{"horizon": h, "Validation": len(val)-h+1, "Test": len(test)-h+1} for h in HORIZONS]
    caption(f"Train có {len(train)} tháng, Validation có {len(val)} tháng và Test có {len(test)} tháng.")
    data_table(pd.DataFrame(rows), "Số dự báo ở mỗi kỳ hạn của hai tập đánh giá.")
    section("Đặc trưng học có giám sát")
    st.markdown("**F1** dùng các độ trễ 1, 2, 3 và 12. **F2** bổ sung trung bình 3 và 6 tháng, "
                "độ lệch chuẩn 6 tháng cùng hai biến nhận diện tháng 1 và 2.")
    feature = choose("Bộ đặc trưng minh họa", ["F1", "F2"], "feature_show")
    data = feature_table(train, feature).tail(12).rename_axis("Tháng đích").reset_index()
    data = data.rename(columns={**{f"lag_{k}": f"Trễ {k}" for k in (1, 2, 3, 12)},
                                "rolling_mean_3": "TB 3", "rolling_mean_6": "TB 6", "rolling_std_6": "ĐLC 6",
                                "is_jan": "T1", "is_feb": "T2", "target": "Đích (%)"})
    data_table(data, "Đặc trưng của 12 tháng cuối Train, chỉ sử dụng thông tin trước tháng đích.", 2)
    section(f"Lưới {len(grid)} cấu hình")
    rows = [{"Thuật toán": display_model(spec["family"]), "Đặc trưng": spec["feature_set"],
             "Cửa sổ (tháng)": spec["window"], "Cấu hình": display_model(name)} for name, spec in grid.items()]
    data_table(pd.DataFrame(rows), "Các cấu hình Ridge, SVR và Random Forest đã đánh giá trên Validation.", height=260)
    with st.expander("Dự báo đệ quy và khóa cấu hình"):
        st.markdown("Mỗi tháng gốc dùng cửa sổ 36, 60 hoặc 120 tháng. Sau 12 tháng tạo trễ, còn lần lượt "
                    "24, 48 hoặc 108 hàng huấn luyện. Ridge và SVR chuẩn hóa trong từng cửa sổ. "
                    "Mỗi bước tiếp theo dùng giá trị vừa dự báo để cập nhật đặc trưng.")
        st.markdown("Trong mỗi họ, giữ cấu hình có Pearson r một bước dương. Nếu không có, xét cả họ. "
                    "Chọn RMSE thấp nhất theo từng kỳ hạn, phân xử hòa bằng tên. Việc vượt hai đối chứng "
                    "chỉ là thông tin đối chiếu. Kiểm tra SHA-256 của khóa trước khi đọc Test.")


def validation():
    a, b, c, d = st.columns([1.25, 1, 1, 1.5])
    with a:
        family = st.selectbox("Thuật toán", ["Tất cả", *FAMILIES], format_func=display_model, key="ml_family")
    with b:
        features = st.selectbox("Bộ đặc trưng", ["Tất cả", "F1", "F2"], key="ml_features")
    with c:
        window = st.selectbox("Cửa sổ", [0, 36, 60, 120], format_func=lambda w: f"{w} tháng" if w else "Tất cả", key="ml_window")
    with d:
        h = horizon("ml_val_h")
    pool = [n for n, spec in grid.items() if (family == "Tất cả" or spec["family"] == family)
            and (features == "Tất cả" or spec["feature_set"] == features)
            and (not window or spec["window"] == window)]
    ar = baselines(h)[-1]
    defaults = [locked[f"{f}_{h}"]["model"] for f in FAMILIES]
    matched = [n for n in defaults if n in pool]
    chosen = models(f"ml_val_{h}_{family}_{features}_{window}", [ar, *pool], [ar, *matched],
                    "Cấu hình hiển thị · AR(1) luôn có sẵn để đối chiếu")
    if not matched:
        caption("Bộ lọc không chứa cấu hình khóa ở kỳ hạn này. Chọn thêm cấu hình trong danh sách để so sánh.")
    published = table("05_validation_scores")
    s = published[published.horizon == h].set_index("model")
    one_step = published[published.horizon == 1].set_index("model")
    if chosen:
        evaluation(experiment("validation", ml=True), s, chosen, h, "ml_val")
        tracking(one_step.loc[chosen], val, "Độ bám và điều kiện chọn · h = 1", validation_key="ml_tracking")
        if h != 1:
            tracking(s.loc[chosen], val.iloc[h-1:], f"Độ bám tại kỳ hạn hiển thị · h = {h}")
    else:
        st.info("Chọn cấu hình để xem đường dự báo, sai số và độ bám.")
    section("Xếp hạng theo RMSE trên Validation")
    rank = s.loc[pool, ["RMSE", "MAE", "corr", "std_pred"]].reset_index().sort_values(["RMSE", "model"])
    rank["Đạt r₁ > 0"] = rank.model.map(one_step["corr"]) > 0
    rank["Đã khóa"] = rank.model.isin(defaults)
    rank.insert(0, "Hạng", range(1, len(rank)+1))
    caption(f"{len(rank)} cấu hình khớp thuật toán, đặc trưng và cửa sổ. Các đường đã chọn chỉ giới hạn biểu đồ và bảng độ bám.")
    data_table(rank, "Xếp hạng các cấu hình qua bộ lọc, trình bày cả điều kiện tương quan một bước.", height=320)
    section("Chín lựa chọn đã khóa")
    rows = [{"model": v["model"], "horizon": v["horizon"], "RMSE": v["val_RMSE"],
             "MAE": v["val_MAE"], "r (h=1)": v["val_corr_h1"]} for v in locked.values()]
    data_table(pd.DataFrame(rows), "Cấu hình khóa, RMSE và MAE trên Validation cùng tương quan một bước.")
    caption("Sai số và độ lệch chuẩn tính bằng điểm phần trăm. Một cấu hình có thể được chọn cho nhiều kỳ hạn.")


def testing():
    caption("Test đã được xem ở các chương trước. So sánh này mang tính hồi cứu và giữ nguyên cấu hình khóa từ Validation.")
    h = horizon("ml_test_h")
    official = baselines(h) + list(FAMILIES)
    chosen = models("ml_test_models", official, official, "Mô hình chính thức")
    if chosen:
        published = table("05_test_scores")
        s = published[published.horizon == h].set_index("model").loc[chosen]
        evaluation(experiment("test", ml=True), s, chosen, h, "ml_test")
        bar(s.gain_vs_AR_pct, "Mức giảm RMSE so với AR(1)", "ml_gain", "%", 2)
        caption("Số dương là mức giảm sai số, số âm là mức tăng. Mốc AR(1) cố định khi thay bộ lọc.")
        tracking(s, test.iloc[h-1:], f"Độ bám trên Test · h = {h}", test_bars=True)
        with st.expander("Cấu hình học máy áp dụng tại kỳ hạn này"):
            for f in FAMILIES:
                st.markdown(display_model(locked[f"{f}_{h}"]["model"]))
    else:
        st.info("Chọn ít nhất một mô hình để xem kết quả chính thức.")
    active = {locked[f"{f}_{h}"]["model"] for f in FAMILIES}
    extra_test([name for name in grid if name not in active], h, ml=True)


def discussion():
    section("Sai số trung bình có dấu trong tháng 1–2")
    bias = table("05_seasonal_bias")
    jan = bias[bias.jan_feb]
    summary = jan.pivot(index="model", columns="horizon", values="mean")
    summary.columns = [f"h={k} · {int(jan[jan.horizon == k]['size'].iloc[0])} tháng" for k in summary.columns]
    data_table(summary.reset_index(), "Sai số trung bình đầu năm của sáu mô hình ở ba kỳ hạn.")
    caption("Thực tế trừ dự báo, tính bằng điểm phần trăm. Số dương biểu thị xu hướng dự báo thấp.")
    section("Chẩn đoán sai số một bước")
    diagnostics(table("05_residual_h1").rename(columns={"Unnamed: 0": "model"}), "Chẩn đoán một bước trên Test hồi cứu.")
    section("Đánh đổi giữa sai số và độ bám")
    s = table("05_test_scores")
    ml = s[s.model.isin(FAMILIES)]
    gains = int((ml.gain_vs_AR_pct > 0).sum())
    note(f"Trên toàn Test hồi cứu, {gains}/{len(ml)} đại diện học máy giảm RMSE so với AR(1). "
         "Mẫu đầu năm nhỏ và chưa có kiểm định chênh lệch sai số.")
    st.markdown("- **Ridge** bám biến động tốt nhất trong ba họ và có RMSE thấp nhất ở 3 và 6 tháng, "
                "nhưng giả định quan hệ tuyến tính.\n"
                "- **SVR** nắm bắt quan hệ phi tuyến, song biên độ dự báo còn nhỏ.\n"
                "- **Random Forest** có RMSE một tháng thấp nhất. Lợi thế thu hẹp khi dự báo xa.\n"
                "- **AR(1)** đơn giản và giảm RMSE so với hai đối chứng, nhưng thường dự báo thấp đầu năm. "
                "**Naive** và **SNaive** dễ diễn giải, song lần lượt phụ thuộc mạnh vào tháng gần nhất và cùng kỳ năm trước.")


tabs("ml_tabs", {"Thiết kế": design, "Validation": validation, "Test hồi cứu": testing,
                 "Sai số và thảo luận": discussion})
