import streamlit as st

from components.charts import ACTUAL, RED, TEAL, bar, comparison
from components.filters import choose
from components.layout import caption, header, note, section, tabs
from components.tables import data_table
from core.data_loader import artifact, dataset, split_data, table, require
from core.leakage import published
from cpi_forecast.leakage import leaky_moving_average

header("Rò rỉ dữ liệu", "Chương 7 · Đối chứng với AR(1), cửa sổ huấn luyện 36 tháng, dự báo trước 1 tháng trên Test.")
summary = published()


def plot(columns, key, alt):
    test = split_data().test
    fc = artifact("04_leakage_forecasts").set_index("target_date")
    require(fc.index.equals(test.index) and fc.y_true.equals(test.rename("y_true"))
            and fc.horizon.eq(1).all(), "Chuỗi đối chứng không khớp với Test.")
    names = {"y_true": ACTUAL, "y_pred": "Dự báo chuẩn", **columns}
    comparison(fc[list(names)].rename(columns=names), alt, key)


def results(labels):
    d = summary.loc[labels] if labels else summary
    data_table(d.rename_axis("Quy trình").reset_index(), "Sai số và mức giảm so với dự báo chuẩn.")
    caption("RMSE và MAE tính bằng điểm phần trăm. Mức giảm âm nghĩa là sai số tăng so với mốc chuẩn.")


def scaling():
    section("Chuẩn hóa trước khi chia tập")
    plot({"scaled": "Rò rỉ"}, "global_scale", "Đường dự báo chuẩn và đường chuẩn hóa toàn chuỗi gần như trùng nhau.")
    note("Hai đường dự báo trùng nhau ở độ chính xác hiển thị. Có thể ẩn từng đường bằng chú giải.")
    results(["Chuẩn", "Chuẩn hóa toàn chuỗi"])
    with st.expander("Vì sao điểm số ít thay đổi?"):
        st.markdown("Chuẩn hóa dùng cả trung bình và độ lệch chuẩn tương lai. AR(1) có hệ số chặn gần như "
                    "giữ nguyên dự báo sau khi đổi về thang gốc. Điểm số giống nhau vẫn có thể đi kèm rò rỉ.")


def long_window():
    w = choose("Cửa sổ làm mượt", [12, 24], "long_window", lambda n: f"{n} tháng")
    plot({f"smooth_{w}": "Chuỗi mượt", f"center_{w}": "Rò rỉ"}, "long_plot",
         f"Chuỗi mượt tâm {w} tháng dao động ít hơn mức thay đổi CPI gốc.")
    smooth, raw = f"Tâm w={w} · đích mượt", f"Tâm w={w} · đích gốc"
    note(f"Với cùng dự báo, mức giảm RMSE là {summary.at[smooth, 'Giảm RMSE (%)']:.2f}% khi chấm trên "
         f"chuỗi mượt và {summary.at[raw, 'Giảm RMSE (%)']:.2f}% khi chấm trên CPI gốc.")
    results(["Chuẩn", smooth, raw])
    section("Độ lệch chuẩn trên Test")
    d = table("04_do_dao_dong_chuoi_muot").iloc[0]
    forecast = table("04_do_dao_dong_du_bao")
    row = forecast[forecast["Quy trình"].str.contains(f"w={w}")].iloc[0]
    st.markdown(f"Chuỗi gốc **{d['std cpi_pct thật']:.4f}** · Chuỗi mượt **{d[f'std chuỗi mượt w={w}']:.4f}** "
                f"· Dự báo trên chuỗi mượt **{row['std dự báo']:.4f}** điểm phần trăm.")
    caption("Chấm trên chuỗi mượt đã thay đổi biến mục tiêu. Mức giảm này không đo khả năng dự báo CPI gốc.")


def short_window():
    w = choose("Cửa sổ làm mượt", [3, 5], "short_window", lambda n: f"{n} tháng")
    plot({f"past_{w}": "Chỉ quá khứ", f"center_{w}": "Rò rỉ · tâm"}, "short_plot",
         f"Đối chứng quá khứ và cửa sổ tâm {w} tháng cùng chấm trên giá trị thực.")
    note(f"Cửa sổ tâm {w} tháng nhìn trước {w//2} tháng. Cả hai cách đều được chấm trên cùng chuỗi CPI gốc.")
    results(["Chuẩn", f"Quá khứ w={w}", f"Tâm w={w}"])
    series = dataset().cpi_pct
    past = leaky_moving_average(series, w, centered=False)
    centered = leaky_moving_average(series, w, centered=True)
    caption(f"Tương quan giữa hai tháng liền kề trên toàn mẫu là {series.autocorr():.4f} ở chuỗi gốc, "
            f"{past.autocorr():.4f} khi chỉ dùng quá khứ và {centered.autocorr():.4f} với cửa sổ tâm. "
            "Làm mượt có thể tăng tương quan ngay cả khi không nhìn trước.")
    section("Tách ảnh hưởng của việc nhìn trước")
    impact = table("04_kb3_tac_dong_nhin_truoc").set_index("Cửa sổ w").loc[w]
    for metric in ("RMSE", "MAE"):
        valid, total, extra = impact.filter(like=metric).tolist()
        change = f"tăng {-valid:.1f}%" if valid < 0 else f"giảm {valid:.1f}%"
        st.markdown(f"**{metric}** {change} khi chỉ dùng quá khứ. Nhìn trước đóng góp thêm "
                    f"{extra:.1f} điểm phần trăm, đưa mức giảm tổng cộng lên {total:.1f}%.")


def synthesis():
    section("Mức giảm RMSE so với mốc chuẩn")
    reduction = summary["Giảm RMSE (%)"].iloc[1:]
    colors = [TEAL if "Quá khứ" in name else RED for name in reduction.index]
    bar(reduction, "Các kịch bản đối chứng", "leak_summary", "%", 2, colors)
    note("Mức giảm lớn nhất xuất hiện khi thay cả đích đánh giá bằng chuỗi mượt. "
         "Hai đối chứng chỉ dùng quá khứ đều làm tăng RMSE.")
    results(None)
    section("Kiểm soát rò rỉ")
    st.markdown("Chia chuỗi theo thời gian. Tại mỗi tháng gốc, chỉ ước lượng phép biến đổi và mô hình trên "
                "lịch sử đã biết. Tạo đặc trưng từ quá khứ và chấm dự báo trên biến mục tiêu gốc.")
    caption("Kết quả chỉ áp dụng cho AR(1) trên 46 tháng đích ở h = 1. Nghiên cứu chưa kiểm định ý nghĩa của các chênh lệch.")


tabs("leak_tabs", {"Chuẩn hóa toàn chuỗi": scaling, "Làm mượt tâm dài": long_window,
                   "Cửa sổ ngắn có đối chứng": short_window, "Tổng hợp": synthesis})
