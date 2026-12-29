import pandas as pd
import streamlit as st

from components.charts import ACTUAL, bar, comparison
from components.filters import choose, horizon, models
from components.layout import caption, header, note, section
from components.tables import data_table, display_model
from core.data_loader import dataset, split_data, stat_lock
from core.forecasting import MODELS, run_demo

header("Demo dự báo", "Ước lượng mức thay đổi CPI so với tháng trước từ lịch sử có tại tháng gốc.")
y = dataset().cpi_pct
months = y.index.strftime("%m/%Y").tolist()
with st.container(border=True):
    chosen = models("demo_models", MODELS, MODELS, "Mô hình dự báo")
    a, b, c = st.columns([1.2, 1.35, 1], vertical_alignment="bottom")
    month = a.selectbox("Tháng cuối của lịch sử", months, index=len(months)-1, key="demo_month")
    with b:
        h = horizon("demo_h")
    submit = c.button("Thực hiện dự báo", type="primary", key="demo_run", width="stretch", icon=":material/play_arrow:")

origin = y.index[months.index(month)]
history = y.loc[:origin]
target = origin + pd.offsets.MonthBegin(h)
if target <= y.index[-1]:
    mode = "Dự báo hồi cứu"
elif origin == y.index[-1]:
    mode = "Dự báo tương lai"
else:
    mode = "Dự báo tương lai · có một phần thực tế"
left, right = st.columns([1.65, 1], vertical_alignment="center")
with left:
    st.markdown(f"**{mode}** · Đích h = {h} vào **{target:%m/%Y}**")
    caption(f"Lịch sử đầu vào từ {history.index[0]:%m/%Y} đến {month} ({len(history)} tháng).")
with right:
    window = choose("Lịch sử hiển thị", [12, 24, 36], "demo_window", lambda n: f"{n} tháng")
visible = history.tail(window)
with st.expander("Nguyên tắc dự báo đệ quy"):
    st.markdown("Mỗi mô hình dùng cửa sổ riêng kết thúc ở tháng gốc. Lựa chọn 12, 24 hoặc 36 tháng "
                "chỉ thay đổi phần lịch sử trên biểu đồ. Số liệu thực tế sau mốc gốc chỉ dùng để đối chiếu.")
    st.markdown(f"Giữ cấu hình đã khóa cho h = {h} tháng. Thống kê là cấu hình thắng của chương 5–6 ở kỳ hạn này "
                f"({display_model(stat_lock()[h]['model'])}) nên có thể khác nhau giữa các kỳ hạn. "
                "Với mô hình tự hồi quy và các mô hình học máy, dự báo ở mỗi bước "
                "thay cho giá trị chưa biết khi tạo đầu vào bước sau. Naive lặp lại giá trị cuối, "
                f"SNaive dùng giá trị cùng tháng năm trước. Chỉ bước {h} là kỳ hạn đích chính thức.")
lock_date = split_data().val.index[-1]
if origin < lock_date:
    st.warning(f"Minh họa hồi cứu. Cấu hình được chọn sau tháng gốc, với Validation kết thúc vào {lock_date:%m/%Y}.")
if not chosen:
    st.info("Chọn ít nhất một mô hình trước khi thực hiện dự báo.")
    st.stop()

request = (tuple(chosen), month, h)
if submit:
    st.session_state["demo_request"] = request
if st.session_state.get("demo_request") != request:
    section("Lịch sử quan sát")
    comparison(visible.to_frame(ACTUAL), f"Lịch sử CPI trong {len(visible)} tháng đến tháng gốc.", "demo_history")
    caption("Chọn tháng gốc trong quá khứ để đối chiếu dự báo với thực tế.")
    st.stop()

with st.spinner("Đang ước lượng các mô hình từ lịch sử đã chọn…"):
    paths, configs, warnings = run_demo(history, h, chosen)
for message in warnings:
    label, sep, rest = message.partition(" cần ")
    st.warning(display_model(label) + sep + rest if sep else message)
if paths.empty:
    st.stop()

actual = y.reindex(paths.index)
frame = paths.reindex(visible.index.append(paths.index))
frame[ACTUAL] = y.reindex(frame.index)
left, right = st.columns([1.55, 1])
with left:
    st.markdown("**Diễn biến CPI và đường dự báo**")
    comparison(frame, "Thay đổi CPI đã quan sát và các đường dự báo sau vạch tháng gốc.", "demo_result", origin)
with right:
    values = frame.loc[target].dropna()
    bar(values, f"Tháng đích {target:%m/%Y}", "demo_target", "Thay đổi CPI (%)",
        height=360, padding=.6 if values.min() < 0 else .4)
step_note = "Bước 1 là đích chính thức." if h == 1 else f"Các bước 1–{h-1} là trung gian. Chỉ chấm bước {h}."
coverage = f"Có số liệu đối chiếu cho {actual.count()}/{h} tháng." if actual.count() else "Chưa có thực tế để đối chiếu."
note(f"Vùng tô sau tháng gốc {month} là kỳ dự báo. {step_note} {coverage}")
section("Kết quả theo tháng đích")
rows = []
for step, (date, values) in enumerate(paths.iterrows(), 1):
    for model, prediction in values.items():
        rows.append({"target_date": date, "Bước": f"{step} · " + ("Đích chính thức" if step == h else "Trung gian"),
                     "model": model, "y_pred": prediction, "y_true": actual.loc[date],
                     "error": actual.loc[date]-prediction})
results = pd.DataFrame(rows)
official = results.target_date == target
data_table(results[official], "Dự báo tại kỳ hạn chính thức. Sai số bằng thực tế trừ dự báo.")
caption("Dấu gạch ngang biểu thị tháng chưa có thực tế. Sai số dương nghĩa là mô hình dự báo thấp.")
export = results.copy()
export.insert(0, "origin", origin)
export.insert(1, "horizon", h)
export["official"] = official
st.download_button(
    "Tải dự báo và sai số (CSV)",
    export.to_csv(index=False, date_format="%Y-%m").encode("utf-8-sig"),
    file_name=f"CPI_{origin:%Y-%m}_h{h}.csv",
    mime="text/csv",
    on_click="ignore",
)
if h > 1:
    with st.expander(f"Các bước trung gian từ 1 đến {h-1}"):
        data_table(results[~official], "Đường dự báo trước kỳ hạn đích, chỉ để minh họa các bước đệ quy.")
with st.expander("Cấu hình và cách đọc kết quả"):
    data_table(configs, "Cấu hình đã áp dụng và yêu cầu lịch sử tối thiểu theo mô hình.")
    caption("T là số tháng của cửa sổ. Cửa sổ mở rộng dùng toàn bộ lịch sử đến tháng gốc. Kết quả ở một tháng gốc chỉ dùng để minh họa quy trình cuốn chiếu.")
