# Tài liệu ôn vấn đáp: đồ án dự báo CPI Việt Nam

> Cách dùng: đọc **Phần 0** trước (bức tranh tổng thể + 10 câu "chốt hạ"), sau đó tra từng file → từng hàm ở các phần sau. Mỗi hàm có: mục đích, vào/ra, **tại sao**, **dữ liệu biến đổi thế nào**, và chỗ **dễ nhầm**.

---

## Phần 0. Bức tranh tổng thể

### 0.1. Luồng xử lý của dự án

```
data.py          đọc 2 nguồn (Excel 2006–2025 + CSV 2026) → bảng sạch (date, cpi_prev100, cpi_pct, cpi_index)
   ↓
eda.py           thống kê mô tả, ngoại lai IQR, theo năm / theo tháng / theo giai đoạn
decomposition.py tách xu hướng + mùa vụ + nhiễu (CHỈ để phân tích quá khứ)
diagnostics.py   ACF, kiểm định phần dư (t, Ljung-Box), kiểm định tính dừng (ADF/KPSS)
   ↓
split.py         chia Train / Validation / Test theo thứ tự thời gian
models.py        6 mô hình tự cài: Naive, Seasonal Naive, MA, SES, TSLM, AR
evaluation.py    RMSE/MAE/MAPE + rolling-origin (đánh giá cuốn chiếu) + bootstrap khối
   ↓
leakage.py       thí nghiệm cố tình rò rỉ dữ liệu để đo "sai số ảo"
plots.py         các biểu đồ dùng chung
```

### 0.2. Hai chuỗi cốt lõi

| Chuỗi | Ý nghĩa | Công thức | Tính chất |
|---|---|---|---|
| `cpi_prev100` | CPI so với tháng trước (tháng trước = 100) | dữ liệu gốc, vd. 101.14 | thô |
| `cpi_pct` | % thay đổi so với tháng trước (lạm phát theo tháng) | `cpi_prev100 − 100` | dao động quanh 0, gần **dừng** → biến dự báo chính |
| `cpi_index` | mức giá tích lũy (12/2005 = 100) | `100 × cumprod(cpi_prev100/100)` | tăng dài hạn, **không dừng** |

### 0.3. Quy tắc chống rò rỉ dữ liệu (data leakage) toàn dự án

**Rò rỉ dữ liệu** = thông tin từ Test/tương lai lọt vào huấn luyện hoặc tiền xử lý → sai số đo được **đẹp hơn thực tế** sẽ gặp khi triển khai.

1. **Chia theo thời gian, không xáo trộn** (`split.py`). Chuỗi có tự tương quan: tháng t gần như bản sao tháng t−1, xáo trộn = cho mô hình "nhìn trước".
2. **Vai trò 3 tập:** Train để ước lượng; Validation để **chọn** mô hình/siêu tham số; Test chỉ chạm **một lần** sau khi chốt mô hình. Chọn mô hình theo Test = rò rỉ gián tiếp.
3. **Mô hình chỉ nhận `history`** (`models.py`): hàm dự báo không được đưa dữ liệu tương lai nên *về cấu trúc* không thể dùng tương lai.
4. **Rolling-origin** (`evaluation.py`): `history = values[:origin]`, và tham số `end` ngăn mục tiêu tràn sang Test.
5. **Tiền xử lý có "học" tham số** (chuẩn hóa mean/std, làm mượt tâm, chọn ngưỡng IQR để cắt ngoại lai…) phải `fit` **chỉ trên Train**, rồi áp lại cho Val/Test.
6. **Biến đổi từng quan sát chỉ dùng quá khứ/hiện tại** (`to_pct_change`, `to_index` bằng `cumprod`) thì an toàn khi chạy trên cả chuỗi.
7. **Thống kê EDA/bóc tách cổ điển** dùng toàn mẫu → chỉ để **mô tả**, không đưa vào làm đặc trưng của mô hình.

### 0.4. `fit` / `transform` / `fit_transform` (dễ bị hỏi)

| Lệnh | Làm gì | Dùng trên |
|---|---|---|
| `scaler.fit(train)` | ước lượng mean, std **từ train** | Train |
| `scaler.transform(x)` | áp dụng **đúng mean/std đã học**, không ước lượng lại | Train, Val, Test |
| `scaler.fit_transform(train)` | = `fit` rồi `transform` trên cùng tập | **Chỉ Train** |

Sai điển hình: `fit_transform(toàn bộ dữ liệu)` rồi mới chia tập (đây chính là kịch bản *Global Scaling* trong `leakage.py`).

### 0.5. Mười câu "chốt hạ" nên thuộc

1. **Vì sao dự báo `cpi_pct` thay vì `cpi_index`?** `cpi_index` có xu hướng (không dừng); `cpi_pct` dao động quanh 0, gần dừng, hợp với mô hình dừng; và mô hình mùa vụ dạng cộng cần giá trị có thể âm.
2. **Vì sao không xáo trộn khi chia tập?** Tự tương quan → xáo trộn làm Train chứa tương lai của Test.
3. **Rolling-origin khác "khớp một lần" thế nào?** Mỗi điểm gốc chỉ dùng dữ liệu đến điểm gốc, dự báo 1..h bước, rồi dịch gốc lên → mô phỏng dùng thật, cho nhiều mẫu sai số, và không rò rỉ.
4. **Vì sao RMSE là tiêu chí chính, MAE song hành?** RMSE phạt nặng cú lệch lớn (bình phương); MAE bền với ngoại lai. RMSE ≥ MAE luôn đúng; RMSE ≫ MAE nghĩa là có vài sai số rất lớn.
5. **Vì sao bỏ MAPE?** `cpi_pct` quanh 0 → chia cho số rất nhỏ → MAPE phóng đại.
6. **Dự báo tốt nhưng RMSE thấp có chắc bám thực tế?** Không: mô hình dự báo phẳng quanh trung bình cũng có RMSE thấp → xem thêm `corr`, `std_pred/std_true` (`forecast_tracking_stats`).
7. **Phần dư "giống nhiễu trắng" nghĩa là gì?** Trung bình ≈ 0, không còn tự tương quan (ACF không vượt ngưỡng, Ljung-Box p > 0.05).
8. **ADF và KPSS khác nhau thế nào?** H0 ngược nhau (ADF: không dừng; KPSS: dừng). Cùng cho "dừng" mới chắc.
9. **Vì sao bóc tách cổ điển không dùng để dự báo?** Trung bình trượt tâm 2×12 dùng y[t+6] (tương lai); chỉ số mùa vụ tính trên cả mẫu.
10. **Global Scaling có làm sai số "ảo" không?** Sai về quy trình, nhưng với mô hình affine (Naive, MA, SES, TSLM, AR có hằng số) dự báo gần như không đổi (chênh ~1e-16 trong kiểm tra của tôi trên dữ liệu giả lập). Hại thật ở mô hình nhạy thang đo (mạng nơ-ron, chính quy hóa, KNN). Rò rỉ nặng hơn là **Look-ahead Smoothing**.

---

## Phần 1. `data.py`: đọc, làm sạch, chuẩn hóa

**Mục tiêu:** đưa 2 nguồn khác dạng về **một bảng dài** có trục thời gian đều, sạch, rồi suy ra `cpi_pct`, `cpi_index`.

### `load_raw(xlsx_path, csv_path)`
- **Vào → Ra:** 2 đường dẫn → `(wide, extra)`. `wide` ~ (12, 21): cột `thang_label` + 20 cột năm 2006–2025. `extra`: bảng dài 2026.
- **Tại sao `skiprows=2`:** Excel có 2 dòng đầu không phải dữ liệu (tên bảng + dòng trống). Nếu không bỏ, tiêu đề cột thành `Unnamed: x`.
- **`rename(columns={wide.columns[0]: "thang_label"})`:** đổi theo **vị trí** nên không phụ thuộc tên gốc; chỉ đổi nhãn, không đổi giá trị.

### `wide_to_long(wide)`
- **Tại sao:** mô hình chuỗi thời gian cần một cột thời gian + một cột giá trị (dạng dài); bảng gốc trải năm ra nhiều cột (dạng rộng, tiện cho người đọc).
- **`melt`:** "nấu chảy" các cột năm thành 2 cột `year`, `cpi_prev100`; `id_vars="thang_label"` giữ làm khóa. Shape (12, 21) → **(240, 3)** (12 tháng × 20 năm). `melt` duyệt theo từng cột năm nên kết quả xếp theo năm trước, tháng sau.
- **`str.extract(r"(\d+)")`:** "Tháng 3" → "3" → `int` 3. Cần số nguyên để dựng ngày và sắp xếp ("10" < "2" nếu để chuỗi).
- **`year.astype(int)`:** thống nhất kiểu với bảng 2026 để `concat` không biến cột thành `object`.

### `standardize_extra(extra)`
- Đổi tên `nam, thang, cpi_so_voi_thang_truoc` → `year, month, cpi_prev100`, chọn đúng 3 cột (bỏ metadata `nguon`, `ngay_tai`), ép `year, month` về `int`.
- **Tại sao:** hai nguồn phải **cùng tên cột, cùng kiểu** thì nối mới đúng; lệch tên → pandas âm thầm sinh cột NaN.

### `clean_cpi(wide, extra, expected_rows=None)`
1. `concat([...], ignore_index=True)`: nối dọc (240, 3) + (k, 3); `ignore_index` đánh lại chỉ số 0..n−1.
2. `pd.to_datetime(dict(year, month, day=1))`: ghép 3 cột thành mốc ngày (vd. 2006-01-01). Chọn **ngày 1** vì CPI là số liệu tháng và khớp tần suất `"MS"` (Month Start).
3. `sort_values("date").reset_index(drop=True)`: **bắt buộc sắp xếp**, vì `to_index` dùng `cumprod` theo thứ tự hàng; đảo thứ tự = chỉ số sai, mọi lag/rolling/split sau đó cũng sai.
4. `validate_cpi(...)`: dừng sớm nếu dữ liệu lỗi.
- **Ra:** DataFrame (240 + số tháng 2026, 4): `date, year, month, cpi_prev100`.

### `validate_cpi(df, expected_rows=None)`
| Kiểm tra | Vì sao |
|---|---|
| Không NaN | NaN làm `cumprod` lan sang **mọi tháng sau**; ARIMA/ETS không nhận NaN |
| Không trùng tháng | trùng → nhân đôi tác động trong `cumprod` |
| Không thiếu tháng (`date_range(freq="MS")` − `date`) | chuỗi phải có bước đều; thiếu tháng thì "lag 12" không còn là 12 tháng thật, mùa vụ lệch |
| Đủ số dòng (tùy chọn) | chắc không mất/thừa dữ liệu |

`full.difference(df["date"])` = các tháng "đáng ra phải có" mà không có.

### `to_pct_change(cpi_prev100)`
- `cpi_pct = cpi_prev100 − 100` (101.14 → 1.14; 99.61 → −0.39).
- **Toán:** P_t/P_{t−1} = 101.14/100 ⇒ tốc độ tăng = (P_t/P_{t−1} − 1)×100% = 1.14%. Dữ liệu **đã là tỷ lệ so với tháng trước** nên không cần `.shift()`/`.pct_change()`.
- Tính từng dòng độc lập → không rò rỉ. `round(2)` chỉ bỏ sai số dấu phẩy động.

### `to_index(cpi_prev100, base=100.0)`
- `base × cumprod(cpi_prev100/100)`: chỉ số liên hoàn (chain index). Ví dụ `[101, 102, 99]` → hệ số `[1.01, 1.02, 0.99]` → `cumprod = [1.01, 1.0302, 1.019898]` → ×100 = `[101, 103.02, 101.99]`.
- Mốc gốc (=100) ở **ngay trước tháng đầu** (12/2005 nếu chuỗi bắt đầu 01/2006).
- `cumprod` tại t chỉ dùng 1..t → không rò rỉ. **Phải đã sắp xếp.**
- Lưu ý: dữ liệu gốc làm tròn 2 chữ số nên sai số nhỏ tích lũy qua nhiều tháng.

### `load_clean_cpi(path)`
- `parse_dates=["date"]` đưa chuỗi ngày về `datetime64`; `set_index("date")` đưa `date` làm chỉ mục (6 cột → 5 cột + chỉ mục).
- `df.index.freq = "MS"`: đọc CSV làm mất thông tin tần suất; statsmodels cần `freq` để biết bước 1 tháng, chu kỳ mùa vụ 12 và gán nhãn đúng cho tháng tương lai. Chỉ khai báo, không đổi dữ liệu (báo lỗi nếu chỉ mục không đều).

### `build_clean_dataset(...)`
Gọi gọn `load_raw → clean_cpi → thêm cpi_pct, cpi_index`. Thứ tự quan trọng: `to_index` chỉ đúng khi `df` đã sắp xếp. Ra: (n, 6).

---

## Phần 2. `eda.py`: thống kê mô tả

> Tất cả tính trên **mọi** quan sát → dùng để **mô tả/định hướng**. Nếu dùng để làm sạch trước khi huấn luyện (vd. cắt ngoại lai theo IQR) thì phải tính ngưỡng chỉ trên Train.

### `describe_series(s)`
- Trả về 9 chỉ số: `count, mean, median, std, min, q1, q3, max, n_negative`.
- **`std` của pandas mặc định `ddof=1`** (mẫu), khác numpy (`ddof=0`).
- So `mean` với `median`: `mean > median` → đuôi phải dài (có tháng tăng giá rất mạnh).
- `n_negative = int((s < 0).sum())`: số tháng `cpi_pct < 0` (giảm giá so với tháng trước).

### `iqr_bounds(s, k=1.5)`
- Hàng rào Tukey: `[Q1 − k·IQR, Q3 + k·IQR]`, `IQR = Q3 − Q1`; trùng đầu mút râu boxplot khi k = 1.5.
- **Vì sao bền:** dựa vào phân vị nên không bị chính ngoại lai kéo lệch (khác `mean ± 3std`). Với phân phối chuẩn, khoảng 0.7% điểm nằm ngoài.

### `iqr_outliers(s, k=1.5)`
- `s[(s < lower) | (s > upper)]`: `|` là HOẶC theo phần tử (phải có ngoặc; không dùng `or`). Giữ chỉ mục ngày → biết **tháng nào** bất thường. NaN so sánh ra False nên không bị tính.
- **Diễn giải:** ngoại lai trong CPI thường là **cú sốc giá thật** (vd. lạm phát cao 2008), không tự động xóa.

### `yearly_summary(s)`
- `s.groupby(s.index.year).agg(["mean","std","min","max"])` → (số năm, 4). Dùng để xem mức và độ biến động đổi theo năm (dấu hiệu không dừng/phương sai đổi).
- **Gotcha:** năm 2026 chưa đủ 12 tháng; nếu chỉ có 1 tháng thì `std = NaN`.

### `monthly_summary(s)`
- `g = s.groupby(s.index.month)` là đối tượng GroupBy (chưa tính); mỗi `g.mean()`, `g.std()`… trả Series 12 phần tử (chỉ mục 1..12) rồi ghép thành DataFrame (12, 8) kèm `iqr = q3 − q1`.
- **Mùa vụ:** các tháng khác nhau có hệ thống → có mùa vụ. **Tết âm lịch** rơi vào tháng 1 *hoặc* 2 dương lịch tùy năm nên hiệu ứng bị "chia" giữa hai tháng, mùa vụ "mờ" hơn so với mùa vụ cố định theo lịch.

### `monthly_profile_by_period(s, periods)`
- Với mỗi giai đoạn `(start, end)` (gồm cả hai đầu): lọc bằng mặt nạ trên năm, rồi trung bình theo tháng → Series 12; ghép thành bảng (12, số giai đoạn).
- **Tại sao:** SARIMA/ETS/bóc tách cổ điển giả định **hình mẫu mùa vụ ổn định**. Nếu hồ sơ 12 tháng của các giai đoạn khác nhau rõ → giả định yếu.

---

## Phần 3. `decomposition.py`: bóc tách xu hướng, mùa vụ, nhiễu

> **CHỈ ĐỂ PHÂN TÍCH QUÁ KHỨ.** Xu hướng tại t dùng y[t−6..t+5]; chỉ số mùa vụ tính trên toàn mẫu → **không** dùng các cột `trend/seasonal/residual` làm đặc trưng dự báo (đưa thông tin tương lai vào).

### `centered_ma_2x12(y)`
- **Vì sao 2×12:** chu kỳ 12 là số **chẵn** nên trung bình 12 tháng thường rơi giữa hai tháng. Lấy trung bình của hai MA-12 liền kề → cửa sổ **13 điểm**, trọng số `[0.5, 1×11, 0.5]/12` (tổng = 1), tâm đúng ở tháng t.
- Mỗi tháng lịch nhận tổng trọng số đúng 1/12 (hai đầu t−6 và t+6 cùng là một tháng: 1/24+1/24) ⇒ mùa vụ chu kỳ 12 bị triệt tiêu khỏi xu hướng.
- `np.convolve(..., mode="valid")`: chỉ lấy vị trí cửa sổ nằm trọn trong dữ liệu → độ dài **n − 12**. Trọng số đối xứng nên không lo đảo thứ tự.
- Gán vào `trend[6 : 6+len(values)]` → **6 NaN đầu và 6 NaN cuối**.

### `classical_additive_decompose(y, period=12)`
Mô hình cộng: `y = T + S + R`.
1. `trend = centered_ma_2x12(y)`.
2. `detrended = y − trend` (NaN ở hai đầu).
3. `key` = số tháng (1..12) của mỗi quan sát (hoặc `vị trí % 12` nếu không có DatetimeIndex). `groupby(key).mean()` → trung bình theo tháng (bỏ NaN) = chỉ số mùa vụ thô, shape (12,).
4. Trừ `month_mean.mean()` để **12 chỉ số cộng bằng 0**: nếu không, mức trung bình chung (thuộc xu hướng) bị lẫn vào mùa vụ.
5. `month_mean.reindex(key).to_numpy()`: tra bảng, lặp 12 giá trị theo chu kỳ thành mảng dài n; `.to_numpy()` bỏ chỉ mục tháng để không bị căn theo nhãn 1..12.
6. `residual = y − trend − seasonal`.
- **Vì sao dạng cộng:** biên độ mùa vụ của `cpi_pct` gần như không đổi theo mức, và `cpi_pct` có giá trị âm nên dạng nhân (cần y > 0) không dùng được.
- Cần ≥ 24 tháng; hiện chỉ `period = 12`.

### `seasonal_indices(decomp)`
`s.groupby(s.index.month).first()` → 12 chỉ số (mỗi tháng một giá trị, vì lặp lại mọi năm).

### `seasonal_strength(decomp)` / `trend_strength(decomp)`
- `Fs = max(0, 1 − Var(R)/Var(S+R))`, `Ft = max(0, 1 − Var(R)/Var(T+R))` (Hyndman & Athanasopoulos).
- **Trực giác:** không có mùa vụ ⇒ Var(S+R) ≈ Var(R) ⇒ Fs ≈ 0. Mùa vụ mạnh ⇒ Var(S+R) ≫ Var(R) ⇒ Fs ≈ 1. `dropna()` bỏ 6 tháng đầu/cuối để các cột cùng tập thời điểm; `max(0, …)` chặn giá trị âm do sai số mẫu.

---

## Phần 4. `diagnostics.py`: chẩn đoán phần dư và tính dừng

**Ý tưởng:** phần dư `e_t = y_t − ŷ_t` của mô hình tốt phải giống **nhiễu trắng** (trung bình 0, phương sai không đổi, không tự tương quan). Còn tự tương quan ⇒ mô hình chưa khai thác hết quá khứ. Phần dư phải tính trên dữ liệu **chưa thấy** mới phản ánh chất lượng dự báo thật; phần dư trong mẫu chỉ cho biết độ khớp.

### `residuals(y_true, y_pred)`
`e = y_true − y_pred`, trừ **theo vị trí** (đã `asarray`, bỏ chỉ mục pandas) nên hai dãy phải cùng thứ tự thời gian. `e > 0` ⇒ mô hình dự báo **thấp** hơn thực tế.

### `acf(x, nlags=24)`
```
r_k = Σ (y_t − ȳ)(y_{t−k} − ȳ) / Σ (y_t − ȳ)²
```
- `d = x − x.mean()`; `denom = Σ d²` (cũng là tử số khi k = 0 ⇒ `r_0 = 1`).
- **Dịch k bước bằng cắt mảng:** `d[k:]` = d_k..d_{n−1} (thời điểm t), `d[:n−k]` = d_0..d_{n−k−1} (thời điểm t−k); nhân từng cặp rồi cộng.
- **Mẫu số luôn là tổng đầy đủ** (không chia n−k): ước lượng hơi chệch nhưng bảo đảm |r_k| ≤ 1 (chuẩn của statsmodels).
- `nlags ≥ n` → lỗi (lag lớn chỉ dựa vài cặp, rất nhiễu).
- Nếu ACF dùng để nhận dạng mô hình thì nên tính trên Train.

### `acf_confidence_bound(n, z=1.96)`
`±1.96/√n`: với nhiễu trắng và n lớn, mỗi `r_k ≈ N(0, 1/n)` (Bartlett) ⇒ 95% nằm trong dải. Ví dụ n = 240 ⇒ ngưỡng ≈ 0.127.

### `acf_table(x, nlags=24)`
Bảng (nlags, 3): `acf`, `bound`, `exceeds = |acf| > bound`, chỉ mục `lag` = 1..nlags (bỏ lag 0). `bound` là số vô hướng, tự broadcast. **Phải loại NaN trước** vì `len(x)` dùng để tính ngưỡng (xem `residual_acf_table`).

### `residual_summary(e)`
7 chỉ số: `n, mean, std, skew, excess_kurtosis, min, max` (bỏ NaN, cần ≥ 3 điểm).
- `skew = m3 / m2^1.5` (= 0 nếu đối xứng; > 0 đuôi phải dài); `excess_kurtosis = m4/m2² − 3` (chuẩn = 0; > 0 đuôi dày). `m2, m3, m4` là moment tổng thể (chia n).
- `std` dùng `ddof=1` còn moment dùng chia n — hai chuẩn hóa khác nhau, chênh nhỏ khi n lớn.
- `e[~np.isnan(e)]`: mặt nạ giữ phần tử không phải NaN. NaN thường nằm ở đầu chuỗi (giai đoạn khởi động).

### `residual_mean_test(e)`
- Kiểm định t một mẫu, H0: `E[e] = 0` (không chệch). `se = std/√n`, `t = mean/se`, tự do n−1; `p = 2·sf(|t|, n−1)` (`sf` = 1 − cdf, chính xác hơn khi p rất nhỏ; ×2 vì hai phía).
- `|t| < 2` ≈ `p > 0.05`. Thiếu scipy ⇒ `p_value = None`.
- **Hạn chế:** giả định phần dư độc lập; nếu còn tự tương quan thì `se` bị đánh giá thấp, `t` bị thổi phồng ⇒ phải xem thêm ACF/Ljung-Box.

### `residual_acf_table(e, nlags=24)`
Bỏ NaN rồi gọi `acf_table`. An toàn vì NaN nằm **liên tiếp ở đầu chuỗi**; nếu NaN nằm giữa, việc ghép hai điểm không liền kề sẽ làm sai khoảng cách thời gian của các lag.

### `ljung_box(e, lags=12, model_df=0)`
```
Q = n(n+2) · Σ_{k=1..lags} r_k² / (n−k)      ~  χ²(lags − model_df)  dưới H0
```
- H0: phần dư là nhiễu trắng. `p < 0.05` ⇒ còn tự tương quan.
- **Vì sao gộp lag:** nhìn riêng từng lag, với 12 lag mức 95% ta kỳ vọng ~0.6 lag vượt ngưỡng **chỉ do ngẫu nhiên**; Ljung-Box gom thành một thống kê.
- Trọng số `1/(n−k)` là hiệu chỉnh mẫu nhỏ so với Box-Pierce. `n − np.arange(1, lags+1)` là phép trừ vector hóa.
- **`model_df`:** số tham số ARMA đã ước lượng (p+q) làm giảm bậc tự do. Để mặc định 0 với phần dư từ mô hình có ước lượng tham số ⇒ p-value **lớn hơn thực tế** (kiểm định dễ dãi). *(Lưu ý: `residual_report` gọi với `model_df = 0`.)*

### `residual_report(e, nlags=12, alpha=0.05, max_exceed=1)`
Gộp 3 tiêu chuẩn thành một dòng, `white_noise` = cả ba đạt:
1. `ok_mean`: `p_mean > alpha`.
2. `ok_acf`: số lag vượt ngưỡng ≤ `max_exceed` (kỳ vọng ~0.6/12 lag do ngẫu nhiên nên cho phép 1).
3. `ok_lb`: `p_LB > alpha`.
- Không có scipy (`p = None`) ⇒ coi là **không đạt** (thận trọng).
- **`tab.loc[1, "acf"]` vs `.iloc`:** `.loc` chọn theo **nhãn** (chỉ mục là lag bắt đầu từ 1 ⇒ nhãn 1 = lag 1); `.iloc[1]` chọn theo **vị trí** (hàng thứ hai = lag 2). `tab["bound"].iloc[0]` lấy hàng đầu theo vị trí (cột `bound` đồng nhất nên lấy hàng nào cũng được).

### `stationarity_report(x, regression="c", alpha=0.05)`
| | H0 | p < α nghĩa là |
|---|---|---|
| **ADF** | có nghiệm đơn vị (**không dừng**) | bằng chứng chuỗi **dừng** |
| **KPSS** | **dừng** quanh một mức | bằng chứng chuỗi **không dừng** |

| ADF | KPSS | Kết luận |
|---|---|---|
| bác bỏ | không bác bỏ | **dừng** (chắc) |
| không bác bỏ | bác bỏ | **không dừng** (chắc) |
| cùng bác bỏ / cùng không bác bỏ | | **mơ hồ** (thay đổi cấu trúc, dữ liệu ít, mức TB đổi theo giai đoạn) |

- `regression="c"`: chỉ hằng số (dừng quanh một mức); `"ct"`: hằng số + xu hướng tuyến tính.
- `adfuller` trả 6 giá trị (`stat, p, usedlag, nobs, critical values, icbest`); `autolag="AIC"` tự chọn số lag. `kpss` trả 4 giá trị; `nlags="auto"`. KPSS p-value được nội suy, chỉ nằm trong [0.01; 0.10]. Cảnh báo bị tắt vì KPSS hay phát `InterpolationWarning`.
- Ứng dụng: `cpi_index` thường không dừng ⇒ cần sai phân; `cpi_pct` gần dừng. Nếu dùng để quyết định bậc sai phân d thì chạy trên **Train**.

---

## Phần 5. `split.py`: chia Train / Validation / Test

### `Split` (NamedTuple)
Bộ ba `(train, val, test)` vừa truy cập `split.train`, vừa duyệt theo thứ tự (dùng `zip(..., split)` trong `describe_split`).

### `_check_index(data)`
Chỉ mục phải là **DatetimeIndex, không trùng, tăng dần**.
- Cần ngày thật để so với Timestamp.
- Trùng tháng ⇒ một tháng nằm ở hai nơi.
- **Tăng dần** là điều kiện để "cắt theo vị trí (`iloc`)" trùng với "cắt theo thời gian"; nếu đảo thứ tự thì "n tháng đầu" không còn là n tháng **cũ nhất** ⇒ rò rỉ.

### `verify_split(split)`
Chốt chặn cuối: ba tập không rỗng; `train.max < val.min` và `val.max < test.min` (**nhỏ hơn hẳn**, bằng nhau = chồng lấn).

### `sequential_split(data, train_end, val_end)`
- Quy tắc: `train: idx ≤ train_end`; `val: train_end < idx ≤ val_end`; `test: idx > val_end` (gồm cả mốc cuối của mỗi tập). Ba mặt nạ loại trừ nhau và phủ kín dữ liệu.
- `data.loc[mặt nạ bool]` giữ hàng True; `&` là VÀ theo phần tử (cần ngoặc). `.copy()` để các tập độc lập (sửa một tập không ảnh hưởng tập khác, tránh `SettingWithCopyWarning`).
- Ví dụ `("2019-12-01", "2022-12-01")` với dữ liệu bắt đầu 01/2006: Train = **168** tháng, Val = **36** tháng, Test = phần còn lại từ 01/2023.

### `sequential_split_by_size(data, n_train, n_val)`
- Chia theo số quan sát; điều kiện `n_train + n_val < len(data)` bảo đảm còn ≥ 1 tháng cho Test.
- **`.iloc[a:b]` cắt theo vị trí và LOẠI TRỪ b; `.loc[nhãn_a:nhãn_b]` cắt theo nhãn và BAO GỒM cả hai đầu.**

### `describe_split(split)`
`{train/val/test: {start, end, n_months}}` → `DataFrame(rows).T` (3×3). `.min().date()` đổi Timestamp thành ngày.

---

## Phần 6. `models.py`: sáu mô hình tự cài

**Quy ước:** `forecast_fn(history, h, **tham_số) → mảng (h,)`; `history` chỉ gồm dữ liệu **đến điểm gốc**. `*_fitted(y, …)` trả giá trị khớp **trong mẫu** (dài bằng y, NaN ở đầu) để tính phần dư chẩn đoán; **không** dùng để báo cáo độ chính xác dự báo.

### Tiện ích
- **`_as_1d(y)`:** ép về mảng float 1 chiều, không rỗng, **không NaN** (NaN lan truyền âm thầm qua `mean/cumsum/lstsq`).
- **`_check_h(h)`:** `int(h) != h` bắt h = 2.5; h = 3.0 vẫn hợp lệ và được ép về 3.
- **`_tail(y, window)`:** lấy `window` quan sát cuối: `y[-window:]` (chỉ số âm, đếm từ cuối). Trả `(đoạn dùng, start = len(y) − window)`; `start` giúp các hàm `*_fitted` đặt kết quả đúng chỗ trong mảng dài bằng y. Cửa sổ trượt giúp thích nghi khi cấu trúc đổi theo giai đoạn.

### 1. Naive
- **`naive_forecast`:** `ŷ_{n+k} = y_n`. Là bước ngẫu nhiên; **chuẩn so sánh tối thiểu**: mô hình phức tạp phải thắng Naive mới đáng dùng.
- **`naive_fitted`:** `out[1:] = y[:-1]` (tương đương `shift(1)`) ⇒ `out[t] = y_{t−1}`; chỉ dùng quá khứ ⇒ dự báo 1 bước thật; phần tử đầu là NaN.

### 2. Seasonal Naive
- **`seasonal_naive_forecast`:** `y[-m:][np.arange(h) % m]`. `y[-m:]` là một chu kỳ cuối; `np.arange(h) % m` lặp vòng khi h > m; dự báo bước k lấy cùng tháng năm trước. Ví dụ dữ liệu 24 điểm `0..23`, h = 3 ⇒ `[12, 13, 14]`.
- **`seasonal_naive_fitted`:** `out[m:] = y[:-m]` ⇒ `out[t] = y_{t−m}`.

### 3. Moving Average
- **`moving_average_forecast`:** trung bình `window` tháng cuối, dự báo **phẳng** (không có xu hướng/mùa vụ). `window` lớn ⇒ mượt hơn nhưng phản ứng chậm.
- **`moving_average_fitted`:** mẹo **tổng cộng dồn** `c = [0, cumsum(y)]` (dài n+1) ⇒ `Σ y[t−w..t−1] = c[t] − c[t−w]`, không cần vòng lặp (O(n)). `t = arange(window, n)`; `out[t] = (c[t] − c[t−window])/window`. Cửa sổ **không chứa y_t** ⇒ không rò rỉ.

### 4. SES (san bằng mũ đơn), alpha tự ước lượng
- **Mô hình:** `l_0 = y_0`, `l_t = α·y_t + (1−α)·l_{t−1}`; trọng số quan sát cũ giảm theo hàm mũ; dự báo mọi bước = `l_n` (phẳng). α lớn ⇒ bám dữ liệu mới; α nhỏ ⇒ rất mượt.
- **`_ALPHA_GRID = linspace(0.01, 1.0, 100)`:** dò lưới thay vì tối ưu liên tục: đơn giản, xác định, không cần scipy; độ chính xác 0.01.
- **`_ses_levels(y, alpha)`:**
  - `level` là mảng shape (100,): mỗi phần tử ứng với một alpha ⇒ **một vòng lặp theo t cập nhật đồng thời cả 100 alpha**.
  - **Thứ tự quan trọng:** `sse += (y[t] − level)²` tính **trước** khi cập nhật `level` bằng y_t ⇒ đó là sai số dự báo một bước thật (dùng thông tin đến t−1).
  - `level = ...` gán mảng **mới** (không sửa tại chỗ) nên các mảng trong `levels` không bị ghi đè.
  - Trả `levels` shape (n, 100) và `sse` shape (100,).
- **`ses_alpha`:** `alpha = grid[argmin(sse)]` (`argmin` trả chỉ số của giá trị nhỏ nhất, hòa thì lấy đầu).
- **`ses_forecast`:** alpha ước lượng **chỉ trên history (trong cửa sổ)**; `levels[-1][argmin(sse)]` = mức cuối của alpha tốt nhất.
- **`ses_fitted`:** `out[start+1:] = best[:-1]` ⇒ `ŷ_t = l_{t−1}`. ⚠️ **Alpha được chọn trên toàn cửa sổ (kể cả các tháng đang khớp)** nên có chút "nhìn trước" ở khâu chọn alpha ⇒ chỉ để mô tả/chẩn đoán.

### 5. TSLM: hồi quy theo thời gian (+ biến giả tháng)
`y_t = b0 + b1·t + Σ_k d_k·1[tháng_t = k]`
- **`_tslm_design(t, months, seasonal_months)`:** ma trận X shape (n, 2 + K): cột hằng số, cột t, mỗi tháng được chọn một cột 0/1. Chỉ dùng ≤ 11 biến giả (đủ 12 + hằng số ⇒ cộng tuyến hoàn hảo, "bẫy biến giả").
- **`_month_of(idx, first_month)`:** `(first_month − 1 + idx) % 12 + 1` (đổi về 0..11, cộng vị trí, lấy dư 12, đổi lại 1..12). Với first_month = 1: vị trí 0 → 1, 11 → 12, 12 → 1.
- **`tslm_fit`:** `t = arange(n)` tính từ 0 **trong cửa sổ**; `np.linalg.lstsq(X, y, rcond=None)[0]` là nghiệm bình phương tối thiểu (hàm trả `(hệ số, tổng bp phần dư, hạng, giá trị suy biến)`, `[0]` lấy hệ số). Cần `n ≥ 2 + K`.
- **`tslm_forecast`:** tháng lịch của `used[0]` bị dịch `start` tháng: `fm = (first_month − 1 + start) % 12 + 1`. Ngoại suy `t = n..n+h−1`; `X @ beta` ⇒ (h,). ⚠️ Xu hướng tuyến tính kéo dài mãi ⇒ rủi ro khi tầm dài.
- **`tslm_fitted`:** giá trị khớp trong mẫu trên cửa sổ; `out[:start]` là NaN. Phần dư ở đây **nhỏ hơn** sai số ngoài mẫu.

### 6. AR: tự hồi quy trên các độ trễ chọn trước
`y_t = c + Σ_l φ_l·y_{t−l}`
- **`_ar_lags`:** chuẩn hóa `lags` thành tuple số nguyên ≥ 1.
- **`ar_fit`:** `p = max(lags)`; `p` quan sát đầu chỉ làm biến giải thích. Mục tiêu `y[p:]`; biến trễ l là `y[p−l : n−l]`. **Cắt mảng này chính là phép "shift"**: hàng i có mục tiêu `y_{p+i}`, biến trễ l là `y_{p+i−l}`. Ví dụ lags `(1, 12)`, p = 12: cột lag 1 = `y[11:n−1]`, cột lag 12 = `y[0:n−12]`, mục tiêu = `y[12:n]`. Mọi biến giải thích của hàng t đều thuộc quá khứ của t ⇒ không rò rỉ. X shape (n−p, 1+số lag).
- **`ar_forecast`:** **đệ quy đa bước**: `ext` = lịch sử + các dự báo đã sinh; mỗi bước `ŷ = c + Σ φ·ext[−l]` (`ext[-l]` là phần tử thứ l tính từ cuối), rồi **thêm vào `ext`** làm đầu vào cho bước kế. Hệ quả: sai số tích lũy theo tầm; AR dừng thì dự báo xa hội tụ về mức trung bình. Trả `ext[len(used):]`.
- **`ar_fitted`:** dựng lại X như `ar_fit`; `out[start+p:] = X @ beta`.

### Đăng ký mô hình
- **`MODELS`:** dict `tên → (forecast_fn, fitted_fn)`; thêm mô hình mới chỉ cần thêm một dòng.
- **`get_model(name, **params)`:** `functools.partial(forecast_fn, **params)` "đóng băng" tham số từ khóa ⇒ mọi mô hình có chung giao diện `fn(history, h)`, nên `rolling_origin` không cần biết mô hình nào cần tham số gì. Ví dụ `get_model("ar", lags=(1, 12), window=36)`.

---

## Phần 7. `evaluation.py`: thước đo + đánh giá cuốn chiếu

### Thước đo
| Hàm | Công thức | Ghi chú |
|---|---|---|
| `mae` | `mean(|y − ŷ|)` | cùng đơn vị với y, ít nhạy ngoại lai |
| `rmse` | `sqrt(mean((y − ŷ)²))` | bình phương ⇒ sai số 2 phạt gấp 4 lần sai số 1; luôn ≥ MAE |
| `mape` | `100·mean(|y − ŷ|/|y|)` | **không hợp khi y gần 0** (như `cpi_pct`) |

**`mape(…, zero="raise"|"skip")`:** `mask = y_true != 0`; `"raise"` báo lỗi nếu có y = 0 (không để âm thầm ra số vô nghĩa); `"skip"` bỏ các tháng đó (phải nêu rõ trong báo cáo); không còn điểm hợp lệ ⇒ NaN.

### `rolling_origin(y, model_fn, first_origin, end=None, max_h=6, window=None, step=1)`
**Cơ chế chống rò rỉ:**
```python
for origin in range(first_origin, end, step):
    history = values[:origin]          # vị trí 0..origin-1; KHÔNG có vị trí `origin`
    if window is not None: history = history[-window:]
    h_avail = min(max_h, end - origin) # không dự báo vượt quá `end`
    pred = model_fn(history, h_avail)  # mô hình được khớp lại ở MỖI điểm gốc
```
- `values[:origin]` loại trừ chỉ số `origin` ⇒ tháng đích đầu tiên (vị trí `origin`) **không** nằm trong history.
- `origin_date = y.index[origin − 1]` = tháng cuối cùng mô hình **đã thấy**. Dự báo bước `k+1` ứng với vị trí `origin + k`.
- **`end`:** khi đánh giá Validation phải đặt `end = len(train) + len(val)` để không dùng tháng Test làm mục tiêu.
- **`window`:** `None` = cửa sổ mở rộng (dùng cả lịch sử); số nguyên = cửa sổ cố định (`history[-window:]`).
- Ra: bảng dài (origin_date, target_date, horizon, y_true, y_pred, error).
- **Ví dụ số (đã kiểm chứng bằng chạy thử):** Validation 36 tháng, `max_h = 6`, `step = 1` ⇒ 36 điểm gốc; 31 điểm đầu dự báo đủ 6 bước, 5 điểm cuối còn 5, 4, 3, 2, 1 bước ⇒ **201 dòng**; tầm h = 1 có **36** mẫu, tầm h = 6 chỉ **31** mẫu.

### `summarize_horizons(forecasts, horizons, mode, mape_zero)`
- `mode="point"`: tầm h = đúng bước thứ h. `mode="cumulative"`: trung bình sai số của các bước 1..h (lọc `horizon <= h`).
- Rỗng ⇒ ghi hàng NaN và `n = 0`. `n` = số cặp (thực tế, dự báo) dùng để tính.

### `compare_models(...)`
Chạy rolling-origin cho nhiều mô hình trên **cùng điểm gốc, cùng tháng đích** (điều kiện để so sánh công bằng). `fc.assign(model=name)` thêm cột trên **bản sao**. `pd.concat(dict, names=["model"])` tạo MultiIndex (model, horizon).

### `summarize_forecasts(forecasts, …, min_target=None)`
Tóm tắt lại bảng dự báo dài. **Vì sao có `min_target`:** tầm h có tháng đích đầu tiên là `first_origin + h − 1`, nên tầm xa **bỏ lỡ các tháng đầu**; đặt `min_target` = tháng đích đầu của tầm xa nhất để mọi tầm cùng đánh giá trên một tập tháng. `groupby("model", sort=False)` giữ thứ tự xuất hiện.

### `forecast_tracking_stats(forecasts, horizon=1, min_target=None)`
Mỗi mô hình một dòng: `corr, std_pred, std_true, mean_pred, mean_true`.
- **Vì sao cần:** mô hình RMSE thấp có thể chỉ vì dự báo xấp xỉ mức trung bình (đường phẳng). `corr` cao và `std_pred ≈ std_true` ⇒ thực sự bám biến động. `std_pred` rất nhỏ ⇒ dự báo gần như phẳng.
- `np.corrcoef(a, b)[0, 1]`: phần tử ngoài đường chéo của ma trận 2×2; nếu một dãy là hằng số (std = 0) ⇒ NaN (tránh chia 0). `DataFrame(rows).T` để mỗi mô hình là một hàng.

### `pivot_metric` / `best_by_horizon`
- `summary[metric].unstack("horizon")`: đưa tầng `horizon` lên làm cột ⇒ bảng (mô hình × tầm).
- `idxmin(axis=0)`: với **mỗi cột** (mỗi tầm) trả nhãn hàng (mô hình) có giá trị nhỏ nhất.

### `paired_bootstrap_mae_diff(err_model, err_bench, block=6, n_boot=5000, seed=0)`
**Câu hỏi:** mô hình có *thực sự* thắng benchmark về MAE, hay chỉ do may rủi?
- `d_t = |e_bench,t| − |e_model,t|` (dương = mô hình tốt hơn tháng t). **Theo cặp**: so trên cùng tháng nên loại độ khó chung của từng tháng. Hai chuỗi được `align(join="inner")` theo chỉ mục.
- **Bootstrap khối (moving block):** sai số các tầm h > 1 chồng lấn ⇒ các tháng liên tiếp **không độc lập**; lấy lại mẫu từng điểm sẽ đánh giá thấp độ bất định. Lấy theo khối `block ≈ 6` liên tiếp giữ được cấu trúc đó.
- **Cài đặt:** `n_blocks = ceil(n/block)`; `starts = rng.integers(0, n−block+1, (n_boot, n_blocks))` là điểm bắt đầu ngẫu nhiên của từng khối; broadcasting `starts[:, :, None] + arange(block)[None, None, :]` ra tensor (n_boot, n_blocks, block); `reshape(n_boot, −1)[:, :n]` cắt đúng n điểm; `d[idx].mean(axis=1)` ⇒ n_boot trung bình bootstrap.
- Kết quả: `mean_diff`, khoảng 95% = phân vị 2.5%/97.5% của các trung bình bootstrap, `p = 2·min(P(mean ≤ 0), P(mean ≥ 0))` (chặn trên bằng 1). `seed` cố định để tái lập.

---

## Phần 8. `leakage.py`: thí nghiệm rò rỉ dữ liệu

**Thiết kế "một biến duy nhất":** giữ nguyên mô hình, điểm gốc, tầm, thước đo; **chỉ thay chuỗi đầu vào** bằng bản bị rò rỉ ⇒ chênh lệch sai số chỉ do rò rỉ.

| Kịch bản | Kiểu rò rỉ | Cơ chế |
|---|---|---|
| 1. Global Scaling | qua **thống kê** | mean/std tính trên cả 250 tháng (gồm Test) |
| 2. Look-ahead Smoothing | qua **giá trị** | trung bình trượt tâm dùng cả các tháng sau t |

### `leaky_standardize(series)`
`z = (y − μ)/σ` với μ, σ của **toàn chuỗi** (chỗ rò rỉ); `ddof=0` đúng như `StandardScaler`; `sd == 0` ⇒ lỗi. Dựng lại Series với chỉ mục ngày gốc. Ra `(z, mu, sd)`.

### `inverse_standardize(values, mean, std)`
`y = z·std + mean`. Bắt buộc nghịch đảo trước khi tính sai số: RMSE trên thang z có đơn vị "số độ lệch chuẩn", không so được với quy trình chuẩn (điểm phần trăm).

### `run_global_scaling(...)`
Chuẩn hóa toàn chuỗi ⇒ `compare_models` trên z ⇒ nghịch đảo `y_true, y_pred` ⇒ **tính lại** `error` ⇒ `summarize_point`. (Bảng tóm tắt do `compare_models` trả về bị bỏ vì ở thang z.)
- **Điểm quan trọng:** chuẩn hóa là phép **affine**; các mô hình ở `models.py` đều bất biến theo affine ⇒ dự báo sau nghịch đảo **gần như y hệt** dự báo trên chuỗi gốc. Trong kiểm tra của tôi trên dữ liệu giả lập, chênh lệch dự báo cỡ 1e-16. Vì vậy với các mô hình này, kịch bản 1 gần như không tạo "sai số ảo"; hại thật nằm ở mô hình nhạy thang đo. *(Đây là kiểm tra riêng của tôi trên dữ liệu mô phỏng, không phải kết quả thí nghiệm của bạn; hãy đối chiếu với bảng kết quả trong notebook của bạn.)*

### `leaky_moving_average(series, window=12, centered=True)`
- `rolling(window, center=True, min_periods=1).mean()`. Với `window = 12` (chẵn), pandas lấy **y_{t−6}..y_{t+5}** ⇒ **5 tháng tương lai** nằm trong giá trị tại t (đã kiểm chứng bằng chạy thử).
- `centered=False`: chỉ quá khứ + hiện tại ⇒ **đối chứng không rò rỉ** cùng độ dài cửa sổ.
- `min_periods=1`: hai đầu cửa sổ bị cắt cụt vẫn tính trên số điểm có sẵn (models.py không nhận NaN).
- Làm mượt ⇒ chuỗi **ít nhiễu hơn** ⇒ mô hình trông chính xác hơn thật.

### `run_lookahead_smoothing(..., eval_on="smoothed"|"raw", centered=True)`
- Hai tác động cộng dồn: **(a)** lịch sử đưa vào mô hình chứa thông tin các tháng sắp dự báo; **(b)** đích cũng được làm mượt nên sai số thấp "ảo".
- `eval_on="smoothed"`: chấm điểm trên chuỗi mượt (cả (a) lẫn (b)). `eval_on="raw"`: chấm bằng **giá trị thật** ⇒ chỉ còn tác động (a). Cài đặt: `y_all.reindex(fc["target_date"]).to_numpy()` tra y_all theo ngày đích từng dòng; `.to_numpy()` để gán theo thứ tự dòng, không bị căn theo nhãn; rồi tính lại `error`.

### `_rmse`, `summarize_point(fc, horizons)`
`summarize_point`: với mỗi mô hình và mỗi h ⇒ `{RMSE, MAE, n}`; `DataFrame(rows).T.rename_axis("horizon")`. **Sau `.T` mọi cột thành float64 (kể cả `n`)** nên `build_comparison` phải ép `int(r["n"])`. `concat(dict, names=["model"])` ⇒ MultiIndex (model, horizon), cùng định dạng `compare_models`.

### `pct_reduction(clean, leaky)`
`100·(clean − leaky)/clean`. Dương ⇒ quy trình rò rỉ cho sai số "đẹp" hơn. Ví dụ 0.40 → 0.30 ⇒ giảm 25% (đẹp giả, ngoài thực tế không đạt).

### `build_comparison(clean_summary, leaky_summaries)`
`for (model, h), r in summ.iterrows()` mở gói nhãn MultiIndex; `clean_summary.loc[(model, h)]` tra đúng ô của quy trình chuẩn. Cột: RMSE/MAE chuẩn, rò rỉ, % giảm ảo.

### `lag_correlations(actual, pred, max_lag=6)` và `phase_lag`
- `corr(actual[t], pred[t+k])`: ghép bằng `a[:-k]` và `p[k:]`. **k = 0 phải tách riêng** vì `a[:-0]` là mảng **rỗng** (lỗi hay gặp).
- Cần ≥ 3 điểm và cả hai dãy không hằng; ngược lại NaN.
- **Cách đọc:** đỉnh ở k > 0 ⇒ dự báo chỉ "lặp lại quá khứ" (đi chậm k tháng). Ví dụ Naive có `pred[t+1] = actual[t]` ⇒ tương quan đỉnh (=1) tại k = 1: dự báo trông khớp nhưng chỉ là thực tế trễ 1 tháng. Đỉnh ở k = 0 ⇒ cùng pha.
- `phase_lag`: `dropna()` rồi `idxmax()` (nhãn k của giá trị lớn nhất) và `max()` ⇒ `(k*, corr tại k*)`.

---

## Phần 9. `plots.py`: biểu đồ

> Chỉ vẽ, không xử lý số liệu. Mọi hàm trả về `Figure`; `save_path` lưu PNG. Mỗi biểu đồ trả lời một câu hỏi phân tích.

| Hàm | Trả lời câu hỏi | Cách đọc / điểm kỹ thuật |
|---|---|---|
| `plot_two_series` | `cpi_index` khác `cpi_pct` thế nào? | khung trên: xu hướng tăng (không dừng); khung dưới: dao động quanh 0 (gần dừng) ⇒ lý do chọn `cpi_pct`. `sharex=True` căn thẳng trục thời gian |
| `plot_seasonal_boxplot` | Có mùa vụ theo tháng không? | list 12 mảng (mặt nạ `index.month == m`); hộp lệch hẳn khỏi 0 và các hộp khác ⇒ mùa vụ (vd. quanh Tết). `showmeans=True` thêm điểm trung bình |
| `plot_decomposition` | Thành phần T / S / R? | 4 khung; NaN ở hai đầu `trend/residual` tự không được vẽ |
| `plot_acf` | Có tự tương quan? | bỏ lag 0 (`[1:]`) vì r₀ = 1; cột vượt đường đỏ nét đứt ±bound là có ý nghĩa ~95% |
| `_save` | lưu ảnh | `bbox_inches="tight"` cắt lề trắng |
| `plot_residual_diagnostics` | Phần dư có giống nhiễu trắng? | 3 khung: theo thời gian (xu hướng/phương sai đổi/cú sốc), histogram (lệch/đuôi dày, trung bình khỏi 0?), ACF phần dư. `GridSpec` 2×2, hàng trên chiếm 2 cột |
| `plot_forecast_vs_actual` | Dự báo có bám thực tế? | `y.loc[start:stop]` cắt theo **nhãn, gồm cả hai đầu**. Vẽ theo `target_date` (tháng được dự báo). Đường quá phẳng = chỉ dự báo mức trung bình; đi chậm = lặp lại quá khứ |
| `plot_error_by_horizon` | Sai số tăng theo tầm thế nào? | `unstack("horizon")`, mỗi mô hình một đường; `set_xticks` chỉ tại 1, 3, 6 |
| `plot_split` | Phân vùng Train/Val/Test | **Test chỉ tô vùng, không vẽ giá trị**: chỉ *nhìn* đường biến động Test cũng có thể ảnh hưởng quyết định chọn mô hình (rò rỉ "mềm"). `axvspan` tô dải; số tháng Test đếm bằng `date_range(freq="MS")` |
| `plot_val_vs_test` | Mô hình ổn định từ Val sang Test? | cột nhóm: vị trí `x + (j − (n_cols−1)/2)·width` để cả nhóm đối xứng quanh tâm; Test cao hơn Validation nhiều ⇒ overfit Validation hoặc cấu trúc đổi. `ylim ×1.28` chừa chỗ chú giải |
| `plot_error_timeline` | Sai số có hệ thống không, nhất là tháng Tết? | `e = thực tế − dự báo` (> 0: dự báo thấp). Cột đỏ = tháng 1–2; đường nét đứt = sai số TB (độ chệch): lệch xa 0 ⇒ chệch hệ thống. `width=20` tính theo **ngày** vì trục x là ngày thật |

---

## Phần 10. Hai điểm "tự nhận hạn chế" nên chuẩn bị sẵn

1. **`ses_fitted`:** alpha được chọn trên toàn cửa sổ (kể cả các tháng đang khớp) ⇒ có chút nhìn trước ở khâu chọn alpha. Vì vậy chỉ dùng để mô tả/chẩn đoán; dự báo thật (`ses_forecast`) chỉ dùng history nên không rò rỉ.
2. **`ljung_box` trong `residual_report`:** `model_df = 0` mặc định. Với phần dư của mô hình có ước lượng tham số tự hồi quy (AR), bậc tự do thực nhỏ hơn ⇒ p-value hiện tại hơi **dễ dãi** (thiên về kết luận "nhiễu trắng").

Ngoài ra, nếu bị hỏi vì sao thí nghiệm Global Scaling cho sai số gần như không đổi: đây là **tính chất toán học** của mô hình affine (xem Phần 8), không phải lỗi.

---

## Phụ lục. Bảng tra nhanh công thức

| Đại lượng | Công thức |
|---|---|
| % lạm phát tháng | `cpi_pct = cpi_prev100 − 100` |
| Chỉ số tích lũy | `I_t = 100 · Π_{j≤t} (cpi_prev100_j / 100)` |
| Phần dư | `e_t = y_t − ŷ_t` |
| ACF mẫu | `r_k = Σ d_t·d_{t−k} / Σ d_t²`, `d = y − ȳ` |
| Ngưỡng ACF 95% | `±1.96/√n` |
| Kiểm định t phần dư | `t = ē / (s/√n)`, tự do n−1 |
| Ljung-Box | `Q = n(n+2) Σ r_k²/(n−k) ~ χ²(lags − model_df)` |
| SES | `l_t = α·y_t + (1−α)·l_{t−1}`, dự báo = `l_n` |
| TSLM | `y_t = b0 + b1·t + Σ d_k·1[tháng=k]` |
| AR | `y_t = c + Σ φ_l·y_{t−l}` |
| MAE / RMSE / MAPE | `mean|e|` / `√mean(e²)` / `100·mean(|e|/|y|)` |
| Bóc tách cộng | `y = T + S + R`, T bằng MA 2×12 (trọng số `[½,1×11,½]/12`) |
| Độ mạnh mùa vụ | `max(0, 1 − Var(R)/Var(S+R))` |
| IQR | `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]` |
| % giảm sai số ảo | `100·(sai số chuẩn − sai số rò rỉ)/sai số chuẩn` |
