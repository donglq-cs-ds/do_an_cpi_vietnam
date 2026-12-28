# Phân tích và dự báo CPI Việt Nam

Dashboard Streamlit tiếng Việt cho các chương 3–8 của đồ án. Sáu trang trình bày nghiên cứu và một trang chạy dự báo tại tháng gốc do người dùng chọn.

## Chạy trên Windows

Từ thư mục gốc của dự án, nếu đã có môi trường `.venv` với đủ thư viện, chạy trong PowerShell như sau.

```powershell
Set-Location dashboard_codex
..\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Nếu đã kích hoạt môi trường Python, chạy từ `dashboard_codex/` để Streamlit đọc đúng giao diện trong `.streamlit/config.toml`.

```bash
python -m streamlit run streamlit_app.py
```

Mở địa chỉ Streamlit in ra trong cửa sổ lệnh. Kéo chuột trên biểu đồ để phóng to, nhấp đúp để đặt lại và chọn tên trong chú giải để ẩn hoặc hiện đường.

## Cài đặt khi chưa có môi trường

Tạo và kích hoạt môi trường ảo Python ở thư mục dự án, chuyển vào `dashboard_codex/`, rồi chạy các lệnh dưới đây. Không cần cài Jupyter hoặc chạy notebook.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

Môi trường đã kiểm tra sử dụng Python 3.15.2, Streamlit 1.68.0, Plotly 7.2.0, pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, statsmodels 0.15.0 và scikit-learn 1.10.0.

## Cấu trúc

| Đường dẫn | Vai trò |
| --- | --- |
| `streamlit_app.py`, `.streamlit/config.toml`, `cpi.svg` | Điều hướng, giao diện và biểu trưng |
| `app_pages/` | Tổng quan, khám phá, chuỗi thời gian, thống kê, rò rỉ, học máy và demo |
| `core/data_loader.py` | Đọc, kiểm tra và lưu đệm các bảng theo thời điểm sửa tệp |
| `core/experiments.py` | Đối chiếu thực nghiệm và tính riêng cấu hình bổ sung |
| `core/leakage.py` | Đối chứng của Chương 7 |
| `core/forecasting.py` | Chạy mô hình đã khóa với lịch sử đến đúng tháng gốc |
| `components/` | Biểu đồ Plotly, bảng, bộ lọc và bố cục dùng chung |
| `prepare_artifacts.py`, `artifacts/` | Tạo và lưu riêng ba bảng dự báo chi tiết |
| `tests/test_dashboard.py` | Kiểm tra chuỗi đầu vào, khóa cấu hình, điểm số, dự báo và đối chứng |

## Dữ liệu cần có

Giữ `dashboard_codex/` cạnh các thư mục sau trong dự án.

- `src/cpi_forecast/` chứa các thuật toán của đồ án.
- `data/processed/` chứa `cpi_vietnam_clean.csv`, `train.csv`, `val.csv`, `test.csv`. Mẫu gồm 250 tháng từ 01/2006 đến 10/2026, chia tuần tự 168, 36 và 46 tháng.
- `reports/tables/` chứa các bảng `02_*.csv`, `03a_*.csv`, `03b_*.csv`, `04_*.csv`, khóa `03a_mo_hinh_da_chot.json` và kết quả `03b_ket_qua_cuoi_cung.json`.
- Cũng trong `reports/tables/`, giữ các tệp `05_validation_scores.csv`, `05_validation_forecasts.csv`, `05_test_scores.csv`, `05_test_forecasts.csv`, `05_seasonal_bias.csv`, `05_residual_h1.csv`, `05_ml_locked.json` và `05_ml_locked.sha256`. Giữ nguyên nội dung theo byte của khóa học máy để phép kiểm tra SHA-256 khớp.

## Tạo lại bảng trung gian và kiểm tra

Ba bảng chi tiết đã có sẵn. Khi cần tái tạo, chạy từ `dashboard_codex/` bằng môi trường đã kích hoạt.

```bash
python prepare_artifacts.py
python -m unittest discover -s tests
```

Script gọi hàm của đồ án và chỉ ghi lại ba tệp trong `artifacts/`. Bảng `03a_validation_forecasts.csv` có 1.414 dòng cho 14 cấu hình, `03b_test_forecasts.csv` có 393 dòng cho ba mô hình chính thức và `04_leakage_forecasts.csv` có 46 tháng đối chứng. Không chạy lại lưới học máy. Nếu thiếu bảng chính thức, khôi phục đúng tệp đã xuất của nghiên cứu.

## Phạm vi sử dụng

- Mô hình dự báo `cpi_pct` theo tháng (%). Sai số tính bằng điểm phần trăm. `cpi_index` chỉ dùng cho phân tích mức giá tích lũy với gốc 12/2005 bằng 100.
- Ở kỳ hạn 1, 3, 6 tháng, số tháng đích lần lượt là 36, 34, 31 trên Validation và 46, 44, 41 trên Test. Biểu đồ thống kê dùng chuỗi tái tạo đầy đủ độ chính xác. Một số bảng công bố đã làm tròn nên chữ số cuối có thể khác.
- Phần học máy là so sánh hồi cứu vì Test đã được xem trong các chương trước. Cấu hình bổ sung chạy theo yêu cầu, có thể mất thời gian với Random Forest và không tác động tới khóa hay bảng chính thức.
- Demo dùng cùng cấu hình của kỳ hạn đích cho toàn bộ đường dự báo. Các bước trung gian chỉ minh họa. Khi chọn tháng trước 12/2022, cấu hình được lựa chọn sau thời điểm hồi cứu. Không có sai số cho tháng chưa quan sát. Kết quả chạy trực tiếp có thể khác nhỏ giữa các phiên bản thư viện.
- Chỉ dùng dữ liệu nội bộ, không tải lên tệp ngoài và không chỉnh siêu tham số. Nếu thiếu lịch sử, ứng dụng bỏ qua từng mô hình không đủ điều kiện và nêu số tháng cần thiết.
