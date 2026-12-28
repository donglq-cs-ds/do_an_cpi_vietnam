# Đồ án cơ sở ngành – Dự báo ngắn hạn CPI hàng tháng của Việt Nam

- **Sinh viên:** Lê Quang Đông – MSSV 66130564 – Lớp 66.KHMT
- **GVHD:** TS. Phạm Văn Nam
- **Trường/Khoa:** Đại học Nha Trang – Khoa Công nghệ thông tin
- **Đề tài:** Phân tích và dự báo ngắn hạn chuỗi thời gian chỉ số giá tiêu dùng (CPI) hàng tháng của Việt Nam bằng các phương pháp thống kê cơ bản

## Xem kết quả

[Báo cáo Word](reports/Bao_cao_CPI_hoan_thien.docx) · [Hướng dẫn dashboard](dashboard_codex/README.md)

Sau khi cài thư viện, chạy từ thư mục chứa README này.

```bash
cd dashboard_codex
python -m streamlit run streamlit_app.py
```

Trong **Demo dự báo**, chọn tháng gốc, mô hình và kỳ hạn rồi bấm **Thực hiện dự báo**. CSV chứa cả các bước trung gian. Lọc cột `official` bằng True để lấy đúng kỳ hạn.

## Cấu trúc thư mục

```
data/raw/          Dữ liệu gốc tải về (GSO/NSO, IMF) – không sửa tay
data/interim/      Dữ liệu trung gian trong lúc làm sạch
data/processed/    Dữ liệu đã xử lý + chia Train/Val/Test (nộp kèm)
notebooks/         01 → 05, chạy theo thứ tự
src/cpi_forecast/  Mã nguồn tự cài đặt (chia tập, mô hình, đánh giá, chẩn đoán)
dashboard_codex/   Dashboard Streamlit gồm 7 trang
reports/           Hình, bảng kết quả, [báo cáo Word]
docs/              Đề cương, nhật ký gặp GVHD, từ điển dữ liệu, tài liệu tham khảo
tests/             Kiểm thử đơn vị cho các hàm tự cài đặt
```

## Quy trình chạy

1. `pip install -r requirements.txt`
2. Đặt file dữ liệu gốc vào `data/raw/` (xem `data/raw/README.md`)
3. Chạy lần lượt các notebook trong `notebooks/`:

| Bước | Notebook | Nội dung |
|---|---|---|
| 1 | `01_data_cleaning.ipynb` | Thu thập, làm sạch, chuẩn hóa, từ điển dữ liệu |
| 2 | `02_eda_decomposition.ipynb` | EDA, bóc tách Trend / Seasonality / Residual |
| 3a | `03a_model_validation.ipynb` | Chia Train/Val/Test, 14 cấu hình, rolling-origin, chẩn đoán phần dư, chọn mô hình |
| 3b | `03b_model_testing.ipynb` | Đánh giá cuối cùng trên Test (1, 3, 6 tháng) |
| 4 | `04_data_leakage_experiment.ipynb` | Thí nghiệm rò rỉ dữ liệu – "sai số đẹp giả" |
| 5 | `05_machine_learning_extension.ipynb` | Ridge, SVR và Random Forest trên Test hồi cứu |

## Nguyên tắc quan trọng

- Chia dữ liệu **theo thứ tự thời gian**, tuyệt đối không xáo trộn.
- **Không chạm tập Test** cho tới `03b_model_testing.ipynb`.
- Mô hình do sinh viên **tự cài đặt** trong `src/cpi_forecast/models.py`.
