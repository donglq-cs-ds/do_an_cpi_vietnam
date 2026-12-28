# Từ điển dữ liệu – `data/processed/cpi_vietnam_clean.csv`

370 dòng (01/1996 – 10/2026), mỗi dòng một tháng.

| # | Tên cột | Kiểu dữ liệu | Đơn vị | Ý nghĩa | Ví dụ |
|---|---|---|---|---|---|
| 1 | `date` | datetime (YYYY-MM-DD) | tháng (ngày 1) | Mốc thời gian, mỗi tháng đại diện bằng ngày 1 | 2026-02-01 |
| 2 | `year` | int | năm | Năm của quan sát | 2026 |
| 3 | `month` | int (1–12) | tháng | Tháng của quan sát | 2 |
| 4 | `cpi_prev100` | float | chỉ số (tháng trước = 100) | IMF và Cục Thống kê. CPI tháng này so với tháng trước | 101.14 |
| 5 | `cpi_pct` | float | % | Biến mục tiêu: % tăng (+) / giảm (−) so với tháng trước = `cpi_prev100 − 100` | 1.14 |
| 6 | `cpi_index` | float | chỉ số (12/1995 = 100) | Mức giá tích lũy (nhân dồn), dùng vẽ xu hướng dài hạn | 488.54 |

Tháng 12/1995 chỉ là kỳ gốc. Chỉ số tích lũy được tính từ số liệu chưa làm tròn. CSV lưu ba cột CPI đến hai chữ số thập phân.
