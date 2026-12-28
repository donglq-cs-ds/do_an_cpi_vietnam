"""Chuẩn hóa CPI tháng với mốc 12/1995 = 100 bằng build_clean_dataset."""
from pathlib import Path

import pandas as pd

LONG_COLUMNS = ["year", "month", "cpi_prev100"]


# ---------------------------------------------------------------- đọc dữ liệu
def load_raw(xlsx_path, csv_path):
    """Đọc 2 file gốc, trả về (wide, extra).

    - wide : bảng rộng 2006–2025 (hàng = tháng, cột = năm), cột đầu tên `thang_label`.
    - extra: bảng dài 2026 từ thông cáo báo chí (cột nam, thang, cpi_so_voi_thang_truoc, ...).
    """
    wide = pd.read_excel(Path(xlsx_path), skiprows=2)  # bỏ dòng tiêu đề bảng + dòng trống
    wide = wide.rename(columns={wide.columns[0]: "thang_label"})
    extra = pd.read_csv(Path(csv_path))
    return wide, extra


# ------------------------------------------------------- đổi cấu trúc bảng
def wide_to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """Bảng rộng (hàng = 'Tháng 1'…'Tháng 12', cột = năm) -> bảng dài (year, month, cpi_prev100)."""
    long_df = wide.melt(id_vars="thang_label", var_name="year", value_name="cpi_prev100")
    long_df["month"] = long_df["thang_label"].str.extract(r"(\d+)", expand=False).astype(int)
    long_df["year"] = long_df["year"].astype(int)
    return long_df[LONG_COLUMNS]


def standardize_extra(extra: pd.DataFrame) -> pd.DataFrame:
    """Đưa bảng 2026 về cùng tên cột (year, month, cpi_prev100); bỏ cột nguon, ngay_tai."""
    renamed = extra.rename(
        columns={"nam": "year", "thang": "month", "cpi_so_voi_thang_truoc": "cpi_prev100"}
    )
    return renamed[LONG_COLUMNS].astype({"year": int, "month": int})


# -------------------------------------------------------------------- làm sạch
def load_imf(path) -> pd.DataFrame:
    """Đọc tỷ lệ thay đổi tháng, giữ độ chính xác gốc để nhân dồn."""
    raw = pd.read_csv(path)
    series = raw[raw["SERIES_CODE"] == "VNM.CPI._T.SRP_POP_PCH_PA_PT.M"]
    dates = pd.date_range("1996-01", "2005-12", freq="MS")
    months = dates.strftime("%Y-M%m")
    if len(series) != 1 or not months.isin(raw.columns).all():
        raise ValueError("Cần đúng một chuỗi CPI tháng IMF đủ 120 tháng 1996–2005")
    rates = series[months].iloc[0].to_numpy(dtype=float)
    return pd.DataFrame(dict(year=dates.year, month=dates.month, cpi_prev100=100 + rates))


def clean_cpi(wide: pd.DataFrame, extra: pd.DataFrame, expected_rows=None, *, imf=None) -> pd.DataFrame:
    """Hợp nhất các nguồn -> bảng sạch (date, year, month, cpi_prev100), sắp xếp theo thời gian.

    `date` là ngày 1 của tháng. Gọi `validate_cpi` ở cuối; lỗi thì raise ValueError.
    """
    parts = [wide_to_long(wide), standardize_extra(extra)]
    if imf is not None:
        parts.insert(0, imf)
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    df = df.sort_values("date").reset_index(drop=True)
    df = df[["date", "year", "month", "cpi_prev100"]]
    validate_cpi(df, expected_rows=expected_rows)
    return df


def validate_cpi(df: pd.DataFrame, expected_rows=None) -> None:
    """Kiểm tra: không thiếu giá trị, không trùng tháng, không nhảy cóc tháng, (tùy chọn) đủ số dòng."""
    if df["cpi_prev100"].isna().any():
        raise ValueError("Có giá trị CPI bị thiếu")
    if df["date"].duplicated().any():
        raise ValueError("Có tháng bị trùng")
    full = pd.date_range(df["date"].min(), df["date"].max(), freq="MS")
    missing = full.difference(df["date"])
    if len(missing) > 0:
        raise ValueError(f"Thiếu tháng: {[d.strftime('%Y-%m') for d in missing]}")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"Kỳ vọng {expected_rows} dòng nhưng có {len(df)}")


# -------------------------------------------------------------- biến đổi giá trị
def to_pct_change(cpi_prev100: pd.Series) -> pd.Series:
    """% thay đổi so với tháng trước = cpi_prev100 - 100 (101.14 -> 1.14; 99.61 -> -0.39)."""
    return (cpi_prev100 - 100).round(2)


def to_index(cpi_prev100: pd.Series, base: float = 100.0) -> pd.Series:
    """Mức giá tích lũy: mốc ngay trước tháng đầu tiên = `base`, nhân dồn theo từng tháng."""
    return (base * (cpi_prev100 / 100).cumprod()).round(2)


# ------------------------------------------------------- đọc bảng đã làm sạch
def load_clean_cpi(path) -> pd.DataFrame:
    """Đọc data/processed/cpi_vietnam_clean.csv, `date` làm chỉ mục (tần suất đầu tháng 'MS').

    Dùng ở các notebook từ 02 trở đi.
    """
    df = pd.read_csv(Path(path), parse_dates=["date"]).set_index("date")
    df.index.freq = "MS"
    return df


# ------------------------------------------------------------------ gọi gọn
def build_clean_dataset(xlsx_path, csv_path, expected_rows=None, *, imf_path=None) -> pd.DataFrame:
    """Đọc -> làm sạch -> thêm cpi_pct, cpi_index. Trả về bảng 6 cột như cpi_vietnam_clean.csv."""
    wide, extra = load_raw(xlsx_path, csv_path)
    if imf_path is None:
        imf_path = Path(xlsx_path).with_name("cpi_1996_2005_imf.csv")
    df = clean_cpi(wide, extra, expected_rows=expected_rows, imf=load_imf(imf_path))
    df["cpi_pct"] = to_pct_change(df["cpi_prev100"])
    df["cpi_index"] = to_index(df["cpi_prev100"])
    df["cpi_prev100"] = df["cpi_prev100"].round(2)
    return df
