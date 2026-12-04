"""Thống kê mô tả cho phân tích khám phá (notebook 02)."""
import numpy as np
import pandas as pd


def describe_series(s: pd.Series) -> pd.Series:
    """Các chỉ số mô tả cơ bản: số quan sát, trung bình, trung vị, độ lệch chuẩn, min, Q1, Q3, max, số tháng âm."""
    s = s.dropna()
    return pd.Series(
        {
            "count": len(s),
            "mean": s.mean(),
            "median": s.median(),
            "std": s.std(),
            "min": s.min(),
            "q1": s.quantile(0.25),
            "q3": s.quantile(0.75),
            "max": s.max(),
            "n_negative": int((s < 0).sum()),
        }
    )


def iqr_bounds(s: pd.Series, k: float = 1.5):
    """Hai ngưỡng (dưới, trên) của quy tắc IQR: Q1 - k*IQR và Q3 + k*IQR (k = 1.5 là mặc định của boxplot)."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def iqr_outliers(s: pd.Series, k: float = 1.5) -> pd.Series:
    """Các quan sát nằm ngoài ngưỡng IQR (điểm bất thường)."""
    lower, upper = iqr_bounds(s, k)
    return s[(s < lower) | (s > upper)]


def yearly_summary(s: pd.Series) -> pd.DataFrame:
    """Trung bình, độ lệch chuẩn, min, max theo từng năm (chỉ mục của s phải là DatetimeIndex)."""
    return s.groupby(s.index.year).agg(["mean", "std", "min", "max"])


def monthly_summary(s: pd.Series) -> pd.DataFrame:
    """Trung bình, trung vị, độ lệch chuẩn, Q1, Q3, min, max và IQR (= Q3 - Q1) của từng tháng trong năm (1..12)."""
    g = s.groupby(s.index.month)
    out = pd.DataFrame(
        {
            "mean": g.mean(),
            "median": g.median(),
            "std": g.std(),
            "q1": g.quantile(0.25),
            "q3": g.quantile(0.75),
            "min": g.min(),
            "max": g.max(),
        }
    )
    out["iqr"] = out["q3"] - out["q1"]          # độ rộng của "hộp" trong boxplot
    return out


def monthly_profile_by_period(s: pd.Series, periods) -> pd.DataFrame:
    """Trung bình từng tháng (1..12) theo từng giai đoạn.

    periods: danh sách (năm_bắt_đầu, năm_kết_thúc), ví dụ [(2006, 2012), (2013, 2019)].
    Trả về bảng 12 hàng, mỗi cột một giai đoạn, tên cột dạng '2006-2012'.
    """
    cols = {}
    for start, end in periods:
        part = s[(s.index.year >= start) & (s.index.year <= end)]
        cols[f"{start}-{end}"] = part.groupby(part.index.month).mean()
    return pd.DataFrame(cols)
