"""Bóc tách chuỗi thời gian theo mô hình cộng: y = Xu hướng + Mùa vụ + Nhiễu (classical decomposition).

CHỈ DÙNG ĐỂ PHÂN TÍCH QUÁ KHỨ (EDA): trung bình trượt tâm 2x12 dùng cả dữ liệu tương lai
(y[t+6]) nên không được dùng để dự báo.
"""
import numpy as np
import pandas as pd


def centered_ma_2x12(y: pd.Series) -> pd.Series:
    """Trung bình trượt tâm 2x12 (cho chu kỳ 12 tháng).

    Trọng số: 1/24 cho hai đầu (t-6, t+6) và 1/12 cho 11 tháng ở giữa; tổng = 1.
    6 tháng đầu và 6 tháng cuối không đủ dữ liệu nên là NaN.
    """
    weights = np.array([0.5] + [1.0] * 11 + [0.5]) / 12
    values = np.convolve(y.to_numpy(dtype=float), weights, mode="valid")  # độ dài n - 12
    trend = np.full(len(y), np.nan)
    trend[6 : 6 + len(values)] = values
    return pd.Series(trend, index=y.index, name="trend")


def classical_additive_decompose(y: pd.Series, period: int = 12) -> pd.DataFrame:
    """Bóc tách cộng cổ điển. Trả về DataFrame: observed, trend, seasonal, residual.

    Các bước:
      1. Xu hướng = trung bình trượt tâm 2x12.
      2. Khử xu hướng: y - xu hướng.
      3. Chỉ số mùa vụ của mỗi tháng = trung bình phần đã khử xu hướng của tháng đó,
         rồi trừ đi trung bình chung để 12 chỉ số cộng lại bằng 0.
      4. Nhiễu = y - xu hướng - mùa vụ.
    Hiện chỉ hỗ trợ period = 12 (dữ liệu tháng).
    """
    if period != 12:
        raise ValueError("Hiện chỉ hỗ trợ chu kỳ 12 tháng")
    if len(y) < 2 * period:
        raise ValueError("Cần ít nhất 2 chu kỳ (24 tháng) dữ liệu")

    trend = centered_ma_2x12(y)
    detrended = y - trend

    key = y.index.month if isinstance(y.index, pd.DatetimeIndex) else np.arange(len(y)) % period
    month_mean = detrended.groupby(key).mean()
    month_mean = month_mean - month_mean.mean()          # 12 chỉ số cộng lại = 0
    seasonal = pd.Series(month_mean.reindex(key).to_numpy(), index=y.index, name="seasonal")

    residual = (y - trend - seasonal).rename("residual")
    return pd.DataFrame({"observed": y, "trend": trend, "seasonal": seasonal, "residual": residual})


def seasonal_indices(decomp: pd.DataFrame) -> pd.Series:
    """12 chỉ số mùa vụ (theo tháng 1..12) lấy từ kết quả bóc tách."""
    s = decomp["seasonal"]
    return s.groupby(s.index.month).first()


def seasonal_strength(decomp: pd.DataFrame) -> float:
    """Độ mạnh mùa vụ trong [0, 1]: 0 = hầu như không có mùa vụ, gần 1 = mùa vụ chi phối chuỗi.

    = max(0, 1 - Var(nhiễu) / Var(mùa vụ + nhiễu)) (Hyndman & Athanasopoulos, 2021).
    """
    d = decomp.dropna()
    return float(max(0.0, 1 - d["residual"].var() / (d["seasonal"] + d["residual"]).var()))


def trend_strength(decomp: pd.DataFrame) -> float:
    """Độ mạnh xu hướng trong [0, 1] = max(0, 1 - Var(nhiễu) / Var(xu hướng + nhiễu))."""
    d = decomp.dropna()
    return float(max(0.0, 1 - d["residual"].var() / (d["trend"] + d["residual"]).var()))
