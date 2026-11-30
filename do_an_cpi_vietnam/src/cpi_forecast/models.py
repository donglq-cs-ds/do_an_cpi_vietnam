"""4 mô hình thống kê cơ sở – tự cài đặt.

Mỗi mô hình có dạng forecast(history, h, **params) -> np.ndarray độ dài h,
chỉ dùng dữ liệu trong `history` (không nhìn thấy tương lai).
"""
import numpy as np


def naive(history: np.ndarray, h: int) -> np.ndarray:
    """Dự báo = giá trị quan sát cuối cùng."""
    raise NotImplementedError


def seasonal_naive(history: np.ndarray, h: int, m: int = 12) -> np.ndarray:
    """Dự báo = giá trị cùng kỳ của chu kỳ mùa vụ trước (m = 12 tháng)."""
    raise NotImplementedError


def moving_average(history: np.ndarray, h: int, window: int = 12) -> np.ndarray:
    """Dự báo = trung bình `window` quan sát gần nhất."""
    raise NotImplementedError


def ols_trend(history: np.ndarray, h: int) -> np.ndarray:
    """Hồi quy xu hướng tuyến tính, giải bằng phương trình chuẩn: beta = (X'X)^-1 X'y."""
    raise NotImplementedError
