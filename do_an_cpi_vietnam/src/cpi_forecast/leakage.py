"""Thí nghiệm rò rỉ dữ liệu (Bước 5): chuẩn hóa / cửa sổ trượt trên TOÀN BỘ chuỗi trước khi chia tập."""
import numpy as np


def leaky_standardize(series):
    """Chuẩn hóa bằng mean/std của toàn chuỗi (có thông tin tương lai)."""
    raise NotImplementedError


def leaky_moving_average(series, window: int = 12, centered: bool = True):
    """Cửa sổ trượt chứa điểm tương lai (centered) trên toàn chuỗi."""
    raise NotImplementedError
