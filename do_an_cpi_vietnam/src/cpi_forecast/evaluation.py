"""Chỉ số sai số và đánh giá cuốn chiếu (rolling-origin)."""
import numpy as np


def mae(y_true, y_pred) -> float:
    raise NotImplementedError


def mape(y_true, y_pred) -> float:
    raise NotImplementedError


def rolling_origin(series, model_fn, horizon: int, start: int, **params):
    """Kiểm thử trượt: tại mỗi mốc gốc dự báo `horizon` bước (1, 3, 6 tháng).

    Trả về (y_true, y_pred) để tính MAE/MAPE.
    """
    raise NotImplementedError
