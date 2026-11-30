"""Chẩn đoán phần dư: phân bố sai số và ACF (Bước 3)."""
import numpy as np


def residuals(y_true, y_pred) -> np.ndarray:
    """e_t = y_t - y_hat_t."""
    raise NotImplementedError


def acf(x, nlags: int = 24) -> np.ndarray:
    """Hàm tự tương quan mẫu."""
    raise NotImplementedError
