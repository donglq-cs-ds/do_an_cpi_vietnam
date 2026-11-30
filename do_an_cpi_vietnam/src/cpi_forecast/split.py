"""Chia dữ liệu tuần tự Train – Validation – Test (không xáo trộn)."""
import pandas as pd


def time_split(series: pd.Series, train_frac: float = 0.7, val_frac: float = 0.15):
    """Trả về (train, val, test) theo đúng thứ tự thời gian."""
    raise NotImplementedError
