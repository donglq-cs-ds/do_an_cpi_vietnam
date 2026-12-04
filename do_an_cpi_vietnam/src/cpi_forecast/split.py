"""Chia chuỗi thời gian tuần tự thành Train / Validation / Test (tuyệt đối không xáo trộn)."""
from typing import NamedTuple, Union

import pandas as pd

Data = Union[pd.Series, pd.DataFrame]


class Split(NamedTuple):
    train: Data
    val: Data
    test: Data


def _check_index(data: Data) -> None:
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("Dữ liệu phải có chỉ mục là DatetimeIndex (cột date).")
    if not data.index.is_unique:
        raise ValueError("Chỉ mục thời gian có tháng bị trùng.")
    if not data.index.is_monotonic_increasing:
        raise ValueError("Chỉ mục thời gian chưa được sắp xếp tăng dần.")


def verify_split(split: Split) -> None:
    """Kiểm tra 3 tập không rỗng, không chồng nhau và đúng thứ tự thời gian."""
    parts = {"train": split.train, "val": split.val, "test": split.test}
    for name, part in parts.items():
        if len(part) == 0:
            raise ValueError(f"Tập {name} đang rỗng.")
    if not split.train.index.max() < split.val.index.min():
        raise ValueError("Train phải kết thúc trước khi Validation bắt đầu.")
    if not split.val.index.max() < split.test.index.min():
        raise ValueError("Validation phải kết thúc trước khi Test bắt đầu.")


def sequential_split(data: Data, train_end, val_end) -> Split:
    """Chia theo mốc thời gian (gồm cả mốc cuối của mỗi tập).

    train : index <= train_end
    val   : train_end < index <= val_end
    test  : index > val_end

    Ví dụ: sequential_split(df, "2019-12-01", "2022-12-01").
    """
    _check_index(data)
    train_end, val_end = pd.Timestamp(train_end), pd.Timestamp(val_end)
    if not train_end < val_end:
        raise ValueError("train_end phải nhỏ hơn val_end.")
    idx = data.index
    split = Split(
        data.loc[idx <= train_end].copy(),
        data.loc[(idx > train_end) & (idx <= val_end)].copy(),
        data.loc[idx > val_end].copy(),
    )
    verify_split(split)
    return split


def sequential_split_by_size(data: Data, n_train: int, n_val: int) -> Split:
    """Chia theo số quan sát: n_train tháng đầu, n_val tháng kế tiếp, phần còn lại là Test."""
    _check_index(data)
    if n_train < 1 or n_val < 1 or n_train + n_val >= len(data):
        raise ValueError("n_train, n_val phải dương và để lại ít nhất 1 quan sát cho Test.")
    split = Split(
        data.iloc[:n_train].copy(),
        data.iloc[n_train:n_train + n_val].copy(),
        data.iloc[n_train + n_val:].copy(),
    )
    verify_split(split)
    return split


def describe_split(split: Split) -> pd.DataFrame:
    """Bảng tóm tắt: ngày bắt đầu, kết thúc và số tháng của từng tập."""
    rows = {}
    for name, part in zip(("train", "val", "test"), split):
        rows[name] = {
            "start": part.index.min().date(),
            "end": part.index.max().date(),
            "n_months": len(part),
        }
    return pd.DataFrame(rows).T