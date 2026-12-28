"""Các mô hình dự báo, tự cài đặt: Naive, Seasonal Naive, Moving Average, SES, TSLM, AR.

Quy ước chung cho mọi hàm dự báo:
    forecast_fn(history, h, **tham_số) -> mảng độ dài h (dự báo bước 1..h)
`history` chỉ chứa dữ liệu ĐẾN thời điểm gốc, hàm không có cách nào nhìn thấy tương lai.

Tham số `window` (MA, SES, TSLM, AR): chỉ dùng `window` tháng gần nhất của history để ước lượng
(cửa sổ trượt); window=None dùng toàn bộ history.

Hàm `*_fitted(y, ...)` trả về giá trị khớp trong mẫu (cùng độ dài với y, NaN ở đầu chuỗi
nếu chưa đủ dữ liệu) để tính phần dư e_t = y_t - y_hat_t:
    - Naive, SNaive, MA, SES: y_hat_t là dự báo MỘT BƯỚC từ dữ liệu trước t
      (với SES, hệ số alpha được ước lượng trên cả cửa sổ nên chỉ dùng để mô tả).
    - TSLM, AR: y_hat_t là giá trị khớp trong mẫu của hồi quy trên cửa sổ.
"""
from functools import partial

import numpy as np


# ---------- tiện ích ----------
def _as_1d(y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("Dữ liệu phải là mảng 1 chiều, không rỗng.")
    if np.isnan(y).any():
        raise ValueError("Dữ liệu chứa NaN.")
    return y


def _check_h(h: int) -> int:
    if int(h) != h or h < 1:
        raise ValueError("Tầm dự báo h phải là số nguyên >= 1.")
    return int(h)


def _tail(y: np.ndarray, window):
    """Lấy `window` quan sát cuối (None = tất cả). Trả về (đoạn dùng, chỉ số bắt đầu trong y)."""
    if window is None:
        return y, 0
    if int(window) != window or window < 1:
        raise ValueError("window phải là số nguyên >= 1.")
    window = int(window)
    if window > len(y):
        raise ValueError(f"window phải trong [1, {len(y)}], nhận {window}.")
    return y[-window:], len(y) - window


# ---------- 1. Naive ----------
def naive_forecast(history, h: int) -> np.ndarray:
    """y_hat_{n+k} = y_n: lặp lại giá trị tháng gần nhất."""
    y, h = _as_1d(history), _check_h(h)
    return np.full(h, y[-1])


def naive_fitted(y) -> np.ndarray:
    y = _as_1d(y)
    out = np.full(len(y), np.nan)
    out[1:] = y[:-1]
    return out


# ---------- 2. Seasonal Naive ----------
def seasonal_naive_forecast(history, h: int, m: int = 12) -> np.ndarray:
    """y_hat_{n+k} = giá trị cùng tháng của năm gần nhất (chu kỳ m)."""
    y, h = _as_1d(history), _check_h(h)
    if len(y) < m:
        raise ValueError(f"Cần ít nhất m = {m} quan sát, hiện có {len(y)}.")
    return y[-m:][np.arange(h) % m]


def seasonal_naive_fitted(y, m: int = 12) -> np.ndarray:
    y = _as_1d(y)
    out = np.full(len(y), np.nan)
    out[m:] = y[:-m]
    return out


# ---------- 3. Moving Average ----------
def moving_average_forecast(history, h: int, window: int | None = 12) -> np.ndarray:
    """Trung bình cửa sổ gần nhất, hoặc toàn bộ lịch sử nếu window=None."""
    y, h = _as_1d(history), _check_h(h)
    used, _ = _tail(y, window)
    return np.full(h, used.mean())


def moving_average_fitted(y, window: int | None = 12) -> np.ndarray:
    y = _as_1d(y)
    n = len(y)
    out = np.full(n, np.nan)
    if window is None:
        out[1:] = np.cumsum(y[:-1]) / np.arange(1, n)
        return out
    if window < 1:
        raise ValueError("window phải >= 1.")
    if n > window:
        c = np.concatenate([[0.0], np.cumsum(y)])
        t = np.arange(window, n)
        out[t] = (c[t] - c[t - window]) / window
    return out


# ---------- 4. SES: san bằng mũ đơn, alpha tự ước lượng ----------
_ALPHA_GRID = np.linspace(0.01, 1.0, 100)


def _ses_levels(y: np.ndarray, alpha: np.ndarray):
    """Mức l_t của SES với từng alpha trong lưới. l_0 = y_0, l_t = a*y_t + (1-a)*l_{t-1}.

    Trả về (levels, sse): levels[t] có shape (n_alpha,) là mức SAU khi thấy y_t;
    sse là tổng bình phương sai số một bước (y_t - l_{t-1}), t = 1..n-1, theo từng alpha.
    """
    n = len(y)
    level = np.full_like(alpha, y[0])
    levels = [level]
    sse = np.zeros_like(alpha)
    for t in range(1, n):
        sse += (y[t] - level) ** 2
        level = alpha * y[t] + (1.0 - alpha) * level
        levels.append(level)
    return np.array(levels), sse


def ses_alpha(y) -> float:
    """alpha làm tổng bình phương sai số một bước nhỏ nhất (tìm trên lưới 0,01..1,00)."""
    y = _as_1d(y)
    if len(y) < 2:
        raise ValueError("Cần ít nhất 2 quan sát để ước lượng alpha.")
    _, sse = _ses_levels(y, _ALPHA_GRID)
    return float(_ALPHA_GRID[np.argmin(sse)])


def ses_forecast(history, h: int, window=None) -> np.ndarray:
    """Dự báo phẳng bằng mức SES cuối cùng; alpha ước lượng trên `window` tháng gần nhất."""
    y, h = _as_1d(history), _check_h(h)
    y, _ = _tail(y, window)
    levels, sse = _ses_levels(y, _ALPHA_GRID)
    return np.full(h, levels[-1][np.argmin(sse)])


def ses_fitted(y, window=None) -> np.ndarray:
    y = _as_1d(y)
    used, start = _tail(y, window)
    levels, sse = _ses_levels(used, _ALPHA_GRID)
    best = levels[:, np.argmin(sse)]
    out = np.full(len(y), np.nan)
    out[start + 1:] = best[:-1]            # y_hat_t = l_{t-1}
    return out


# ---------- 5. TSLM: hồi quy tuyến tính theo thời gian (+ biến giả tháng) ----------
def _tslm_design(t: np.ndarray, months: np.ndarray, seasonal_months) -> np.ndarray:
    cols = [np.ones(len(t)), t.astype(float)]
    for k in seasonal_months:
        cols.append((months == k).astype(float))
    return np.column_stack(cols)


def _month_of(index_in_history: np.ndarray, first_month: int) -> np.ndarray:
    """Tháng lịch (1..12) của các vị trí trong history; history[0] thuộc tháng `first_month`."""
    return (first_month - 1 + index_in_history) % 12 + 1


def tslm_fit(y, seasonal_months=(), first_month: int = 1) -> np.ndarray:
    """Ước lượng [b0, b1, d_k...] của y_t = b0 + b1*t + sum_k d_k*1[tháng_t = k], t = 0..n-1."""
    y = _as_1d(y)
    seasonal_months = tuple(seasonal_months)
    if len(y) < 2 + len(seasonal_months):
        raise ValueError("Không đủ quan sát để ước lượng TSLM.")
    t = np.arange(len(y))
    X = _tslm_design(t, _month_of(t, first_month), seasonal_months)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def tslm_forecast(history, h: int, window=None, seasonal_months=(), first_month: int = 1) -> np.ndarray:
    """Hồi quy theo thời gian trên `window` tháng gần nhất rồi kéo dài ra h bước.

    seasonal_months=() : TSLM thuần (chỉ xu hướng);  (1, 2) : thêm biến giả tháng 1 và 2.
    first_month: tháng lịch của history[0] (dữ liệu CPI bắt đầu 01/1996 nên mặc định là 1).
    """
    y, h = _as_1d(history), _check_h(h)
    used, start = _tail(y, window)
    fm = (first_month - 1 + start) % 12 + 1
    beta = tslm_fit(used, seasonal_months, fm)
    n = len(used)
    t = np.arange(n, n + h)
    X = _tslm_design(t, _month_of(t, fm), tuple(seasonal_months))
    return X @ beta


def tslm_fitted(y, window=None, seasonal_months=(), first_month: int = 1) -> np.ndarray:
    y = _as_1d(y)
    used, start = _tail(y, window)
    fm = (first_month - 1 + start) % 12 + 1
    beta = tslm_fit(used, seasonal_months, fm)
    t = np.arange(len(used))
    out = np.full(len(y), np.nan)
    out[start:] = _tslm_design(t, _month_of(t, fm), tuple(seasonal_months)) @ beta
    return out


# ---------- 6. AR: tự hồi quy trên các độ trễ chọn trước ----------
def _ar_lags(lags) -> tuple:
    lags = tuple(int(l) for l in lags)
    if not lags or min(lags) < 1:
        raise ValueError("lags phải là các số nguyên >= 1.")
    return lags


def ar_fit(y, lags=(1,)) -> np.ndarray:
    """Ước lượng [c, phi_l...] của y_t = c + sum_l phi_l * y_{t-l} bằng bình phương tối thiểu."""
    y, lags = _as_1d(y), _ar_lags(lags)
    p = max(lags)
    rows = len(y) - p
    if rows < len(lags) + 1:
        raise ValueError(f"Cần ít nhất {p + len(lags) + 1} quan sát cho AR{lags}, hiện có {len(y)}.")
    X = np.column_stack([np.ones(rows)] + [y[p - l: len(y) - l] for l in lags])
    return np.linalg.lstsq(X, y[p:], rcond=None)[0]


def ar_forecast(history, h: int, lags=(1,), window=None) -> np.ndarray:
    """AR trên các độ trễ `lags` (vd. (1,) hoặc (1, 12)), ước lượng trên `window` tháng gần nhất.

    Dự báo đa bước theo kiểu đệ quy: bước k dùng dự báo của các bước trước làm đầu vào.
    """
    y, h, lags = _as_1d(history), _check_h(h), _ar_lags(lags)
    used, _ = _tail(y, window)
    beta = ar_fit(used, lags)
    ext = list(used)
    for _ in range(h):
        ext.append(beta[0] + sum(b * ext[-l] for b, l in zip(beta[1:], lags)))
    return np.array(ext[len(used):])


def ar_fitted(y, lags=(1,), window=None) -> np.ndarray:
    y, lags = _as_1d(y), _ar_lags(lags)
    used, start = _tail(y, window)
    beta = ar_fit(used, lags)
    p = max(lags)
    X = np.column_stack([np.ones(len(used) - p)] + [used[p - l: len(used) - l] for l in lags])
    out = np.full(len(y), np.nan)
    out[start + p:] = X @ beta
    return out


# ---------- đăng ký mô hình ----------
MODELS = {
    "naive": (naive_forecast, naive_fitted),
    "snaive": (seasonal_naive_forecast, seasonal_naive_fitted),
    "ma": (moving_average_forecast, moving_average_fitted),
    "ses": (ses_forecast, ses_fitted),
    "tslm": (tslm_forecast, tslm_fitted),
    "ar": (ar_forecast, ar_fitted),
}


def get_model(name: str, **params):
    """Trả về (forecast_fn, fitted_fn) đã gắn sẵn tham số.

    Ví dụ: fc, fit = get_model("ma", window=6)
           fc(history, 3)  -> dự báo 3 tháng
           get_model("tslm", window=24, seasonal_months=(1, 2))
           get_model("ar", lags=(1, 12), window=36)
    """
    if name not in MODELS:
        raise KeyError(f"Mô hình không tồn tại: {name}. Có: {list(MODELS)}")
    forecast_fn, fitted_fn = MODELS[name]
    return partial(forecast_fn, **params), partial(fitted_fn, **params)
