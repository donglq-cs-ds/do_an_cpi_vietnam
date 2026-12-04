"""Thước đo sai số (RMSE, MAE, MAPE) và đánh giá cuốn chiếu (rolling-origin).

Tiêu chí chọn mô hình: RMSE là tiêu chí chính, MAE song hành, độ bám (corr, std_pred) là điều kiện lọc.
"""
from typing import Callable, Mapping

import numpy as np
import pandas as pd


# ---------- thước đo ----------
def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    """RMSE = sqrt(mean((y - yhat)^2)). Phạt nặng các cú lệch lớn hơn MAE."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred, zero: str = "raise") -> float:
    """MAPE theo % = 100 * mean(|y - yhat| / |y|).

    zero="raise": báo lỗi nếu có y_true = 0 (mặc định, để không âm thầm cho số vô nghĩa).
    zero="skip" : bỏ các tháng y_true = 0 (cần nêu rõ trong báo cáo).
    Lưu ý: khi y_true rất gần 0 (như cpi_pct) MAPE bị phóng đại rất lớn.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true != 0
    if zero == "raise":
        if not mask.all():
            raise ValueError("y_true có giá trị 0: MAPE không xác định (dùng zero='skip' nếu muốn bỏ).")
    elif zero != "skip":
        raise ValueError("zero phải là 'raise' hoặc 'skip'.")
    if not mask.any():
        return float("nan")
    return float(100 * np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


# ---------- rolling-origin ----------
def rolling_origin(
    y: pd.Series,
    model_fn: Callable,
    first_origin: int,
    end: int = None,
    max_h: int = 6,
    window: int = None,
    step: int = 1,
) -> pd.DataFrame:
    """Kiểm thử trượt: tại mỗi điểm gốc, chỉ dùng dữ liệu đến điểm gốc để dự báo 1..max_h bước.

    y            : Series chỉ mục thời gian (ví dụ concat Train + Validation)
    model_fn     : hàm (history, h) -> mảng h giá trị (xem models.get_model)
    first_origin : số quan sát dùng làm lịch sử ở lần dự báo đầu tiên
                   (vd. len(train) -> dự báo đầu tiên là tháng đầu tiên của Validation)
    end          : vị trí (loại trừ) mà mọi mục tiêu phải nằm trước. Mặc định len(y).
                   Khi đánh giá Validation phải đặt end = len(train) + len(val)
                   để KHÔNG dùng tháng nào của Test làm mục tiêu.
    window       : None = cửa sổ mở rộng (dùng cả lịch sử); số nguyên = cửa sổ cố định,
                   chỉ đưa `window` tháng gần nhất vào mô hình.
    step         : bước dịch điểm gốc (1 = mỗi tháng một lần).

    Trả về bảng dài: origin_date (tháng cuối cùng được dùng), target_date, horizon,
    y_true, y_pred, error = y_true - y_pred. Gần cuối đoạn đánh giá, các điểm gốc chỉ
    có ít hơn max_h mục tiêu nên tầm xa có ít mẫu hơn tầm gần (cột n trong bảng tóm tắt).
    """
    if not isinstance(y, pd.Series):
        raise TypeError("y phải là pandas Series có chỉ mục thời gian.")
    end = len(y) if end is None else end
    if not (1 <= first_origin < end <= len(y)):
        raise ValueError("Cần 1 <= first_origin < end <= len(y).")
    if max_h < 1 or step < 1:
        raise ValueError("max_h và step phải >= 1.")

    values = y.to_numpy(dtype=float)
    rows = []
    for origin in range(first_origin, end, step):
        history = values[:origin]            # chỉ đến điểm gốc, không thấy tương lai
        if window is not None:
            history = history[-window:]
        h_avail = min(max_h, end - origin)
        pred = np.asarray(model_fn(history, h_avail), dtype=float)
        if pred.shape != (h_avail,):
            raise ValueError(f"model_fn phải trả về {h_avail} giá trị, nhận {pred.shape}.")
        for k in range(h_avail):
            pos = origin + k
            rows.append({
                "origin_date": y.index[origin - 1],
                "target_date": y.index[pos],
                "horizon": k + 1,
                "y_true": values[pos],
                "y_pred": pred[k],
                "error": values[pos] - pred[k],
            })
    return pd.DataFrame(rows)


def summarize_horizons(forecasts: pd.DataFrame, horizons=(1, 3, 6),
                       mode: str = "point", mape_zero: str = "skip") -> pd.DataFrame:
    """RMSE / MAE / MAPE / n theo tầm dự báo.

    mode="point"      : tầm h = chỉ đánh giá đúng bước thứ h phía trước.
    mode="cumulative" : tầm h = trung bình sai số của các bước 1..h.
    """
    if mode not in ("point", "cumulative"):
        raise ValueError("mode phải là 'point' hoặc 'cumulative'.")
    rows = []
    for h in horizons:
        sub = forecasts[forecasts["horizon"] == h] if mode == "point" else forecasts[forecasts["horizon"] <= h]
        if len(sub) == 0:
            rows.append({"horizon": h, "RMSE": np.nan, "MAE": np.nan, "MAPE": np.nan, "n": 0})
            continue
        rows.append({
            "horizon": h,
            "RMSE": rmse(sub["y_true"], sub["y_pred"]),
            "MAE": mae(sub["y_true"], sub["y_pred"]),
            "MAPE": mape(sub["y_true"], sub["y_pred"], zero=mape_zero),
            "n": len(sub),
        })
    return pd.DataFrame(rows).set_index("horizon")


def compare_models(
    y: pd.Series,
    models: Mapping[str, Callable],
    first_origin: int,
    end: int = None,
    horizons=(1, 3, 6),
    mode: str = "point",
    window: int = None,
    step: int = 1,
    mape_zero: str = "skip",
):
    """Chạy rolling-origin cho nhiều mô hình trên CÙNG điểm gốc.

    models: {"Naive": fn, "MA(6)": fn, ...} với fn(history, h) -> mảng.
    Trả về (summary, forecasts):
      summary   : DataFrame chỉ mục (model, horizon), cột RMSE, MAE, MAPE, n
      forecasts : bảng dài của tất cả mô hình (cột model + các cột của rolling_origin)
    """
    max_h = max(horizons)
    summaries, all_fc = {}, []
    for name, fn in models.items():
        fc = rolling_origin(y, fn, first_origin, end=end, max_h=max_h, window=window, step=step)
        summaries[name] = summarize_horizons(fc, horizons, mode, mape_zero)
        all_fc.append(fc.assign(model=name))
    summary = pd.concat(summaries, names=["model"])
    forecasts = pd.concat(all_fc, ignore_index=True)
    return summary, forecasts


def summarize_forecasts(forecasts: pd.DataFrame, horizons=(1, 3, 6), mode: str = "point",
                        mape_zero: str = "skip", min_target=None) -> pd.DataFrame:
    """Tóm tắt lại bảng dự báo dài (từ compare_models) cho từng mô hình.

    min_target: chỉ giữ các dự báo có tháng đích >= mốc này. Dùng để so các tầm h trên CÙNG
    tập tháng đích (vì tầm xa có ít tháng đích hơn tầm gần, MAE giữa các tầm không so thẳng được).
    Trả về bảng cùng định dạng với compare_models: chỉ mục (model, horizon), cột RMSE, MAE, MAPE, n.
    """
    fc = forecasts
    if min_target is not None:
        fc = fc[fc["target_date"] >= pd.Timestamp(min_target)]
    parts = {name: summarize_horizons(g, horizons, mode, mape_zero) for name, g in fc.groupby("model", sort=False)}
    return pd.concat(parts, names=["model"])


def forecast_tracking_stats(forecasts: pd.DataFrame, horizon: int = 1, min_target=None) -> pd.DataFrame:
    """Dự báo có "bám theo" biến động thực tế không? Mỗi mô hình một dòng:
    corr (tương quan giữa y_true và y_pred), std_pred / std_true (độ lệch chuẩn của dự báo / của thực tế),
    mean_pred / mean_true. Mô hình có std_pred rất nhỏ so với std_true là dự báo gần như phẳng."""
    fc = forecasts[forecasts["horizon"] == horizon]
    if min_target is not None:
        fc = fc[fc["target_date"] >= pd.Timestamp(min_target)]
    rows = {}
    for name, g in fc.groupby("model", sort=False):
        a, b = g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float)
        corr = float(np.corrcoef(a, b)[0, 1]) if b.std() > 0 and a.std() > 0 else float("nan")
        rows[name] = {"corr": corr, "std_pred": b.std(ddof=1), "std_true": a.std(ddof=1),
                      "mean_pred": b.mean(), "mean_true": a.mean()}
    return pd.DataFrame(rows).T


def pivot_metric(summary: pd.DataFrame, metric: str = "RMSE") -> pd.DataFrame:
    """Bảng rộng: hàng = mô hình, cột = tầm dự báo (dễ đưa vào báo cáo)."""
    return summary[metric].unstack("horizon")


def best_by_horizon(summary: pd.DataFrame, metric: str = "RMSE") -> pd.Series:
    """Mô hình có sai số nhỏ nhất ở từng tầm dự báo."""
    return pivot_metric(summary, metric).idxmin(axis=0).rename("best_model")


def paired_bootstrap_mae_diff(err_model, err_bench, block: int = 6, n_boot: int = 5000, seed: int = 0) -> dict:
    """Mô hình có thực sự thắng benchmark về MAE? Bootstrap khối (moving block) trên hiệu sai số.

    d_t = |e_bench,t| - |e_model,t| (dương = mô hình tốt hơn ở tháng t). Hai chuỗi sai số phải
    cùng tháng đích (căn theo chỉ mục nếu là pandas Series). Dùng khối vì sai số các tầm h > 1
    chồng lấn nhau nên các tháng liên tiếp không độc lập; block ~ 6 là đủ cho h <= 6.
    Trả về: mean_diff (= MAE benchmark - MAE mô hình), ci_low/ci_high (khoảng 95%), p_two_sided
    (tỷ lệ bootstrap cắt qua 0, x2), n.
    """
    if isinstance(err_model, pd.Series) and isinstance(err_bench, pd.Series):
        err_model, err_bench = err_model.align(err_bench, join="inner")
    a, b = np.asarray(err_model, float), np.asarray(err_bench, float)
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("Hai chuỗi sai số phải cùng độ dài (>= 2) và cùng tháng đích.")
    d = np.abs(b) - np.abs(a)
    n = len(d)
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"mean_diff": float(d.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "p_two_sided": float(min(1.0, p)), "n": n}
