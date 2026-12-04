"""Thí nghiệm rò rỉ dữ liệu (Bước 5): chuẩn hóa / làm mượt TOÀN BỘ chuỗi trước khi chia tập.

Hai kịch bản cố tình sai quy trình (chỉ dùng để đối chứng, KHÔNG dùng để dự báo thật):
    1. Global Scaling      : StandardScaler (mean, std) tính trên cả 250 tháng, gồm cả Test.
    2. Look-ahead Smoothing: trung bình trượt tâm (center=True) trên cả 250 tháng, dùng cả
                             y_{t+1}, y_{t+2}, ... của tương lai.
Cả hai dùng lại đúng `compare_models` / `rolling_origin` của quy trình chuẩn, chỉ khác ở
CHUỖI ĐẦU VÀO, nên mọi chênh lệch sai số đều do rò rỉ gây ra.

Thước đo: RMSE (tiêu chí chính) và MAE (song hành); MAPE đã bỏ vì `cpi_pct` dao động quanh 0.
"""
from typing import Callable, Mapping, Tuple

import numpy as np
import pandas as pd

from .evaluation import compare_models, mae


# ---------- 1. Chuẩn hóa toàn chuỗi ----------
def leaky_standardize(series: pd.Series) -> Tuple[pd.Series, float, float]:
    """Chuẩn hóa z = (y - mean) / std bằng mean/std của TOÀN chuỗi (có thông tin tương lai).

    std dùng ddof=0, đúng như sklearn.preprocessing.StandardScaler.
    Trả về (chuỗi đã chuẩn hóa, mean, std).
    """
    y = np.asarray(series, dtype=float)
    mu, sd = float(y.mean()), float(y.std(ddof=0))
    if sd == 0:
        raise ValueError("Độ lệch chuẩn bằng 0: không chuẩn hóa được.")
    return pd.Series((y - mu) / sd, index=series.index, name=series.name), mu, sd


def inverse_standardize(values, mean: float, std: float) -> np.ndarray:
    """Nghịch đảo chuẩn hóa: y = z * std + mean."""
    return np.asarray(values, dtype=float) * std + mean


def run_global_scaling(y_all: pd.Series, model_fns: Mapping[str, Callable], first_origin: int,
                       horizons=(1, 3, 6), end: int = None):
    """Kịch bản 1: chuẩn hóa toàn chuỗi -> rolling-origin trên Test -> nghịch đảo -> tính sai số.

    Trả về (summary, forecasts). y_true, y_pred, error đã đưa về thang gốc (% so với tháng
    trước) nên RMSE/MAE so sánh trực tiếp được với quy trình chuẩn.
    """
    z, mu, sd = leaky_standardize(y_all)
    _, fc = compare_models(z, model_fns, first_origin=first_origin, end=end, horizons=horizons)
    fc = fc.copy()
    for col in ("y_true", "y_pred"):
        fc[col] = inverse_standardize(fc[col], mu, sd)
    fc["error"] = fc["y_true"] - fc["y_pred"]
    return summarize_point(fc, horizons), fc


# ---------- 2. Làm mượt nhìn trước tương lai ----------
def leaky_moving_average(series: pd.Series, window: int = 12, centered: bool = True) -> pd.Series:
    """Trung bình trượt trên TOÀN chuỗi.

    centered=True : cửa sổ đặt quanh t, chứa cả y_{t+1}, y_{t+2}, ... (rò rỉ tương lai).
    centered=False: cửa sổ chỉ chứa quá khứ (đối chứng, không rò rỉ).
    min_periods=1 để hai đầu chuỗi không có NaN (models.py không nhận NaN).
    """
    if window < 1:
        raise ValueError("window phải >= 1.")
    return series.rolling(window=window, center=centered, min_periods=1).mean()


def run_lookahead_smoothing(y_all: pd.Series, model_fns: Mapping[str, Callable], smooth_window: int,
                            first_origin: int, horizons=(1, 3, 6), end: int = None,
                            eval_on: str = "smoothed", centered: bool = True):
    """Kịch bản 2: làm mượt tâm toàn chuỗi -> rolling-origin trên Test.

    eval_on="smoothed": đích đánh giá cũng là chuỗi đã làm mượt (cách một quy trình rò rỉ
                        thường báo cáo: tiền xử lý cả chuỗi rồi mới chia tập).
    eval_on="raw"     : mô hình học từ chuỗi đã làm mượt nhưng chấm điểm với giá trị thật chưa
                        làm mượt (tách riêng tác động của rò rỉ ở phía đầu vào).
    centered=True : cửa sổ tâm, nhìn trước tương lai (rò rỉ).
    centered=False: cửa sổ chỉ chứa quá khứ, dùng làm ĐỐI CHỨNG không rò rỉ cùng độ dài cửa sổ.
    """
    if eval_on not in ("smoothed", "raw"):
        raise ValueError("eval_on phải là 'smoothed' hoặc 'raw'.")
    smooth = leaky_moving_average(y_all, smooth_window, centered=centered)
    _, fc = compare_models(smooth, model_fns, first_origin=first_origin, end=end, horizons=horizons)
    fc = fc.copy()
    if eval_on == "raw":
        fc["y_true"] = y_all.reindex(fc["target_date"]).to_numpy()
        fc["error"] = fc["y_true"] - fc["y_pred"]
    return summarize_point(fc, horizons), fc


# ---------- tiện ích so sánh ----------
def _rmse(y_true, y_pred) -> float:
    """Căn bậc hai của trung bình bình phương sai số."""
    e = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(e ** 2)))


def summarize_point(fc: pd.DataFrame, horizons=(1, 3, 6)) -> pd.DataFrame:
    """RMSE (chính) / MAE (song hành) / n theo (model, horizon); tầm h = đúng bước thứ h."""
    parts = {}
    for name, g in fc.groupby("model", sort=False):
        rows = {}
        for h in horizons:
            s = g[g["horizon"] == h]
            rows[h] = {"RMSE": _rmse(s["y_true"], s["y_pred"]),
                       "MAE": mae(s["y_true"], s["y_pred"]), "n": len(s)}
        parts[name] = pd.DataFrame(rows).T.rename_axis("horizon")
    return pd.concat(parts, names=["model"])


def pct_reduction(clean: float, leaky: float) -> float:
    """% giảm sai số ảo = 100 * (sai số chuẩn - sai số rò rỉ) / sai số chuẩn (áp dụng cho RMSE và MAE).
    Dương = quy trình rò rỉ cho sai số 'đẹp' hơn quy trình chuẩn."""
    return float(100 * (clean - leaky) / clean)


def build_comparison(clean_summary: pd.DataFrame, leaky_summaries: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Bảng đối chiếu Chuẩn vs Rò rỉ, cùng mô hình và cùng tầm h.

    Cột: RMSE chuẩn / rò rỉ / % giảm RMSE ảo (tiêu chí chính) và MAE chuẩn / rò rỉ / % giảm MAE ảo (song hành).
    leaky_summaries: {"Kịch bản ...": summary}, mỗi summary có chỉ mục (model, horizon).
    """
    rows = []
    for scenario, summ in leaky_summaries.items():
        for (model, h), r in summ.iterrows():
            c = clean_summary.loc[(model, h)]
            rows.append({
                "Kịch bản": scenario, "Mô hình": model, "Tầm h": int(h), "n": int(r["n"]),
                "RMSE chuẩn": c["RMSE"], "RMSE rò rỉ": r["RMSE"],
                "% giảm RMSE ảo": pct_reduction(c["RMSE"], r["RMSE"]),
                "MAE chuẩn": c["MAE"], "MAE rò rỉ": r["MAE"],
                "% giảm MAE ảo": pct_reduction(c["MAE"], r["MAE"]),
            })
    return pd.DataFrame(rows)


def lag_correlations(actual, pred, max_lag: int = 6) -> pd.Series:
    """Tương quan chéo corr(actual[t], pred[t + k]) với k = 0..max_lag.

    Đỉnh ở k > 0 nghĩa là dự báo chỉ 'lặp lại quá khứ' (đi chậm k tháng so với thực tế);
    đỉnh ở k = 0 nghĩa là dự báo cùng pha.
    """
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    out = {}
    for k in range(max_lag + 1):
        x, y = (a, p) if k == 0 else (a[:-k], p[k:])
        ok = len(x) >= 3 and x.std() > 0 and y.std() > 0
        out[k] = float(np.corrcoef(x, y)[0, 1]) if ok else float("nan")
    return pd.Series(out, name="corr").rename_axis("lag_k")


def phase_lag(actual, pred, max_lag: int = 6) -> Tuple[int, float]:
    """Độ trễ pha k* (tháng) có tương quan chéo lớn nhất và giá trị tương quan tại k*."""
    c = lag_correlations(actual, pred, max_lag).dropna()
    return int(c.idxmax()), float(c.max())
