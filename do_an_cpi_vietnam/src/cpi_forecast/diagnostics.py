"""Chẩn đoán phần dư và tự tương quan (ACF)."""
import numpy as np
import pandas as pd


def residuals(y_true, y_pred) -> np.ndarray:
    """e_t = y_t - y_hat_t."""
    return np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)


def acf(x, nlags: int = 24) -> np.ndarray:
    """Hàm tự tương quan mẫu r_0..r_nlags (r_0 luôn bằng 1).

    r_k = tổng[(y_t - ybar)(y_{t-k} - ybar)] / tổng[(y_t - ybar)^2]
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if nlags >= n:
        raise ValueError("nlags phải nhỏ hơn số quan sát")
    d = x - x.mean()
    denom = np.sum(d * d)
    return np.array([np.sum(d[k:] * d[: n - k]) / denom for k in range(nlags + 1)])


def acf_confidence_bound(n: int, z: float = 1.96) -> float:
    """Ngưỡng tin cậy ~95% quanh 0 của ACF nếu chuỗi là nhiễu trắng: ±z/sqrt(n)."""
    return z / np.sqrt(n)


def acf_table(x, nlags: int = 24) -> pd.DataFrame:
    """Bảng ACF từ lag 1 đến nlags: giá trị acf, ngưỡng tin cậy và cột `exceeds` (True nếu |acf| > ngưỡng)."""
    values = acf(x, nlags)[1:]
    bound = acf_confidence_bound(len(x))
    return pd.DataFrame(
        {"acf": values, "bound": bound, "exceeds": np.abs(values) > bound},
        index=pd.RangeIndex(1, nlags + 1, name="lag"),
    )


# ---------- bổ sung cho 03a: chẩn đoán phần dư ----------
def residual_summary(e) -> pd.Series:
    """Thống kê mô tả phần dư (bỏ NaN): n, trung bình, độ lệch chuẩn, độ lệch (skew),
    độ nhọn dư (excess kurtosis), min, max. Trung bình gần 0 là dấu hiệu không chệch."""
    e = np.asarray(e, dtype=float)
    e = e[~np.isnan(e)]
    if len(e) < 3:
        raise ValueError("Cần ít nhất 3 phần dư.")
    d = e - e.mean()
    m2 = np.mean(d ** 2)
    return pd.Series({
        "n": len(e),
        "mean": e.mean(),
        "std": e.std(ddof=1),
        "skew": np.mean(d ** 3) / m2 ** 1.5,
        "excess_kurtosis": np.mean(d ** 4) / m2 ** 2 - 3,
        "min": e.min(),
        "max": e.max(),
    })


def residual_mean_test(e) -> dict:
    """Kiểm định "trung bình phần dư = 0" (mô hình không chệch): t = trung bình / sai số chuẩn.

    se = std / sqrt(n). |t| < 2 (p_value > 0.05) nghĩa là trung bình lệch khỏi 0 không đáng kể.
    p_value = None nếu không có scipy.
    """
    e = np.asarray(e, dtype=float)
    e = e[~np.isnan(e)]
    n = len(e)
    if n < 3:
        raise ValueError("Cần ít nhất 3 phần dư.")
    se = e.std(ddof=1) / np.sqrt(n)
    t = float(e.mean() / se)
    try:
        from scipy.stats import t as t_dist
        p = float(2 * t_dist.sf(abs(t), n - 1))
    except ImportError:
        p = None
    return {"mean": float(e.mean()), "se": float(se), "t": t, "p_value": p}


def residual_acf_table(e, nlags: int = 24) -> pd.DataFrame:
    """ACF của phần dư (bỏ NaN ở đầu chuỗi), cùng định dạng với acf_table."""
    e = np.asarray(e, dtype=float)
    return acf_table(e[~np.isnan(e)], nlags)


def ljung_box(e, lags: int = 12, model_df: int = 0) -> dict:
    """Kiểm định Ljung-Box: H0 = phần dư là nhiễu trắng.

    Q = n(n+2) * tổng_{k=1..lags} r_k^2 / (n-k), so với chi-bình phương (lags - model_df bậc tự do).
    p_value < 0.05 -> bác bỏ H0, phần dư còn tự tương quan. p_value = None nếu không có scipy.
    """
    e = np.asarray(e, dtype=float)
    e = e[~np.isnan(e)]
    n = len(e)
    r = acf(e, lags)[1:]
    q = float(n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1))))
    dof = lags - model_df
    try:
        from scipy.stats import chi2
        p = float(chi2.sf(q, dof))
    except ImportError:
        p = None
    return {"Q": q, "df": dof, "p_value": p}

def residual_report(e, nlags: int = 12, alpha: float = 0.05, max_exceed: int = 1) -> pd.Series:
    """Báo cáo chẩn đoán "phần dư có giống nhiễu trắng không" trong một dòng.

    Ba tiêu chuẩn:
      ok_mean : trung bình phần dư ~ 0 (kiểm định t, p_mean > alpha)
      ok_acf  : số lag (1..nlags) có |ACF| vượt ngưỡng <= max_exceed. Với 12 lag ở mức 95%
                kỳ vọng khoảng 0,6 lag vượt do ngẫu nhiên nên cho phép tối đa 1 lag lẻ.
      ok_lb   : Ljung-Box có p > alpha (không bác bỏ "phần dư là nhiễu trắng")
    white_noise = cả ba tiêu chuẩn cùng đạt.
    """
    s = residual_summary(e)
    mt = residual_mean_test(e)
    tab = residual_acf_table(e, nlags)
    lb = ljung_box(e, lags=nlags)
    n_exceed = int(tab["exceeds"].sum())
    ok_mean = mt["p_value"] is not None and mt["p_value"] > alpha
    ok_acf = n_exceed <= max_exceed
    ok_lb = lb["p_value"] is not None and lb["p_value"] > alpha
    return pd.Series({
        "n": int(s["n"]), "mean": s["mean"], "std": s["std"], "skew": s["skew"],
        "excess_kurt": s["excess_kurtosis"], "mean_t": mt["t"], "mean_p": mt["p_value"],
        "acf_lag1": tab.loc[1, "acf"], "acf_bound": tab["bound"].iloc[0], "n_lag_exceed": n_exceed,
        "lb_Q": lb["Q"], "lb_p": lb["p_value"],
        "ok_mean": bool(ok_mean), "ok_acf": bool(ok_acf), "ok_lb": bool(ok_lb),
        "white_noise": bool(ok_mean and ok_acf and ok_lb),
    })



def stationarity_report(x, regression: str = "c", alpha: float = 0.05) -> pd.DataFrame:
    """Kiểm định tính dừng bằng hai phép bổ sung nhau (cần statsmodels).

    ADF  : H0 = có nghiệm đơn vị (KHÔNG dừng). p < alpha -> bác bỏ H0 -> bằng chứng chuỗi dừng.
    KPSS : H0 = dừng quanh một mức. p < alpha -> bác bỏ H0 -> bằng chứng chuỗi KHÔNG dừng.
    Hai phép cùng cho "dừng" mới là bằng chứng chắc; kết quả ngược nhau thì chuỗi mơ hồ
    (thường gặp khi mức trung bình đổi theo giai đoạn). p-value KPSS của statsmodels được nội suy
    và chỉ nằm trong [0,01 ; 0,10].
    """
    import warnings
    try:
        from statsmodels.tsa.stattools import adfuller, kpss
    except ImportError as e:
        raise ImportError("Cần cài statsmodels: pip install statsmodels") from e
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_stat, adf_p, adf_lags, adf_n, _, _ = adfuller(x, regression=regression, autolag="AIC")
        kp_stat, kp_p, kp_lags, _ = kpss(x, regression=regression, nlags="auto")
    return pd.DataFrame([
        {"test": "ADF", "H0": "có nghiệm đơn vị (không dừng)", "stat": adf_stat, "p_value": adf_p,
         "lags": adf_lags, "n": adf_n,
         "ket_luan": "dừng (bác bỏ H0)" if adf_p < alpha else "chưa bác bỏ được 'không dừng'"},
        {"test": "KPSS", "H0": "dừng quanh một mức", "stat": kp_stat, "p_value": kp_p,
         "lags": kp_lags, "n": len(x),
         "ket_luan": "KHÔNG dừng (bác bỏ H0)" if kp_p < alpha else "chưa bác bỏ được 'dừng'"},
    ]).set_index("test")
