"""Hàm vẽ dùng chung cho các notebook (chỉ vẽ, không xử lý số liệu)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .diagnostics import acf, acf_confidence_bound

MONTH_LABELS = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12"]


def plot_two_series(index_series, pct_series, save_path=None):
    """Vẽ song song cpi_index (xu hướng dài hạn) và cpi_pct (dao động quanh 0)."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    axes[0].plot(index_series.index, index_series.values, lw=1.4, color="tab:red")
    axes[0].set_title("cpi_index: mức giá tích lũy (12/2005 = 100)")
    axes[1].plot(pct_series.index, pct_series.values, lw=1)
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set_title("cpi_pct: % thay đổi so với tháng trước")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_seasonal_boxplot(s, save_path=None):
    """Boxplot cpi_pct theo 12 tháng trong năm."""
    data = [s[s.index.month == m].values for m in range(1, 13)]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.boxplot(data, showmeans=True)
    ax.set_xticklabels(MONTH_LABELS)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title("cpi_pct theo tháng trong năm (2006–2026)")
    ax.set_ylabel("% so với tháng trước")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_decomposition(decomp, save_path=None):
    """4 khung: chuỗi gốc, xu hướng, mùa vụ, nhiễu."""
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    for ax, col, title in zip(
        axes,
        ["observed", "trend", "seasonal", "residual"],
        ["Chuỗi gốc (cpi_pct)", "Xu hướng", "Mùa vụ", "Nhiễu"],
    ):
        ax.plot(decomp.index, decomp[col], lw=1)
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_title(title, loc="left", fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_acf(acf_values, bound, save_path=None, title="ACF của cpi_pct"):
    """Biểu đồ cột ACF kèm dải ngưỡng tin cậy."""
    lags = np.arange(len(acf_values))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(lags[1:], acf_values[1:], width=0.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(bound, color="tab:red", ls="--", lw=1)
    ax.axhline(-bound, color="tab:red", ls="--", lw=1)
    ax.set_xlabel("Độ trễ (lag, tháng)")
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig



def _save(fig, save_path):
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def plot_residual_diagnostics(resid, title: str = "", save_path=None, nlags: int = 24):
    """3 biểu đồ chẩn đoán phần dư: theo thời gian, phân bố (histogram), ACF.

    resid: pandas Series (nên có chỉ mục thời gian) hoặc mảng; NaN ở đầu chuỗi được bỏ.
    """
    e = resid if isinstance(resid, pd.Series) else pd.Series(np.asarray(resid, float))
    e = e.dropna()

    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    ax_t = fig.add_subplot(gs[0, :])
    ax_h = fig.add_subplot(gs[1, 0])
    ax_a = fig.add_subplot(gs[1, 1])

    ax_t.plot(e.index, e.to_numpy(), lw=1)
    ax_t.axhline(0, color="gray", lw=0.8)
    ax_t.set_title("Phần dư theo thời gian")

    ax_h.hist(e.to_numpy(), bins=30, edgecolor="white")
    ax_h.axvline(0, color="gray", lw=0.8)
    ax_h.set_title(f"Phân bố phần dư (TB = {e.mean():.3f}, độ lệch chuẩn = {e.std():.3f})")
    ax_h.set_xlabel("e_t = y_t − ŷ_t")

    a = acf(e.to_numpy(), nlags)
    bound = acf_confidence_bound(len(e))
    ax_a.bar(np.arange(1, nlags + 1), a[1:], width=0.6)
    ax_a.axhline(0, color="gray", lw=0.8)
    for s in (bound, -bound):
        ax_a.axhline(s, color="red", ls="--", lw=1)
    ax_a.set_title(f"ACF của phần dư (ngưỡng ±{bound:.3f})")
    ax_a.set_xlabel("lag (tháng)")

    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_forecast_vs_actual(y: pd.Series, forecasts: pd.DataFrame, horizon: int = 1,
                            models=None, title: str = "", save_path=None):
    """Giá trị thực và dự báo của từng mô hình ở một tầm `horizon`, vẽ theo tháng mục tiêu.

    forecasts: bảng từ evaluation.compare_models (có cột model, target_date, horizon, y_pred).
    """
    fc = forecasts[forecasts["horizon"] == horizon]
    if "model" not in fc.columns:
        fc = fc.assign(model="mô hình")
    names = list(models) if models is not None else list(fc["model"].unique())

    start, stop = fc["target_date"].min(), fc["target_date"].max()
    actual = y.loc[start:stop]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(actual.index, actual.to_numpy(), color="black", lw=1.6, label="Thực tế")
    for name in names:
        sub = fc[fc["model"] == name]
        ax.plot(sub["target_date"], sub["y_pred"], lw=1.1, label=name)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_title(title or f"Dự báo tầm {horizon} tháng so với thực tế")
    ax.set_ylabel("cpi_pct (%)")
    ax.legend(ncol=min(len(names) + 1, 5))
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_error_by_horizon(summary: pd.DataFrame, metric: str = "MAE", title: str = "", save_path=None):
    """Sai số theo tầm dự báo (1, 3, 6 tháng), mỗi mô hình một đường.

    summary: bảng từ compare_models, chỉ mục (model, horizon).
    """
    wide = summary[metric].unstack("horizon")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, row in wide.iterrows():
        ax.plot(wide.columns, row.to_numpy(), marker="o", label=name)
    ax.set_xticks(list(wide.columns))
    ax.set_xlabel("Tầm dự báo (tháng)")
    ax.set_ylabel(metric)
    ax.set_title(title or f"{metric} theo tầm dự báo")
    ax.legend()
    fig.tight_layout()
    _save(fig, save_path)
    return fig

def plot_split(train, val, test_start, test_end, save_path=None, title: str = ""):
    """Biểu đồ phân vùng Train – Validation – Test.

    Test được niêm phong: chỉ tô vùng thời gian [test_start, test_end], KHÔNG vẽ giá trị.
    """
    test_start, test_end = pd.Timestamp(test_start), pd.Timestamp(test_end)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(train.index, train.to_numpy(), lw=1, color="tab:blue", label=f"Train: {len(train)} tháng")
    ax.plot(val.index, val.to_numpy(), lw=1, color="tab:orange", label=f"Validation: {len(val)} tháng")
    n_test = len(pd.date_range(test_start, test_end, freq="MS"))
    ax.axvspan(test_start, test_end, color="lightgray", alpha=0.6, label=f"Test (niêm phong): {n_test} tháng")
    ax.axvline(val.index.min(), color="black", ls="--", lw=0.8)
    ax.axvline(test_start, color="black", ls="--", lw=0.8)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_title(title or "Phân vùng Train – Validation – Test (theo thứ tự thời gian)")
    ax.set_ylabel("cpi_pct (%)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_val_vs_test(table: pd.DataFrame, ylabel: str = "MAE", title: str = "", save_path=None):
    """Biểu đồ cột nhóm để đối chiếu Validation với Test.

    table: mỗi HÀNG là một nhóm cột (vd. "h=1 | OLS(w=60)"), mỗi CỘT là một chuỗi cột
    (vd. "Validation", "Test"). Giá trị được ghi ngay trên đầu mỗi cột.
    """
    n_rows, n_cols = table.shape
    x = np.arange(n_rows)
    width = 0.8 / n_cols
    fig, ax = plt.subplots(figsize=(max(7.0, 2.4 * n_rows + 2), 4.8))
    for j, col in enumerate(table.columns):
        bars = ax.bar(x + (j - (n_cols - 1) / 2) * width, table[col].to_numpy(float),
                      width=width * 0.92, label=str(col))
        for b in bars:
            ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in table.index])
    ax.set_ylim(0, float(np.nanmax(table.to_numpy(float))) * 1.28)   # chừa chỗ cho chú giải, không che nhãn
    ax.set_ylabel(ylabel)
    ax.set_title(title or f"{ylabel}: Validation so với Test")
    ax.legend(ncol=min(n_cols, 2), fontsize=9, loc="upper left")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_error_timeline(errors: pd.Series, highlight_months=(1, 2),
                        highlight_label: str = "Tháng 1–2 (quanh Tết)", title: str = "", save_path=None):
    """Sai số dự báo có dấu (thực tế − dự báo) theo tháng đích; tô đỏ các tháng trong `highlight_months`.

    Cột dương: mô hình dự báo THẤP hơn thực tế. Đường nét đứt: sai số trung bình (độ chệch).
    """
    e = errors.dropna()
    hl = np.asarray(e.index.month.isin(highlight_months))
    vals = e.to_numpy(float)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(e.index[~hl], vals[~hl], width=20, color="tab:blue", label="Tháng khác")
    if hl.any():
        ax.bar(e.index[hl], vals[hl], width=20, color="tab:red", label=highlight_label)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(vals.mean(), color="gray", ls="--", lw=1, label=f"Sai số TB = {vals.mean():+.3f}")
    ax.set_ylabel("e = thực tế − dự báo (điểm %)")
    ax.set_title(title or "Sai số dự báo theo tháng đích")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.2 * (hi - lo))                              # chừa chỗ cho chú giải, không che cột
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    fig.tight_layout()
    _save(fig, save_path)
    return fig

