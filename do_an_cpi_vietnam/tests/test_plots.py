import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cpi_forecast.decomposition import classical_additive_decompose
from cpi_forecast.diagnostics import acf, acf_confidence_bound
from cpi_forecast.plots import plot_acf, plot_decomposition, plot_seasonal_boxplot, plot_two_series


def _series():
    idx = pd.date_range("2010-01-01", periods=72, freq="MS")
    return pd.Series(np.random.default_rng(0).standard_normal(72), index=idx)


def test_all_plots_run_and_save(tmp_path):
    y = _series()
    figs = [
        plot_two_series(y.cumsum() + 100, y, tmp_path / "a.png"),
        plot_seasonal_boxplot(y, tmp_path / "b.png"),
        plot_decomposition(classical_additive_decompose(y), tmp_path / "c.png"),
        plot_acf(acf(y.values, 24), acf_confidence_bound(len(y)), tmp_path / "d.png"),
    ]
    for name in "abcd":
        assert (tmp_path / f"{name}.png").stat().st_size > 0
    for f in figs:
        plt.close(f)


def test_new_diagnostic_plots_run(tmp_path):
    import pandas as pd

    from cpi_forecast.evaluation import compare_models
    from cpi_forecast.models import get_model
    from cpi_forecast.plots import plot_error_by_horizon, plot_forecast_vs_actual, plot_residual_diagnostics

    idx = pd.date_range("2000-01-01", periods=120, freq="MS")
    y = pd.Series(np.random.default_rng(0).standard_normal(120), index=idx)
    models = {"Naive": get_model("naive")[0], "MA(6)": get_model("ma", window=6)[0]}
    summary, fc = compare_models(y, models, first_origin=90, end=120)

    figs = [
        plot_residual_diagnostics(y, "t", tmp_path / "r.png", nlags=12),
        plot_forecast_vs_actual(y, fc, horizon=1, save_path=tmp_path / "f.png"),
        plot_error_by_horizon(summary, save_path=tmp_path / "e.png"),
    ]
    for name in "ref":
        assert (tmp_path / f"{name}.png").stat().st_size > 0
    for f in figs:
        plt.close(f)


def test_plot_split_runs_and_does_not_need_test_values(tmp_path):
    import pandas as pd

    from cpi_forecast.plots import plot_split

    idx = pd.date_range("2010-01-01", periods=48, freq="MS")
    y = pd.Series(np.random.default_rng(0).standard_normal(48), index=idx)
    fig = plot_split(y.iloc[:30], y.iloc[30:40], "2012-11-01", "2013-12-01", tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size > 0
    ax = fig.axes[0]
    assert len(ax.lines) >= 2 and "niêm phong" in ax.get_legend().get_texts()[2].get_text()
    plt.close(fig)


def test_val_vs_test_and_error_timeline_run(tmp_path):
    import pandas as pd

    from cpi_forecast.plots import plot_error_timeline, plot_val_vs_test

    table = pd.DataFrame({"Validation": [0.38, 0.37], "Test": [0.30, 0.31]}, index=["h=1", "h=3"])
    fig1 = plot_val_vs_test(table, save_path=tmp_path / "v.png")
    assert (tmp_path / "v.png").stat().st_size > 0
    assert len(fig1.axes[0].patches) == 4          # 2 nhóm x 2 cột

    idx = pd.date_range("2023-01-01", periods=24, freq="MS")
    e = pd.Series(np.random.default_rng(0).standard_normal(24), index=idx)
    fig2 = plot_error_timeline(e, save_path=tmp_path / "t.png")
    assert (tmp_path / "t.png").stat().st_size > 0
    assert len(fig2.axes[0].patches) == 24         # mỗi tháng đúng một cột
    plt.close(fig1)
    plt.close(fig2)

