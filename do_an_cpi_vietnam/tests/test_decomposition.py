import numpy as np
import pandas as pd
import pytest

from cpi_forecast.decomposition import (
    centered_ma_2x12,
    classical_additive_decompose,
    seasonal_indices,
    seasonal_strength,
    trend_strength,
)

PATTERN = np.array([0.6, 1.2, -0.5, -0.3, 0.1, 0.0, -0.2, -0.1, 0.2, -0.3, -0.4, -0.3])
PATTERN = PATTERN - PATTERN.mean()               # 12 chỉ số cộng lại = 0


def make_series(n_years=10, slope=0.01, noise=0.0, seed=0):
    idx = pd.date_range("2010-01-01", periods=12 * n_years, freq="MS")
    t = np.arange(len(idx))
    rng = np.random.default_rng(seed)
    y = slope * t + np.tile(PATTERN, n_years) + noise * rng.standard_normal(len(idx))
    return pd.Series(y, index=idx)


# ------------------------------------------------------------ trung bình trượt 2x12
def test_ma_has_6_nan_at_each_end():
    trend = centered_ma_2x12(make_series())
    assert trend.iloc[:6].isna().all() and trend.iloc[-6:].isna().all()
    assert trend.iloc[6:-6].notna().all()


def test_ma_of_constant_is_constant():
    y = pd.Series(5.0, index=pd.date_range("2020-01-01", periods=36, freq="MS"))
    assert np.allclose(centered_ma_2x12(y).dropna(), 5.0)


def test_ma_reproduces_a_straight_line():
    idx = pd.date_range("2020-01-01", periods=48, freq="MS")
    y = pd.Series(0.3 * np.arange(48) + 2.0, index=idx)
    trend = centered_ma_2x12(y).dropna()
    assert np.allclose(trend, y.loc[trend.index])


def test_ma_removes_a_pure_seasonal_pattern():
    idx = pd.date_range("2010-01-01", periods=60, freq="MS")
    y = pd.Series(np.tile(PATTERN, 5), index=idx)
    assert np.allclose(centered_ma_2x12(y).dropna(), 0.0, atol=1e-12)


# ----------------------------------------------------------------------- bóc tách
def test_decompose_recovers_known_components():
    y = make_series()
    d = classical_additive_decompose(y)
    assert np.allclose(seasonal_indices(d).to_numpy(), PATTERN)
    assert np.allclose(d["residual"].dropna(), 0.0, atol=1e-10)


def test_decompose_components_add_up_to_observed():
    d = classical_additive_decompose(make_series(noise=0.3))
    ok = d.dropna()
    assert np.allclose(ok["trend"] + ok["seasonal"] + ok["residual"], ok["observed"])


def test_seasonal_indices_sum_to_zero():
    d = classical_additive_decompose(make_series(noise=0.3))
    assert seasonal_indices(d).sum() == pytest.approx(0.0, abs=1e-10)


def test_decompose_nan_only_at_edges():
    d = classical_additive_decompose(make_series())
    assert d["trend"].isna().sum() == 12
    assert d["residual"].isna().sum() == 12
    assert d["seasonal"].notna().all()


def test_decompose_rejects_bad_input():
    with pytest.raises(ValueError):
        classical_additive_decompose(make_series(), period=4)
    with pytest.raises(ValueError):
        classical_additive_decompose(make_series(n_years=1))


# --------------------------------------------------------------------- độ mạnh
def test_seasonal_strength_high_for_pure_seasonal():
    d = classical_additive_decompose(make_series(slope=0.0, noise=0.01))
    assert seasonal_strength(d) > 0.95


def test_seasonal_strength_low_for_pure_noise():
    idx = pd.date_range("2000-01-01", periods=240, freq="MS")
    y = pd.Series(np.random.default_rng(1).standard_normal(240), index=idx)
    assert seasonal_strength(classical_additive_decompose(y)) < 0.3


def test_trend_strength_high_for_strong_trend():
    d = classical_additive_decompose(make_series(slope=0.5, noise=0.2))
    assert trend_strength(d) > 0.95


# ------------------------------------- đối chiếu với thư viện (nếu đã cài statsmodels)
def test_matches_statsmodels_on_noisy_series():
    sm = pytest.importorskip("statsmodels.tsa.seasonal")
    y = make_series(noise=0.5, seed=3)
    mine = classical_additive_decompose(y)
    ref = sm.seasonal_decompose(y, model="additive", period=12)
    assert np.allclose(mine["trend"].dropna(), ref.trend.dropna())
    assert np.allclose(mine["seasonal"], ref.seasonal)
    assert np.allclose(mine["residual"].dropna(), ref.resid.dropna())


# ------------------------------------------------------- dữ liệu thật (nếu có)
def test_real_cpi_matches_statsmodels():
    from pathlib import Path

    sm = pytest.importorskip("statsmodels.tsa.seasonal")
    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "cpi_vietnam_clean.csv"
    if not path.exists():
        pytest.skip("chưa có dữ liệu sạch")
    from cpi_forecast.data import load_clean_cpi

    y = load_clean_cpi(path)["cpi_pct"]
    mine = classical_additive_decompose(y)
    ref = sm.seasonal_decompose(y, model="additive", period=12)
    assert np.allclose(mine["trend"].dropna(), ref.trend.dropna())
    assert np.allclose(mine["seasonal"], ref.seasonal)
    assert np.allclose(mine["residual"].dropna(), ref.resid.dropna())
