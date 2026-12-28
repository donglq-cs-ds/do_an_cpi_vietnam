import numpy as np
import pandas as pd
import pytest

from cpi_forecast.models import (
    MODELS,
    get_model,
    moving_average_fitted,
    moving_average_forecast,
    naive_fitted,
    naive_forecast,
    ar_fit,
    ar_fitted,
    ar_forecast,
    ses_alpha,
    ses_fitted,
    ses_forecast,
    seasonal_naive_fitted,
    seasonal_naive_forecast,
    tslm_fit,
    tslm_fitted,
    tslm_forecast,
)

Y = np.arange(1.0, 25.0)            # 1..24


# ----------------------------------------------------------------------- Naive
def test_naive_forecast_repeats_last_value():
    assert naive_forecast([1, 2, 5], 3).tolist() == [5, 5, 5]


def test_naive_fitted_is_one_step_shift():
    out = naive_fitted([1.0, 2.0, 5.0])
    assert np.isnan(out[0])
    assert out[1:].tolist() == [1.0, 2.0]


# ------------------------------------------------------------- Seasonal Naive
def test_snaive_forecast_repeats_last_cycle():
    y = np.arange(1.0, 25.0)                      # 2 chu kỳ: 1..12, 13..24
    assert seasonal_naive_forecast(y, 14).tolist() == list(range(13, 25)) + [13, 14]


def test_snaive_needs_one_full_cycle():
    with pytest.raises(ValueError):
        seasonal_naive_forecast(np.arange(5.0), 3)


def test_snaive_fitted_shifts_by_m():
    out = seasonal_naive_fitted(Y, m=12)
    assert np.isnan(out[:12]).all()
    assert out[12:].tolist() == Y[:12].tolist()


def test_snaive_custom_period():
    assert seasonal_naive_forecast([1, 2, 3, 4], 5, m=2).tolist() == [3, 4, 3, 4, 3]


# --------------------------------------------------------------- Moving Average
def test_ma_forecast_is_flat_mean_of_last_window():
    assert moving_average_forecast([1, 2, 3, 4, 10], 3, window=2).tolist() == [7, 7, 7]


def test_ma_window_validation():
    with pytest.raises(ValueError):
        moving_average_forecast([1, 2, 3], 1, window=5)
    with pytest.raises(ValueError):
        moving_average_forecast([1, 2, 3], 1, window=0)


def test_ma_fitted_matches_pandas_rolling_shift():
    y = np.random.default_rng(0).standard_normal(50)
    ref = pd.Series(y).rolling(6).mean().shift(1).to_numpy()
    assert np.allclose(moving_average_fitted(y, 6), ref, equal_nan=True)


def test_ma_fitted_equals_forecast_one_step():
    y = np.random.default_rng(1).standard_normal(30)
    fitted = moving_average_fitted(y, 5)
    for t in range(5, 30):
        assert fitted[t] == pytest.approx(moving_average_forecast(y[:t], 1, 5)[0])


# ------------------------------------------------------------------------ SES
def test_ses_alpha_one_for_random_walk_like_series():
    y = np.cumsum(np.ones(40))                       # bước nhảy đều: mức mới nhất là tốt nhất
    assert ses_alpha(y) == pytest.approx(1.0)


def test_ses_constant_series_returns_constant():
    assert np.allclose(ses_forecast(np.full(30, 0.7), 4), 0.7)


def test_ses_forecast_is_flat_and_between_min_max():
    y = np.random.default_rng(5).standard_normal(50)
    out = ses_forecast(y, 6)
    assert np.allclose(out, out[0]) and y.min() <= out[0] <= y.max()


def test_ses_window_uses_only_recent_months():
    y = np.concatenate([np.full(40, 100.0), np.full(24, 1.0)])
    assert np.allclose(ses_forecast(y, 2, window=24), 1.0)


def test_ses_fitted_is_one_step_and_has_nan_head():
    y = np.random.default_rng(6).standard_normal(30)
    out = ses_fitted(y)
    assert np.isnan(out[0]) and np.isfinite(out[1:]).all()


# ----------------------------------------------------------------------- TSLM
def test_tslm_pure_recovers_exact_line():
    t = np.arange(30)
    b = tslm_fit(2.0 + 0.5 * t)
    assert np.allclose(b, [2.0, 0.5])


def test_tslm_pure_matches_polyfit_on_noisy_data():
    y = np.random.default_rng(2).standard_normal(60).cumsum()
    slope, intercept = np.polyfit(np.arange(60), y, 1)
    assert np.allclose(tslm_fit(y), [intercept, slope])


def test_tslm_forecast_extends_the_line():
    y = 2.0 + 0.5 * np.arange(10)
    assert np.allclose(tslm_forecast(y, 3), [7.0, 7.5, 8.0])


def test_tslm_window_uses_only_recent_months():
    y = np.concatenate([np.full(20, 100.0), 1.0 * np.arange(10)])
    assert np.allclose(tslm_forecast(y, 2, window=10), [10.0, 11.0])


def test_tslm_dummies_recover_january_february_effects():
    n = 48                                            # 4 năm, bắt đầu tháng 1
    months = np.arange(n) % 12 + 1
    y = 0.2 + 0.01 * np.arange(n) + 1.0 * (months == 1) + 0.5 * (months == 2)
    fc = tslm_forecast(y, 14, window=36, seasonal_months=(1, 2))
    t = np.arange(n, n + 14)
    m = t % 12 + 1
    expected = 0.2 + 0.01 * t + 1.0 * (m == 1) + 0.5 * (m == 2)
    assert np.allclose(fc, expected)


def test_tslm_dummies_follow_first_month():
    n = 36
    months = (np.arange(n) + 6) % 12 + 1              # chuỗi bắt đầu từ tháng 7
    y = 1.0 * (months == 1)
    fc = tslm_forecast(y, 12, seasonal_months=(1,), first_month=7)
    fut_months = (np.arange(n, n + 12) + 6) % 12 + 1
    assert np.allclose(fc, 1.0 * (fut_months == 1))


def test_tslm_fitted_in_sample():
    y = 2.0 + 0.5 * np.arange(10)
    assert np.allclose(tslm_fitted(y), y)


def test_tslm_fitted_window_has_nan_before_window():
    out = tslm_fitted(np.arange(20.0), window=8)
    assert np.isnan(out[:12]).all() and np.isfinite(out[12:]).all()


def test_tslm_needs_enough_points():
    with pytest.raises(ValueError):
        tslm_fit([1.0])


# ------------------------------------------------------------------------- AR
def test_ar1_recovers_coefficients_exactly():
    y = [1.0]
    for _ in range(59):
        y.append(0.3 + 0.6 * y[-1])                   # chuỗi tất định y_t = 0.3 + 0.6 y_{t-1}
    assert np.allclose(ar_fit(y, (1,)), [0.3, 0.6])


def test_ar1_forecast_is_recursive():
    y = [1.0]
    for _ in range(59):
        y.append(0.3 + 0.6 * y[-1])
    out = ar_forecast(y, 3, lags=(1,))
    exp, last = [], y[-1]
    for _ in range(3):
        last = 0.3 + 0.6 * last
        exp.append(last)
    assert np.allclose(out, exp)


def test_ar_lags_1_12_uses_year_ago_value():
    rng = np.random.default_rng(7)
    e = rng.standard_normal(200) * 0.01
    y = np.zeros(200)
    y[:12] = rng.standard_normal(12)
    for t in range(12, 200):
        y[t] = 0.5 * y[t - 12] + 0.2 * y[t - 1] + e[t]
    c, p1, p12 = ar_fit(y, (1, 12))
    assert p1 == pytest.approx(0.2, abs=0.05) and p12 == pytest.approx(0.5, abs=0.05)


def test_ar_window_limits_training_data():
    y = np.concatenate([np.full(30, 50.0), np.arange(24.0)])
    out = ar_forecast(y, 1, lags=(1,), window=24)
    assert out[0] == pytest.approx(24.0)             # đường thẳng 0..23 -> bước kế tiếp 24


def test_ar_needs_enough_points():
    with pytest.raises(ValueError):
        ar_fit(np.arange(5.0), (1, 12))


def test_ar_fitted_matches_forecast_one_step():
    y = np.random.default_rng(8).standard_normal(60)
    fit = ar_fitted(y, lags=(1,), window=36)
    assert np.isnan(fit[:25]).all()
    beta = ar_fit(y[-36:], (1,))
    assert fit[-1] == pytest.approx(beta[0] + beta[1] * y[-2])


# ---------------------------------------------------------- kiểm tra đầu vào
@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_returns_h_values(name):
    fc, _ = get_model(name)
    for h in (1, 3, 6):
        assert fc(np.random.default_rng(3).standard_normal(40), h).shape == (h,)


@pytest.mark.parametrize("bad", [0, -1, 1.5])
def test_bad_horizon_rejected(bad):
    with pytest.raises(ValueError):
        naive_forecast([1, 2, 3], bad)


def test_nan_and_empty_rejected():
    with pytest.raises(ValueError):
        naive_forecast([1.0, np.nan], 1)
    with pytest.raises(ValueError):
        naive_forecast([], 1)
    with pytest.raises(ValueError):
        naive_forecast(np.ones((3, 2)), 1)


# --------------------------------------------------------------- get_model
def test_get_model_binds_params():
    fc, fit = get_model("ma", window=2)
    assert fc([1, 2, 3, 4], 1).tolist() == [3.5]
    assert fit(np.array([1.0, 2.0, 3.0, 4.0]))[2] == 1.5


def test_get_model_unknown_name():
    with pytest.raises(KeyError):
        get_model("khong_ton_tai")


# ------------------------------------------- không nhìn thấy tương lai (rò rỉ)
@pytest.mark.parametrize("name,params", [("naive", {}), ("snaive", {}), ("ma", {"window": 6})])
def test_fitted_at_t_ignores_values_from_t_onwards(name, params):
    _, fit = get_model(name, **params)
    y = np.random.default_rng(4).standard_normal(40)
    t = 25
    changed = y.copy()
    changed[t:] += 100.0                      # phá hoại mọi giá trị từ t trở đi
    assert fit(y)[t] == pytest.approx(fit(changed)[t])


def test_expanding_mean_uses_only_observed_months():
    forecast, fitted = get_model("ma", window=None)
    y = np.array([1., 3., 8., 100.])
    np.testing.assert_allclose(fitted(y), [np.nan, 1., 2., 4.])
    np.testing.assert_allclose(forecast(y[:3], 6), np.full(6, 4.))
    np.testing.assert_allclose(forecast(y, 1), [28.])
