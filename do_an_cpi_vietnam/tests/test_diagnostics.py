import numpy as np
import pytest

from cpi_forecast.diagnostics import acf, acf_confidence_bound, acf_table, residuals


def test_residuals():
    assert residuals([1, 2, 3], [0.5, 2, 4]).tolist() == [0.5, 0.0, -1.0]


def test_acf_lag0_is_one():
    x = np.random.default_rng(0).standard_normal(100)
    assert acf(x, 10)[0] == pytest.approx(1.0)


def test_acf_length():
    assert len(acf(np.arange(50.0), 12)) == 13


def test_acf_alternating_series_is_negative_at_lag1():
    x = np.array([1.0, -1.0] * 50)
    r = acf(x, 2)
    assert r[1] < -0.9 and r[2] > 0.9


def test_acf_trending_series_is_high_at_lag1():
    assert acf(np.arange(100.0), 1)[1] > 0.9


def test_acf_rejects_too_many_lags():
    with pytest.raises(ValueError):
        acf(np.arange(10.0), 10)


def test_acf_confidence_bound():
    assert acf_confidence_bound(100) == pytest.approx(0.196)
    assert acf_confidence_bound(250) < acf_confidence_bound(100)


def test_acf_matches_statsmodels():
    st = pytest.importorskip("statsmodels.tsa.stattools")
    x = np.random.default_rng(5).standard_normal(200).cumsum()
    assert np.allclose(acf(x, 24), st.acf(x, nlags=24))


def test_acf_table_structure_and_flags():
    x = np.array([1.0, -1.0] * 50)               # lag 1 rất âm, lag 2 rất dương
    t = acf_table(x, 4)
    assert list(t.index) == [1, 2, 3, 4]
    assert list(t.columns) == ["acf", "bound", "exceeds"]
    assert bool(t.loc[1, "exceeds"]) and bool(t.loc[2, "exceeds"])
    assert t["bound"].iloc[0] == pytest.approx(acf_confidence_bound(100))


# ------------------------------------------------ chẩn đoán phần dư (03a)
from cpi_forecast.diagnostics import ljung_box, residual_acf_table, residual_summary


def test_residual_summary_known_values():
    s = residual_summary([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert s["n"] == 5
    assert s["mean"] == pytest.approx(0.0)
    assert s["std"] == pytest.approx(np.sqrt(2.5))
    assert s["skew"] == pytest.approx(0.0)
    assert s["min"] == -2.0 and s["max"] == 2.0


def test_residual_summary_ignores_nan_and_needs_3():
    assert residual_summary([np.nan, 1.0, 2.0, 3.0])["n"] == 3
    with pytest.raises(ValueError):
        residual_summary([1.0, 2.0])


def test_residual_summary_gaussian_has_small_skew_and_kurtosis():
    s = residual_summary(np.random.default_rng(0).standard_normal(5000))
    assert abs(s["skew"]) < 0.15 and abs(s["excess_kurtosis"]) < 0.3


def test_residual_acf_table_drops_nan():
    e = np.concatenate([[np.nan] * 5, np.random.default_rng(1).standard_normal(100)])
    t = residual_acf_table(e, 10)
    assert len(t) == 10
    assert t["bound"].iloc[0] == pytest.approx(acf_confidence_bound(100))


def test_ljung_box_white_noise_not_rejected():
    e = np.random.default_rng(7).standard_normal(300)
    assert ljung_box(e, lags=12)["p_value"] > 0.05


def test_ljung_box_rejects_autocorrelated_series():
    e = np.random.default_rng(7).standard_normal(300).cumsum()
    assert ljung_box(e, lags=12)["p_value"] < 0.001


def test_ljung_box_degrees_of_freedom():
    assert ljung_box(np.random.default_rng(0).standard_normal(100), lags=12, model_df=2)["df"] == 10


def test_ljung_box_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.diagnostic")
    e = np.random.default_rng(3).standard_normal(120).cumsum() * 0.1 + np.random.default_rng(4).standard_normal(120)
    ref = sm.acorr_ljungbox(e, lags=[12])
    mine = ljung_box(e, lags=12)
    assert mine["Q"] == pytest.approx(float(ref["lb_stat"].iloc[0]))
    assert mine["p_value"] == pytest.approx(float(ref["lb_pvalue"].iloc[0]))


def test_residual_mean_test_zero_mean_not_rejected():
    from cpi_forecast.diagnostics import residual_mean_test

    e = np.random.default_rng(0).standard_normal(200)
    r = residual_mean_test(e)
    assert abs(r["t"]) < 3 and r["p_value"] > 0.01
    assert r["se"] == pytest.approx(e.std(ddof=1) / np.sqrt(200))


def test_residual_mean_test_detects_bias():
    from cpi_forecast.diagnostics import residual_mean_test

    e = np.random.default_rng(0).standard_normal(200) + 1.0
    assert residual_mean_test(e)["p_value"] < 1e-6


def test_residual_mean_test_needs_3_and_ignores_nan():
    from cpi_forecast.diagnostics import residual_mean_test

    with pytest.raises(ValueError):
        residual_mean_test([1.0, 2.0])
    assert residual_mean_test([np.nan, 1.0, 2.0, 3.0])["mean"] == pytest.approx(2.0)


# ------------------------------------------------------------- residual_report
def test_residual_report_white_noise_passes_all_criteria():
    from cpi_forecast.diagnostics import residual_report

    r = residual_report(np.random.default_rng(11).standard_normal(300))
    assert r["ok_mean"] and r["ok_acf"] and r["ok_lb"] and r["white_noise"]
    assert r["n"] == 300


def test_residual_report_autocorrelated_fails():
    from cpi_forecast.diagnostics import residual_report

    r = residual_report(np.random.default_rng(11).standard_normal(300).cumsum())
    assert not r["ok_lb"] and not r["white_noise"]


def test_residual_report_biased_fails_mean_criterion():
    from cpi_forecast.diagnostics import residual_report

    r = residual_report(np.random.default_rng(11).standard_normal(300) + 1.0)
    assert not r["ok_mean"] and not r["white_noise"]


def test_residual_report_max_exceed_tolerance():
    from cpi_forecast.diagnostics import residual_report

    e = np.random.default_rng(5).standard_normal(200).cumsum()
    strict = residual_report(e, max_exceed=0)
    loose = residual_report(e, max_exceed=100)
    assert loose["ok_acf"] and not strict["ok_acf"]
