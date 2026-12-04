import numpy as np
import pandas as pd
import pytest

from cpi_forecast.eda import (
    describe_series,
    iqr_bounds,
    iqr_outliers,
    monthly_profile_by_period,
    monthly_summary,
    yearly_summary,
)


@pytest.fixture
def series():
    """36 tháng (2020–2022), giá trị 1..36 -> dễ tính tay."""
    idx = pd.date_range("2020-01-01", periods=36, freq="MS")
    return pd.Series(np.arange(1, 37, dtype=float), index=idx)


def test_describe_series_known_values():
    s = pd.Series([-1.0, 0.0, 1.0, 2.0, 3.0])
    d = describe_series(s)
    assert d["count"] == 5
    assert d["mean"] == 1.0
    assert d["median"] == 1.0
    assert d["min"] == -1.0 and d["max"] == 3.0
    assert d["n_negative"] == 1


def test_describe_series_ignores_nan():
    assert describe_series(pd.Series([1.0, np.nan, 3.0]))["count"] == 2


def test_iqr_bounds_known_values():
    s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)  # Q1 = 3, Q3 = 7, IQR = 4
    lower, upper = iqr_bounds(s)
    assert lower == pytest.approx(3 - 6)
    assert upper == pytest.approx(7 + 6)


def test_iqr_outliers_detects_extreme_values():
    s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 100, -90], dtype=float)
    out = iqr_outliers(s)
    assert sorted(out.tolist()) == [-90.0, 100.0]


def test_iqr_outliers_none_for_clean_data():
    assert iqr_outliers(pd.Series(np.arange(1.0, 20.0))).empty


def test_yearly_summary(series):
    out = yearly_summary(series)
    assert list(out.index) == [2020, 2021, 2022]
    assert out.loc[2020, "mean"] == 6.5          # trung bình của 1..12
    assert out.loc[2022, "max"] == 36.0


def test_monthly_summary_has_12_rows(series):
    out = monthly_summary(series)
    assert list(out.index) == list(range(1, 13))
    assert out.loc[1, "mean"] == 13.0            # (1 + 13 + 25) / 3
    assert out.loc[12, "max"] == 36.0
    assert {"mean", "median", "std", "q1", "q3", "min", "max", "iqr"} <= set(out.columns)
    assert np.allclose(out["iqr"], out["q3"] - out["q1"])


def test_monthly_profile_by_period(series):
    out = monthly_profile_by_period(series, [(2020, 2020), (2021, 2022)])
    assert list(out.columns) == ["2020-2020", "2021-2022"]
    assert out.loc[1, "2020-2020"] == 1.0
    assert out.loc[1, "2021-2022"] == 19.0       # (13 + 25) / 2
