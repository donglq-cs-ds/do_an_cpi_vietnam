import numpy as np
import pandas as pd
import pytest

from cpi_forecast.evaluation import (
    best_by_horizon,
    compare_models,
    mae,
    mape,
    pivot_metric,
    rmse,
    rolling_origin,
    summarize_horizons,
)
from cpi_forecast.models import get_model


@pytest.fixture
def y():
    idx = pd.date_range("2015-01-01", periods=30, freq="MS")
    return pd.Series(np.arange(1.0, 31.0), index=idx)


# --------------------------------------------------------------------- thước đo
def test_mae_known_value():
    assert mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)


def test_rmse_known_value():
    # sai số 0, 0, 2 -> sqrt((0 + 0 + 4) / 3)
    assert rmse([1, 2, 3], [1, 2, 5]) == pytest.approx(np.sqrt(4 / 3))


def test_rmse_penalises_big_errors_more_than_mae():
    # cùng MAE = 1 nhưng một cú lệch lớn làm RMSE cao hơn
    even, spiky = ([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 4.0])
    zeros = [0.0] * 4
    assert mae(even, zeros) == pytest.approx(mae(spiky, zeros))
    assert rmse(spiky, zeros) > rmse(even, zeros)
    assert rmse(even, zeros) == pytest.approx(1.0) and rmse(spiky, zeros) == pytest.approx(2.0)


def test_mape_known_value():
    assert mape([100, 200], [110, 180]) == pytest.approx(10.0)


def test_mape_zero_raise_by_default():
    with pytest.raises(ValueError):
        mape([0.0, 1.0], [0.5, 1.0])


def test_mape_zero_skip_drops_zero_months():
    assert mape([0.0, 100.0], [5.0, 110.0], zero="skip") == pytest.approx(10.0)


def test_mape_all_zero_returns_nan_when_skipping():
    assert np.isnan(mape([0.0, 0.0], [1.0, 1.0], zero="skip"))


def test_mape_bad_option():
    with pytest.raises(ValueError):
        mape([1.0], [1.0], zero="khac")


def test_mape_explodes_near_zero():
    # minh họa vì sao MAPE không hợp với cpi_pct: giá trị thực 0,01 và sai số 0,3 -> 3000%
    assert mape([0.01], [0.31]) == pytest.approx(3000.0)


# --------------------------------------------------------------- rolling_origin
def test_rolling_origin_row_count_and_horizons(y):
    fc = rolling_origin(y, get_model("naive")[0], first_origin=10, end=15, max_h=3)
    # origin 10,11,12 có đủ 3 bước; origin 13 có 2; origin 14 có 1
    assert len(fc) == 3 + 3 + 3 + 2 + 1
    assert fc.groupby("horizon").size().to_dict() == {1: 5, 2: 4, 3: 3}


def test_rolling_origin_never_targets_beyond_end(y):
    fc = rolling_origin(y, get_model("naive")[0], first_origin=10, end=15, max_h=6)
    assert fc["target_date"].max() == y.index[14]
    assert fc["target_date"].min() == y.index[10]


def test_rolling_origin_naive_values(y):
    fc = rolling_origin(y, get_model("naive")[0], first_origin=10, end=14, max_h=2)
    first = fc.iloc[0]
    assert first["origin_date"] == y.index[9]
    assert first["y_pred"] == y.iloc[9]          # Naive = giá trị cuối của lịch sử
    assert first["y_true"] == y.iloc[10]
    assert first["error"] == first["y_true"] - first["y_pred"]


def test_rolling_origin_history_never_contains_target(y):
    seen = []

    def spy(history, h):
        seen.append(len(history))
        return np.zeros(h)

    rolling_origin(y, spy, first_origin=10, end=14, max_h=2)
    assert seen == [10, 11, 12, 13]              # lịch sử dài đúng bằng vị trí điểm gốc


def test_rolling_origin_fixed_window(y):
    seen = []

    def spy(history, h):
        seen.append(len(history))
        return np.zeros(h)

    rolling_origin(y, spy, first_origin=10, end=14, max_h=1, window=5)
    assert seen == [5, 5, 5, 5]


def test_rolling_origin_step(y):
    fc = rolling_origin(y, get_model("naive")[0], first_origin=10, end=20, max_h=1, step=3)
    assert fc["origin_date"].tolist() == [y.index[9], y.index[12], y.index[15], y.index[18]]


def test_rolling_origin_rejects_bad_arguments(y):
    fn = get_model("naive")[0]
    with pytest.raises(ValueError):
        rolling_origin(y, fn, first_origin=0)
    with pytest.raises(ValueError):
        rolling_origin(y, fn, first_origin=10, end=10)
    with pytest.raises(ValueError):
        rolling_origin(y, fn, first_origin=10, end=99)
    with pytest.raises(TypeError):
        rolling_origin(y.to_numpy(), fn, first_origin=10)


def test_rolling_origin_checks_model_output_length(y):
    with pytest.raises(ValueError):
        rolling_origin(y, lambda h_, k: np.zeros(1), first_origin=10, end=14, max_h=3)


# ---------------------------------------------------------- summarize_horizons
def _fc():
    rows = []
    for h, errs in {1: [1.0, 1.0, 1.0], 2: [2.0, 2.0], 3: [6.0]}.items():
        for e in errs:
            rows.append({"horizon": h, "y_true": 10.0 + e, "y_pred": 10.0, "error": e})
    return pd.DataFrame(rows)


def test_summarize_point_mode():
    s = summarize_horizons(_fc(), (1, 2, 3), mode="point")
    assert s["MAE"].tolist() == [1.0, 2.0, 6.0]
    assert s["n"].tolist() == [3, 2, 1]


def test_summarize_has_rmse_column():
    s = summarize_horizons(_fc(), (1, 2, 3), mode="point")
    assert list(s.columns) == ["RMSE", "MAE", "MAPE", "n"]
    # sai số đồng nhất theo từng tầm nên RMSE = MAE = |e|
    assert s["RMSE"].tolist() == pytest.approx([1.0, 2.0, 6.0])


def test_summarize_rmse_cumulative_mode():
    s = summarize_horizons(_fc(), (1, 2, 3), mode="cumulative")
    assert s.loc[2, "RMSE"] == pytest.approx(np.sqrt((3 * 1 + 2 * 4) / 5))
    assert s.loc[3, "RMSE"] > s.loc[3, "MAE"]


def test_summarize_cumulative_mode():
    s = summarize_horizons(_fc(), (1, 2, 3), mode="cumulative")
    assert s.loc[2, "MAE"] == pytest.approx((3 * 1 + 2 * 2) / 5)
    assert s.loc[3, "n"] == 6


def test_summarize_missing_horizon_gives_nan():
    s = summarize_horizons(_fc(), (1, 9))
    assert s.loc[9, "n"] == 0 and np.isnan(s.loc[9, "MAE"]) and np.isnan(s.loc[9, "RMSE"])


def test_summarize_bad_mode():
    with pytest.raises(ValueError):
        summarize_horizons(_fc(), mode="khac")


# -------------------------------------------------------------- compare_models
def test_compare_models_structure(y):
    models = {"Naive": get_model("naive")[0], "MA(3)": get_model("ma", window=3)[0]}
    summary, fc = compare_models(y, models, first_origin=15, end=25, horizons=(1, 3))
    assert summary.index.names == ["model", "horizon"]
    assert set(summary.index.get_level_values("model")) == {"Naive", "MA(3)"}
    assert set(fc["model"]) == {"Naive", "MA(3)"}
    assert fc["target_date"].max() == y.index[24]


def test_compare_models_same_origins_for_all_models(y):
    models = {"a": get_model("naive")[0], "b": get_model("ma", window=3)[0]}
    _, fc = compare_models(y, models, first_origin=15, end=25)
    cols = ["origin_date", "target_date"]
    a = fc[fc.model == "a"][cols].reset_index(drop=True)
    b = fc[fc.model == "b"][cols].reset_index(drop=True)
    assert a.equals(b)


def test_pivot_and_best_by_horizon(y):
    # Chuỗi tăng đều 1 đơn vị/tháng: OLS khớp hoàn hảo, Naive luôn sai ~h
    models = {"Naive": get_model("naive")[0], "OLS": get_model("tslm", seasonal_months=())[0]}
    summary, _ = compare_models(y, models, first_origin=15, end=25, horizons=(1, 3, 6))
    wide = pivot_metric(summary, "MAE")
    assert list(wide.index) == ["Naive", "OLS"] and list(wide.columns) == [1, 3, 6]
    assert (wide.loc["OLS"] < 1e-9).all()
    assert best_by_horizon(summary).tolist() == ["OLS", "OLS", "OLS"]
    assert best_by_horizon(summary, "MAE").tolist() == ["OLS", "OLS", "OLS"]


def test_default_metric_is_rmse(y):
    models = {"Naive": get_model("naive")[0], "OLS": get_model("tslm", seasonal_months=())[0]}
    summary, _ = compare_models(y, models, first_origin=15, end=25, horizons=(1, 3, 6))
    assert pivot_metric(summary).equals(pivot_metric(summary, "RMSE"))
    assert best_by_horizon(summary).equals(best_by_horizon(summary, "RMSE"))


# ------------------------------------------------------- summarize_forecasts
def test_summarize_forecasts_matches_compare_models(y):
    from cpi_forecast.evaluation import summarize_forecasts

    models = {"Naive": get_model("naive")[0], "MA(3)": get_model("ma", window=3)[0]}
    summary, fc = compare_models(y, models, first_origin=15, end=25)
    again = summarize_forecasts(fc)
    assert np.allclose(summary["MAE"], again["MAE"])
    assert np.allclose(summary["RMSE"], again["RMSE"])
    assert list(again.index.get_level_values("model").unique()) == ["Naive", "MA(3)"]   # giữ thứ tự


def test_summarize_forecasts_min_target_gives_same_targets_for_all_horizons(y):
    from cpi_forecast.evaluation import summarize_forecasts

    models = {"Naive": get_model("naive")[0]}
    _, fc = compare_models(y, models, first_origin=15, end=25, horizons=(1, 3, 6))
    full = summarize_forecasts(fc)
    common = summarize_forecasts(fc, min_target=y.index[15 + 5])      # tháng đích đầu tiên của tầm 6
    assert full["n"].tolist() == [10, 8, 5]
    assert common["n"].tolist() == [5, 5, 5]


# ------------------------------------------------------ forecast_tracking_stats
def test_tracking_stats_flat_forecast_has_zero_std():
    from cpi_forecast.evaluation import forecast_tracking_stats

    fc = pd.DataFrame({
        "model": ["flat"] * 4 + ["perfect"] * 4,
        "horizon": [1] * 8,
        "target_date": pd.date_range("2020-01-01", periods=4, freq="MS").tolist() * 2,
        "y_true": [1.0, 2.0, 3.0, 4.0] * 2,
        "y_pred": [2.5] * 4 + [1.0, 2.0, 3.0, 4.0],
    })
    t = forecast_tracking_stats(fc)
    assert t.loc["flat", "std_pred"] == 0 and np.isnan(t.loc["flat", "corr"])
    assert t.loc["perfect", "corr"] == pytest.approx(1.0)
    assert t.loc["flat", "mean_pred"] == 2.5 and t.loc["flat", "mean_true"] == 2.5


def test_tracking_stats_filters_horizon_and_min_target():
    from cpi_forecast.evaluation import forecast_tracking_stats

    fc = pd.DataFrame({
        "model": ["m"] * 6,
        "horizon": [1, 1, 1, 3, 3, 3],
        "target_date": pd.date_range("2020-01-01", periods=3, freq="MS").tolist() * 2,
        "y_true": [1.0, 2.0, 3.0, 9.0, 9.0, 9.0],
        "y_pred": [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
    })
    assert forecast_tracking_stats(fc, horizon=1).loc["m", "mean_true"] == 2.0
    assert forecast_tracking_stats(fc, horizon=1, min_target="2020-02-01").loc["m", "mean_true"] == 2.5
