"""Thiết kế cố định của 03a, 03b và 05. Các phép ước lượng nằm trong cpi_forecast."""
import pandas as pd
import streamlit as st

from core.data_loader import (HORIZONS, FAMILIES, artifact, check_forecasts, ml_lock,
                              require, split_data, stat_lock, table)
from cpi_forecast.evaluation import (compare_models, forecast_tracking_stats, rolling_origin,
                                     summarize_forecasts)
from cpi_forecast.models import get_model

BENCH = ["Naive", "SNaive"]
STAT_FILES = {"validation": "03a_validation_forecasts", "test": "03b_test_forecasts"}


def candidates():
    specs = {"Naive": ("naive", {}), "SNaive": ("snaive", {"m": 12})}
    for label, family, params in [
        ("MA({})", "ma", {}), ("SES(w={})", "ses", {}),
        ("TSLM_pure(w={})", "tslm", {}),
        ("TSLM_seas(w={})", "tslm", {"seasonal_months": (1, 2)}),
        ("AR(1)(w={})", "ar", {"lags": (1,)}),
        ("AR(1,12)(w={})", "ar", {"lags": (1, 12)}),
    ]:
        for w in (36, 60, 120, None):
            tag = "Expanding" if w is None else w
            specs[label.format(tag)] = family, dict(params, window=w)
    return specs


def baselines(h):
    return BENCH + [stat_lock()[h]["model"]]


def locked_models():
    lock = stat_lock()
    return list(dict.fromkeys(BENCH + [lock[h]["model"] for h in HORIZONS]))


def functions(names):
    specs = candidates()
    return {n: get_model(specs[n][0], **specs[n][1])[0] for n in names}


def recreate_statistics():
    train, val, test = split_data()
    dev = pd.concat([train, val])
    names = list(candidates())
    require(names == table("03a_diem_validation").model.tolist(), "Lưới không khớp notebook 03a.")
    official = locked_models()
    for phase, y, first, target, models in [
        ("validation", dev, len(train), val, names),
        ("test", pd.concat([dev, test]), len(dev), test, official),
    ]:
        _, fc = compare_models(y, functions(models), first_origin=first, end=len(y), horizons=HORIZONS)
        fc = fc[fc.horizon.isin(HORIZONS)]
        check_forecasts(fc, target, models)
        yield STAT_FILES[phase], fc


@st.cache_data(show_spinner=False)
def scores(fc, h):
    summary = summarize_forecasts(fc, horizons=(h,)).droplevel("horizon")
    return summary[["RMSE", "MAE", "n"]].join(forecast_tracking_stats(fc, h)[["corr", "std_pred"]])


@st.cache_data(show_spinner=False)
def _checked(fc, target, names):
    check_forecasts(fc, target, names)
    return fc


def ml_validation_tracking(published, h):
    """Đánh giá một bước của từng cấu hình đang so sánh tại kỳ hạn h."""
    one_step = published[published.horizon == 1].set_index("model")
    # Trong 05, nhãn Thống kê chỉ một cấu hình khác nhau ở mỗi h.
    # Lấy cả r, độ lệch chuẩn và sai số một bước của đúng cấu hình từ 03a.
    name = stat_lock()[h]["model"]
    fields = ["RMSE", "MAE", "corr", "std_pred", "n"]
    one_step.loc["Thống kê", fields] = scores(experiment("validation"), 1).loc[name, fields]
    return one_step


def experiment(phase, ml=False):
    _, val, test = split_data()
    target = val if phase == "validation" else test
    if ml:
        published = table(f"05_{phase}_scores")
        fc = table(f"05_{phase}_forecasts")
        names = published.model.unique().tolist()
        for h, config in stat_lock().items():
            stat = fc.loc[(fc.model == "Thống kê") & (fc.horizon == h), "configuration"]
            require(not stat.empty and stat.eq(config["model"]).all(),
                    f"Mốc thống kê của 05 khác khóa 03a ở h={h}.")
        if phase == "test":
            lock = ml_lock()
            for f in FAMILIES:
                for h in HORIZONS:
                    cfg = fc.loc[(fc.model == f) & (fc.horizon == h), "configuration"]
                    require(cfg.eq(lock[f"{f}_{h}"]["model"]).all(), "Cấu hình Test khác khóa học máy.")
    else:
        fc = artifact(STAT_FILES[phase])
        names = list(candidates()) if phase == "validation" else locked_models()
    return _checked(fc, target, names)


@st.cache_data(show_spinner=False)
def train_errors(train, name):
    return rolling_origin(train, functions([name])[name], first_origin=120, max_h=1).set_index("target_date").error


@st.cache_data(show_spinner=False, max_entries=80)
def supplementary(y, first, name, h, ml):
    if ml:
        from cpi_forecast.ml_models import candidate_grid, get_ml_model
        fn = get_ml_model(candidate_grid()[name], first_month=y.index[0].month)
    else:
        fn = functions([name])[name]
    fc = rolling_origin(y, fn, first_origin=first, max_h=h)
    result = fc[fc.horizon == h].assign(model=name)
    check_forecasts(result, y.iloc[first:], [name], (h,))
    return result
