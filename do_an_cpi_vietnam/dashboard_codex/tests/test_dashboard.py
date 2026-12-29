"""Đối chiếu số liệu và kiểm tra ranh giới thời gian, không chạy lại lưới học máy."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.charts import bar, tracking_scatter
from components.tables import display_model
from core.data_loader import (FAMILIES, HORIZONS, artifact, check_forecasts, dataset,
                              ml_lock, split_data, stat_lock, table, validate_dataset)
from core.experiments import candidates, experiment, ml_validation_tracking, scores, supplementary, train_errors
from core.forecasting import MODELS, run_demo
from core.leakage import published
from cpi_forecast.diagnostics import residual_report
from cpi_forecast.evaluation import mae, rmse
from cpi_forecast.ml_models import candidate_grid


class DashboardChecks(unittest.TestCase):
    def test_sample(self):
        df = dataset()
        self.assertEqual(len(df), 370)
        self.assertEqual(tuple(map(len, split_data())), (252, 60, 58))
        for bad in [df.iloc[::-1], df.drop(df.index[1]), pd.concat([df, df.tail(1)])]:
            with self.assertRaises(ValueError):
                validate_dataset(bad)
        missing = df.copy()
        missing.loc[missing.index[0], "cpi_pct"] = np.nan
        with self.assertRaises(ValueError):
            validate_dataset(missing)

    def test_horizons(self):
        for phase, expected in [("validation", [60, 58, 55]), ("test", [58, 56, 53])]:
            for ml in [False, True]:
                fc = experiment(phase, ml)
                n = fc.groupby(["model", "horizon"]).size().unstack()
                self.assertEqual(n.columns.tolist(), [1, 3, 6])
                self.assertTrue((n == expected).all().all())
        fc = experiment("test")
        fc.loc[fc.index[0], "origin_date"] = fc.target_date.iloc[0]
        with self.assertRaises(ValueError):
            check_forecasts(fc, split_data().test, fc.model.unique())

    def test_locks_and_validation(self):
        grid = candidate_grid()
        self.assertEqual(len(grid), 80)
        stat = experiment("validation")
        self.assertEqual(set(stat.model), set(candidates()))
        saved = table("03a_diem_validation").set_index("model")
        self.assertEqual(len(saved), 26)
        r = scores(stat, 1)["corr"]
        ml = table("05_validation_scores")
        ml_r = ml[ml.horizon == 1].set_index("model")["corr"]
        for h in HORIZONS:
            s = scores(stat, h)
            for metric in ("RMSE", "MAE"):
                np.testing.assert_allclose(s[metric], saved.loc[s.index, f"{metric} h={h}"], atol=1e-12, rtol=0)
            winner = s.loc[r > 0, "RMSE"].idxmin()
            self.assertEqual(winner, stat_lock()[h]["model"])
            self.assertLess(s.at[winner, "RMSE"], s.loc[["Naive", "SNaive"], "RMSE"].min())
            self.assertAlmostEqual(s.at[winner, "RMSE"], stat_lock()[h]["val_RMSE"], places=4)
            for f in FAMILIES:
                lock = ml_lock()[f"{f}_{h}"]
                pool = [k for k, v in grid.items() if v["family"] == f]
                eligible = [k for k in pool if ml_r[k] > 0]
                sub = ml[(ml.horizon == h) & ml.model.isin(eligible or pool)]
                self.assertEqual(sub.sort_values(["RMSE", "model"]).iloc[0].model, lock["model"])
                self.assertEqual(grid[lock["model"]], lock["spec"])

    def test_published_scores(self):
        for phase in ("validation", "test"):
            ml = experiment(phase, ml=True)
            saved = table(f"05_{phase}_scores")
            for h in HORIZONS:
                s = scores(ml, h)
                cols = ["RMSE", "MAE", "corr", "std_pred", "n"]
                official = saved[saved.horizon == h].set_index("model")
                np.testing.assert_allclose(s[cols], official.loc[s.index, cols], atol=1e-12, rtol=0)
                # Dòng Thống kê trong 05 dùng cấu hình đã khóa riêng cho từng kỳ hạn.
                name = stat_lock()[h]["model"]
                stat = scores(experiment(phase), h)
                np.testing.assert_allclose(stat.loc[["Naive", "SNaive", name], cols],
                                           s.loc[["Naive", "SNaive", "Thống kê"], cols], atol=1e-12, rtol=0)
                if phase == "test":
                    gain = 100 * (1 - official.RMSE / official.at["Thống kê", "RMSE"])
                    np.testing.assert_allclose(gain, official.gain_vs_stat_pct, atol=1e-12, rtol=0)

    def test_ml_tracking_uses_one_step_of_selected_stat_model(self):
        saved = table("03a_diem_validation").set_index("model")
        published = table("05_validation_scores")
        for h, cfg in stat_lock().items():
            tracking = ml_validation_tracking(published, h)
            row = saved.loc[cfg["model"]]
            actual = tracking.loc["Thống kê", ["corr", "std_pred", "RMSE", "MAE"]]
            expected = row[["corr (h=1)", "std_pred (h=1)", "RMSE h=1", "MAE h=1"]]
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
            ml = published[published.horizon == 1].set_index("model").drop(index="Thống kê")
            pd.testing.assert_frame_equal(tracking.drop(index="Thống kê"), ml)

    def test_one_step_residuals(self):
        train = split_data().train
        frames = {"Validation": experiment("validation"), "Test": experiment("test")}
        for source in ("03a_chan_doan_phan_du", "03b_chan_doan_1_buoc"):
            for row in table(source).itertuples():
                phase = row.tap.split()[0]
                if phase == "Train":
                    errors = train_errors(train, row.model)
                    self.assertTrue(errors.index.equals(train.index[120:]))
                else:
                    fc = frames[phase]
                    errors = fc.loc[(fc.model == row.model) & (fc.horizon == 1), "error"]
                report = residual_report(errors)
                for key in ("n", "n_lag_exceed", "white_noise"):
                    self.assertEqual(report[key], getattr(row, key))
                for key in ("mean_p", "acf_bound", "lb_Q", "lb_p"):
                    self.assertAlmostEqual(report[key], getattr(row, key), delta=0.000500001)

    def test_leakage(self):
        d = artifact("04_leakage_forecasts")
        self.assertEqual(len(d), 58)
        self.assertTrue(pd.DatetimeIndex(d.target_date).equals(split_data().test.index))
        clean = experiment("test")
        h1 = clean[(clean.horizon == 1) & (clean.model == stat_lock()[1]["model"])]
        np.testing.assert_allclose(d[["y_true", "y_pred"]], h1[["y_true", "y_pred"]], atol=1e-12, rtol=0)
        self.assertTrue((d.origin_date + pd.offsets.MonthBegin() == d.target_date).all())
        pairs = {"Chuẩn": ("y_true", "y_pred"), "Chuẩn hóa toàn chuỗi": ("y_true", "scaled")}
        for w in (12, 24):
            pairs[f"Tâm w={w} · đích mượt"] = (f"smooth_{w}", f"center_{w}")
            pairs[f"Tâm w={w} · đích gốc"] = ("y_true", f"center_{w}")
        for w in (3, 5):
            pairs[f"Tâm w={w}"] = ("y_true", f"center_{w}")
            pairs[f"Quá khứ w={w}"] = ("y_true", f"past_{w}")
        saved = published()
        for name, (actual, pred) in pairs.items():
            self.assertAlmostEqual(rmse(d[actual], d[pred]), saved.at[name, "RMSE"], places=4)
            self.assertAlmostEqual(mae(d[actual], d[pred]), saved.at[name, "MAE"], places=4)

    def test_demo(self):
        y = dataset().cpi_pct
        self.assertTrue(run_demo(y, 1, [])[0].empty)
        paths, _, messages = run_demo(y.iloc[:1], 6, MODELS)
        self.assertEqual(paths.columns.tolist(), ["Naive"])
        self.assertEqual(len(messages), 5)
        self.assertTrue(run_demo(y.iloc[:11], 1, ["SNaive"])[0].empty)
        self.assertTrue(run_demo(y.iloc[:119], 1, ["Thống kê"])[0].empty)
        self.assertTrue(run_demo(y.iloc[:59], 1, ["Ridge"])[0].empty)
        self.assertTrue(run_demo(y.iloc[:119], 6, ["SVR"])[0].empty)
        fc = experiment("test", ml=True)
        for h in HORIZONS:
            history = y.iloc[:312]
            paths, configs, messages = run_demo(history, h, MODELS)
            self.assertFalse(messages)
            ref = fc[(fc.origin_date == history.index[-1]) & (fc.horizon == h)].set_index("model")
            for name in MODELS:
                self.assertAlmostEqual(paths[name].iloc[-1], ref.at[name, "y_pred"], places=10)
            for f in FAMILIES:
                self.assertEqual(configs.set_index("model").at[f, "Cấu hình áp dụng"], ml_lock()[f"{f}_{h}"]["model"])
        future, _, _ = run_demo(y, 6, MODELS)
        self.assertEqual(future.shape, (6, 6))
        self.assertTrue(future.index.equals(pd.date_range("2026-11", "2027-04", freq="MS")))
        self.assertTrue(np.isfinite(future).all().all())

    def test_supplementary_is_separate(self):
        before = experiment("test")
        additional = supplementary(dataset().cpi_pct, 312, "MA(Expanding)", 3, False)
        self.assertEqual(len(additional), 56)
        self.assertFalse(before.model.isin(additional.model).any())
        pd.testing.assert_frame_equal(before, experiment("test"))

    def test_common_target_months(self):
        fc = experiment("validation")
        months = pd.date_range("2017-06", "2021-12", freq="MS")
        common = fc[fc.target_date.isin(months)]
        self.assertEqual(len(months), 55)
        self.assertTrue(common.groupby(["model", "horizon"]).target_date.nunique().eq(55).all())
        for metric in ("RMSE", "MAE"):
            saved = table(f"03a_{metric.lower()}_cung_tap_thang_dich").set_index("model")
            for h in HORIZONS:
                actual = scores(common, h).loc[saved.index, metric]
                np.testing.assert_allclose(actual, saved[f"{metric} h={h}"], atol=1e-12, rtol=0)

    def test_tracking_scatter(self):
        val = split_data().val
        for ml in (False, True):
            summary = scores(experiment("validation", ml), 1)
            with patch("components.charts.show") as show, patch("components.charts.caption"):
                tracking_scatter(summary, val, "tracking")
            fig = show.call_args.args[0]
            horizontal, vertical = fig.layout.shapes
            self.assertEqual((horizontal.y0, horizontal.y1), (0, 0))
            self.assertEqual((vertical.x0, vertical.x1), (val.std(), val.std()))
            points = {name: (x, y, t.marker.symbol) for t in fig.data for name, x, y in zip(t.text, t.x, t.y)}
            self.assertEqual(len(points), len(summary))
            for name, row in summary.iterrows():
                self.assertEqual(points[display_model(name)], (row.std_pred, row["corr"],
                                 "circle" if row["corr"] > 0 else "diamond"))

    def test_signed_bars_and_reference(self):
        test = split_data().test
        saved = table("05_test_scores")
        with patch("components.charts.show") as show, patch("components.charts.st.markdown"):
            for h in HORIZONS:
                rows = saved[saved.horizon == h].set_index("model")
                gains = rows.gain_vs_stat_pct
                for subset in (gains, gains[gains < 0], gains[gains > 0], gains[gains == 0]):
                    bar(subset, "Giảm RMSE", "gain", "%", 2)
                    fig = show.call_args.args[0]
                    lo, hi = fig.layout.xaxis.range
                    np.testing.assert_allclose(fig.data[0].x, subset)
                    self.assertLessEqual(lo, min(0, subset.min()))
                    self.assertGreater(hi, max(0, subset.max()))
                ref = test.iloc[h-1:].std()
                bar(rows.loc[["SVR"], "std_pred"], "Độ lệch chuẩn", "std", reference=ref)
                fig = show.call_args.args[0]
                self.assertEqual(fig.layout.shapes[0].x0, ref)
                self.assertGreater(fig.layout.xaxis.range[1], ref)
