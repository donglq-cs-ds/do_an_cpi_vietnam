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
from core.experiments import candidates, experiment, scores, supplementary
from core.forecasting import MODELS, run_demo
from core.leakage import published
from cpi_forecast.evaluation import mae, rmse
from cpi_forecast.ml_models import candidate_grid


class DashboardChecks(unittest.TestCase):
    def test_sample(self):
        df = dataset()
        self.assertEqual(len(df), 250)
        self.assertEqual(tuple(map(len, split_data())), (168, 36, 46))
        for bad in [df.iloc[::-1], df.drop(df.index[1]), pd.concat([df, df.tail(1)])]:
            with self.assertRaises(ValueError):
                validate_dataset(bad)
        missing = df.copy()
        missing.loc[missing.index[0], "cpi_pct"] = np.nan
        with self.assertRaises(ValueError):
            validate_dataset(missing)

    def test_horizons(self):
        for phase, expected in [("validation", [36, 34, 31]), ("test", [46, 44, 41])]:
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
        self.assertEqual(len(grid), 60)
        stat = experiment("validation")
        self.assertEqual(set(stat.model), set(candidates()))
        saved = table("03a_diem_validation").set_index("model")
        self.assertEqual(len(saved), 14)
        r = scores(stat, 1)["corr"]
        ml = table("05_validation_scores")
        ml_r = ml[ml.horizon == 1].set_index("model")["corr"]
        for h in HORIZONS:
            s = scores(stat, h)
            for metric in ("RMSE", "MAE"):
                np.testing.assert_allclose(s[metric], saved.loc[s.index, f"{metric} h={h}"], atol=.000501)
            winner = s.loc[r > 0, "RMSE"].idxmin()
            self.assertEqual(winner, stat_lock()[h]["model"])
            self.assertAlmostEqual(s.at[winner, "RMSE"], stat_lock()[h]["val_RMSE"], places=4)
            for f in FAMILIES:
                lock = ml_lock()[f"{f}_{h}"]
                pool = [k for k, v in grid.items() if v["family"] == f]
                eligible = [k for k in pool if ml_r[k] > 0]
                sub = ml[(ml.horizon == h) & ml.model.isin(eligible or pool)]
                self.assertEqual(sub.sort_values(["RMSE", "model"]).iloc[0].model, lock["model"])
                self.assertEqual(grid[lock["model"]], lock["spec"])

    def test_published_scores(self):
        reference = {"Naive": [.451319, .612397, .522520], "SNaive": [.496050, .497896, .484778],
                     "AR(1)(w=36)": [.386082, .389576, .386011], "Ridge": [.346343, .371003, .358822],
                     "SVR": [.358322, .381802, .382931], "RF": [.345669, .375214, .383284]}
        for phase in ("validation", "test"):
            ml = experiment(phase, ml=True)
            saved = table(f"05_{phase}_scores")
            for h in HORIZONS:
                s = scores(ml, h)
                cols = ["RMSE", "MAE", "corr", "std_pred", "n"]
                official = saved[saved.horizon == h].set_index("model")
                np.testing.assert_allclose(s[cols], official.loc[s.index, cols], atol=1e-12, rtol=0)
                if phase == "test":
                    stat = scores(experiment("test"), h)
                    np.testing.assert_allclose(stat[cols], s.loc[stat.index, cols], atol=1e-12, rtol=0)
                    for name, values in reference.items():
                        self.assertAlmostEqual(s.at[name, "RMSE"], values[HORIZONS.index(h)], places=6)

    def test_leakage(self):
        d = artifact("04_leakage_forecasts")
        self.assertEqual(len(d), 46)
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
        self.assertTrue(run_demo(y.iloc[:35], 1, ["AR(1)"])[0].empty)
        self.assertTrue(run_demo(y.iloc[:59], 1, ["Ridge"])[0].empty)
        self.assertTrue(run_demo(y.iloc[:119], 1, ["SVR", "RF"])[0].empty)
        fc = experiment("test", ml=True)
        for h in HORIZONS:
            history = y.iloc[:204]
            paths, configs, messages = run_demo(history, h, MODELS)
            self.assertFalse(messages)
            ref = fc[(fc.origin_date == history.index[-1]) & (fc.horizon == h)].set_index("model")
            for name in MODELS:
                key = stat_lock()[h]["model"] if name == "AR(1)" else name
                self.assertAlmostEqual(paths[name].iloc[-1], ref.at[key, "y_pred"], places=10)
            for f in FAMILIES:
                self.assertEqual(configs.set_index("model").at[f, "Cấu hình áp dụng"], ml_lock()[f"{f}_{h}"]["model"])
        future, _, _ = run_demo(y, 6, MODELS)
        self.assertEqual(future.shape, (6, 6))
        self.assertTrue(future.index.equals(pd.date_range("2026-11", "2027-04", freq="MS")))
        self.assertTrue(np.isfinite(future).all().all())

    def test_supplementary_is_separate(self):
        before = experiment("test")
        additional = supplementary(dataset().cpi_pct, 204, "MA(24)", 3, False)
        self.assertEqual(len(additional), 44)
        self.assertFalse(before.model.isin(additional.model).any())
        pd.testing.assert_frame_equal(before, experiment("test"))

    def test_common_target_months(self):
        fc = experiment("validation")
        months = pd.date_range("2020-06", "2022-12", freq="MS")
        common = fc[fc.target_date.isin(months)]
        self.assertEqual(len(months), 31)
        self.assertTrue(common.groupby(["model", "horizon"]).target_date.nunique().eq(31).all())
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
                gains = rows.gain_vs_AR_pct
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
