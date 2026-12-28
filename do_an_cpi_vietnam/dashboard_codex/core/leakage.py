"""Chỉ dùng cho đối chứng ở Chương 7."""
import pandas as pd

from core.data_loader import split_data, stat_lock, table
from core.experiments import functions
from cpi_forecast.leakage import run_global_scaling, run_lookahead_smoothing
from cpi_forecast.evaluation import rolling_origin


def recreate_leakage():
    train, val, test = split_data()
    y, first = pd.concat([train, val, test]), len(train) + len(val)
    name = stat_lock()[1]["model"]
    model = functions([name])
    clean = rolling_origin(y, model[name], first, max_h=1)
    _, scaled = run_global_scaling(y, model, first, horizons=(1,))
    frame = clean[["origin_date", "target_date", "horizon", "y_true", "y_pred"]].copy()
    frame["scaled"] = scaled.y_pred
    for w in (3, 5, 12, 24):
        _, center = run_lookahead_smoothing(y, model, w, first, (1,), eval_on="smoothed")
        frame[f"center_{w}"] = center.y_pred
        if w in (3, 5):
            _, past = run_lookahead_smoothing(y, model, w, first, (1,), eval_on="raw", centered=False)
            frame[f"past_{w}"] = past.y_pred
        else:
            frame[f"smooth_{w}"] = center.y_true
    return frame


def published():
    """Các bảng đã xuất có tiêu đề khác nhau cho ba kịch bản."""
    base = table("04_kb1_global_scaling").iloc[0]
    rows = {"Chuẩn": [base["RMSE chuẩn"], base["MAE chuẩn"], 0., 0.]}
    cols = ["RMSE rò rỉ", "MAE rò rỉ", "% giảm RMSE ảo", "% giảm MAE ảo"]
    rows["Chuẩn hóa toàn chuỗi"] = base[cols].tolist()
    for _, row in table("04_so_sanh_ro_ri").iterrows():
        for start, target in [(3, "mượt"), (7, "gốc")]:
            rows[f"Tâm {row.iloc[0]} · đích {target}"] = row.iloc[[start, start+2, start+1, start+3]].tolist()
    for _, row in table("04_kb3_cua_so_ngan").iterrows():
        w, method = row["Kịch bản"].split(", ")
        label = "Quá khứ" if method.startswith("chỉ") else "Tâm"
        rows[f"{label} {w}"] = row[cols].tolist()
    return pd.DataFrame.from_dict(rows, orient="index",
                                  columns=["RMSE", "MAE", "Giảm RMSE (%)", "Giảm MAE (%)"])
