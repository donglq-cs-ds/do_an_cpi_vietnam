"""Đọc trực tiếp các tệp nghiên cứu. Không ghi vào data/ hoặc reports/."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import streamlit as st

from core import ARTIFACTS, DATA, ROOT, TABLES
from cpi_forecast.data import load_clean_cpi, load_imf, validate_cpi, to_index, to_pct_change
from cpi_forecast.split import Split, verify_split

HORIZONS = (1, 3, 6)
SIZES = {"train": 252, "val": 60, "test": 58}
IMF = ROOT / "data" / "raw" / "cpi_1996_2005_imf.csv"
FAMILIES = ("Ridge", "SVR", "RF")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_dataset(df):
    validate_cpi(df.reset_index(), expected_rows=sum(SIZES.values()))
    require(df.index.equals(pd.date_range("1996-01", "2026-10", freq="MS")),
            "Tháng phải liên tục, tăng dần từ 01/1996 đến 10/2026.")
    require(np.isfinite(df.to_numpy(dtype=float)).all(), "Dữ liệu có ô thiếu hoặc không hữu hạn.")
    require((df.year == df.index.year).all() and (df.month == df.index.month).all(),
            "Năm hoặc tháng không khớp với cột ngày.")
    imf = load_imf(IMF)
    imf_dates = pd.to_datetime(dict(year=imf["year"], month=imf["month"], day=1))
    imf_prev = pd.Series(imf["cpi_prev100"].to_numpy(), index=imf_dates)
    require(np.allclose(df.loc[imf_dates, "cpi_prev100"], imf_prev.round(2), atol=1e-12, rtol=0),
            "Giai đoạn 1996–2005 không khớp dữ liệu gốc IMF sau khi làm tròn.")
    raw_prev = df["cpi_prev100"].astype(float).copy()
    raw_prev.loc[imf_dates] = imf_prev
    require(np.allclose(df.cpi_pct, to_pct_change(raw_prev), atol=1e-12, rtol=0) and
            np.allclose(df.cpi_index, to_index(raw_prev), atol=1e-12, rtol=0),
            "Hai biến CPI không khớp với chỉ số gốc.")


@st.cache_data(show_spinner=False, max_entries=2)
def _dataset(stamp):
    try:
        df = load_clean_cpi(DATA / "cpi_vietnam_clean.csv")
    except ValueError as exc:
        raise ValueError("Kiểm tra cột ngày, thứ tự, tháng trùng hoặc thiếu trong bảng CPI.") from exc
    validate_dataset(df)
    return df


def dataset():
    return _dataset(((DATA / "cpi_vietnam_clean.csv").stat().st_mtime_ns, IMF.stat().st_mtime_ns))


@st.cache_data(show_spinner=False)
def _csv(path, stamp):
    df = pd.read_csv(path, encoding="utf-8-sig")
    for col in ("date", "origin_date", "target_date"):
        if col in df and path.name != "02_thong_ke_theo_thang.csv":
            df[col] = pd.to_datetime(df[col], format="%Y-%m-%d")
    return df


def table(name, folder=TABLES):
    path = folder / f"{name}.csv"
    return _csv(path, path.stat().st_mtime_ns)


def split_data():
    parts = Split(*(table(key, DATA).set_index("date").cpi_pct for key in SIZES))
    require(tuple(map(len, parts)) == tuple(SIZES.values()), "Kích thước tập phải là 252 / 60 / 58.")
    verify_split(parts)
    require(pd.concat(parts).equals(dataset().cpi_pct), "Các tập đã lưu không khớp với chuỗi CPI sạch.")
    return parts


def read_json(name):
    return json.loads((TABLES / f"{name}.json").read_text(encoding="utf-8-sig"))


def stat_lock():
    raw = (TABLES / "03a_mo_hinh_da_chot.json").read_bytes()
    saved = json.loads(raw)
    # 03b ghi mã băm trên Windows. Git có thể đổi CRLF thành LF khi checkout.
    digest = sha256(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()[:16]
    result = read_json("03b_ket_qua_cuoi_cung")
    require(set(saved) == set(map(str, HORIZONS)), "Thiếu kỳ hạn trong khóa thống kê.")
    for h in HORIZONS:
        cfg = saved[str(h)]
        require({"model", "key", "params", "beats_benchmarks", "val_corr_h1"}.issubset(cfg),
                f"Thiếu trường thông tin trong khóa thống kê ở h={h}.")
        tested = result[str(h)]
        require(tested["spec_sha256_16"] == digest
                and all(tested[key] == cfg[key] for key in ("model", "key", "params")),
                f"Khóa 03a không khớp kết quả Test 03b ở h={h}.")
        require(cfg["beats_benchmarks"] and cfg["val_corr_h1"] > 0,
                f"Cấu hình khóa h={h} không thỏa điều kiện chọn.")
    return {h: saved[str(h)] for h in HORIZONS}


def ml_lock():
    raw = (TABLES / "05_ml_locked.json").read_bytes()
    digest = (TABLES / "05_ml_locked.sha256").read_text().strip()
    require(sha256(raw).hexdigest() == digest, "Mã SHA-256 của khóa học máy không khớp.")
    lock = json.loads(raw)
    require(set(lock) == {f"{f}_{h}" for h in HORIZONS for f in FAMILIES},
            "Khóa học máy phải có đủ chín cặp thuật toán và kỳ hạn.")
    return lock


def check_forecasts(fc, target, names, horizons=HORIZONS):
    """Kiểm tra cả tháng gốc, tháng đích, biến thực tế và số phép dự báo mỗi nhóm."""
    require(fc[["model", "horizon"]].notna().all().all(), "Thiếu mô hình hoặc kỳ hạn.")
    groups = fc.groupby(["model", "horizon"], sort=False)
    require(set(groups.groups) == {(n, h) for n in names for h in horizons},
            "Thiếu hoặc thừa cấu hình hay kỳ hạn trong bảng dự báo.")
    require(np.isfinite(fc[["y_true", "y_pred", "error"]]).all().all(),
            "Bảng dự báo có giá trị thiếu hoặc không hữu hạn.")
    for (name, h), g in groups:
        expected = target.iloc[h-1:]
        require(pd.DatetimeIndex(g.target_date).equals(expected.index)
                and (g.origin_date + pd.offsets.MonthBegin(int(h))).equals(g.target_date)
                and np.allclose(g.y_true, expected, atol=1e-12, rtol=0)
                and np.allclose(g.y_true - g.y_pred, g.error, atol=1e-12, rtol=0),
                f"Sai tháng, số dự báo hoặc giá trị đối chiếu của {name}, h={h}.")


def artifact(name):
    df = table(name, ARTIFACTS)
    if name == "04_leakage_forecasts":
        test = split_data().test
        require(pd.DatetimeIndex(df["target_date"]).equals(test.index)
                and np.allclose(df["y_true"], test, atol=1e-12, rtol=0)
                and df["horizon"].eq(1).all(),
                "Bảng rò rỉ đã cũ hoặc không khớp tập Test.")
    return df
