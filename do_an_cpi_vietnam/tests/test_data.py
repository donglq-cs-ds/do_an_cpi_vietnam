from pathlib import Path

import pandas as pd
import pytest

from cpi_forecast.data import (
    build_clean_dataset,
    clean_cpi,
    standardize_extra,
    to_index,
    to_pct_change,
    validate_cpi,
    wide_to_long,
)

ROOT = Path(__file__).resolve().parents[1]
XLSX = ROOT / "data" / "raw" / "CPI_2006-2025.xlsx"
CSV = ROOT / "data" / "raw" / "cpi_2026_bo_sung.csv"
CLEAN = ROOT / "data" / "processed" / "cpi_vietnam_clean.csv"


# ---- dữ liệu mẫu nhỏ: 2 năm x 12 tháng, có dạng giống file Excel gốc ----
@pytest.fixture
def wide():
    return pd.DataFrame(
        {
            "thang_label": [f"Tháng {m}" for m in range(1, 13)],
            "2006": [101.2, 102.1, 99.5] + [100.0] * 9,
            "2007": [101.1, 102.2, 99.8] + [100.0] * 9,
        }
    )


@pytest.fixture
def extra():
    return pd.DataFrame(
        {
            "nam": [2008],
            "thang": [1],
            "cpi_so_voi_thang_truoc": [102.38],
            "nguon": ["http://x"],
            "ngay_tai": ["19/11/2026"],
        }
    )


# ------------------------------------------------------------------ wide_to_long
def test_wide_to_long_shape_and_columns(wide):
    out = wide_to_long(wide)
    assert out.shape == (24, 3)
    assert list(out.columns) == ["year", "month", "cpi_prev100"]


def test_wide_to_long_maps_values_correctly(wide):
    out = wide_to_long(wide)
    value = out[(out.year == 2007) & (out.month == 2)]["cpi_prev100"].iloc[0]
    assert value == 102.2


def test_wide_to_long_year_and_month_are_int(wide):
    out = wide_to_long(wide)
    assert pd.api.types.is_integer_dtype(out["year"])
    assert pd.api.types.is_integer_dtype(out["month"])


# --------------------------------------------------------------- standardize_extra
def test_standardize_extra_drops_source_columns(extra):
    out = standardize_extra(extra)
    assert list(out.columns) == ["year", "month", "cpi_prev100"]
    assert out.iloc[0].tolist() == [2008, 1, 102.38]


# ---------------------------------------------------------------------- clean_cpi
def test_clean_cpi_merges_sorts_and_creates_date(wide, extra):
    df = clean_cpi(wide, extra)          # 24 tháng của 2006–2007 + 1/2008 = 25 dòng
    assert len(df) == 25
    assert df["date"].is_monotonic_increasing
    assert df["date"].iloc[0] == pd.Timestamp("2006-01-01")
    assert df["date"].iloc[-1] == pd.Timestamp("2008-01-01")
    assert list(df.columns) == ["date", "year", "month", "cpi_prev100"]


def test_clean_cpi_detects_month_gap(wide, extra):
    extra_gap = extra.assign(thang=3)    # 3/2008 -> thiếu tháng 1 và 2/2008
    with pytest.raises(ValueError, match="Thiếu tháng"):
        clean_cpi(wide, extra_gap)


def test_clean_cpi_expected_rows(wide, extra):
    with pytest.raises(ValueError, match="Kỳ vọng"):
        clean_cpi(wide, extra, expected_rows=10)


# ------------------------------------------------------------------- validate_cpi
def _frame(dates, values):
    return pd.DataFrame({"date": pd.to_datetime(dates), "cpi_prev100": values})


def test_validate_accepts_good_data():
    validate_cpi(_frame(["2020-01-01", "2020-02-01", "2020-03-01"], [100.1, 100.2, 99.9]))


def test_validate_detects_missing_value():
    with pytest.raises(ValueError, match="thiếu"):
        validate_cpi(_frame(["2020-01-01", "2020-02-01"], [100.1, None]))


def test_validate_detects_duplicate_month():
    with pytest.raises(ValueError, match="trùng"):
        validate_cpi(_frame(["2020-01-01", "2020-01-01"], [100.1, 100.2]))


def test_validate_detects_skipped_month():
    with pytest.raises(ValueError, match="Thiếu tháng"):
        validate_cpi(_frame(["2020-01-01", "2020-03-01"], [100.1, 100.2]))


# ------------------------------------------------------------------ to_pct_change
def test_to_pct_change_examples_from_notebook():
    s = pd.Series([101.14, 101.23, 99.61])
    assert to_pct_change(s).tolist() == [1.14, 1.23, -0.39]


# ---------------------------------------------------------------------- to_index
def test_to_index_first_three_months_of_2006():
    s = pd.Series([101.2, 102.1, 99.5])
    assert to_index(s).tolist() == [101.2, 103.33, 102.81]


def test_to_index_custom_base():
    assert to_index(pd.Series([110.0]), base=50).iloc[0] == 55.0


# ----------------------------------------------- tích hợp với dữ liệu thật (nếu có)
@pytest.mark.skipif(not (XLSX.exists() and CSV.exists()), reason="chưa có dữ liệu gốc trong data/raw")
def test_real_data_has_370_clean_rows():
    df = build_clean_dataset(XLSX, CSV, expected_rows=370)
    assert df.shape == (370, 6)
    assert df["date"].min() == pd.Timestamp("1996-01-01")
    assert df.loc[0, ["cpi_prev100", "cpi_pct", "cpi_index"]].tolist() == [100.88, 0.88, 100.88]
    assert df.loc[119:120, "cpi_index"].tolist() == [149.91, 151.70]
    assert df["date"].max() == pd.Timestamp("2026-10-01")


@pytest.mark.skipif(
    not (XLSX.exists() and CSV.exists() and CLEAN.exists()),
    reason="chưa có đủ dữ liệu gốc / dữ liệu sạch",
)
def test_real_data_matches_saved_clean_csv():
    built = build_clean_dataset(XLSX, CSV)
    saved = pd.read_csv(CLEAN, parse_dates=["date"])
    pd.testing.assert_frame_equal(built, saved, check_dtype=False)


# ------------------------------------------------------------------ load_clean_cpi
def test_load_clean_cpi_sets_date_index(tmp_path):
    from cpi_forecast.data import load_clean_cpi

    p = tmp_path / "clean.csv"
    pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-02-01"],
            "year": [2020, 2020],
            "month": [1, 2],
            "cpi_prev100": [100.5, 100.2],
            "cpi_pct": [0.5, 0.2],
            "cpi_index": [100.5, 100.7],
        }
    ).to_csv(p, index=False)
    df = load_clean_cpi(p)
    assert isinstance(df.index, pd.DatetimeIndex) and df.index.name == "date"
    assert df.index.freqstr == "MS"
    assert df["cpi_pct"].tolist() == [0.5, 0.2]
