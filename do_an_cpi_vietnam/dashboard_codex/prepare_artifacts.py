"""Chuẩn bị ba bảng chi tiết tách biệt với dữ liệu nghiên cứu."""
from core import ARTIFACTS

if __name__ == "__main__":
    import logging
    import pandas as pd

    # Khi chạy độc lập, Streamlit dùng bộ nhớ đệm cục bộ.
    logging.getLogger("streamlit.runtime.caching.cache_data_api").disabled = True
    from core.data_loader import require, split_data
    from core.experiments import recreate_statistics
    from core.leakage import recreate_leakage

    frames = dict(recreate_statistics())
    leak = recreate_leakage()
    test = split_data().test
    require(pd.DatetimeIndex(leak["target_date"]).equals(test.index) and leak["horizon"].eq(1).all(),
            "Bảng rò rỉ không khớp tập Test.")
    frames["04_leakage_forecasts"] = leak
    ARTIFACTS.mkdir(exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(ARTIFACTS / f"{name}.csv", index=False, lineterminator="\n")
        print(f"{name}.csv   {len(frame)} dòng")
