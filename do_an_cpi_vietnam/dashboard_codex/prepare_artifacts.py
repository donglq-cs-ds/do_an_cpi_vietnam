"""Chuẩn bị ba bảng chi tiết tách biệt với dữ liệu nghiên cứu."""
from core import ARTIFACTS

if __name__ == "__main__":
    import logging

    # Khi chạy độc lập, Streamlit dùng bộ nhớ đệm cục bộ.
    logging.getLogger("streamlit.runtime.caching.cache_data_api").disabled = True
    from core.experiments import recreate_statistics
    from core.leakage import recreate_leakage

    frames = dict(recreate_statistics())
    frames["04_leakage_forecasts"] = recreate_leakage()
    ARTIFACTS.mkdir(exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(ARTIFACTS / f"{name}.csv", index=False, lineterminator="\n")
        print(f"{name}.csv   {len(frame)} dòng")
