"""Chạy dashboard từ đường dẫn cũ."""
import runpy
import sys
from pathlib import Path

dashboard = Path(__file__).resolve().parents[1] / "dashboard_codex"
if str(dashboard) not in sys.path:
    sys.path.insert(0, str(dashboard))
runpy.run_path(str(dashboard / "streamlit_app.py"))
