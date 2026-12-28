"""Các bộ chuyển đổi dữ liệu và mô hình của đồ án."""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
DATA = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"
ARTIFACTS = APP / "artifacts"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
