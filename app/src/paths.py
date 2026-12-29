"""Vị trí dữ liệu dùng chung. Đặt DS314_DATA_ROOT nếu để dữ liệu ngoài thư mục data/."""

import os
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_ROOT.parent


def resolve_data_root() -> Path:
    """Kiểm tra đường dẫn trước khi mở dữ liệu."""
    raw = os.environ.get("DS314_DATA_ROOT", "").strip()
    if not raw:
        return REPO_ROOT / "data"
    root = Path(raw).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise NotADirectoryError(root)
    return root


DATA_ROOT = resolve_data_root()
INDEX_ASSETS = DATA_ROOT / "index_assets"
