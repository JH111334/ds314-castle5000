"""Thư mục dữ liệu của nhánh người."""

import os
from pathlib import Path


def resolve_data_root() -> Path:
    """Kiểm tra đường dẫn trước khi mở dữ liệu."""
    raw = os.environ.get("DS314_DATA_ROOT", "").strip()
    if not raw:
        return Path(__file__).resolve().parents[2] / "data"
    root = Path(raw).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise NotADirectoryError(root)
    return root


DATA = resolve_data_root()
INDEX_ASSETS = DATA / "index_assets"
PEOPLE = DATA / "people"
