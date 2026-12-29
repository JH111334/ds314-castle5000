"""Đóng gói và kiểm tra dữ liệu theo danh sách SHA-256 cố định."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DS314_DATA_ROOT", "").strip() or ROOT / "data").expanduser().resolve()
MANIFEST = Path(__file__).with_name("data_manifest.json")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def entries():
    files = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name in files:
        path = DATA / name
        if not path.resolve().is_relative_to(DATA.resolve()) or path.is_symlink():
            raise ValueError(f"Đường dẫn không hợp lệ: {name}")
    return files


def check():
    expected = entries()
    bad = [key for key, sha in expected.items()
           if not (DATA / key).is_file() or digest(DATA / key) != sha]
    if bad:
        raise SystemExit(f"Thiếu hoặc sai {len(bad)}/{len(expected)} tệp, ví dụ {bad[0]}")
    print(f"Đủ {len(expected)} tệp dữ liệu, mã băm khớp.")


def pack(archive):
    check()
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as bundle:
        for name in entries():
            bundle.write(DATA / name, name)
    print(f"{archive.name}: {archive.stat().st_size / 1e6:.1f} MB")


def unpack(archive):
    expected = entries()
    DATA.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory(dir=DATA) as tmp:
        if len(bundle.namelist()) != len(expected) or set(bundle.namelist()) != set(expected):
            raise ValueError("Gói thiếu tệp, có tệp lạ hoặc trùng đường dẫn.")
        for name, sha in expected.items():
            path = Path(tmp) / name
            path.parent.mkdir(exist_ok=True, parents=True)
            with bundle.open(name) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if digest(path) != sha:
                raise ValueError(f"Sai SHA-256: {name}")
        for name, sha in expected.items():
            dest = DATA / name
            if dest.exists() and (not dest.is_file() or digest(dest) != sha):
                raise FileExistsError(f"Đã có bản khác của {name}. Chọn DS314_DATA_ROOT mới.")
        for name in expected:
            dest = DATA / name
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True, parents=True)
                (Path(tmp) / name).rename(dest)
    check()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("pack", "unpack"):
        commands.add_parser(name).add_argument("archive", type=Path)
    commands.add_parser("check")
    args = parser.parse_args()
    if args.command == "check":
        check()
    else:
        {"pack": pack, "unpack": unpack}[args.command](args.archive)


if __name__ == "__main__":
    main()
