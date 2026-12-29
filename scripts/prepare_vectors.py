"""Kiểm tra và giải nén vector ảnh cho giao diện."""

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

if __package__:
    from .data import DATA, digest
else:
    from data import DATA, digest

ARCHIVES = {
    "castle5000_cradiov4h_siglip2g": "e0855d2b704eecdeaec0b6e84a42ff2d2f428177545e4ce51fdda775434ca726",
    "castle5000_person_crops_cradiov4h_1536": "983b345a6479d4d2f1378f2bd46a56ae765e759c7a1e2e045b336ed2a313ed06",
    "castle5000_person_crops_siglip2_1152": "b2bad5e6e0ec2c6454f5422a33b4abba136d92073968417ae4f558e8363ce1ba",
    "castle5000_siglip2_naflex_cc24074": "b28c6e28be6996189fb15c62799f3b9ee37dfdc32cd07e12cf4900f0a43b6af6",
}

def verify(path: Path, expected: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {path.name}. Xem docs/RUN.md.")
    if digest(path) != expected:
        raise ValueError(f"Sai SHA-256 của {path.name}")


def publish(stage: Path, target: Path) -> None:
    """Giữ nguyên các tệp có sẵn và dừng nếu nội dung khác."""
    files = [p for p in stage.rglob("*") if p.is_file()]
    if not files:
        raise ValueError("Thư mục nguồn trống.")
    for path in files:
        dest = target / path.relative_to(stage)
        if dest.is_symlink() or not dest.resolve().is_relative_to(DATA.resolve()):
            raise ValueError(f"Đích không hợp lệ: {dest.name}")
        if dest.exists():
            verify(dest, digest(path))
    for path in files:
        dest = target / path.relative_to(stage)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.rename(dest)


def _extract(archive: Path, name: str, dest: Path) -> None:
    with zipfile.ZipFile(archive) as z:
        for entry in z.namelist():
            if not entry.startswith(name + "/") or ".." in entry or "\\" in entry:
                raise ValueError(archive.name)
        z.extractall(dest)


def prepare(source: Path, ui: str = "dual") -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        stage = Path(tmp)
        for name, expected in ARCHIVES.items():
            if ui == "contest" and "cradiov4h" not in name:
                continue
            archive = source / f"{name}.zip"
            verify(archive, expected)
            _extract(archive, name, stage / "vectors")
            print(f"Đã kiểm tra {archive.name}", flush=True)
        publish(stage, DATA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--ui", default="dual", choices=["contest", "dual"], help="Chuẩn bị vector giao diện.")
    args = parser.parse_args()
    prepare(args.source, args.ui)
