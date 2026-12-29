"""Kiểm tra vector từ thư mục chạy và đóng riêng từng gói."""

import argparse
import csv
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "castle5000_cradiov4h_siglip2g"
PERSON = {
    "castle5000_person_crops_cradiov4h_1536": 1536,
    "castle5000_person_crops_siglip2_1152": 1152,
}
REGIONS = {
    "regions9_depth": ("region_embeddings.npy", "regions.json"),
    "regions9_spatial": ("region_embeddings.npy", "regions.json"),
    "windows15_place": ("window_embeddings.npy", "windows.json"),
    "windows15_spatial": ("window_embeddings.npy", "windows.json"),
}


def verify(folder):
    if folder.name == IMAGE:
        sys.path.insert(0, str(ROOT / "app/src"))
        try:
            from kaggle_assets import verify_embed_dir
        finally:
            sys.path.pop(0)
        info = verify_embed_dir(folder)
        if info["dim"] != 1536 or info["rows"] != 5000 or len(info["region_sets"]) != 4:
            raise ValueError("Thiếu vector ảnh, vùng cắt hoặc vùng không gian.")
        return ["manifest.json", "global/embeddings.npy", "global/keyframe_map.csv"] + [
            f"{name}/{filename}" for name, files in REGIONS.items() for filename in files
        ]
    dim = PERSON[folder.name]
    matrix = folder / "emb/img_full.npy"
    manifest = folder / "emb/people_manifest_used.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    arr = np.load(matrix, mmap_mode="r", allow_pickle=False)
    if not count or arr.shape != (count, dim) or not np.isfinite(arr).all():
        raise ValueError(f"Sai ma trận {folder.name}")
    return ["emb/img_full.npy", "emb/people_manifest_used.csv"]


def _write_archive(source, name, members, path) -> str:
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for rel in members:
            f = source / name / rel
            if not f.resolve().is_relative_to((source / name).resolve()):
                raise ValueError(rel)
            z.write(f, f"{name}/{rel}")
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError(name)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(source, dest):
    inputs = {name: verify(source / name) for name in [IMAGE, *PERSON]}
    dest.mkdir(parents=True, exist_ok=True)
    if any((dest / f"{name}.zip").exists() for name in inputs):
        raise FileExistsError("Chọn thư mục mới để giữ nguyên các gói đã có.")
    hashes = {}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        for name, members in inputs.items():
            path = Path(tmp) / f"{name}.zip"
            hashes[path.name] = _write_archive(source, name, members, path)
        for filename in hashes:
            (Path(tmp) / filename).replace(dest / filename)
    print(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    pack(args.source, args.dest)
