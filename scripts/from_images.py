"""Dựng danh mục, hộp người, trạng thái cửa và STRUCT từ ba lô ảnh."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

from data import DATA, ROOT, digest

BASE = DATA / "raw_rebuild"
SOURCES = BASE / "sources"
LEXICON = ROOT / "offline/struct/lexicon/kitchen_lexicon_v0.7.json"
SIZES = (1853, 1767, 1380)
sys.path.insert(0, str(ROOT / "offline/struct"))
from build_struct import add_places, build_row, load_people, load_places  # noqa: E402


def unpack(archive, target, expected):
    """Kiểm đủ tệp và mã băm trước khi đưa vào thư mục dữ liệu."""
    if target.is_symlink() or not target.resolve().is_relative_to(DATA.resolve()):
        raise ValueError("Đường dẫn đích không hợp lệ.")
    target.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=target) as tmp:
        if sorted(z.namelist()) != sorted(expected):
            raise ValueError("Sai danh sách tệp.")
        for name, sha in expected.items():
            dest = target / name
            if Path(name).name != name or dest.is_symlink():
                raise ValueError(name)
            path = Path(tmp) / name
            path.write_bytes(z.read(name))
            if digest(path) != sha:
                raise ValueError(f"Sai SHA-256 của {name}")
            if dest.exists() and digest(dest) != sha:
                raise FileExistsError(name)
        for name in expected:
            if not (target / name).exists():
                (Path(tmp) / name).rename(target / name)


def run(script, *args):
    subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)], check=True)


def save(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"{path.name} khác bản mới. Chọn DS314_DATA_ROOT trống.")
    else:
        path.write_bytes(data)


def inventory(images, source):
    """Ghép từng JPEG với hộp Florence đã lưu bằng tên và SHA-256."""
    result = {}
    for batch, size in enumerate(SIZES, 1):
        folder = images / f"Batch{batch}"
        entries = [p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"}]
        rows = (source / f"BBOX-BATCH{batch}.jsonl").read_text(encoding="utf8").splitlines()
        if len(entries) != size or len(rows) != size:
            raise ValueError(f"Batch{batch} cần {size} JPEG và {size} bản ghi.")
        for row in map(json.loads, rows):
            key = row["imageID"]
            frame = key.removeprefix("day1_Kitchen_")
            path = folder / (frame + ".jpg")
            if path.parent != folder or path.is_symlink() or key in result or digest(path) != row["image_sha256"]:
                raise ValueError(f"Ảnh trùng hoặc sai SHA-256: {key}")
            with Image.open(path) as pic:
                if pic.format != "JPEG" or pic.size != (1280, 720):
                    raise ValueError(key)
                pic.verify()
            result[key] = (path, row["image_sha256"])
        print(f"Batch{batch} khớp {size} ảnh.", flush=True)
    return result


def catalog(images, source, out):
    files = inventory(images, source)
    original = source / "metadata_sample.csv"
    with original.open(encoding="utf8", newline="") as stream:
        header, *rows = csv.reader(stream)
    if len(rows) != 5000 or {r[0] for r in rows} != files.keys():
        raise ValueError("Sai tập mã ảnh.")
    a, b = io.StringIO(newline=""), io.StringIO(newline="")
    writer, vector = csv.writer(a), csv.writer(b)
    writer.writerow([*header, "relative_path", "sha256", "bytes", "width", "height"])
    vector.writerow(["embedding_row", "batch", "clip_id", "keyframe_id", "filename", "relative_path"])
    for i, row in enumerate(rows):
        path, sha = files[row[0]]
        rel = path.relative_to(images).as_posix()
        writer.writerow([*row, f"images/{rel}", sha, path.stat().st_size, 1280, 720])
        vector.writerow([i, path.parent.name, *path.stem.split("_"), path.name, rel])
    for name, buf in (("catalog.csv", a), ("keyframe_map.csv", b)):
        payload = buf.getvalue().encode()
        if hashlib.sha256(payload).hexdigest() != CHECK["derived"][name]:
            raise ValueError(f"Sai thứ tự hoặc nội dung {name}")
        save(out / name, payload)
    for i, size in enumerate(SIZES, 1):
        path = out / f"batch{i}.jsonl"
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            dest = Path(tmp) / path.name
            run("offline/metadata/castle5000_prepare_manifest.py", "--root", images.parent,
                "--original", original, "--batch", i, "--output", dest, "--expected-rows", size)
            save(path, dest.read_bytes())


def structural(src, dest, fridge):
    """Tính lại người và cảnh. Đọc các vật đã được OWLv2 và SigLIP2 xác nhận."""
    places = load_places(json.loads(LEXICON.read_bytes()))
    cards = set((src / "exclude_testcard.txt").read_text().split())
    people, _ = load_people(src)
    if len(cards) != 50:
        raise ValueError("Thiếu bảng màu.")
    dest.mkdir(exist_ok=True)
    for i in range(1, 4):
        name = f"STRUCT-BATCH{i}.jsonl"
        built = []
        for line in (src / name).read_text(encoding="utf8").splitlines():
            old = json.loads(line)
            row = build_row(old["image"], [], people, {}, cards, fridge, saved_objects=old["objects"])
            row = add_places(row, places)
            for key in old.keys() - {"provenance"}:
                if old[key] != row[key]:
                    raise ValueError(f"Lệch {row['imageID']} tại {key}")
            row["provenance"] = {"objects": "saved_owlv2_siglip2", "people": "saved_florence2",
                                 "scene": "recomputed_from_jpeg"}
            built.append(json.dumps(row, ensure_ascii=False))
        save(dest / name, ("\n".join(built) + "\n").encode())
    print("Khớp người, cảnh và mô tả STRUCT trên 5.000 ảnh.")


def rebuild(out, crops):
    src = SOURCES
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        features, states = Path(tmp) / "features.jsonl", Path(tmp) / "fridge.json"
        run("offline/struct/fridge_state.py", "--images", DATA / "images", "--testcards",
            src / "exclude_testcard.txt", "--features", features, "--out", states)
        structural(src, out / "struct", json.loads(states.read_bytes()))
        save(out / "fridge.json", states.read_bytes())
        run("offline/metadata/rebuild_csv.py", src, out / "csv")
        merged = Path(tmp) / "merged.csv"
        run("offline/struct/merge_csv8.py", "--csv", *sorted((out / "csv").glob("METADATA-BATCH*.csv")),
            "--struct-dir", out / "struct", "--out", merged)
        if digest(merged) != CHECK["derived"]["merged.csv"]:
            raise ValueError("Lệch METADATA-ALL-LEXICON.csv")
        save(out / "merged.csv", merged.read_bytes())
        if crops:
            run("offline/people/crop_people_zones.py", "--images", DATA / "images", "--bbox",
                *sorted(src.glob("BBOX-BATCH*.jsonl")), "--lexicon", LEXICON, "--out", out / "crops",
                "--parts", "people")
            manifest = out / "crops/people_manifest.csv"
            if digest(manifest) != CHECK["derived"]["people_manifest.csv"]:
                raise ValueError("Sai danh mục ảnh cắt.")
            link = Path(tmp) / "people_link.csv"
            run("offline/people/link_crops.py", "--manifest", manifest, "--struct", out / "struct", "--out", link)
            if digest(link) != digest(src / "people_link.csv"):
                raise ValueError("Sai liên kết hộp người.")
            save(out / "people_link.csv", link.read_bytes())


CHECK = json.loads(Path(__file__).with_name("rebuild_manifest.json").read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="ds314_rebuild_inputs.zip")
    parser.add_argument("--bands", type=Path, help="ds314_people_bands.zip")
    parser.add_argument("--crops", action="store_true", help="Xuất 13.170 ảnh cắt riêng")
    parser.add_argument("--train", action="store_true", help="Huấn luyện K18 và K15")
    args = parser.parse_args()
    if args.archive:
        unpack(args.archive, SOURCES, CHECK["sources"])
    if args.bands:
        unpack(args.bands, BASE / "emb", CHECK["emb"])
    for section in (("sources", "emb") if args.train else ("sources",)):
        for name, sha in CHECK[section].items():
            path = BASE / section / name
            if path.is_symlink() or not path.is_file() or digest(path) != sha:
                parser.error(f"Thiếu hoặc sai {name}. Xem docs/FROM_IMAGES.md.")
    catalog(DATA / "images", SOURCES, BASE)
    save(DATA / "catalog.csv", (BASE / "catalog.csv").read_bytes())
    rebuild(BASE, args.crops)
    if args.train:
        run("offline/people/train_roster.py")
        run("offline/people/assemble_runtime.py")
    print("Hoàn tất. Đầu ra trong raw_rebuild/.")


if __name__ == "__main__":
    main()
