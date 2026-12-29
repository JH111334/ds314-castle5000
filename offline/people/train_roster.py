"""Huấn luyện hai cấu hình trang phục từ ảnh cắt đã mã hóa."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from k18_fit import SAME_K15, SAME_K18, RosterFit, unit
from k18_labels import build_person_profiles_v2, load_clean_labels
from paths import DATA

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_vectors(folder, size):
    vectors = []
    for band in ("full", "upper", "lower"):
        x = np.load(folder / f"img_{band}.npy", allow_pickle=False)
        if x.shape != (size, 1152) or not np.allclose(np.linalg.norm(x.astype(np.float32), axis=1), 1, atol=0.002):
            raise ValueError(f"Sai kích thước hoặc chuẩn vector {band}.")
        vectors.append(unit(x))
    x = np.concatenate(vectors, axis=1) / np.sqrt(np.float32(3))
    x -= x.mean(0)
    idx = np.random.default_rng(0).choice(len(x), 4000, replace=False)
    _, s, vt = np.linalg.svd(x[idx], full_matrices=False)
    return vectors[0], unit(x @ vt[:256].T), float((s[:256] ** 2).sum() / (s ** 2).sum())


def inputs(src, emb, expected=13170):
    rows = table(emb / "people_manifest_used.csv")
    links = table(src / "people_link.csv")
    names = [r["crop"] for r in rows]
    if len(names) != expected or len(set(names)) != len(names) or names != [r["crop"] for r in links]:
        raise ValueError("Sai liên kết ảnh cắt.")
    frames = []
    for i in range(1, 4):
        with (src / f"STRUCT-BATCH{i}.jsonl").open(encoding="utf8") as stream:
            for r in map(json.loads, stream):
                frames.append((int(r["hour"]), int(r["frame"]), r["imageID"]))
    ids = {f[2] for f in frames}
    if len(frames) != 5000 or len(ids) != 5000 or any(r["imageID"] not in ids for r in rows):
        raise ValueError("Mã khung không khớp.")
    duplicate = np.array([r["duplicate"] == "True" for r in links])
    crops = defaultdict(list)
    for i, row in enumerate(rows):
        if not duplicate[i]:
            crops[row["imageID"]].append(i)
    full, x, variance = load_vectors(emb, len(rows))
    features = dict(X=x, e_full=full, man=rows, dup=duplicate, frames_sorted=sorted(frames),
                    box=np.array([[r[k] for k in ("x0", "y0", "x1", "y1")] for r in rows], np.float32),
                    hour=np.array([int(r["hour"]) for r in rows]), crops_by_iid=crops)
    return features, variance


def train(src, out, features, k, matches=None):
    labels = DATA / "people/labels"
    row_of = {r["crop"]: i for i, r in enumerate(features["man"])}
    negative = read(labels / "khong_phai_nguoi.json")["labels"]
    if matches is not None:
        if not set(matches.values()) <= row_of.keys() or len(set(matches.values())) != len(matches):
            raise ValueError("Sai ánh xạ ảnh cắt.")
        row_of = {old: row_of[new] for old, new in matches.items()}
        negative = {matches[c]: v for c, v in negative.items() if c in matches}
    reviewed = read(src / "duyet_lai_2811_full_219.json")["labels"]
    mapping = read(src / "duyet_lai_2811_k18_map.json")
    extra = read(src / "k18_p9_p12_labels.json")["labels"]
    if len(reviewed) != 219 or set(mapping) != set(reviewed) or len(extra) != 160:
        raise ValueError("Thiếu nhãn duyệt trang phục.")
    idx, ys, rejected = load_clean_labels(row_of, labels, reviewed, extra, mapping, use_k18=k == 18)
    if set(ys) != set(range(k)):
        raise ValueError("Sai tập lớp ngoại hình.")
    print(f"K{k} dùng {len(idx)} nhãn", flush=True)
    return RosterFit(
        "K18_v2" if k == 18 else "K15_clean", K=k, same_map=SAME_K18 if k == 18 else SAME_K15,
        lab_idx=idx, lab_y=ys, non_person_rows=rejected,
        neg_labels=negative,
        out_roster_path=out / f"roster_k{k}.jsonl", **features,
    ).fit()


def main():
    base = DATA / "raw_rebuild"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=base / "sources")
    parser.add_argument("--emb", type=Path, default=base / "emb")
    parser.add_argument("--out", type=Path, default=base / "trained")
    parser.add_argument("--matches", type=Path)
    args = parser.parse_args()
    if args.out.resolve() == (DATA / "index_assets").resolve():
        parser.error("Chọn thư mục riêng để giữ bản thi.")
    args.out.mkdir(parents=True, exist_ok=True)
    build_person_profiles_v2(args.sources / "person_profiles_k15.json", args.out / "profiles_k18.json", ROOT)
    mapping = read(args.matches) if args.matches else {}
    features, variance = inputs(args.sources, args.emb, mapping.get("size", 13170))
    results = {"pca_256_variance": round(variance, 4)}
    for k in (18, 15):
        score = train(args.sources, args.out, features, k, mapping.get("pairs"))
        print(k, score["loho_with_link"], flush=True)
        results[f"k{k}"] = score
        (args.out / "training.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
