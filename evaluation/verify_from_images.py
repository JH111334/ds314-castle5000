"""Đối chiếu biên nhận huấn luyện và các tệp được dựng từ JPEG."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("DS314_DATA_ROOT") or ROOT / "data")
BASE = DATA / "raw_rebuild"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def correct(n, score):
    candidates = [i for i in range(n + 1) if round(i / n, 4) == score]
    if len(candidates) != 1:
        raise ValueError("Không xác định được số lượt đúng.")
    return candidates[0]


def metrics(record):
    result = {}
    linked = record["loho_with_link"]
    total = hits = class_hits = 0
    for group in ("thuong", "dong"):
        row = linked[group]
        count = row["n"]
        if type(count) is not int or count < 1:
            raise ValueError("Số ảnh cắt không hợp lệ.")
        n_ok = correct(count, row["person_acc"])
        class_hits += correct(count, row["class_acc"])
        result[group] = {"correct": n_ok, "count": count}
        total += count
        hits += n_ok
    if (round(hits / total, 4) != linked["overall_person_acc"]
            or round(class_hits / total, 4) != linked["overall_class_acc"]
            or total > record["train_label_count"]):
        raise ValueError("Sai mẫu số đánh giá theo giờ.")
    result.update(labels=record["train_label_count"], evaluated=total, correct=hits,
                  person_accuracy=linked["overall_person_acc"], class_accuracy=linked["overall_class_acc"])
    return result


def summarize():
    saved = read(BASE / "sources/roster_ab_comparison_receipt.json")
    actual = read(BASE / "trained/training.json")
    assets = BASE / "runtime/index_assets"
    hashes = read(ROOT / "scripts/rebuild_manifest.json")
    for section in ("sources", "derived"):
        root = BASE if section == "derived" else BASE / section
        for name, sha in hashes[section].items():
            path = BASE / "emb/people_manifest_used.csv" if name == "people_manifest.csv" else root / name
            if digest(path) != sha:
                raise ValueError(name)
    for i in range(1, 4):
        name = f"METADATA-BATCH{i}.csv"
        if digest(BASE / "csv" / name) != hashes["sources"][name]:
            raise ValueError(name)
    if digest(assets / "bm25_index_5000.json") != digest(DATA / "index_assets/bm25_index_5000.json"):
        raise ValueError("Chỉ mục chữ khác bản thi.")
    if digest(assets / "roster.jsonl") != digest(BASE / "trained/roster_k18.jsonl"):
        raise ValueError("Ứng dụng chưa dùng danh sách người mới.")
    return {
        "original": {"k15": metrics(saved["variant_a_k15_clean"]), "k18": metrics(saved["variant_b_k18_v2"]),
                     "pca_variance": saved["pca_256_variance"]},
        "rebuilt": {"k15": metrics(actual["k15"]), "k18": metrics(actual["k18"]),
                    "pca_variance": actual["pca_256_variance"]},
        "bands_sha256": {name: digest(BASE / "emb" / name) for name in hashes["emb"]},
        "bm25_sha256": digest(assets / "bm25_index_5000.json"),
        "fridge_open": len(read(BASE / "fridge.json")["fridge_open"]),
        "roster_rows": len((assets / "roster.jsonl").read_text(encoding="utf8").splitlines()),
    }


if __name__ == "__main__":
    result = summarize()
    path = BASE / "rebuild_results.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")
    reference = Path(__file__).parent / "results/rebuild_results.json"
    print(json.dumps(result["rebuilt"], indent=2))
    if result != read(reference):
        raise SystemExit("Có chênh lệch với bản công bố. Xem raw_rebuild/rebuild_results.json.")
