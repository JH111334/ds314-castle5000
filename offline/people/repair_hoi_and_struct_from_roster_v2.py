"""Đồng bộ nhãn người khi hộp bao khớp một đối một với danh sách K18."""

import argparse
import json
from collections import Counter
from pathlib import Path

if __package__:
    from .rebuild_roster_v2 import DATA, encode, restore_assets, save, target
else:
    from rebuild_roster_v2 import DATA, encode, restore_assets, save, target


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    area = sum((box[2] - box[0]) * (box[3] - box[1]) for box in (a, b))
    return overlap / (area - overlap) if overlap else 0.0


def sync(frame, roster, attrs, struct):
    people = frame["people"]["items"] if struct else frame["people"]
    stats = Counter()
    matches = []
    for node in people:
        box = node.get("box" if struct else "bbox")
        if not box or node.get("duplicate"):
            stats["excluded"] += 1
            continue
        ids = [i for i, item in enumerate(roster) if iou(box, item["bbox"]) >= 0.90]
        matches.append((node, ids))
    hits = Counter(i for _, ids in matches for i in ids)
    for node, ids in matches:
        if len(ids) != 1 or hits[ids[0]] != 1:
            stats["unmatched"] += 1
            continue
        item = roster[ids[0]]
        if item["person"] is None or item["src"] == "inferred":
            stats["uncertain"] += 1
            continue
        values = {"outfit": attrs[item["cls"]]}
        if struct:
            values.update(person=item["person"], person_p=item["p_cal"], outfit_class=item["cls"])
        else:
            values.update(person_id=item["person"], cls=item["cls"])
        if all(node.get(k) == v for k, v in values.items()):
            stats["same"] += 1
        else:
            node.update(values)
            stats["changed"] += 1
    return stats


def _repair_batch(path, frames, attrs, seen, stats, is_struct):
    rows = []
    with path.open(encoding="utf-8-sig") as f:
        for frame in map(json.loads, f):
            iid = frame["imageID"]
            if iid not in frames or iid in seen:
                raise ValueError(f"Mã lạ hoặc trùng: {iid}")
            seen.add(iid)
            stats.update(sync(frame, frames[iid]["items"], attrs, is_struct))
            rows.append(frame)
    return rows


def repair(source, frames, attrs):
    outputs = {}
    counts = {}
    for folder, prefix in (("struct_v2", "STRUCT"), ("hoi_sg", "HOI-SG")):
        seen = set()
        stats = Counter()
        for n in (1, 2, 3):
            name = f"{prefix}-BATCH{n}.jsonl"
            rows = _repair_batch(source / folder / name, frames, attrs, seen, stats, folder == "struct_v2")
            outputs[folder, name] = encode(rows)
        if seen != frames.keys():
            raise ValueError(f"{folder}: thiếu {len(frames) - len(seen)} khung")
        counts[folder] = stats
    return outputs, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "index_assets")
    parser.add_argument("--write", action="store_true", help="Xuất bản đồng bộ vào data/derived")
    args = parser.parse_args()
    frames, attrs, _ = restore_assets(DATA)
    outputs, counts = repair(args.source, frames, attrs)
    if args.write:
        root = target(DATA)
        for (folder, name), content in outputs.items():
            dest = root / folder
            if dest.is_symlink() or dest.resolve() != dest:
                raise ValueError("Thư mục xuất không hợp lệ")
            dest.mkdir(exist_ok=True)
            save(dest, name, content)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
