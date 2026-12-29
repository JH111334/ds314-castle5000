"""Khôi phục danh tính từ lớp K18 đã lưu và đối chiếu 219 nhãn duyệt."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("DS314_DATA_ROOT", "").strip() or ROOT / "data")
MANIFEST = ROOT / "scripts/data_manifest.json"
ROSTER = "index_assets/roster.jsonl"
PROFILES = "index_assets/person_profiles.json"
LABELS = "people/labels/duyet_lai_2811.json"


def verified_bytes(data, name):
    expected = json.loads(MANIFEST.read_text(encoding="utf8"))[name]
    content = (data / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Sai SHA-256: {name}")
    return content


def class_map(profiles):
    persons, attrs = {}, {}
    for pid, profile in profiles["people"].items():
        for outfit in profile["outfits"]:
            cls = outfit["class"]
            if cls in persons:
                raise ValueError(f"Lớp trùng: {cls}")
            persons[cls] = int(pid)
            attrs[cls] = outfit["attrs"]
    if set(persons) != set(range(1, 19)) or len(set(persons.values())) != 12:
        raise ValueError("Cần đủ 18 lớp và 12 người")
    return persons, attrs


def restore(rows, persons):
    frames, crops = {}, {}
    for frame in rows:
        image = frame["imageID"]
        if image in frames:
            raise ValueError(f"Trùng khung: {image}")
        seen = set()
        for item in frame["items"]:
            cls = item["cls"]
            if cls is None and item["src"] != "unknown":
                raise ValueError(f"Thiếu lớp: {image}")
            pid = persons[cls] if cls is not None else None
            if pid is not None:
                if pid in seen or item["src"] == "unknown":
                    raise ValueError(f"Danh tính không hợp lệ: {image}")
                seen.add(pid)
            item["person"] = pid
            crop = item["crop"]
            if crop is not None:
                if crop in crops:
                    raise ValueError(f"Trùng ảnh cắt: {crop}")
                crops[crop] = item
        frames[image] = frame
    return frames, crops


def _review_status(item, label):
    if item is None:
        return "absent"
    if item["cls"] is None:
        return "unknown"
    if str(item["cls"]) == label:
        return "same_class"
    if str(item["person"]) == label:
        return "same_person"
    return "conflict"


def reviewed_map(labels, crops, persons):
    entries = {}
    for crop, label in labels.items():
        item = crops.get(crop)
        outfit = item["cls"] if item else None
        status = _review_status(item, label)
        entries[crop] = {"review": label, "observed_class": outfit, "status": status}
    return {
        "source": "frozen_roster_v2",
        "class_to_person": persons,
        "status_counts": Counter(x["status"] for x in entries.values()),
        "entries": entries,
    }


def encode(rows):
    return "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode()


def restore_assets(data):
    persons, attrs = class_map(json.loads(verified_bytes(data, PROFILES)))
    original = verified_bytes(data, ROSTER)
    frames, crops = restore(map(json.loads, original.splitlines()), persons)
    if len(frames) != 5000 or encode(frames.values()) != original:
        raise ValueError("Bản khôi phục K18 không khớp dữ liệu đã lưu")
    labels = json.loads(verified_bytes(data, LABELS))["labels"]
    return frames, attrs, reviewed_map(labels, crops, persons)


def target(data):
    folder = (data / "derived/roster_v2").resolve()
    if not folder.is_relative_to(data.resolve()) or folder != data.resolve() / "derived/roster_v2":
        raise ValueError("Đường dẫn đầu ra không hợp lệ")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save(folder, name, payload):
    path = folder / name
    if path.exists() or path.is_symlink():
        if path.is_symlink() or path.read_bytes() != payload:
            raise FileExistsError(f"Không ghi đè: {path}")
        return
    with path.open("xb") as f:
        f.write(payload)


def main():
    frames, _, mapping = restore_assets(DATA)
    folder = target(DATA)
    save(folder, "roster.jsonl", encode(frames.values()))
    save(folder, "duyet_lai_2811_k18_map.json", json.dumps(mapping, ensure_ascii=False, indent=2).encode())
    print(f"{len(frames)} khung, SHA-256 khớp. Nhãn đối chiếu: {dict(mapping['status_counts'])}")


if __name__ == "__main__":
    main()
