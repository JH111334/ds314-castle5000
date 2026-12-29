"""Gán place (vùng người đứng, lexicon v0.7) cho từng người trong STRUCT.

Luật (place_rules của lexicon): điểm chân = giữa cạnh dưới hộp; place = tâm cụm gần nhất;
nếu d1/d2 > 0.8 thì ghi thêm place thứ hai với trọng số. Đếm theo place bỏ hộp trùng của
Florence (IoU >= 0.6 hoặc hộp nằm >= 85% trong hộp đã giữ). people.count = số người sau khi bỏ trùng
(số Florence gốc ở people.count_florence); count_kitchen = không tính người ở phòng khách.
Trên 27 ảnh đích X/Y: đúng 22/27 (Florence gốc 16/27), lệch <= 1: 26/27 (24/27).

Áp lên STRUCT có sẵn:
    python people_places.py --lexicon lexicon/kitchen_lexicon_v0.7.json --struct-dir <thư mục STRUCT>
"""
import argparse
import json
import math
from pathlib import Path

NUM = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
SAY = {"living_room": "in the living room", "doorway": "at the doorway",
       "island_far_left": "at the far-left end of the island", "island_far_center": "behind the island",
       "sink_side": "at the sink", "stove_front": "at the stove", "right_counter": "at the right counter",
       "fridge_bins": "by the fridge and bins", "stools_side": "by the bar stools",
       "foreground_left": "in the left foreground", "foreground_center": "in the foreground",
       "foreground_right": "in the right foreground"}


def load_places(lexicon):
    return {k: v["feet_center"] for k, v in lexicon["places"].items()}


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9), inter / (min(area(a), area(b)) + 1e-9)


def is_dup(box, kept):
    return any(iou >= 0.6 or inside >= 0.85 for iou, inside in (_iou(box, k) for k in kept))


def assign(box, places):
    fx, fy = (box[0] + box[2]) / 2, box[3]
    d = sorted((math.hypot(fx - cx, fy - cy), k) for k, (cx, cy) in places.items())
    (d1, p1), (d2, p2) = d[0], d[1]
    out = {"place": p1, "feet": [round(fx, 1), round(fy, 1)]}
    if d2 > 0 and d1 / d2 > 0.8:
        out["place2"] = p2
        out["w"] = round(d2 / (d1 + d2), 2)
    return out


def update_place_text(row, people, n_old, n):
    old = "empty_kitchen" if n_old == 0 else f"people_{min(n_old, 6)}{'plus' if n_old >= 6 else ''}"
    new = "empty_kitchen" if n == 0 else f"people_{min(n, 6)}{'plus' if n >= 6 else ''}"
    row["labels_text"] = " ".join(new if t == old else t for t in row["labels_text"].split())
    tokens = [f"person_{p}" for p in people["by_place"]]
    tokens += [f"person_{p}_count_{n if n < 3 else '3plus'}" for p, n in people["by_place"].items()]
    row["labels_text"] = " ".join(dict.fromkeys(row["labels_text"].split() + tokens))
    parts = [f"{NUM[min(n, 12)].capitalize()} {'person' if n == 1 else 'people'} {SAY[p]}."
             for p, n in sorted(people["by_place"].items(), key=lambda kv: -kv[1])]
    sentences = row["meta_sentence"].split(". ")
    if parts and len(sentences) > 1:
        sentences[1] = (f"{NUM[min(n, 12)].capitalize()} {'person' if n == 1 else 'people'}"
                        + ("." if sentences[1].endswith(".") else ""))
        head = ". ".join(sentences[:2])
        tail = ". ".join(sentences[2:])
        row["meta_sentence"] = " ".join([head + ("" if head.endswith(".") else "."), *parts, tail]).strip()


def add_places(row, places):
    people = row["people"]
    kept, by_place = [], {}
    for item in sorted(people["items"], key=lambda it: -(it["box"][2] - it["box"][0]) * (it["box"][3] - it["box"][1])):
        item.pop("zone", None)
        item.update(assign(item["box"], places))
        item["duplicate"] = is_dup(item["box"], kept)
        if not item["duplicate"]:
            kept.append(item["box"])
            by_place[item["place"]] = by_place.get(item["place"], 0) + 1
    people["items"].sort(key=lambda it: int(it["id"][1:]))
    people["by_place"] = dict(sorted(by_place.items()))
    n_old, n = people["count"], sum(by_place.values())
    people["count_florence"] = n_old
    people["count"] = n
    people["count_kitchen"] = n - by_place.get("living_room", 0)
    if "person" in row.get("class_count", {}):
        if n:
            row["class_count"]["person"] = n
        else:
            row["class_count"].pop("person")
    people["place_src"] = "lexicon_v0.7 places, feet point nearest centre"
    if row["scene"].get("test_card"):
        return row
    update_place_text(row, people, n_old, n)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lexicon", required=True, type=Path)
    ap.add_argument("--struct-dir", required=True, type=Path)
    args = ap.parse_args()
    places = load_places(json.load(open(args.lexicon, encoding="utf-8")))
    for path in sorted(args.struct_dir.glob("STRUCT-BATCH*.jsonl")):
        rows = [add_places(json.loads(line), places) for line in open(path, encoding="utf-8")]
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(path.name, len(rows))


if __name__ == "__main__":
    main()
