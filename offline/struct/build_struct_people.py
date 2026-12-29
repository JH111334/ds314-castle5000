"""Ghi danh tính người và bộ đồ vào STRUCT (bản mới, không đè bản đang dùng).

Vào: STRUCT-BATCH1..3.jsonl; people_link.csv (crop ↔ people.items[].id); person_assign.csv
(người, lớp ngoại hình, độ tin cho mỗi crop); person_profiles.json (bộ đồ mỗi lớp theo id lexicon v0.10).
Ra: <out>/STRUCT-BATCHn.jsonl, mỗi người trong people.items thêm:
    "person": 5, "person_p": 0.97, "outfit_class": 5, "outfit": {"sex": "male", "top_type": [...], ...}
Người không có crop (hộp < 60 px) hoặc máy không chắc: "person": null, không có outfit.

python build_struct_people.py <thư mục STRUCT> <thư mục people_v1> <thư mục ra>
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app" / "src" / "vendor_hao"))
from person_attrs import load, verify  # noqa: E402

src, people_dir, out = (Path(a) for a in sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
pa = load()
prof = json.loads((people_dir / "person_profiles.json").read_text(encoding="utf-8"))["people"]
outfit_of = {}
for p, v in prof.items():
    for o in v["outfits"]:
        bad = verify(o["attrs"], pa)
        if bad:
            raise SystemExit(f"hồ sơ người {p} có giá trị ngoài lexicon: {bad}")
        outfit_of[o["class"]] = (int(p), o["attrs"])
link = {r["crop"]: (r["frame"], r["struct_id"]) for r in csv.DictReader(open(people_dir / "people_link.csv", encoding="utf-8"))}
who = {}
for r in csv.DictReader(open(people_dir / "person_assign.csv", encoding="utf-8")):
    if r["person"] and r["crop"] in link and link[r["crop"]][1]:
        who[link[r["crop"]]] = (int(r["person"]), int(r["outfit_class"]), float(r["p"]))
n_items = n_named = 0
for b in (1, 2, 3):
    with open(src / f"STRUCT-BATCH{b}.jsonl", encoding="utf-8") as fi, \
            open(out / f"STRUCT-BATCH{b}.jsonl", "w", encoding="utf-8") as fo:
        for line in fi:
            r = json.loads(line)
            frame = r["image"][:-4]
            for it in r["people"]["items"]:
                n_items += 1
                w = who.get((frame, it["id"]))
                if w:
                    person, cls, p = w
                    it["person"], it["person_p"], it["outfit_class"] = person, round(p, 3), cls
                    it["outfit"] = outfit_of[cls][1]
                    n_named += 1
                else:
                    it["person"] = None
            r["people"]["identity_src"] = "person_assign.py (12 người, gán theo frame), hồ sơ person_profiles.json, lexicon v0.10"
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"người trong STRUCT: {n_items}, có danh tính: {n_named} ({n_named / n_items:.0%})")
