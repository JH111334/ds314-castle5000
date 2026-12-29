"""Sinh STRUCT-BATCHn.jsonl và cột class/class_count theo id lexicon cho 5000 ảnh.

Đầu vào: hộp OWLv2 đã qua SigLIP2 xác nhận (verified.jsonl của kaggle_verify_objects.ipynb),
hộp người Florence (BBOX-BATCHn.jsonl), lexicon, danh sách thẻ test, trạng thái tủ lạnh.
    python build_struct.py --verified verified.jsonl --owl-labels owl_labels.json \
        --verify-classes verify_classes.json --bbox-dir data/intermediate/florence \
        --lexicon offline/struct/lexicon/kitchen_lexicon_v0.7.json --testcards exclude_testcard.txt \
        --fridge fridge_states.json --out-dir <thư mục ra>
"""
import argparse
import json
from datetime import date
from pathlib import Path

from people_places import add_places, load_places
from verify_rules import decide, is_duplicate, object_zones, on_open_fridge_door, zone_of

COUNTED = {"water_bottle", "tea_towel", "plate"}
FILTER = {"water_bottle", "tea_towel", "stock_pot", "plate", "frying_pan", "drinking_glass", "mug", "cutting_board"}
NOUN = {"water_bottle": ("large water bottle", "large water bottles"),
        "tea_towel": ("checked tea towel", "checked tea towels"),
        "stock_pot": ("steel pot", "steel pots"), "plate": ("plate", "plates"),
        "frying_pan": ("frying pan", "frying pans"), "drinking_glass": ("drinking glass", "drinking glasses"),
        "mug": ("mug", "mugs"), "cutting_board": ("cutting board", "cutting boards"),
        "orange_towel": ("orange towel", "orange towels")}
WHERE = {"island": "on the island", "stools": "at the near end of the island", "bins": "on the floor by the bins",
         "floor": "on the floor", "floor_mat_front": "on the floor in the foreground", "stove": "on the stove",
         "back_counter": "on the back counter", "left_counter": "on the left counter", "sink": "by the sink",
         "tap": "on the tap", "oven_handle": "hanging on the oven door", "cupboard_door": "hanging on the cupboard door",
         "fridge_door": "near the fridge", "living_room": "in the living room"}
NUM = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def bucket(n):
    return "3plus" if n >= 3 else str(n)


def load_people(bbox_dir):
    people, batch = {}, {}
    for b in (1, 2, 3):
        for line in open(bbox_dir / f"BBOX-BATCH{b}.jsonl", encoding="utf-8"):
            rec = json.loads(line)
            name = rec["imageID"].replace("day1_Kitchen_", "") + ".jpg"
            batch[name] = b
            people[name] = [[round(x * 1.28, 1), round(y * 0.72, 1), round(x2 * 1.28, 1), round(y2 * 0.72, 1)]
                            for x, y, x2, y2 in (p["xyxy"] for p in rec["people"])]
    return people, batch


def sentence(hour, n_people, objects):
    parts = [f"{hour}:00."]
    parts.append("Nobody in the kitchen." if n_people == 0 else
                 f"{NUM[min(n_people, 12)].capitalize()} {'person' if n_people == 1 else 'people'}.")
    for o in objects:
        if o["id"] not in NOUN or o["zone"] not in WHERE:
            continue
        one, many = NOUN[o["id"]]
        if o["id"] in COUNTED:
            n = o["count"]
            phrase = f"{NUM[min(n, 12)].capitalize()} {one if n == 1 else many}"
        elif o["count"] == 1:
            phrase = f"{'An' if one[0] in 'aeiou' else 'A'} {one}"
        else:
            phrase = many.capitalize()
        parts.append(f"{phrase} {WHERE[o['zone']]}.")
    return " ".join(parts)


def tokens_for(n_people, objects):
    tokens = ["empty_kitchen" if n_people == 0 else f"people_{min(n_people, 6)}{'plus' if n_people >= 6 else ''}"]
    totals = {}
    for o in objects:
        totals[o["id"]] = totals.get(o["id"], 0) + o["count"]
        if o["zone"] == "other":
            tokens.append(o["id"])
            continue
        tokens += [o["id"], f"{o['id']}_{o['zone']}"]
        if o["id"] in COUNTED:
            tokens.append(f"{o['id']}_{o['zone']}_count_{bucket(o['count'])}")
    for i in sorted(COUNTED & set(totals)):
        tokens.append(f"{i}_count_{bucket(totals[i])}")
    return tokens, totals


def group_objects(dets, zones, fridge_open):
    kept = []
    for label, score, box, top_names in sorted(dets, key=lambda d: -d[1]):
        zone = zone_of(box, zones)
        final = decide(label, score, top_names, zone)
        if final is None or (fridge_open and on_open_fridge_door(box)):
            continue
        if is_duplicate(kept, final, box):
            continue
        kept.append({"id": final, "box": [round(v, 1) for v in box], "score": score, "zone": zone})
    groups = {}
    for k in kept:
        groups.setdefault((k["id"], k["zone"]), []).append(k)
    objects = [{"id": i, "zone": z, "count": len(g), "score_max": max(x["score"] for x in g),
                "use": "filter" if i in FILTER else "sparse", "boxes": [x["box"] for x in g]}
               for (i, z), g in sorted(groups.items())]
    return objects


def build_row(name, dets, people, zones, testcards, fridge, *, saved_objects=None):
    hour, frame = map(int, name[:-4].split("_"))
    fridge_open = name in fridge["fridge_open"]
    objects = group_objects(dets, zones, fridge_open) if saved_objects is None else saved_objects
    n_people = len(people.get(name, []))
    tokens, totals = tokens_for(n_people, objects)
    test_card = name in testcards
    meta = "Calibration test card." if test_card else sentence(hour, n_people, objects)
    scene = {"test_card": test_card, "fridge_open": fridge_open,
             "tall_cupboard_open_experimental": name in fridge["tall_cupboard_open"]}
    if fridge_open:
        notes = fridge["fridge_notes"][name]
        scene["fridge_notes"] = {**notes, "src": "rule_by_time_verified_on_78_open_frames"}
        k = notes["count"]
        tokens += ["fridge_open", f"fridge_notes_{k}"]
        meta += f" The fridge door is open, with {NUM[k]} paper{'s' if k > 1 else ''} on it: {notes['desc']}."
    return {
        "imageID": f"day1_Kitchen_{name[:-4]}", "image": name, "hour": hour, "frame": frame,
        "scene": scene,
        "people": {"count": n_people, "src": "florence2_od",
                   "items": [{"id": f"p{i}", "box": b, "zone": None} for i, b in enumerate(people.get(name, []))]},
        "objects": objects,
        "labels_text": " ".join(dict.fromkeys(tokens)),
        "meta_sentence": meta,
        "class_count": dict(sorted({**({"person": n_people} if n_people else {}), **totals}.items())),
        "provenance": {
            "objects": "owlv2-base-patch16-ensemble >= 0.3 (water_bottle, tea_towel >= 0.25), "
                       "siglip2-so400m verify (rules v1)",
            "people": "florence-2-base-ft <OD>", "coords": "pixel xyxy 1280x720", "lexicon": "kitchen_lexicon_v0.7",
            "scene": "fridge_open: pixel rule, 78/78 correct on visual check, recall 7/8 on TKIS targets; "
                     "boxes on the open fridge door dropped",
            "built": date.today().isoformat()},
    }


def main():
    ap = argparse.ArgumentParser()
    for name in ("verified", "owl-labels", "verify-classes", "bbox-dir", "lexicon", "testcards", "fridge", "out-dir"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    args = ap.parse_args()

    owl = json.load(open(args.owl_labels, encoding="utf-8"))
    classes = json.load(open(args.verify_classes, encoding="utf-8"))
    lexicon = json.load(open(args.lexicon, encoding="utf-8"))
    zones = object_zones(lexicon)
    places = load_places(lexicon)
    testcards = set(args.testcards.read_text().split())
    fridge = json.load(open(args.fridge, encoding="utf-8"))
    fridge["fridge_open"] = set(fridge["fridge_open"])
    fridge["tall_cupboard_open"] = set(fridge["tall_cupboard_open"])
    people, batch = load_people(args.bbox_dir)

    rows = []
    for line in open(args.verified, encoding="utf-8"):
        rec = json.loads(line)
        dets = [(owl[r[0]], r[1], r[2:6], [classes[k] for k, _ in r[6]]) for r in rec["rows"]]
        rows.append(add_places(build_row(rec["image"], dets, people, zones, testcards, fridge), places))
    rows.sort(key=lambda r: (r["hour"], r["frame"]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for b in (1, 2, 3):
        with open(args.out_dir / f"STRUCT-BATCH{b}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                if batch[r["image"]] == b:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "ảnh;", sum(r["scene"]["fridge_open"] for r in rows), "tủ lạnh mở")


if __name__ == "__main__":
    main()
