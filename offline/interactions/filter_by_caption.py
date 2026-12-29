"""Lọc hành động / vật cầm của HOI-SG bằng caption đã duyệt và vài luật chỗ đứng.

Giữ một hành động (activities) hoặc vật cầm (holds) khi caption tiếng Việt của frame có bằng chứng;
số người được giữ không quá số lần caption nhắc tới. Thiếu bằng chứng thì bỏ (thiếu ít hại hơn sai).
Cạnh human_object "near/on/standing near/facing" bỏ; cạnh hành động / cầm giữ theo node đã lọc.

Chạy: python offline/interactions/filter_by_caption.py <hoi_dir> <struct_dir> <caption.csv> <out_dir>
Ra:   out_dir/HOI-SG-BATCH1..3.jsonl (cùng định dạng) + out_dir/bao_cao.json
"""
import csv
import glob
import json
import os
import re
import sys
from collections import Counter

STOVE = {"stove_front"}
FAR = {"living_room", "doorway"}

CATS = [
    ("cooking", r"cook|stir|fry|saut|using stove|boil"),
    ("washing", r"wash|rins"),
    ("preparing", r"prepar|cut|chop|slic|peel|mix|knead|assembl|ingredient|serv"),
    ("drinking", r"drink|sip"),
    ("eating", r"\beat"),
    ("phone", r"phone"),
    ("tv", r"\btv\b|televis"),
    ("cleaning", r"clean|wip|dry"),
    ("opening_fridge", r"fridge|refrigerat"),
    ("pouring", r"pour"),
    ("walking", r"walk"),
    ("holding", r"^hold"),
    ("social", r"interact|convers|talk|chat|social|discuss|gestur"),
    ("looking", r"watch|look|observ|gaz"),
]

EVID = {
    "cooking": r"khuấy|lật|nêm|chiên|xào|\brán\b|đảo(?! bếp)|(cầm|giữ|dùng)[^.;]{0,20}(chảo|nồi|xẻng|vá|muôi)"
               r"|(nhìn|cúi)[^.;]{0,25}(chảo|nồi)",
    "washing": r"(?<!bồn )(?<!chậu )\brửa\b|tay (trong|ở|dưới) (bồn|chậu)|cúi[^.;]{0,15}(bồn|chậu) rửa",
    "preparing": r"\bcắt\b|\bthái\b|trộn|\bbày\b|xếp[^.;]{0,15}(đồ|thức) ăn|gói|nhào|phết|bóc|chuẩn bị|sơ chế"
                 r"|(xuống|trên|vào) thớt",
    "drinking": r"\buống\b|nhấp|(cốc|ly|chai)[^.;]{0,20}(lên )?miệng",
    "eating": r"(?<!thức )(?<!đồ )(?<!món )(?<!bữa )(?<!nấu )\băn\b|nhai|cắn",
    "phone": r"điện thoại",
    "tv": r"màn hình|tivi|ti vi|\btv\b",
    "cleaning": r"\blau\b|\bdọn\b",
    "opening_fridge": r"mở[^.;]{0,20}tủ lạnh|tủ lạnh[^.;]{0,20}(đang )?mở",
    "pouring": r"\brót\b|đổ[^.;]{0,10}vào",
    "walking": r"bước|đang đi|đi (qua|về|vào|ra|tới|ngang)|di chuyển",
    "looking": r"nhìn|quan sát|\bxem\b|theo dõi",
}

HOLD_VI = {
    "bowl": r"bát|\btô\b|chén", "tea_towel": r"khăn", "orange_towel": r"khăn", "towel": r"khăn",
    "stock_pot": r"nồi", "pot": r"nồi", "frying_pan": r"chảo", "pan": r"chảo",
    "mug": r"cốc|\bly\b|tách", "cup": r"cốc|\bly\b|tách", "drinking_glass": r"cốc|\bly\b", "glass": r"cốc|\bly\b",
    "drink": r"cốc|\bly\b|chai|lon", "cutting_board": r"thớt", "plate": r"đĩa|dĩa", "dish": r"đĩa|dĩa|bát",
    "knife": r"\bdao\b", "utensil": r"muỗng|thìa|đũa|\bvá\b|muôi|xẻng|kẹp|phới|dụng cụ",
    "utensils": r"muỗng|thìa|đũa|\bvá\b|muôi|xẻng|kẹp|phới|dụng cụ", "spoon": r"muỗng|thìa",
    "chopsticks": r"đũa", "water_bottle": r"chai|bình", "bottle": r"chai|bình", "phone": r"điện thoại",
    "smartphone": r"điện thoại", "food": r"thức ăn|đồ ăn|thực phẩm|bánh|thịt", "vegetables": r"rau|củ|thực phẩm",
    "vegetable": r"rau|củ|thực phẩm", "fruit": r"trái cây|\bquả\b", "paper": r"giấy", "laptop": r"laptop|máy tính",
    "remote_control": r"điều khiển", "box": r"hộp", "kettle": r"ấm", "book": r"sách", "plastic_bag": r"túi",
    "tray": r"khay", "banana": r"chuối", "pineapple": r"dứa|thơm", "meat": r"thịt", "sponge": r"miếng rửa|bọt biển",
}
HOLD_VERB = r"cầm|giữ|bưng|xách|ôm|nâng|đưa|giơ|chìa|\bbê\b|đỡ|mang|nắm|dùng|tay (phải |trái )?(có|với)|hai tay"
OBJ_SPATIAL = {"near", "on", "standing near", "standing_near", "facing", "standing", "standing_at",
               "standing_in_front_of", "standing next to", "standing_next_to", "next to", "beside", "at"}
ACT_EDGE = {"holding": "holding", "has": "holding", "cooking": "cooking", "cooking at": "cooking",
            "washing": "washing", "using": None, "cutting": "preparing", "stirring": "cooking"}


def norm(s):
    return re.sub(r"\s+", " ", str(s).replace("_", " ").strip().lower())


def cat_of(act):
    a = norm(act)
    for name, pat in CATS:
        if re.search(pat, a):
            return name
    return None


def hold_key(h):
    h = norm(h).replace(" ", "_")
    return {"cutting board": "cutting_board"}.get(h, h)


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def inside(obj, box):
    x0, y0, x1, y1 = max(obj[0], box[0]), max(obj[1], box[1]), min(obj[2], box[2]), min(obj[3], box[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    a = (obj[2] - obj[0]) * (obj[3] - obj[1])
    return i / a if a > 0 else 0.0


def count_hold_evidence(cap, key):
    pat = HOLD_VI.get(key)
    if not pat:
        return 0
    return len(re.findall(rf"({HOLD_VERB})[^.;]{{0,30}}?({pat})", cap))


def stove_people_mentioned(cap):
    return bool(re.search(r"(cạnh|trước|ở|tại|phía|đứng)[^.;]{0,10}bếp nấu", cap))


def filter_edges(rec, people, rep):
    by_slot = {p.get("slot"): p for p in people}
    edges = []
    for e in rec.get("edges") or []:
        pred = norm(e.get("predicate", ""))
        if e.get("type") == "human_object":
            if pred in OBJ_SPATIAL:
                rep["edge_bo_khong_gian"] += 1
                continue
            if pred in ACT_EDGE:
                node = by_slot.get(e.get("subject"))
                need = ACT_EDGE[pred]
                obj = hold_key(e.get("object", ""))
                if node is None:
                    continue
                if need == "holding" and obj not in node["holds"]:
                    rep["edge_bo_hanh_dong"] += 1
                    continue
                if need and need != "holding" and not any(cat_of(a) == need for a in node["activities"]):
                    rep["edge_bo_hanh_dong"] += 1
                    continue
                if need is None and obj not in node["holds"]:
                    rep["edge_bo_hanh_dong"] += 1
                    continue
        edges.append(e)
    rec["edges"] = edges


def matching_holds(people, objs, cap, rep):
    keep_hold = {i: [] for i in range(len(people))}
    holders = {}
    for i, p in enumerate(people):
        for h in p.get("holds") or []:
            key = hold_key(h)
            rep["hold_in"] += 1
            holders.setdefault(key, []).append(i)
    for key, idx in holders.items():
        k = count_hold_evidence(cap, key)
        if not k:
            continue
        boxes = [b for o in objs if o.get("id") == key for b in o.get("boxes", [])]

        def own(i, boxes=boxes):
            bb = people[i].get("bbox")
            return max((inside(b, bb) for b in boxes), default=0.0) if bb else 0.0

        idx = sorted(set(idx), key=lambda i: -own(i))[:k]
        for i in idx:
            keep_hold[i].append(key)
            rep["hold_out"] += 1
    return keep_hold


def matching_activities(people, cap, rep):
    keep_act = {i: [] for i in range(len(people))}
    by_cat = {}
    for i, p in enumerate(people):
        for a in p.get("activities") or []:
            c = cat_of(a)
            rep["act_in"][c or "khac"] += 1
            if c in (None, "social", "holding"):
                keep_act[i].append(a)
                continue
            by_cat.setdefault(c, []).append((i, a))
    for c, items in by_cat.items():
        if c in ("cooking", "washing", "eating", "drinking"):
            items = [(i, a) for i, a in items if people[i]["_place"] not in FAR]
        k = len(re.findall(EVID.get(c, r"$^"), cap))
        if c == "cooking":
            stove = [(i, a) for i, a in items if people[i]["_place"] in STOVE]
            other = [(i, a) for i, a in items if people[i]["_place"] not in STOVE]
            ok = stove if stove_people_mentioned(cap) else []
            ok = ok + other[: max(0, k - len(ok))] if k else ok
        else:
            seen, ok = set(), []
            for i, a in items:
                if len(seen) < k and i not in seen:
                    seen.add(i)
                    ok.append((i, a))
        for i, a in ok:
            keep_act[i].append(a)
            rep["act_out"][c] += 1
    return keep_act


def filter_frame(rec, cap, st, rep):
    people = rec.get("people") or []
    if not people:
        return rec
    cap = (cap or "").lower()
    sp = (st or {}).get("people", {}).get("items", []) if st else []
    objs = (st or {}).get("objects", []) if st else []
    for p in people:
        best = max(((iou(p["bbox"], s["box"]), s.get("place")) for s in sp if p.get("bbox") and s.get("box")),
                   default=(0.0, None))
        p["_place"] = best[1] if best[0] >= 0.3 else None

    keep_act = matching_activities(people, cap, rep)

    keep_hold = matching_holds(people, objs, cap, rep)

    for i, p in enumerate(people):
        p["activities"] = keep_act[i]
        p["holds"] = keep_hold[i]
        if not keep_hold[i]:
            p["activities"] = [a for a in p["activities"] if cat_of(a) != "holding"]
        p.pop("_place", None)

    filter_edges(rec, people, rep)
    rec["summary_en"] = summary(rec)
    return rec


def summary(rec):
    parts = []
    for p in rec.get("people") or []:
        bits = [p.get("slot", "")]
        if p.get("person_id") is not None:
            bits.append(f"person_{p['person_id']}")
        if p.get("posture"):
            bits.append(str(p["posture"]))
        bits += [norm(a) for a in p.get("activities") or []]
        if p.get("holds"):
            bits.append("holding " + ", ".join(norm(h) for h in p["holds"]))
        parts.append(" ".join(b for b in bits if b))
    return "; ".join(parts)


def main():
    hoi_dir, st_dir, cap_csv, out = sys.argv[1:5]
    cap = {r["imageID"]: r["captioning_vi"] for r in csv.DictReader(open(cap_csv, encoding="utf-8-sig"))}
    st = {}
    for f in glob.glob(os.path.join(st_dir, "STRUCT-BATCH*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            st[r["imageID"]] = r
    rep = {"act_in": Counter(), "act_out": Counter(), "hold_in": 0, "hold_out": 0,
           "edge_bo_khong_gian": 0, "edge_bo_hanh_dong": 0, "khong_co_caption": 0}
    os.makedirs(out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(hoi_dir, "HOI-SG-BATCH*.jsonl"))):
        with open(os.path.join(out, os.path.basename(f)), "w", encoding="utf-8", newline="\n") as fh:
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                if r["imageID"] not in cap:
                    rep["khong_co_caption"] += 1
                r = filter_frame(r, cap.get(r["imageID"]), st.get(r["imageID"]), rep)
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep["act_in"], rep["act_out"] = dict(rep["act_in"]), dict(rep["act_out"])
    json.dump(rep, open(os.path.join(out, "bao_cao.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
