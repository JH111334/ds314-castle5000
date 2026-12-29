"""Nối từng crop người với một người trong STRUCT theo IoU. Ra: data/people/people_link.csv."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from paths import INDEX_ASSETS, PEOPLE

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manifest", default=PEOPLE / "emb/people_manifest_used.csv")
parser.add_argument("--struct", type=Path, default=INDEX_ASSETS / "struct_v2")
parser.add_argument("--out", default=PEOPLE / "people_link.csv")
args = parser.parse_args()
man = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
struct = {}
for b in (1, 2, 3):
    for line in open(args.struct / f"STRUCT-BATCH{b}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        struct[r["image"][:-4]] = r


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


rows, hit = [], 0
for i, m in enumerate(man):
    box = [float(m[k]) for k in ("x0", "y0", "x1", "y1")]
    items = struct.get(m["frame"], {}).get("people", {}).get("items", [])
    best, bi = None, 0.0
    for it in items:
        v = iou(box, it["box"])
        if v > bi:
            best, bi = it, v
    ok = best is not None and bi >= 0.5
    hit += ok
    rows.append({"row": i, "crop": m["crop"], "frame": m["frame"], "hour": m["hour"], "height": m["height"],
                 "struct_id": best["id"] if ok and best is not None else "", "iou": round(bi, 3),
                 "place": best.get("place", "") if ok and best is not None else "", "place2": best.get("place2", "") if ok and best is not None else "",
                 "duplicate": best.get("duplicate", False) if ok and best is not None else ""})
with open(args.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
places: defaultdict[str, int] = defaultdict(int)
for r in rows:
    places[str(r["place"]) or "(không nối được)"] += 1
print(f"nối được {hit}/{len(rows)} crop với người STRUCT (IoU >= 0.5)")
print("crop theo place:", dict(sorted(places.items(), key=lambda x: -x[1])))
