"""Nhận tủ lạnh mở bằng luật điểm ảnh và ghi số tờ giấy trên cửa theo giờ.

Chạy được trên CPU, có thể chạy nhiều lần: đặc trưng đã tính được giữ trong --features.
    python fridge_state.py --images <thư mục chứa Batch1..3> --testcards exclude_testcard.txt \
        --features fridge_features.jsonl --out fridge_states.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

DOOR_DARK = (820, 380, 960, 560)
DOOR_EDGE = (640, 360, 700, 700)
DARK_MEAN_MAX = 55
EDGE_GRAD_MIN = 15
CUPBOARD_STD_MAX = 10
CUPBOARD_MEAN_MIN = 90
NOTES = [
    (lambda h, f: h <= 9, 1, "a yellow COVID-19 notice"),
    (lambda h, f: h <= 13, 2, "a yellow COVID-19 notice and a white sheet"),
    (lambda h, f: h == 15 and f < 2000, 3, "a yellow notice, a white sheet and a pink card"),
    (lambda h, f: True, 4, "a large handwritten white sheet, a yellow notice, a white sheet and a pink card"),
]


def features(path):
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    x0, y0, x1, y1 = DOOR_DARK
    dark = g[y0:y1, x0:x1]
    x0, y0, x1, y1 = DOOR_EDGE
    edge = g[y0:y1, x0:x1]
    grad = float(np.abs(np.diff(edge, axis=1)).mean(0).max())
    return {"image": path.name, "dark_mean": round(float(dark.mean()), 1),
            "dark_std": round(float(dark.std()), 1), "edge_grad": round(grad, 1)}


def fridge_notes(name):
    hour, frame = map(int, Path(name).stem.split("_"))
    for match, count, desc in NOTES:
        if match(hour, frame):
            return count, desc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--testcards", required=True, type=Path)
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0, help="số ảnh mới tối đa mỗi lần chạy (0 = hết)")
    args = ap.parse_args()

    done = {}
    if args.features.exists():
        done = {r["image"]: r for r in map(json.loads, open(args.features, encoding="utf-8"))}
    files = sorted(p for b in ("Batch1", "Batch2", "Batch3") for p in (args.images / b).glob("*.jpg"))
    todo = [p for p in files if p.name not in done]
    if args.limit:
        todo = todo[:args.limit]
    with open(args.features, "a", encoding="utf-8") as fh:
        for p in todo:
            row = features(p)
            done[p.name] = row
            fh.write(json.dumps(row) + "\n")
    print(f"{len(done)}/{len(files)} ảnh đã có đặc trưng")
    if len(done) < len(files):
        return

    testcards = set(args.testcards.read_text().split())
    rows = [r for r in done.values() if r["image"] not in testcards]
    fridge_open = sorted(r["image"] for r in rows
                         if r["dark_mean"] < DARK_MEAN_MAX and r["edge_grad"] >= EDGE_GRAD_MIN)
    cupboard = sorted(r["image"] for r in rows
                      if r["dark_std"] < CUPBOARD_STD_MAX and r["dark_mean"] > CUPBOARD_MEAN_MIN)
    notes = {n: dict(zip(("count", "desc"), fridge_notes(n))) for n in fridge_open}
    json.dump({"fridge_open": fridge_open, "tall_cupboard_open": cupboard, "fridge_notes": notes},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(len(fridge_open), "frame tủ lạnh mở;", len(cupboard), "frame tủ cao mở (chưa soát)")


if __name__ == "__main__":
    main()
