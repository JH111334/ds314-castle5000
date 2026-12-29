"""Tính lại CSV8 từ hộp người, vật và phần mô tả Qwen lưu trong CSV nhóm."""

import argparse
import io
import csv
import json
from collections import Counter
from pathlib import Path

from castle5000_finalize_metadata import CSV8, by_id, digest, join_captions, read_csv


def restore(original, detections, captions):
    if captions.keys() != detections.keys() or not captions.keys() <= original.keys():
        raise ValueError("Mã ảnh không khớp giữa CSV và hộp.")
    for key, old in original.items():
        if key not in detections:
            continue
        row = detections[key]
        classes = Counter(b["label"] for b in row["people"] + row["objects"])
        lead = captions[key]["description"].removesuffix(" " + old["description"])
        text, _ = join_captions(lead, old["description"])
        result = {**old, "class": json.dumps(sorted(classes)),
                  "class_count": json.dumps(dict(sorted(classes.items()))), "description": text}
        if result != captions[key]:
            raise ValueError(f"Sai số đếm, trường gốc hoặc thứ tự mô tả ở {key}")
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    original = by_id(read_csv(args.sources / "metadata_sample.csv"), "imageID")
    for batch in range(1, 4):
        name = f"METADATA-BATCH{batch}.csv"
        with (args.sources / f"BBOX-BATCH{batch}.jsonl").open(encoding="utf8") as f:
            boxes = by_id(list(map(json.loads, f)), "imageID")
        published = by_id(read_csv(args.sources / name), "imageID")
        rows = list(restore(original, boxes, published))
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=CSV8)
        writer.writeheader()
        writer.writerows(rows)
        content = stream.getvalue().encode("utf-8-sig")
        target = args.out / name
        if content != (args.sources / name).read_bytes():
            raise ValueError(f"Sai nội dung {name}")
        if target.exists():
            if digest(target) != digest(args.sources / name):
                raise FileExistsError(name)
        else:
            target.write_bytes(content)
        print(f"{name} khớp {len(rows)} dòng.")


if __name__ == "__main__":
    main()
