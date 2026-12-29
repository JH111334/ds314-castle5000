"""Ghép CSV8 ba batch thành một file 5000 dòng, thay class/class_count bằng id lexicon từ STRUCT.

    python merge_csv8.py --csv METADATA-BATCH1.csv METADATA-BATCH2.csv METADATA-BATCH3.csv \
        --struct-dir <thư mục STRUCT-BATCHn.jsonl> --out METADATA-ALL-LEXICON.csv
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs=3, required=True, type=Path)
    ap.add_argument("--struct-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    struct = {}
    for b in (1, 2, 3):
        for line in open(args.struct_dir / f"STRUCT-BATCH{b}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            struct[r["imageID"]] = r["class_count"]
    rows, fields = [], None
    for path in args.csv:
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            fields = fields or list(r.keys())
            counts = struct[r["imageID"]]
            r["class"] = json.dumps(sorted(counts), ensure_ascii=False)
            r["class_count"] = json.dumps(counts, ensure_ascii=False)
            rows.append(r)
    ids = [r["imageID"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(struct):
        raise SystemExit("CSV và STRUCT không khớp danh sách ảnh")
    rows.sort(key=lambda r: (int(r["hour"]), int(r["frame"])))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "dòng")


if __name__ == "__main__":
    main()
