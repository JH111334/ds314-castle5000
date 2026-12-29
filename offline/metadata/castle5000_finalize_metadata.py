"""Chốt CSV8 từ Florence, caption Qwen và metadata gốc."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from unicodedata import normalize

CSV8 = ("imageID", "owner", "day", "hour", "frame", "class", "class_count", "description")
SHA = re.compile(r"[0-9a-f]{64}")
PERSON = {"person", "people", "man", "woman", "boy", "girl", "child", "adult"}
FLORENCE = "microsoft/Florence-2-base-ft"
FLORENCE_REVISION = "f6c1a25888ffc1d945ee8a1a77ac833c7303d46e"
FLORENCE_WEIGHT_SHA = "58757d657ff44051314c8030b68e04cb1bb618ca9a4885418f111f6fb708185a"
QWEN = "Qwen/Qwen3-VL-4B-Instruct"
QWEN_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
QWEN_WEIGHTS = {
    "model-00001-of-00002.safetensors": "30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9",
    "model-00002-of-00002.safetensors": "046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6",
}


def digest(path: Path) -> str:
    """Tính SHA-256 theo từng khối."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def by_id(rows: list[dict], key: str) -> dict[str, dict]:
    """Từ chối ID trùng hoặc trống."""
    result = {}
    for row in rows:
        name = row[key]
        if not isinstance(name, str) or not name or name in result:
            raise ValueError(f"ID không hợp lệ: {name}")
        result[name] = row
    return result


def batch_manifest(path: Path, batch: int) -> dict[str, dict]:
    """Khóa đúng ảnh của một batch."""
    if batch not in (1, 2, 3):
        raise ValueError("Batch phải là 1, 2 hoặc 3.")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    selected = {}
    for name, row in by_id(rows, "image_id").items():
        if row["source_batch"] != f"Batch{batch}.zip":
            continue
        image = PurePosixPath(row["relative_path"])
        if (len(image.parts) != 3 or image.parts[:2] != ("images", f"Batch{batch}")
                or not re.fullmatch(r"[A-Za-z0-9_-]+\.(?:jpg|jpeg)", image.name, re.I)
                or not SHA.fullmatch(row["sha256"])):
            raise ValueError(f"Manifest không hợp lệ: {name}")
        selected[name] = row
    if not selected or len({r["relative_path"] for r in selected.values()}) != len(selected):
        raise ValueError("Batch trống hoặc đường dẫn bị trùng.")
    return selected


def read_csv(path: Path) -> list[dict]:
    """Đọc CSV8 với UTF-8."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != CSV8:
            raise ValueError("Header phải theo CSV8.")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("CSV8 có dòng thừa hoặc thiếu cột.")
    return rows


def read_receipts(paths: list[Path]) -> dict[str, dict]:
    """Nối các shard có khóa rows và ID duy nhất."""
    rows = []
    for path in paths:
        content = json.loads(path.read_text(encoding="utf-8-sig"))
        rows.extend(content["rows"])
    return by_id(rows, "imageID")


def florence_fields(row: dict) -> tuple[list[str], dict[str, int]]:
    """Đếm các hộp hợp lệ theo nhãn Florence."""
    if (row["error"] is not None or row["model"] != FLORENCE or row["revision"] != FLORENCE_REVISION
            or row["files_sha256"]["model.safetensors"] != FLORENCE_WEIGHT_SHA):
        raise ValueError(f"Florence chưa có kết quả hợp lệ: {row['imageID']}")
    if type(row["florence_candidate"]) is not int or row["florence_candidate"] != len(row["boxes"]):
        raise ValueError(f"Số vùng người không khớp: {row['imageID']}")
    labels: Counter[str] = Counter()
    seen_boxes, ids = set(), set()
    for box in [*row["boxes"], *row["objects"]]:
        label = normalize("NFC", " ".join(box["label"].casefold().split()))
        label = "person" if label in PERSON else label
        xyxy = box["xyxy"]
        if (not label or len(label) > 80 or not any(c.isalpha() for c in label)
                or len(xyxy) != 4 or any(type(v) is not int or not 0 <= v <= 1000 for v in xyxy)
                or xyxy[0] >= xyxy[2] or xyxy[1] >= xyxy[3]
                or not isinstance(box["id"], str) or not box["id"] or box["id"] in ids):
            raise ValueError(f"Hộp Florence sai schema: {row['imageID']}")
        ids.add(box["id"])
        identity = label, tuple(xyxy)
        if identity not in seen_boxes:
            labels[label] += 1
            seen_boxes.add(identity)
    if labels["person"] != row["florence_candidate"]:
        raise ValueError(f"Vùng người bị trùng hoặc sai nhóm: {row['imageID']}")
    return sorted(labels), dict(sorted(labels.items()))


def join_captions(qwen: str, original: str) -> tuple[str, int]:
    """Đặt caption Qwen trước caption gốc."""
    if not isinstance(qwen, str) or not isinstance(original, str) or not qwen.strip() or not original.strip():
        raise ValueError("Thiếu một trong hai caption.")
    if any(c in qwen for c in ("\r", "\n", "\x00", "\ufffd")) or "\x00" in original:
        raise ValueError("Caption chứa ký tự lỗi.")
    lead = qwen.strip()
    if lead[-1] not in ".!?":
        lead += "."
    joined = lead + " " + original
    return joined, len(lead) + 1


def finalize(manifest: dict, original: list[dict], detector: dict, captions: dict) -> tuple[list[dict], list[dict]]:
    """Ghép theo ID và kiểm SHA trước khi tạo từng dòng."""
    old = by_id(original, "imageID")
    if not manifest.keys() <= old.keys() or detector.keys() != manifest.keys() or captions.keys() != manifest.keys():
        raise ValueError("Thiếu hoặc thừa ID so với batch trong manifest.")
    result, evidence = [], []
    for name in old:
        if name not in manifest:
            continue
        source, d, c = old[name], detector[name], captions[name]
        sha = manifest[name]["sha256"]
        if d["image_sha256"] != sha or c["image_sha256"] != sha:
            raise ValueError(f"SHA ảnh không khớp: {name}")
        if c["model"] != QWEN or c["revision"] != QWEN_REVISION or c.get("error") is not None:
            raise ValueError(f"Caption Qwen chưa hợp lệ: {name}")
        classes, counts = florence_fields(d)
        joined, split = join_captions(c["caption_qwen"], source["description"])
        result.append(source | {"class": json.dumps(classes, ensure_ascii=False),
                                "class_count": json.dumps(counts, ensure_ascii=False), "description": joined})
        evidence.append({"imageID": name, "image_sha256": sha, "class_source": FLORENCE,
                         "class_count_source": FLORENCE, "class_count": counts,
                         "florence_flags": d["flags"], "caption_order": ["qwen", "original"],
                         "original_caption_start": split, "qwen_origin": c.get("origin", "qwen_direct")})
    validate_output(result, evidence, old, detector, captions)
    return result, evidence


def validate_output(rows: list[dict], evidence: list[dict], original: dict, detector: dict, captions: dict) -> None:
    """Kiểm từng dòng xuất và ranh giới hai caption."""
    if by_id(rows, "imageID").keys() != detector.keys():
        raise ValueError("Coverage CSV8 đầu ra sai.")
    for row, trace in zip(rows, evidence, strict=True):
        name = row["imageID"]
        old = original[name]
        classes, counts = florence_fields(detector[name])
        description, split = join_captions(captions[name]["caption_qwen"], old["description"])
        if (tuple(row) != CSV8 or trace["imageID"] != name or trace["class_count"] != counts
                or any(row[k] != old[k] for k in CSV8[:5])
                or json.loads(row["class"]) != classes or json.loads(row["class_count"]) != counts
                or row["description"] != description or trace["original_caption_start"] != split
                or row["description"][split:] != old["description"]):
            raise ValueError(f"CSV8 hoặc caption ghép sai: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--florence", type=Path, nargs="+", required=True)
    parser.add_argument("--qwen", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int)
    args = parser.parse_args()
    manifest = batch_manifest(args.manifest, args.batch)
    if args.expected_rows is not None and len(manifest) != args.expected_rows:
        raise ValueError(f"Manifest có {len(manifest)} ảnh, cần {args.expected_rows}.")
    original = read_csv(args.original)
    detector, qwen = read_receipts(args.florence), read_receipts(args.qwen)
    rows, evidence = finalize(manifest, original, detector, qwen)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        stage = Path(temporary) / "export"
        stage.mkdir()
        csv_path = stage / f"METADATA-BATCH{args.batch}.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV8)
            writer.writeheader()
            writer.writerows(rows)
        validate_output(read_csv(csv_path), evidence, by_id(original, "imageID"), detector, qwen)
        sidecar = stage / "PROVENANCE.jsonl"
        with sidecar.open("w", encoding="utf-8", newline="\n") as stream:
            for item in evidence:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        qa = {"batch": args.batch, "rows": len(rows), "class_source": FLORENCE,
              "florence_revision": FLORENCE_REVISION, "qwen_revision": QWEN_REVISION,
              "caption_order": ["qwen", "original"], "manifest_sha256": digest(args.manifest),
              "original_sha256": digest(args.original), "florence_receipt_sha256": [digest(p) for p in args.florence],
              "qwen_receipt_sha256": [digest(p) for p in args.qwen],
              "csv_sha256": digest(csv_path), "provenance_sha256": digest(sidecar),
              "empty_class": sum(not t["class_count"] for t in evidence),
              "florence_flagged": sum(bool(t["florence_flags"]) for t in evidence),
              "retrieval": "NOT_RUN"}
        (stage / "QA.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"Đã xác thực {len(rows)} dòng Batch {args.batch}.")


if __name__ == "__main__":
    main()
