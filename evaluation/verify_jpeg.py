"""Kiểm tra đầu ra từ JPEG."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_from_images import DATA as DATA_ROOT, metrics

BASE = DATA_ROOT / "jpeg_run"

REFERENCE = Path(__file__).parent / "results/jpeg.json"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(name):
    return json.loads((BASE / name).read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def lines(path):
    with path.open(encoding="utf8") as f:
        yield from map(json.loads, f)


def check(condition, label):
    if not condition:
        raise ValueError(label)


def models(catalog):
    report = {}
    for name in ("florence", "qwen"):
        receipt = read(f"metadata/{name}_receipt.json")
        output = read(f"metadata/{name}.json")["rows"]
        check(sha(BASE / f"metadata/{name}.json") == receipt["sha256"], name)
        check(len(output) == receipt["count"] == 5000 and not any(r["error"] for r in output), name)
        check({r["imageID"]: r["image_sha256"] for r in output} == catalog, name)
        report[name] = dict(count=len(output), shards=len(receipt["shards"]), sha256=receipt["sha256"],
                            model=output[0]["model"], revision=output[0]["revision"])
    obj = read("objects/receipt.json")
    for file, digest in obj["outputs"].items():
        check(sha(BASE / "objects" / file) == digest, file)
    for file, field, count in (("owl_all", "det", "detections"), ("verified", "rows", "candidates")):
        boxes = list(lines(BASE / f"objects/{file}.jsonl"))
        check(len(boxes) == 5000 and {"day1_Kitchen_" + Path(r["image"]).stem for r in boxes} == catalog.keys(), file)
        check(sum(len(r[field]) for r in boxes) == obj[count], count)
    report["objects"] = {k: obj[k] for k in ("images", "detections", "candidates", "classified", "outputs", "models")}
    report["objects"]["shards"] = len(obj["workers"])
    return report


def people():
    matching = read("matches.json")
    links = rows(BASE / "sources/people_link.csv")
    names = [r["crop"] for r in rows(BASE / "emb/people_manifest_used.csv")]
    check(len(set(names)) == len(names) == matching["size"] and names == [r["crop"] for r in links], "crop")
    check(all(float(r["iou"]) >= .5 for r in links), "IoU")
    for region in ("full", "upper", "lower"):
        x = np.load(BASE / f"emb/img_{region}.npy", mmap_mode="r")
        check(x.shape == (len(names), 1152) and np.isfinite(x).all(), region)
    result = {k: matching[k] for k in ("reference", "size", "matched", "renamed")}
    training = read("trained/training.json")
    result.update({k: metrics(training[k]) for k in ("k15", "k18")})
    return result


def captions(catalog):
    folder = BASE / "runtime/index_assets"
    manifest = read("runtime/index_assets/index_manifest_5000.json")
    check(sha(folder / manifest["bm25_file"]) == manifest["bm25_sha256"], "BM25")
    cap = BASE / "caption/full/captions_qwen30b.csv"
    source = manifest["caption_source"]
    check(cap.read_bytes() == (folder / source["file"]).read_bytes(), "CSV")
    check(hashlib.sha256(cap.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == source["sha256"], "LF")
    text = rows(cap)
    check(len(text) == 5000 and {r["imageID"] for r in text} == catalog.keys(), "caption")
    graphs = [r for i in (1, 2, 3) for r in lines(BASE / f"hoi/HOI-SG-BATCH{i}.jsonl")]
    check(len(graphs) == 5000 and {g["imageID"] for g in graphs} == catalog.keys(), "HOI")
    cards = {r["imageID"] for r in graphs if r.get("test_card")}
    active = [r["captioning_vi"] for r in text if r["imageID"] not in cards]
    check(len(active) == 4950 and all(40 <= len(t.split()) <= 75 for t in active), "độ dài")
    hoi = read("hoi/hoi_sg_full_receipt.json")
    graph = {k: hoi["stage2"][k] for k in ("model", "input_frames", "valid_json", "invalid_json", "gpu", "revision")}
    graph["pose"] = hoi["stage1"]["frames_processed"]
    check(graph["valid_json"] == 4950 and graph["invalid_json"] == 0, "HOI JSON")
    packets = read("packets/packets_manifest.json")
    check(packets["metadata_csv_sha256"] == sha(BASE / "merged.csv"), "gói mô tả")
    stats = read("caption/full/summary.json")
    check(stats["invalid"] == 0 and stats["count"] == len(active) == packets["item_count"], "mô tả")
    return dict(hoi=graph, caption=dict(stats, sha256=sha(cap), packets=packets["packet_count"]),
                index={k: manifest[k] for k in ("doc_count", "active_doc_count", "test_card_count", "terms_count", "bm25_sha256")})


def main():
    catalog = {r["imageID"]: r["sha256"] for r in rows(DATA_ROOT / "catalog.csv")}
    check(len(catalog) == 5000, "catalog")
    report = dict(models(catalog), people=people(), **captions(catalog))
    dest = BASE / "verified.json"
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")
    reference = json.loads(REFERENCE.read_bytes())
    if report != reference:
        diff = [k for k in report if report[k] != reference.get(k)]
        raise SystemExit(f"Khác lần đo đã lưu ở {diff}. Xem jpeg_run/verified.json.")
    print("Đã kiểm tra", len(catalog), "ảnh.")


if __name__ == "__main__":
    main()
