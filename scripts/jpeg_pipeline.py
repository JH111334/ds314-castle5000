"""Dựng lại các thành phần từ JPEG trong thư mục riêng."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict

from data import DATA, ROOT, digest

BASE = DATA / "jpeg_run"
SRC = DATA / "raw_rebuild/sources"
META = BASE / "metadata"
OBJ = BASE / "objects"
OUT = BASE / "sources"
CROPS = BASE / "crops"
ASSETS = BASE / "people_run/index_assets"
LEX = ROOT / "offline/struct/lexicon/kitchen_lexicon_v0.7.json"
HOI = BASE / "hoi"
CAP = BASE / "caption/full/captions_qwen30b.csv"


def run(script, *args):
    env = dict(os.environ, DS314_BUILD="jpeg_run", DS314_DATA_ROOT=str(DATA), PYTHONUTF8="1")
    subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)], check=True, cwd=ROOT, env=env)


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def iou(a, b):
    def area(box):
        return max(0, box[2]-box[0])*max(0, box[3]-box[1])
    common = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return common / max(1, area(a)+area(b)-common)


def group(rows):
    frames = defaultdict(dict)
    for r in rows:
        frames[r["imageID"]][r["crop"]] = [int(r[k]) for k in ("x0", "y0", "x1", "y1")]
    return frames


def unique(scores):
    ranking = sorted(scores.items(), key=lambda x: -x[1])
    if ranking and ranking[0][1] >= 0.8 and (len(ranking) == 1 or ranking[0][1]-ranking[1][1] >= .05):
        return ranking[0][0]
    return None


def align(old, new):
    """Chuyển nhãn khi hai hộp chọn nhau và có IoU từ 0,8."""
    pairs = {}
    current = group(new)
    for key, boxes in group(old).items():
        fresh = current.get(key, {})
        for name, box in boxes.items():
            choice = unique({p: iou(box, b) for p, b in fresh.items()})
            if choice and unique({p: iou(b, fresh[choice]) for p, b in boxes.items()}) == name:
                pairs[name] = choice
    return {"size": len(new), "reference": len(old), "matched": len(pairs),
            "renamed": sum(k != v for k, v in pairs.items()), "pairs": pairs}


def crops():
    catalog = {r["imageID"]: r["sha256"] for r in table(DATA / "catalog.csv")}
    boxes = [META / f"BBOX-BATCH{i}.jsonl" for i in range(1, 4)]
    rows = [json.loads(line) for file in boxes for line in file.read_text("utf8").splitlines()]
    if len(rows) != 5000 or {r["imageID"]: r["image_sha256"] for r in rows} != catalog:
        raise ValueError("Hộp không khớp ảnh.")
    run("offline/people/crop_people_zones.py", "--images", DATA / "images", "--bbox", *boxes,
        "--lexicon", LEX, "--out", CROPS, "--parts", "people")
    old = DATA / "raw_rebuild/emb/people_manifest_used.csv"
    hashes = json.loads((ROOT / "scripts/rebuild_manifest.json").read_bytes())
    if digest(old) != hashes["derived"]["people_manifest.csv"]:
        raise ValueError("Sai tọa độ gốc của các nhãn đã duyệt.")
    result = align(table(old), table(CROPS / "people_manifest.csv"))
    (BASE / "matches.json").write_text(json.dumps(result), encoding="utf8")
    print({k: v for k, v in result.items() if k != "pairs"})


def bands():
    n = json.loads((BASE / "matches.json").read_bytes())["size"]
    subprocess.run([sys.executable, "-m", "modal", "run", "offline/people/embed_bands.py",
                    "--crops", str(CROPS), "--output", str(BASE / "emb"), "--expected", str(n)],
                   check=True, cwd=ROOT)


def scene():
    run("offline/struct/fridge_state.py", "--images", DATA / "images", "--testcards",
        SRC / "exclude_testcard.txt", "--features", BASE / "features.jsonl", "--out", BASE / "fridge.json")


def structure():
    run("offline/struct/build_struct.py", "--verified", OBJ / "verified.jsonl",
        "--owl-labels", OBJ / "owl_labels.json", "--verify-classes", OBJ / "verify_classes.json",
        "--bbox-dir", META, "--lexicon", LEX, "--testcards", SRC / "exclude_testcard.txt",
        "--fridge", BASE / "fridge.json", "--out-dir", BASE / "struct")
    OUT.mkdir(exist_ok=True)
    for name in ("duyet_lai_2811_full_219.json", "duyet_lai_2811_k18_map.json",
                 "k18_p9_p12_labels.json", "person_profiles_k15.json"):
        shutil.copyfile(SRC / name, OUT / name)
    for f in (BASE / "struct").glob("STRUCT-BATCH*.jsonl"):
        shutil.copyfile(f, OUT / f.name)


def people():
    run("offline/people/link_crops.py", "--manifest", CROPS / "people_manifest.csv", "--struct",
        BASE / "struct", "--out", OUT / "people_link.csv")
    if digest(CROPS / "people_manifest.csv") != digest(BASE / "emb/people_manifest_used.csv"):
        raise ValueError("Mã ảnh cắt không khớp vector.")
    run("offline/people/train_roster.py", "--sources", OUT, "--emb", BASE / "emb",
        "--out", BASE / "trained", "--matches", BASE / "matches.json")
    run("offline/people/assemble_runtime.py", "--people-only", "--name", "people_run")


def hoi():
    run("offline/interactions/modal_build_hoi_sg.py", "--mode", "full", "--out-dir", HOI,
        "--roster-jsonl", ASSETS / "roster.jsonl", "--profiles-json", ASSETS / "person_profiles.json",
        "--struct-dir", ASSETS / "struct_v2")


def packets():
    run("offline/struct/merge_csv8.py", "--csv", *sorted(META.glob("METADATA-BATCH*.csv")),
        "--struct-dir", BASE / "struct", "--out", BASE / "merged.csv")
    run("offline/captions/prepare_fewshot_caption_packets.py", "--mode", "build-packets",
        "--metadata-csv", BASE / "merged.csv", "--hoi-sg-dir", HOI, "--struct-dir", ASSETS / "struct_v2",
        "--roster-jsonl", ASSETS / "roster.jsonl", "--profiles-json", ASSETS / "person_profiles.json",
        "--events-jsonl", ASSETS / "events.jsonl", "--include-empty-hoi", "--split-by-batch",
        "--out-dir", BASE / "packets")


def caption():
    try:
        run("offline/captions/modal_caption.py", "--mode", "full")
    except subprocess.CalledProcessError:
        summary = CAP.parent / "summary.json"
        if not summary.exists() or not json.loads(summary.read_bytes()).get("invalid"):
            raise
        run("offline/captions/modal_caption.py", "--mode", "repair")


def index():
    run("offline/people/assemble_runtime.py", "--captions", CAP, "--hoi", HOI)
    run("evaluation/check_text_replay.py", "--assets", BASE / "runtime/index_assets")


def main():
    stages = {f.__name__: f for f in (scene, crops, bands, structure, people, hoi, packets, caption, index)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", nargs="+", choices=list(stages))
    BASE.mkdir(parents=True, exist_ok=True)
    for stage in parser.parse_args().steps:
        stages[stage]()


if __name__ == "__main__":
    main()
