"""Chạy OWLv2 rồi xác nhận hộp bằng SigLIP2 theo hai notebook Kaggle."""

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

OWL = "google/owlv2-base-patch16-ensemble"
OWL_REV = "cfd3195ba4ea9592eec887ded089f4c08eff231d"
SIG = "google/siglip2-so400m-patch16-naflex"
SIG_REV = "cc24074f717b612951c2dead130904ab9b65a81e"
SHARD = 100
VOLUME = os.getenv("DS314_HOI_SG_VOLUME")
MOUNTS = {"/vol": modal.Volume.from_name(VOLUME).with_mount_options(read_only=True)} if VOLUME else {}


def cache():
    from transformers import AutoModel, AutoProcessor, Owlv2ForObjectDetection, Owlv2Processor

    Owlv2Processor.from_pretrained(OWL, revision=OWL_REV)
    Owlv2ForObjectDetection.from_pretrained(OWL, revision=OWL_REV)
    AutoProcessor.from_pretrained(SIG, revision=SIG_REV)
    AutoModel.from_pretrained(SIG, revision=SIG_REV)


image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("transformers==4.57.6", "numpy==2.3.1", "pillow==11.3.0", "sentencepiece", "protobuf")
         .run_function(cache)
         .pip_install("scipy==1.16.3"))
app = modal.App("ds314-owlv2-siglip2", image=image)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parameters():
    """Đọc hằng số của notebook bằng AST, giữ thứ tự các lớp."""
    conf = {}
    for task in ("explore", "verify"):
        path = Path(__file__).with_name(f"kaggle_{task}_objects.ipynb")
        cell = json.loads(path.read_bytes())["cells"][1]
        for command in ast.parse("".join(cell["source"])).body:
            if isinstance(command, ast.Assign):
                key = command.targets[0].id
                if key != "GOLD" and not key.startswith("SAM3"):
                    conf[key] = ast.literal_eval(command.value)
    if conf["SIGLIP"] != SIG or len(conf["OWL_VOCAB"]) != 51 or len(conf["CLASSES"]) != 28:
        raise ValueError("Sai từ vựng hoặc mô hình trong notebook.")
    return conf


def overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return ix * iy / (total - ix * iy + 1e-6)


def select(detections, config):
    labels = list(config["OWL_VOCAB"])
    kept = []
    for i, s, *box in detections:
        if s < config["MIN_SCORE"] or labels[i] not in config["KEEP"]:
            continue
        if not any(item[0] == i and overlap(item[2:], box) > 0.5 for item in kept):
            kept.append([i, s, *box])
    return kept


def crop(pic, box, pad):
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    bounds = (int(max(0, x0 - dx)), int(max(0, y0 - dy)),
              int(min(pic.width, x1 + dx)), int(min(pic.height, y1 + dy)))
    if bounds[2] - bounds[0] < 4 or bounds[3] - bounds[1] < 4:
        return None
    return pic.crop(bounds)


def features(x):
    import torch

    tensor = x if torch.is_tensor(x) else x.pooler_output
    return torch.nn.functional.normalize(tensor.float(), dim=-1)


def photo(info):
    from PIL import Image

    rel, expected, raw = info
    if raw is None:
        raw = (Path("/vol/castle5000") / rel).read_bytes()
    if digest(raw) != expected:
        raise ValueError(rel)
    pic = Image.open(io.BytesIO(raw))
    if pic.size != (1280, 720) or pic.format != "JPEG":
        raise ValueError(rel)
    return pic.convert("RGB")


@app.cls(gpu="L4", cpu=4, max_containers=2, timeout=900, retries=1, scaledown_window=30, volumes=MOUNTS,
         env={"DS314_HOI_SG_VOLUME": VOLUME} if VOLUME else {})
class Detector:
    @modal.enter()
    def setup(self):
        import torch
        from transformers import AutoModel, AutoProcessor, Owlv2ForObjectDetection, Owlv2Processor

        torch.set_num_threads(3)
        self.owl_proc = Owlv2Processor.from_pretrained(OWL, revision=OWL_REV, local_files_only=True)
        self.owl = Owlv2ForObjectDetection.from_pretrained(
            OWL, revision=OWL_REV, local_files_only=True,
        ).to("cuda").eval()
        self.sig_proc = AutoProcessor.from_pretrained(SIG, revision=SIG_REV, local_files_only=True)
        self.sig = AutoModel.from_pretrained(
            SIG, revision=SIG_REV, dtype=torch.float16, local_files_only=True,
        ).to("cuda").eval()

    def locate(self, images, config):
        import torch

        words = list(config["OWL_VOCAB"].values())
        inputs = self.owl_proc(text=[words] * len(images), images=images, return_tensors="pt").to("cuda")
        outputs = self.owl(**inputs)
        sizes = torch.tensor([[max(im.size)] * 2 for im in images], device="cuda")
        posts = self.owl_proc.post_process_grounded_object_detection(
            outputs, threshold=config["OWL_THRESHOLD"], target_sizes=sizes,
        )
        for post in posts:
            scores = post["scores"].tolist()
            labels = post["labels"].tolist()
            boxes = post["boxes"].tolist()
            ranked = sorted(zip(scores, labels, boxes, strict=True), reverse=True)
            yield [[int(i), round(s, 3), *[round(v, 1) for v in b]]
                   for s, i, b in ranked[:config["OWL_MAX_PER_IMAGE"]]]

    def classify(self, pending, text):
        import numpy as np
        import torch

        if not pending:
            return
        batch = self.sig_proc(images=[c for _, c in pending], return_tensors="pt").to("cuda")
        batch["pixel_values"] = batch["pixel_values"].half()
        img = features(self.sig.get_image_features(**batch))
        p = torch.softmax(self.sig.logit_scale.exp().float() * img @ text.T, dim=-1).cpu().numpy()
        if not np.isfinite(p).all():
            raise ValueError("Xác suất không hữu hạn.")
        for (row, _), prob in zip(pending, p, strict=True):
            row.append([[int(k), round(float(prob[k]), 4)] for k in np.argsort(-prob)[:5]])
        pending.clear()

    def enqueue(self, rel, pic, det, conf, text, *, records, pending):
        rows = select(det, conf)
        records.append({"image": Path(rel).name, "det": det, "rows": rows})
        for row in rows:
            region = crop(pic, row[2:], conf["PAD"])
            if region is None:
                row.append([])
            else:
                pending.append((row, region))
            if len(pending) == conf["BATCH"]:
                self.classify(pending, text)

    @modal.method()
    def infer(self, task):
        import torch
        import transformers

        start, group, conf = task
        begin = time.perf_counter()
        records, pending = [], []
        prompts = [f"a photo of a {word}" for word in conf["CLASSES"].values()]
        with torch.inference_mode():
            inputs = self.sig_proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt").to("cuda")
            text = features(self.sig.get_text_features(**inputs))
            for i in range(0, len(group), conf["OWL_BATCH"]):
                part = group[i:i + conf["OWL_BATCH"]]
                pics = [photo(x) for x in part]
                for (rel, _, _), pic, det in zip(part, pics, self.locate(pics, conf), strict=True):
                    self.enqueue(rel, pic, det, conf, text, records=records, pending=pending)
                    if len(records) % 50 == 0:
                        self.classify(pending, text)
            self.classify(pending, text)
        return start, records, {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                                "transformers": transformers.__version__, "seconds": time.perf_counter() - begin}

def inventory(catalog):
    root = Path(__file__).resolve().parents[2]
    pinned = json.loads((root / "scripts/rebuild_manifest.json").read_bytes())["derived"]["catalog.csv"]
    if digest(catalog.read_bytes()) != pinned:
        raise ValueError("Sai SHA-256 của catalog.csv")
    with catalog.open(encoding="utf8", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: Path(r["relative_path"]).name)
    if len(rows) != 5000 or len({r["imageID"] for r in rows}) != 5000:
        raise ValueError("Danh mục cần đúng 5.000 ảnh.")
    for row in rows:
        path = catalog.parent / row["relative_path"]
        if row["imageID"] != "day1_Kitchen_" + path.stem or digest(path.read_bytes()) != row["sha256"]:
            raise ValueError(path.name)
    return rows, pinned


def task(rows, base, config, offset):
    part = rows[offset:offset + SHARD]
    group = [(r["relative_path"], r["sha256"], None if VOLUME else (base / r["relative_path"]).read_bytes())
             for r in part]
    return offset, group, config


def validate(records, rows, conf):
    names = [Path(r["relative_path"]).name for r in rows]
    if [r["image"] for r in records] != names:
        raise ValueError("Sai thứ tự ảnh.")
    for record in records:
        if len(record["det"]) > conf["OWL_MAX_PER_IMAGE"]:
            raise ValueError("Quá số hộp.")
        for label, score, *box in record["det"]:
            if (not 0 <= label < len(conf["OWL_VOCAB"]) or not 0 <= score <= 1
                    or len(box) != 4 or not all(map(math.isfinite, box))):
                raise ValueError("Hộp OWLv2 không hợp lệ.")
        if [r[:6] for r in record["rows"]] != select(record["det"], conf):
            raise ValueError("Hộp xác nhận không khớp.")
        for *_, hits in record["rows"]:
            if len(hits) not in (0, 5) or any(not 0 <= k < len(conf["CLASSES"]) or not 0 <= p <= 1 for k, p in hits):
                raise ValueError("Điểm SigLIP2 không hợp lệ.")


def write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def pack(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode()


def dispatch(rows, folder, config, base):
    indices = list(range(0, len(rows), SHARD))
    todo = [i for i in indices if not (folder / f"{i}.json").is_file()]
    if todo:
        with modal.enable_output(), app.run():
            worker = Detector()
            jobs = (task(rows, base, config, i) for i in todo)
            for i, recs, meta in worker.infer.map(jobs, order_outputs=False):
                validate(recs, rows[i:i + SHARD], config)
                meta.update(app=app.app_id, utc=datetime.now(timezone.utc).isoformat())
                write(folder / f"{i}.json", pack({"records": recs, "meta": meta, "sha256": digest(pack(recs))}))
                print(i, len(recs), meta, flush=True)
    results, receipts = [], []
    for i in indices:
        chunk = json.loads((folder / f"{i}.json").read_bytes())
        if digest(pack(chunk["records"])) != chunk["sha256"]:
            raise ValueError(f"Sai mã băm tại ảnh {i}")
        validate(chunk["records"], rows[i:i + SHARD], config)
        results.extend(chunk["records"])
        receipts.append(chunk["meta"])
    return results, receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/jpeg_run/objects"))
    parser.add_argument("--mode", choices=("check", "pilot", "full"), default="check")
    args = parser.parse_args()
    conf = parameters()
    rows, pin = inventory(args.catalog)
    print(f"Đã kiểm {len(rows)} ảnh.", flush=True)
    if args.mode == "check":
        return
    if args.mode == "pilot":
        rows = rows[::625]
    spec = {"catalog_sha256": pin, "models": {OWL: OWL_REV, SIG: SIG_REV}, "params": conf,
            "code_sha256": digest(Path(__file__).read_bytes()), "mode": args.mode}
    folder = args.out / "parts" / digest(pack(spec))
    folder.mkdir(parents=True, exist_ok=True)
    records, meta = dispatch(rows, folder, conf, args.catalog.parent)
    export(records, meta, args.out if args.mode == "full" else args.out / "pilot", spec)


def export(records, meta, out, spec):
    out.mkdir(exist_ok=True, parents=True)
    outputs = {"owl_labels.json": pack(list(spec["params"]["OWL_VOCAB"])),
               "verify_classes.json": pack(list(spec["params"]["CLASSES"]))}
    for name, key in (("owl_all", "det"), ("verified", "rows")):
        outputs[name + ".jsonl"] = b"".join(pack({"image": row["image"], key: row[key]}) + b"\n" for row in records)
    summary = {"images": len(records), "detections": sum(len(r["det"]) for r in records),
               "candidates": sum(len(r["rows"]) for r in records),
               "classified": sum(bool(h[-1]) for r in records for h in r["rows"])}
    if not summary["classified"]:
        raise ValueError("Không có hộp được xác nhận.")
    for name, data in outputs.items():
        write(out / name, data)
    hashes = {name: digest(data) for name, data in outputs.items()}
    write(out / "receipt.json", pack(dict(**spec, **summary, workers=meta, outputs=hashes)))
    print(summary)


if __name__ == "__main__":
    main()
