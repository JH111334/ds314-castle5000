"""Sinh hộp Florence và mô tả Qwen từ JPEG, lưu theo nhóm để chạy tiếp."""

import argparse
import csv
import hashlib
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

import castle5000_finalize_metadata as core
import castle5000_metadata_modal_final as models

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = Path(os.environ.get("DS314_DATA_ROOT") or ROOT / "data").resolve()
SIZE = (1853, 1767, 1380)
BATCH = {"florence": 24, "qwen": 16}
app = modal.App("castle5000-jpeg-metadata")
settings = dict(gpu=["L4", "A10G"], cpu=3, max_containers=4, timeout=1200, retries=1, scaledown_window=30)


if volume := os.environ.get("DS314_HOI_SG_VOLUME"):
    settings["env"] = {"DS314_HOI_SG_VOLUME": volume}
    settings["volumes"] = {"/frames": modal.Volume.from_name(volume).with_mount_options(read_only=True)}


def jpeg(record, raw):
    from PIL import Image

    if raw is None:
        from pathlib import PurePosixPath
        path = PurePosixPath(record["relative_path"])
        if (len(path.parts) != 3 or path.parts[0] != "images"
                or path.parts[1] not in ("Batch1", "Batch2", "Batch3") or path.suffix != ".jpg"):
            raise ValueError(record["image_id"])
        raw = (Path("/frames/castle5000") / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(record["image_id"])
    with Image.open(io.BytesIO(raw), formats=["JPEG"]) as image:
        if image.size != (1280, 720):
            raise ValueError(image.size)
        return image.convert("RGB")


def inference(engine, payload):
    import torch
    import transformers

    key, rows, raw = payload
    begin = time.monotonic()
    images = [jpeg(r, b) for r, b in zip(rows, raw, strict=True)]
    with torch.inference_mode():
        predictions = engine.generate(images)
    result = [dict(imageID=row["image_id"], image_sha256=row["sha256"], error=None, **pred)
              for row, pred in zip(rows, predictions, strict=True)]
    return key, {"rows": result, "seconds": round(time.monotonic() - begin, 3),
                 "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                 "transformers": transformers.__version__, "time": datetime.now(timezone.utc).isoformat()}


def packaged(image):
    file = Path(models.__file__)
    return image.add_local_file(str(file), f"/root/{file.name}")


@app.cls(image=packaged(models.florence_image), **settings)
class Florence:
    @modal.enter()
    def load(self):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoProcessor

        torch.set_num_threads(2)
        path = Path(snapshot_download(core.FLORENCE, revision=core.FLORENCE_REVISION,
                                      allow_patterns=models.FLORENCE_FILES, token=False))
        if path.name != core.FLORENCE_REVISION or core.digest(path / "model.safetensors") != core.FLORENCE_WEIGHT_SHA:
            raise ValueError("Sai bản Florence.")
        model, info = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=True, use_safetensors=True,
            torch_dtype=torch.float16, attn_implementation="eager", output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Sai trọng số Florence.")
        self.model = model.to("cuda").eval()
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=True)

    def generate(self, images):
        import torch

        processor = self.processor
        data = processor(text=["<OD>"] * len(images), images=images, return_tensors="pt").to("cuda", torch.float16)
        ids = self.model.generate(**data, max_new_tokens=512, do_sample=False, num_beams=3)
        output = []
        for row, image in zip(ids.tolist(), images, strict=True):
            while row and row[-1] == processor.tokenizer.pad_token_id:
                row.pop()
            if not row or row[-1] != processor.tokenizer.eos_token_id or len(row) >= 513:
                raise ValueError("Florence cắt đầu ra.")
            text = processor.batch_decode([row], skip_special_tokens=False)[0]
            found = processor.post_process_generation(text, task="<OD>", image_size=image.size)["<OD>"]
            people, objects, flags = models.normalize_detections(found, image.size)
            output.append(dict(model=core.FLORENCE, revision=core.FLORENCE_REVISION, boxes=people, objects=objects,
                               files_sha256={"model.safetensors": core.FLORENCE_WEIGHT_SHA},
                               florence_candidate=len(people), flags=flags, raw=text))
        return output

    @modal.method()
    def predict(self, payload):
        return inference(self, payload)


@app.cls(image=packaged(models.qwen_image), **settings)
class Qwen:
    @modal.enter()
    def load(self):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        torch.set_num_threads(2)
        path = Path(snapshot_download(core.QWEN, revision=core.QWEN_REVISION, token=False,
                                      allow_patterns=["*.json", "*.txt", "*.safetensors"]))
        if path.name != core.QWEN_REVISION or any(core.digest(path / n) != s for n, s in core.QWEN_WEIGHTS.items()):
            raise ValueError("Sai bản Qwen.")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, local_files_only=True, use_safetensors=True, torch_dtype=torch.float16,
            attn_implementation="sdpa").to("cuda").eval()
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": models.PROMPT}]}]
        self.prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, images):
        for image in images:
            image.thumbnail((960, 960))
        inputs = self.processor(text=[self.prompt] * len(images), images=images,
                                return_tensors="pt", padding=True).to("cuda")
        ids = self.model.generate(**inputs, max_new_tokens=192, do_sample=False, return_dict_in_generate=False)
        suffix = ids[:, inputs["input_ids"].shape[1]:]
        eos = self.processor.tokenizer.eos_token_id
        output = []
        for row, text in zip(suffix.tolist(), self.processor.batch_decode(suffix, skip_special_tokens=True), strict=True):
            caption = " ".join(text.split())
            if not caption or eos not in row:
                raise ValueError("Qwen cắt đầu ra.")
            output.append(dict(model=core.QWEN, revision=core.QWEN_REVISION, caption_qwen=caption,
                               origin="qwen_direct", tokens=row.index(eos) + 1))
        return output

    @modal.method()
    def predict(self, payload):
        return inference(self, payload)


def save(path, payload):
    temp = path.with_suffix(".partial")
    temp.write_bytes(payload)
    temp.replace(path)


def encode(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n").encode()


def tasks(manifests, model):
    size = BATCH[model]
    return {f"b{i}_{j:04}": rows[j:j+size] for i, records in enumerate(manifests, 1)
            for rows in [list(records.values())] for j in range(0, len(rows), size)}


def verify(records, rows, model):
    for record, row in zip(records, rows, strict=True):
        if (row["imageID"] != record["image_id"] or row["image_sha256"] != record["sha256"]
                or row["error"] is not None):
            raise ValueError(record["image_id"])
        if model == "florence":
            core.florence_fields(row)
        elif (row["model"] != core.QWEN or row["revision"] != core.QWEN_REVISION
              or not row["caption_qwen"].strip()):
            raise ValueError(row["imageID"])


def batches(jobs, pending):
    for key in pending:
        records = jobs[key]
        if volume:
            yield key, records, [None] * len(records)
            continue
        raw = []
        for item in records:
            path = (DATA / item["relative_path"]).resolve()
            if not path.is_relative_to(DATA / "images") or path.stat().st_size > 12 * 1024**2:
                raise ValueError(item["image_id"])
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != item["sha256"]:
                raise ValueError(item["image_id"])
            raw.append(content)
        yield key, records, raw


def dispatch(manifests, out, model, pilot):
    source = {p.name: core.digest(p) for p in (Path(__file__), Path(core.__file__), Path(models.__file__))}
    folder = out / "parts" / model / hashlib.sha256(encode(source)).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    jobs = tasks(manifests, model)
    first = [f"b{i}_0000" for i in (1, 2, 3)]
    order = first if pilot else list(jobs)
    records = {}
    for key in order:
        path = folder / f"{key}.json"
        if path.is_file():
            saved = json.loads(path.read_bytes())
            verify(jobs[key], saved["rows"], model)
            records[key] = saved
    pending = [k for k in order if k not in records]
    if pending:
        with modal.enable_output(), app.run():
            runner = Florence() if model == "florence" else Qwen()
            run_id = app.app_id
            for key, result in runner.predict.map(batches(jobs, pending), order_outputs=False):
                if key not in pending or key in records:
                    raise ValueError(key)
                verify(jobs[key], result["rows"], model)
                result["app"] = run_id
                result["transport"] = "volume" if volume else "local"
                save(folder / f"{key}.json", encode(result))
                records[key] = result
                print(model, len(records), "/", len(order), key, result["seconds"], flush=True)
    if set(records) != set(order):
        raise ValueError("Thiếu nhóm.")
    rows = [r for key in order for r in records[key]["rows"]]
    name = model + ("_pilot" if pilot else "")
    save(out / f"{name}.json", encode({"rows": rows}))
    print(name, len(rows), flush=True)
    receipt = {"source": source, "count": len(rows), "modal": modal.__version__, "batch": BATCH[model],
               "sha256": core.digest(out / f"{name}.json"),
               "shards": {k: {a: v for a, v in records[k].items() if a != "rows"} for k in order}}
    save(out / f"{name}_receipt.json", encode(receipt))
    return core.by_id(rows, "imageID")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["florence", "qwen", "both"], default="both")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, default=DATA / "jpeg_run/metadata")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    base = DATA / "raw_rebuild"
    manifests = [core.batch_manifest(base / f"batch{i}.jsonl", i) for i in (1, 2, 3)]
    if tuple(map(len, manifests)) != SIZE or len(set().union(*manifests)) != sum(SIZE):
        raise ValueError("Thiếu mã hoặc trùng ảnh.")
    if args.backend in ("florence", "both"):
        detected = dispatch(manifests, out, "florence", args.pilot)
        if not args.pilot:
            for i, keys in enumerate(manifests, 1):
                boxes = [{"imageID": r["imageID"], "image_sha256": r["image_sha256"], "model": r["model"],
                          "revision": r["revision"], "coords": "xyxy_0_1000", "people": r["boxes"],
                          "objects": r["objects"], "flags": r["flags"]} for r in (detected[k] for k in keys)]
                save(out / f"BBOX-BATCH{i}.jsonl", b"".join(map(encode, boxes)))
    if args.backend in ("qwen", "both"):
        captions = dispatch(manifests, out, "qwen", args.pilot)
        if not args.pilot:
            detector = core.read_receipts([out / "florence.json"])
            old = core.read_csv(base / "sources/metadata_sample.csv")
            for i, keys in enumerate(manifests, 1):
                rows, evidence = core.finalize(keys, old, {k: detector[k] for k in keys}, {k: captions[k] for k in keys})
                stream = io.StringIO(newline="")
                writer = csv.DictWriter(stream, fieldnames=core.CSV8)
                writer.writeheader()
                writer.writerows(rows)
                save(out / f"METADATA-BATCH{i}.csv", stream.getvalue().encode("utf-8-sig"))
                save(out / f"PROVENANCE-BATCH{i}.jsonl", b"".join(map(encode, evidence)))


if __name__ == "__main__":
    main()
