"""Tạo biên nhận Florence hoặc Qwen từ ảnh trên Modal Volume riêng."""

import hashlib
import json
import os
import tarfile
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path, PurePosixPath

import modal

from castle5000_finalize_metadata import (
    FLORENCE, FLORENCE_REVISION, FLORENCE_WEIGHT_SHA, PERSON, QWEN, QWEN_REVISION,
    QWEN_WEIGHTS, batch_manifest, digest,
)

app = modal.App("castle5000-metadata-final")
mount = Path("/private")
volume = modal.Volume.from_name(os.environ.get("CASTLE_VOLUME", "castle5000-private"))
volume = volume.with_mount_options(read_only=True)
base = modal.Image.debian_slim(python_version="3.12")
core_file = str(Path(__file__).with_name("castle5000_finalize_metadata.py"))
florence_image = (
    base.pip_install("torch==2.7.1", "torchvision==0.22.1", index_url="https://download.pytorch.org/whl/cu126")
    .pip_install("transformers==4.51.3", "huggingface_hub==0.36.2", "timm==1.0.15",
                 "einops==0.8.1", "Pillow==11.3.0")
    .add_local_file(core_file, "/root/castle5000_finalize_metadata.py")
)
qwen_image = (
    base.pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==4.57.3", "huggingface_hub==0.36.2", "accelerate==1.12.0", "Pillow==11.3.0")
    .add_local_file(core_file, "/root/castle5000_finalize_metadata.py")
)
FLORENCE_FILES = [
    "LICENSE", "config.json", "configuration_florence2.py", "model.safetensors",
    "modeling_florence2.py", "preprocessor_config.json", "processing_florence2.py",
    "tokenizer.json", "tokenizer_config.json", "vocab.json",
]
PROMPT = (
    "Write a short English caption with 1 or 2 sentences for the image. "
    "Mention distinctive visible clothing, objects and their locations. "
    "Describe a visible pose or action if clear. Do not estimate the number of people, "
    "guess hidden objects, or infer contact from proximity. If this is a calibration chart, "
    "describe the visible chart features. Output the caption only."
)


def private_path(value: str) -> Path:
    """Giới hạn đường dẫn ở volume chỉ đọc."""
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError("Đường dẫn volume không hợp lệ.")
    root = mount.resolve()
    candidate = (root / path).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Đường dẫn vượt volume.")
    return candidate


def image_stream(rows: list[dict], root: str, archive: str, archive_sha256: str):
    """Đọc đúng JPEG đã khóa theo manifest."""
    path = private_path(archive) if archive else None
    if path and digest(path) != archive_sha256:
        raise ValueError("SHA archive không khớp.")
    context = tarfile.open(path) if path else nullcontext()
    with context as pack:
        for record in rows:
            relative = record["relative_path"]
            if pack:
                entry = pack.getmember(relative)
                if not entry.isfile() or entry.size > 12 * 1024**2:
                    raise ValueError(f"JPEG không hợp lệ: {relative}")
                stream = pack.extractfile(entry)
                if stream is None:
                    raise ValueError(f"Không đọc được ảnh: {relative}")
                with stream:
                    raw = stream.read()
            else:
                file = private_path(str(PurePosixPath(root) / relative))
                if file.stat().st_size > 12 * 1024**2:
                    raise ValueError(f"JPEG vượt giới hạn: {relative}")
                raw = file.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError(f"SHA JPEG không khớp: {relative}")
            yield record, raw


def _flag_person_box(people: list[dict], xyxy: tuple, flags: set) -> None:
    l, t, r, b = xyxy
    if l <= 8 or t <= 8 or r >= 992 or b >= 992:
        flags.add("occluded_edge")
    if (r-l)*(b-t) < 4500:
        flags.add("small_person_box")
    for item in people[:-1]:
        x, y, u, v = item["xyxy"]
        common = max(0, min(r, u)-max(l, x))*max(0, min(b, v)-max(t, y))
        if common > .55*min((u-x)*(v-y), (r-l)*(b-t)):
            flags.add("possible_merged_or_duplicate")


def normalize_detections(found: dict, size: tuple[int, int]) -> tuple[list[dict], list[dict], list[str]]:
    """Chuẩn hóa tọa độ và bỏ hộp trùng chính xác."""
    import math

    labels, boxes = found["labels"], found["bboxes"]
    if len(labels) != len(boxes) or len(boxes) > 256:
        raise ValueError("Nhãn và hộp detector không khớp.")
    people: list[dict] = []
    objects: list[dict] = []
    seen, flags = set(), set()
    for label, values in zip(labels, boxes, strict=True):
        name = " ".join(label.casefold().split())
        name = "person" if name in PERSON else name
        if (not name or len(name) > 80 or not any(c.isalpha() for c in name)
                or len(values) != 4 or not all(type(v) in (int, float) and math.isfinite(v) for v in values)):
            flags.add("invalid_box")
            continue
        xyxy = tuple(round(1000*v/axis) for v, axis in zip(values, size*2, strict=True))
        l, t, r, b = xyxy
        if min(xyxy) < 0 or max(xyxy) > 1000 or l >= r or t >= b:
            flags.add("invalid_box")
            continue
        if (name, xyxy) in seen:
            flags.add("duplicate_box")
            continue
        seen.add((name, xyxy))
        group, prefix = (people, "p") if name == "person" else (objects, "o")
        group.append({"id": f"{prefix}{len(group)}", "label": name, "xyxy": list(xyxy)})
        if name == "person":
            _flag_person_box(people, xyxy, flags)
    return people, objects, sorted(flags)


@app.function(image=florence_image, gpu=["A10", "L4"], timeout=7200, volumes={"/private": volume})
def florence(rows: list[dict], root: str, archive: str, archive_sha256: str) -> list[dict]:
    """Chạy nhận diện Florence và lưu đủ vùng vật."""
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    snapshot = Path(snapshot_download(FLORENCE, revision=FLORENCE_REVISION, allow_patterns=FLORENCE_FILES, token=False))
    sha = digest(snapshot / "model.safetensors")
    if snapshot.name != FLORENCE_REVISION or sha != FLORENCE_WEIGHT_SHA:
        raise ValueError("Weights Florence lệch khóa.")
    loaded: object = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=True, use_safetensors=True,
        torch_dtype=torch.float16, attn_implementation="eager", output_loading_info=True)
    if not isinstance(loaded, tuple) or len(loaded) != 2:
        raise ValueError("Thiếu thông tin nạp Florence.")
    model, loading = loaded
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Kiến trúc Florence lệch weights.")
    model.to("cuda").eval()
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=True)
    output = []
    for record, jpeg in image_stream(rows, root, archive, archive_sha256):
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as image:
            data = processor(text="<OD>", images=image.convert("RGB"), return_tensors="pt").to("cuda", torch.float16)
            with torch.inference_mode():
                ids = model.generate(**data, max_new_tokens=512, do_sample=False, num_beams=3)
            text = processor.batch_decode(ids, skip_special_tokens=False)[0]
            if ids.shape[-1] - 1 >= 512 or int(ids[0, -1]) != processor.tokenizer.eos_token_id:
                raise ValueError(f"Florence cắt đầu ra: {record['image_id']}")
            found = processor.post_process_generation(text, task="<OD>", image_size=image.size)["<OD>"]
            people, objects, flags = normalize_detections(found, image.size)
        output.append({"imageID": record["image_id"], "image_sha256": record["sha256"],
                       "model": FLORENCE, "revision": FLORENCE_REVISION, "files_sha256": {"model.safetensors": sha},
                       "boxes": people, "objects": objects, "florence_candidate": len(people), "flags": flags,
                       "raw": text, "error": None})
        if len(output) % 25 == 0:
            print(f"Florence {len(output)}/{len(rows)}", flush=True)
    return output


@app.function(image=qwen_image, gpu=["A10", "L4"], timeout=7200, volumes={"/private": volume})
def qwen(rows: list[dict], root: str, archive: str, archive_sha256: str) -> list[dict]:
    """Tạo caption ngắn cho từng JPEG."""
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from typing import Protocol, cast

    class TokenGenerator(Protocol):
        def generate(self, **inputs: object) -> torch.Tensor: ...

    snapshot = Path(snapshot_download(QWEN, revision=QWEN_REVISION, token=False,
                                      allow_patterns=["*.json", "*.txt", "*.safetensors"]))
    if snapshot.name != QWEN_REVISION or any(digest(snapshot / n) != sha for n, sha in QWEN_WEIGHTS.items()):
        raise ValueError("Weights Qwen lệch khóa.")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, use_safetensors=True, torch_dtype=torch.float16,
        attn_implementation="sdpa")
    module: torch.nn.Module = model
    module.to("cuda").eval()
    # Dùng tensor ID để cắt phần prompt trước khi giải mã.
    generator = cast(TokenGenerator, model)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    output = []
    for record, jpeg in image_stream(rows, root, archive, archive_sha256):
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as image:
            image.thumbnail((960, 960))
            data = processor(text=[prompt], images=[image.convert("RGB")], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                ids = generator.generate(**data, max_new_tokens=128, do_sample=False, return_dict_in_generate=False)
        new = ids[:, data["input_ids"].shape[1]:]
        text = " ".join(processor.batch_decode(new, skip_special_tokens=True)[0].split())
        if not text or new.shape[1] >= 128:
            raise ValueError(f"Qwen thiếu caption: {record['image_id']}")
        output.append({"imageID": record["image_id"], "image_sha256": record["sha256"], "model": QWEN,
                       "revision": QWEN_REVISION, "caption_qwen": text, "origin": "qwen_direct", "error": None})
        if len(output) % 25 == 0:
            print(f"Qwen {len(output)}/{len(rows)}", flush=True)
    return output


@app.local_entrypoint()
def main(backend: str, batch: int, manifest: str, manifest_sha256: str, output: str, root: str = ".",
         archive: str = "", archive_sha256: str = "", ids: str = "", shard: int = 0, shards: int = 1) -> None:
    """Khóa manifest và gọi GPU theo từng shard."""
    file = Path(manifest)
    target = Path(output)
    if (not os.environ.get("CASTLE_VOLUME") or target.exists() or digest(file) != manifest_sha256
            or bool(archive) != bool(archive_sha256) or not 0 <= shard < shards):
        raise ValueError("Kiểm tra volume, manifest, archive, shard và output.")
    selected = batch_manifest(file, batch)
    if ids:
        requested = Path(ids).read_text(encoding="utf-8-sig").split()
        if not requested or len(set(requested)) != len(requested) or not set(requested) <= selected.keys():
            raise ValueError("Danh sách ID ngoài batch hoặc bị trùng.")
        selected = {name: selected[name] for name in requested}
    ordered = list(selected.values())[shard::shards]
    if not ordered or backend not in {"florence", "qwen"}:
        raise ValueError("Shard rỗng hoặc backend sai.")
    runner = florence if backend == "florence" else qwen
    rows = runner.remote(ordered, root, archive, archive_sha256)
    if [r["imageID"] for r in rows] != [r["image_id"] for r in ordered]:
        raise ValueError("Kết quả GPU sai thứ tự hoặc thiếu ảnh.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"manifest_sha256": manifest_sha256, "batch": batch, "rows": rows}, stream, ensure_ascii=False)
        stream.write("\n")
