"""Mã hóa toàn thân và hai vùng trang phục theo thứ tự ảnh cắt của Hào."""

import csv
import hashlib
import io
import json
from pathlib import Path

import modal

MODEL = "google/siglip2-so400m-patch16-naflex"
REV = "cc24074f717b612951c2dead130904ab9b65a81e"
BANDS = {"full": (0, 1), "upper": (0.10, 0.55), "lower": (0.50, 0.95)}
SHARD = 384


def cache_model():
    from transformers import AutoModel, AutoProcessor

    AutoProcessor.from_pretrained(MODEL, revision=REV)
    AutoModel.from_pretrained(MODEL, revision=REV)


image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("transformers==4.57.6", "numpy==2.3.1", "pillow==11.3.0", "sentencepiece", "protobuf")
         .run_function(cache_model))
app = modal.App("ds314-person-bands", image=image)


@app.cls(gpu="L4", cpu=3, max_containers=4, timeout=900, retries=1, scaledown_window=30)
class Encoder:
    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModel, AutoProcessor

        torch.set_num_threads(2)
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            MODEL, revision=REV, dtype=torch.float16, local_files_only=True,
        ).to("cuda").eval()

    @modal.method()
    def encode(self, task):
        import numpy as np
        import torch
        from PIL import Image

        offset, photos = task
        arrays = {}
        for name, (top, bottom) in BANDS.items():
            result = []
            for start in range(0, len(photos), 64):
                batch = []
                for raw in photos[start:start + 64]:
                    pic = Image.open(io.BytesIO(raw)).convert("RGB")
                    batch.append(pic.crop((0, int(pic.height * top), pic.width, int(pic.height * bottom))))
                inputs = self.processor(images=batch, return_tensors="pt").to("cuda")
                inputs["pixel_values"] = inputs["pixel_values"].half()
                with torch.inference_mode():
                    v = self.model.get_image_features(**inputs)
                    if not torch.is_tensor(v):
                        v = v.pooler_output
                    result.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy())
            arrays[name] = np.concatenate(result).astype(np.float16)
        return offset, arrays


def batches(paths, offsets):
    for i in offsets:
        yield i, [p.read_bytes() for p in paths[i:i + SHARD]]


def validate(part, count):
    import numpy as np

    if set(part) != set(BANDS):
        raise ValueError("Thiếu vùng trang phục.")
    for values in part.values():
        if values.shape != (count, 1152) or not np.isfinite(values).all():
            raise ValueError("Vector không hợp lệ.")
        if not np.allclose(np.linalg.norm(values.astype(np.float32), axis=1), 1, atol=0.002):
            raise ValueError("Sai chuẩn vector.")


def _combine(parts, offsets, paths, manifest):
    import numpy as np

    arrays = {k: [] for k in BANDS}
    for i in offsets:
        with np.load(parts / f"{i}.npz", allow_pickle=False) as z:
            part = dict(z)
        validate(part, min(SHARD, len(paths) - i))
        for name in BANDS:
            arrays[name].append(part[name])
    outputs = {"people_manifest_used.csv": manifest.read_bytes()}
    for name, chunks in arrays.items():
        buffer = io.BytesIO()
        np.save(buffer, np.concatenate(chunks))
        outputs[f"img_{name}.npy"] = buffer.getvalue()
    return outputs


@app.local_entrypoint()
def main(crops: str, output: str, expected: int = 13170):
    import numpy as np

    root, dest = Path(crops).resolve(), Path(output)
    manifest = root / "people_manifest.csv"
    rows = list(csv.DictReader(manifest.open(encoding="utf8")))
    paths = [(root / row["crop"]).resolve() for row in rows]
    if (root / "people").is_symlink():
        raise ValueError("Thư mục ảnh không được là liên kết.")
    if expected < 1 or len(set(paths)) != expected or len(paths) != expected:
        raise ValueError("Sai số ảnh cắt riêng biệt.")
    digest = hashlib.sha256(manifest.read_bytes() + REV.encode() + json.dumps(BANDS).encode())
    for p in paths:
        if not p.is_relative_to(root / "people") or p.suffix != ".jpg":
            raise ValueError("Đường dẫn ảnh cắt không hợp lệ.")
        digest.update(hashlib.sha256(p.read_bytes()).digest())
    parts = dest / "parts" / digest.hexdigest()
    parts.mkdir(parents=True, exist_ok=True)
    offsets = list(range(0, len(paths), SHARD))
    todo = [i for i in offsets if not (parts / f"{i}.npz").exists()]
    worker = Encoder()
    for i, result in worker.encode.map(batches(paths, todo), order_outputs=False):
        validate(result, min(SHARD, len(paths) - i))
        temp = parts / f"{i}.tmp.npz"
        np.savez(temp, **result)
        temp.replace(parts / f"{i}.npz")
        print(f"Đã mã hóa {i}..{i + len(result['full']) - 1}", flush=True)
    outputs = _combine(parts, offsets, paths, manifest)
    for name, content in outputs.items():
        if (dest / name).exists() and (dest / name).read_bytes() != content:
            raise FileExistsError(name)
    for name, content in outputs.items():
        (dest / name).write_bytes(content)
    print(json.dumps({n: hashlib.sha256(v).hexdigest() for n, v in outputs.items()}))
