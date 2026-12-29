"""Embed CASTLE5000 bằng SigLIP2 naflex trên GPU Modal: toàn khung + 9 vùng depth9-v1 + 15 cửa sổ theo place.

Mỗi keyframe 25 crop, crop đúng hộp (naflex tự giữ tỉ lệ, không đệm, không ép méo), processor mặc định
(max_num_patches=256), fp16, chuẩn hoá L2. Thứ tự dòng theo `keyframe_map.csv` (cột embedding_row).

Chuẩn bị (một lần): đưa ảnh lên Modal Volume, giữ cấu trúc theo cột relative_path, ví dụ
    modal volume create castle5000-keyframes
    modal volume put castle5000-keyframes "<thư mục ảnh>/Batch1/Batch1" /Batch1/Batch1   (lặp cho Batch2, Batch3)

Chạy (từ thư mục gốc repo):
    modal run offline/embeddings/embed_naflex_modal.py --keyframe-map <siglip2_output>/keyframe_map.csv --windows <windows15_spec.json>
    modal run offline/embeddings/embed_naflex_modal.py ... --limit 50          # chạy thử, ghi vào thư mục *_test
Tải kết quả về:
    modal volume get castle5000-siglip2-naflex /castle5000_siglip2_naflex_cc24074 <thư mục đích>
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import modal

MODEL = "google/siglip2-so400m-patch16-naflex"
REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"   # main 21/02/2025 (mã 6a96e4c... không tồn tại trên Hub)
IMAGES_VOLUME = "castle5000-keyframes"
OUTPUT_VOLUME = "castle5000-siglip2-naflex"
OUT_NAME = "castle5000_siglip2_naflex_cc24074"
HF_CACHE = "/hf"


def _download_model() -> None:
    from transformers import AutoModel, AutoProcessor
    AutoProcessor.from_pretrained(MODEL, revision=REVISION, cache_dir=HF_CACHE)
    AutoModel.from_pretrained(MODEL, revision=REVISION, cache_dir=HF_CACHE)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.0", "transformers==5.22.1", "pillow>=12", "numpy==2.*", "sentencepiece", "protobuf")
    .run_function(_download_model)          # trọng số nằm sẵn trong image, container không tải lại
)
app = modal.App("castle5000-siglip2-naflex", image=image)
images_vol = modal.Volume.from_name(IMAGES_VOLUME)
out_vol = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)


_WORKER: dict = {}


def _worker_init(rows: list[dict], region_boxes: list[list[int]], window_boxes: list[list[int]]) -> None:
    """Mỗi tiến trình CPU giữ một processor riêng (processor naflex chạy Python, luồng bị GIL chặn)."""
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(1)
    _WORKER.update(rows=rows, rb=[tuple(b) for b in region_boxes], wb=[tuple(b) for b in window_boxes],
                   proc=AutoProcessor.from_pretrained(MODEL, revision=REVISION, cache_dir=HF_CACHE))


def _prepare(start: int, count: int):
    """Đọc ảnh, cắt 25 crop/ảnh, chạy processor; trả mảng numpy (không đụng CUDA trong tiến trình con)."""
    from PIL import Image
    rows, crops, ok, skipped = _WORKER["rows"], [], [], []
    for i in range(start, min(start + count, len(rows))):
        try:
            img = Image.open(Path("/data") / rows[i]["relative_path"]).convert("RGB")
            if img.size != (1280, 720):
                raise ValueError(f"kích thước {img.size}")
        except Exception as exc:  # noqa: BLE001 - ghi lại rồi bỏ qua ảnh hỏng
            skipped.append((i, rows[i]["relative_path"], str(exc)))
            continue
        crops += [img] + [img.crop(b) for b in _WORKER["rb"]] + [img.crop(b) for b in _WORKER["wb"]]
        ok.append(i)
    if not crops:
        return ok, None, skipped
    enc = _WORKER["proc"](images=crops, return_tensors="np")
    return ok, {k: enc[k] for k in enc.keys()}, skipped


def _write_modal_outputs(
    out_name: str,
    rows: list[dict],
    mats: tuple,
    region_meta: tuple[list[list[int]], list[str], list[str], list[list[int]]],
    *,
    skipped: list,
    gpu_name: str,
    seconds_total: float,
    seconds_gpu: float,
) -> dict:
    import hashlib
    from datetime import datetime, timezone
    import numpy as np

    g_arr, r_arr, w_arr = mats
    region_boxes, region_codes, window_ids, window_boxes = region_meta
    root = Path("/out") / out_name
    for d in ("global", "regions9_depth", "windows15_place"):
        (root / d).mkdir(parents=True, exist_ok=True)
    np.save(root / "global" / "embeddings.npy", g_arr)
    np.save(root / "regions9_depth" / "region_embeddings.npy", r_arr)
    np.save(root / "windows15_place" / "window_embeddings.npy", w_arr)
    with open(root / "global" / "keyframe_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    common = {"model": MODEL, "revision": REVISION}
    (root / "regions9_depth" / "regions.json").write_text(
        json.dumps({**common, "version": "depth9-v1", "codes": region_codes, "boxes": region_boxes}, indent=1), encoding="utf-8"
    )
    (root / "windows15_place" / "windows.json").write_text(
        json.dumps({**common, "version": "lexicon-v0.7-windows15", "ids": window_ids, "boxes": window_boxes}, indent=1), encoding="utf-8"
    )

    def _stats(arr: np.ndarray) -> dict:
        flat = arr.reshape(-1, arr.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        return {
            "shape": list(arr.shape), "zero_vectors": int((norms == 0).sum()), "nan": int(np.isnan(flat).sum()),
            "norm_min": float(norms[norms > 0].min()) if (norms > 0).any() else 0.0,
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        }

    manifest = {
        **common, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "crop": "đúng hộp, không đệm, không resize trước (naflex giữ tỉ lệ)",
        "processor": "mặc định (max_num_patches=256)", "dtype": "float16", "normalize": "L2",
        "frame": [1280, 720], "rows": len(rows), "row_order": "global/keyframe_map.csv (embedding_row)",
        "files": {"global/embeddings.npy": _stats(g_arr), "regions9_depth/region_embeddings.npy": _stats(r_arr), "windows15_place/window_embeddings.npy": _stats(w_arr)},
        "skipped": skipped, "gpu": gpu_name, "seconds_total": round(seconds_total, 1), "seconds_gpu": round(seconds_gpu, 1),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    out_vol.commit()
    return manifest


def _run_modal_forward(model: Any, arrays: dict, count: int, nr: int, nw: int):
    import torch
    import torch.nn.functional as F

    inp = {k: torch.from_numpy(v).to("cuda", non_blocking=True) for k, v in arrays.items()}
    inp["pixel_values"] = inp["pixel_values"].half()
    with torch.inference_mode():
        out = model.get_image_features(**inp)
    feat = out.pooler_output if hasattr(out, "pooler_output") else out
    return F.normalize(feat.float(), dim=-1).cpu().numpy().astype("float16").reshape(count, 1 + nr + nw, -1)


@app.function(gpu="A100", cpu=16, memory=49152, timeout=3 * 3600,
              volumes={"/data": images_vol, "/out": out_vol})
def embed_all(rows: list[dict], region_boxes: list[list[int]], region_codes: list[str],
              window_ids: list[str], window_boxes: list[list[int]], *, out_name: str,
              images_per_batch: int = 8, workers: int = 14) -> dict:
    import multiprocessing as mp
    import time
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    import numpy as np
    import torch
    from transformers import AutoModel

    t_start = time.perf_counter()
    n, nr, nw = len(rows), len(region_boxes), len(window_boxes)
    g_arr, r_arr, w_arr = np.zeros((n, 1152), np.float16), np.zeros((n, nr, 1152), np.float16), np.zeros((n, nw, 1152), np.float16)
    skipped, starts = [], deque(range(0, n, images_per_batch))
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"), initializer=_worker_init, initargs=(rows, region_boxes, window_boxes))
    inflight = deque(pool.submit(_prepare, starts.popleft(), images_per_batch) for _ in range(min(2 * workers, len(starts))))
    device = torch.device("cuda")
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, cache_dir=HF_CACHE, dtype=torch.float16).to(device).eval()
    t_gpu, done_batches = 0.0, 0
    try:
        while inflight:
            ok, arrays, sk = inflight.popleft().result()
            if starts:
                inflight.append(pool.submit(_prepare, starts.popleft(), images_per_batch))
            skipped += sk
            done_batches += 1
            if arrays is None:
                continue
            t0 = time.perf_counter()
            vec = _run_modal_forward(model, arrays, len(ok), nr, nw)
            t_gpu += time.perf_counter() - t0
            g_arr[ok], r_arr[ok], w_arr[ok] = vec[:, 0], vec[:, 1:1 + nr], vec[:, 1 + nr:]
            if done_batches % 50 == 0 or not inflight:
                print(f"{min(done_batches * images_per_batch, n)}/{n} ảnh, {time.perf_counter() - t_start:.0f} s, GPU {t_gpu:.0f} s, VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)

    return _write_modal_outputs(
        out_name, rows, (g_arr, r_arr, w_arr), (region_boxes, region_codes, window_ids, window_boxes),
        skipped=skipped, gpu_name=torch.cuda.get_device_name(0), seconds_total=time.perf_counter() - t_start, seconds_gpu=t_gpu,
    )


@app.local_entrypoint()
def main(keyframe_map: str, windows: str, limit: int = 0, images_per_batch: int = 8):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app" / "src"))
    from regions import CODES, boxes          # regions.py không cần numpy: chạy được bằng Python có sẵn lệnh modal

    with open(keyframe_map, encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["embedding_row"]))
    if [int(r["embedding_row"]) for r in rows] != list(range(len(rows))):
        raise SystemExit("embedding_row không liên tục 0..N-1")
    for r in rows:
        r.pop("absolute_path", None)                       # đường dẫn Kaggle cũ, không dùng
        r["image_id"] = f"day1_Kitchen_{r['clip_id']}_{r['keyframe_id']}"   # như keyframe_index.make_image_id
    spec = json.loads(Path(windows).read_text(encoding="utf-8"))
    if limit:
        rows = rows[:limit]
    out_name = OUT_NAME + ("_test" if limit else "")
    manifest = embed_all.remote(
        rows, [list(b) for b in boxes()], CODES, spec["ids"], spec["boxes"],
        out_name=out_name, images_per_batch=images_per_batch,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "skipped"}, ensure_ascii=False, indent=1))
    print(f"Bỏ qua {len(manifest['skipped'])} ảnh: {manifest['skipped'][:5]}")
    print(f"Tải về: modal volume get {OUTPUT_VOLUME} /{out_name} <thư mục đích>")
