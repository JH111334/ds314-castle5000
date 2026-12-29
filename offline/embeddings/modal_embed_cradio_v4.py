"""Trích xuất vector ảnh C-RADIOv4-H + siglip2-g (1536D) cho CASTLE5000 trên Modal L40S.

Chia sẻ Modal Volume `ds314-hoi-sg-v1` (`/vol/castle5000/images`) với `modal_build_hoi_sg.py`
để không tải lại ảnh hai lần. Hỗ trợ `--mode dry-run | pilot | full`:
- `dry-run` (0 USD CPU): kiểm tra 5.000 ảnh theo `catalog.csv` và 24 vùng cắt chuẩn `regions.py`.
- `pilot` (Modal L40S): chạy 100 ảnh phân tầng + kiểm định parity `cos >= 0.9995` giữa adaptor
  `siglip2-g` và text tower `google/siglip2-giant-opt-patch16-384` + Data Sign Gate.
- `full` (Modal L40S): chạy đủ 5.000 ảnh (125.000 crop) có checkpoint từng cụm 500 ảnh trên Volume,
  tải bộ bundle `castle5000_cradiov4h_siglip2g` và vector truy vấn cục bộ về cục bộ.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import string
import sys
import time
from typing import TYPE_CHECKING, Any, Mapping, Protocol, TypedDict, cast

import modal
import numpy as np

if TYPE_CHECKING:
    import torch


class _TextLoader(Protocol):
    def __call__(self, model_id: str, *, revision: str) -> torch.nn.Module: ...


REPO_ROOT = Path(__file__).resolve().parents[2]
CRADIO_V4_H_MODEL_ID = "nvidia/C-RADIOv4-H"
CRADIO_V4_H_REVISION = "0057b339059c0b9e1b4ba996f975410ebbfdfcc8"
CRADIO_V4_H_ADAPTOR = "siglip2-g"
SIGLIP2_G_TEXT_MODEL_ID = "google/siglip2-giant-opt-patch16-384"
SIGLIP2_G_TEXT_REVISION = "a713301b217d38485fb2204c808367d10bc3cc40"


def _scale_box(box: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    if w == 1280 and h == 720:
        return box
    sx, sy = w / 1280.0, h / 720.0
    return (max(0, round(box[0] * sx)), max(0, round(box[1] * sy)), min(w, round(box[2] * sx)), min(h, round(box[3] * sy)))

APP_NAME = "ds314-embed-cradio-v4"
VOLUME_NAME = os.getenv("DS314_HOI_SG_VOLUME", "ds314-hoi-sg-v1")
RADIO_VERSION = "c-radio_v4-h"
EMBED_DIM = 1536
GLOBAL_MAX_SIDE = 672
CROP_SIZE = 384
PILOT_REL = "data/intermediate/hoi_sg/pilot100_manifest.json"
OUT_RECEIPT_DIR_REL = "data/intermediate/visual_vectors"
DEFAULT_BUNDLE_REL = "data/vectors/castle5000_cradiov4h_siglip2g"
PILOT_SANITY_QUERIES = [
    "a man in a red plaid shirt near the sink",
    "dark blue hoodie wearing apron",
    "opening the refrigerator door",
    "two people standing at the kitchen island",
    "washing dishes at the sink",
    "thay linh dung gan bon rua trong bep",
]
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


class CradioManifest(TypedDict, total=False):
    backend_id: str
    model: str
    revision: str
    adaptor: str
    text_model: str
    text_revision: str
    dim: int
    canonicalize_punct: bool
    rows: int
    gpu_name: str
    peak_vram_gb: float
    seconds_total: float
    min_text_parity_cos: float


class CropGeometrySpec(TypedDict):
    reg9_codes: list[str]
    reg9_boxes_1280: list[list[int]]
    win15_ids: list[str]
    win15_boxes_1280: list[list[int]]

_HF_TOKEN = os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGINGFACE_HUB_TOKEN", "").strip()
_HF_SECRETS = [modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN})] if _HF_TOKEN else []

cradio_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
cradio_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "torchvision>=0.20.0",
        "timm>=1.0.12",
        "einops>=0.8.0",
        "transformers>=4.49.0,<5.0.0",
        "sentencepiece>=0.2.0",
        "pillow>=10.0.0",
        "numpy>=1.26.0",
        "huggingface_hub>=0.25.0",
        "open_clip_torch>=2.26.0",
    )
)
app = modal.App(APP_NAME)


def _canonicalize_siglip2_text(text: str) -> str:
    return " ".join((text or "").replace("_", " ").translate(_PUNCT_TABLE).lower().split()).strip()


def _load_local_queries(repo_root: Path, *, required: bool = False) -> list[dict[str, str]]:
    """Đọc truy vấn do người chạy cung cấp."""
    path = repo_root / "data" / "local_queries.json"
    if not required and not path.is_file():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Cần danh sách truy vấn.")
    for row in rows:
        if not all(isinstance(row.get(k), str) and row[k].strip()
                   for k in ("query_id", "target_image_id", "query_vi", "query_en")):
            raise ValueError("Thiếu trường truy vấn.")
    return rows


def _select_pilot_rows(repo_root: Path, all_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pilot_path = repo_root / PILOT_REL
    if not pilot_path.is_file():
        raise FileNotFoundError(f"Thiếu {pilot_path}. Chạy `modal_build_hoi_sg.py --mode dry-run-pilot` trước.")
    p_data = json.loads(pilot_path.read_text(encoding="utf-8"))
    raw_entries = p_data.get("pilot_frames") or p_data.get("frames") or []
    by_id = {f"day1_Kitchen_{r['clip_id']}_{r['keyframe_id']}": r for r in all_rows}
    selected: list[dict[str, Any]] = []
    for entry in raw_entries:
        iid = str(entry["imageID"])
        if iid not in by_id:
            raise KeyError(f"Thiếu ảnh pilot {iid} ({entry.get('relative_path')}) trong image_root.")
        selected.append({**by_id[iid], "embedding_row": len(selected), "imageID": iid})
    return selected


def _assert_finite_unit(arr: np.ndarray, label: str) -> dict[str, Any]:
    f32 = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(f32).all():
        raise RuntimeError(f"DATA_SIGN_GATE_FAIL: {label} chứa NaN hoặc Inf.")
    flat = f32.reshape(-1, f32.shape[-1])
    norms = np.linalg.norm(flat, axis=1)
    zeros = int((norms <= 1e-8).sum())
    if zeros > 0:
        raise RuntimeError(f"DATA_SIGN_GATE_FAIL: {label} có {zeros} vector norm 0.")
    return {
        "shape": list(arr.shape),
        "norm_min": round(float(norms.min()), 6),
        "norm_max": round(float(norms.max()), 6),
        "zeros": zeros,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def _verify_text_parity_and_bench(radio: Any, bench_queries: list[dict[str, str]]) -> tuple[dict[str, Any], np.ndarray, bytes]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoProcessor, SiglipTextModel

    ada = radio.adaptors[CRADIO_V4_H_ADAPTOR]
    ada_tok = ada.tokenizer(PILOT_SANITY_QUERIES)
    ada_tok = ada_tok.to("cuda") if hasattr(ada_tok, "to") else {k: v.to("cuda") for k, v in ada_tok.items()}
    with torch.inference_mode():
        t_ada = F.normalize(ada.encode_text(ada_tok, normalize=True).float(), dim=-1)

    hf_proc = AutoProcessor.from_pretrained(SIGLIP2_G_TEXT_MODEL_ID, revision=SIGLIP2_G_TEXT_REVISION)
    hf_text = cast(_TextLoader, SiglipTextModel.from_pretrained)(SIGLIP2_G_TEXT_MODEL_ID, revision=SIGLIP2_G_TEXT_REVISION).cuda().eval()
    hf_inp = hf_proc(
        text=[_canonicalize_siglip2_text(q) for q in PILOT_SANITY_QUERIES],
        padding="max_length", max_length=64, truncation=True, return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        t_hf = F.normalize(hf_text(**hf_inp, return_dict=True).pooler_output.float(), dim=-1)

    pair_cos = [float(x) for x in F.cosine_similarity(t_ada, t_hf, dim=-1).cpu().tolist()]
    min_cos = float(min(pair_cos))
    max_diff = float((t_ada - t_hf).abs().max().item())
    if min_cos < 0.9995:
        raise RuntimeError(f"TEXT_PARITY_GATE_FAIL: min_cos={min_cos:.6f} < 0.9995 (diff={max_diff:.6f})")

    bench_npz_bytes = b""
    if bench_queries:
        with torch.inference_mode():
            in_vi = hf_proc(text=[_canonicalize_siglip2_text(q["query_vi"]) for q in bench_queries], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to("cuda")
            in_en = hf_proc(text=[_canonicalize_siglip2_text(q["query_en"]) for q in bench_queries], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to("cuda")
            vec_vi = F.normalize(hf_text(**in_vi, return_dict=True).pooler_output.float(), dim=-1).cpu().numpy().astype(np.float32)
            vec_en = F.normalize(hf_text(**in_en, return_dict=True).pooler_output.float(), dim=-1).cpu().numpy().astype(np.float32)
        buf = io.BytesIO()
        np.savez_compressed(buf, vec_vi=vec_vi, vec_en=vec_en)
        bench_npz_bytes = buf.getvalue()

    sanity_q_np = t_hf.cpu().numpy().astype(np.float32)
    del hf_text, hf_proc, t_ada, t_hf
    torch.cuda.empty_cache()
    parity = {"min_cos": round(min_cos, 6), "max_abs_diff": round(max_diff, 6), "per_query_cos": [round(x, 6) for x in pair_cos]}
    return parity, sanity_q_np, bench_npz_bytes


def _iter_crops(rgb, local_i, reg9_boxes, win15_boxes):
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    iw, ih = rgb.size
    for kind, boxes_1280 in (("reg9", reg9_boxes), ("win15", win15_boxes)):
        for j, box in enumerate(boxes_1280):
            sx0, sy0, sx1, sy1 = _scale_box(tuple(box), iw, ih)
            crop_im = rgb.crop((sx0, sy0, max(sx0 + 1, sx1), max(sy0 + 1, sy1))).resize((CROP_SIZE, CROP_SIZE), Image.Resampling.BICUBIC)
            yield to_tensor(crop_im), (kind, local_i, j)


def _load_chunk_images(chunk_rows, radio, reg9_boxes, win15_boxes) -> tuple[
    dict[tuple[int, int], list[tuple[int, torch.Tensor]]], list[torch.Tensor], list[tuple[str, int, int]]
]:
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    global_groups: dict[tuple[int, int], list[tuple[int, torch.Tensor]]] = {}
    crop_tensors: list[torch.Tensor] = []
    crop_targets: list[tuple[str, int, int]] = []
    img_root = Path("/vol/castle5000/images")

    for local_i, row in enumerate(chunk_rows):
        img_path = img_root / str(row["relative_path"]).replace("\\", "/").lstrip("./")
        if not img_path.is_file():
            raise FileNotFoundError(f"Thiếu ảnh trên Modal Volume: {img_path}")
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            iw, ih = rgb.size
            scale = min(float(GLOBAL_MAX_SIDE) / float(max(iw, ih)), 1.0)
            th, tw = radio.get_nearest_supported_resolution(max(16, int(round(ih * scale))), max(16, int(round(iw * scale))))
            global_groups.setdefault((th, tw), []).append((local_i, to_tensor(rgb.resize((tw, th), Image.Resampling.BICUBIC))))
            for tensor, target in _iter_crops(rgb, local_i, reg9_boxes, win15_boxes):
                crop_tensors.append(tensor)
                crop_targets.append(target)
    return global_groups, crop_tensors, crop_targets


def _encode_chunk_on_gpu(
    chunk_rows: list[dict[str, Any]],
    *,
    radio: Any,
    geom: Mapping[str, Any],
    global_batch: int,
    crop_batch: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    import torch.nn.functional as F

    reg9_boxes = geom["reg9_boxes_1280"]
    win15_boxes = geom["win15_boxes_1280"]
    m = len(chunk_rows)
    g_chunk = np.zeros((m, EMBED_DIM), dtype=np.float16)
    r_chunk = np.zeros((m, len(reg9_boxes), EMBED_DIM), dtype=np.float16)
    w_chunk = np.zeros((m, len(win15_boxes), EMBED_DIM), dtype=np.float16)

    def _forward(batch_tensors: list[torch.Tensor]) -> np.ndarray:
        x = torch.stack(batch_tensors, dim=0).cuda(non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = radio(x)
            head = out[CRADIO_V4_H_ADAPTOR]
            summary = head.summary if hasattr(head, "summary") else head[0]
            return F.normalize(summary.float(), dim=-1).cpu().numpy().astype(np.float16)

    global_groups, crop_tensors, crop_targets = _load_chunk_images(chunk_rows, radio, reg9_boxes, win15_boxes)

    for items in global_groups.values():
        for pos in range(0, len(items), global_batch):
            sub = items[pos : pos + global_batch]
            for (local_i, _), vec in zip(sub, _forward([t for _, t in sub])):
                g_chunk[local_i] = vec

    for pos in range(0, len(crop_tensors), crop_batch):
        sub_meta = crop_targets[pos : pos + crop_batch]
        for (kind, local_i, reg_j), vec in zip(sub_meta, _forward(crop_tensors[pos : pos + crop_batch])):
            if kind == "reg9":
                r_chunk[local_i, reg_j] = vec
            else:
                w_chunk[local_i, reg_j] = vec
    return g_chunk, r_chunk, w_chunk


def _assemble_and_write_bundle(
    out_dir: Path,
    chunks_dir: Path,
    rows_payload: list[dict[str, Any]],
    geom: Mapping[str, Any],
    *,
    chunk_size: int,
    meta_stats: Mapping[str, Any],
    sanity_q_np: np.ndarray,
) -> dict[str, Any]:
    import csv

    n_total = len(rows_payload)
    g_full = np.empty((n_total, EMBED_DIM), dtype=np.float16)
    r_full = np.empty((n_total, len(geom["reg9_codes"]), EMBED_DIM), dtype=np.float16)
    w_full = np.empty((n_total, len(geom["win15_ids"]), EMBED_DIM), dtype=np.float16)
    for c_start in range(0, n_total, chunk_size):
        c_end = min(n_total, c_start + chunk_size)
        with np.load(chunks_dir / f"chunk_{c_start:05d}_{c_end:05d}.npz") as npz:
            g_full[c_start:c_end], r_full[c_start:c_end], w_full[c_start:c_end] = npz["g"], npz["r"], npz["w"]

    gates = {
        "global": _assert_finite_unit(g_full, "global/embeddings.npy"),
        "reg9": _assert_finite_unit(r_full, "regions9_depth/region_embeddings.npy"),
        "win15": _assert_finite_unit(w_full, "windows15_place/window_embeddings.npy"),
    }
    np.save(out_dir / "global" / "embeddings.npy", g_full)
    np.save(out_dir / "regions9_depth" / "region_embeddings.npy", r_full)
    np.save(out_dir / "windows15_place" / "window_embeddings.npy", w_full)

    with (out_dir / "global" / "keyframe_map.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["embedding_row", "batch", "clip_id", "keyframe_id", "filename", "relative_path"])
        writer.writeheader()
        for idx, row in enumerate(rows_payload):
            writer.writerow({k: (idx if k == "embedding_row" else row[k]) for k in writer.fieldnames})

    common_meta = {"model": CRADIO_V4_H_MODEL_ID, "revision": CRADIO_V4_H_REVISION, "adaptor": CRADIO_V4_H_ADAPTOR, "dim": EMBED_DIM}
    (out_dir / "regions9_depth" / "regions.json").write_text(
        json.dumps({**common_meta, "codes": geom["reg9_codes"], "boxes": geom["reg9_boxes_1280"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (out_dir / "windows15_place" / "windows.json").write_text(
        json.dumps({**common_meta, "ids": geom["win15_ids"], "boxes": geom["win15_boxes_1280"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

    manifest: CradioManifest = {
        "backend_id": "c_radio_v4_h_siglip2g",
        "model": CRADIO_V4_H_MODEL_ID,
        "revision": CRADIO_V4_H_REVISION,
        "adaptor": CRADIO_V4_H_ADAPTOR,
        "text_model": SIGLIP2_G_TEXT_MODEL_ID,
        "text_revision": SIGLIP2_G_TEXT_REVISION,
        "dim": EMBED_DIM,
        "canonicalize_punct": True,
        "rows": n_total,
        "gpu_name": str(meta_stats["gpu_name"]),
        "peak_vram_gb": float(meta_stats["peak_vram_gb"]),
        "seconds_total": float(meta_stats["elapsed_s"]),
        "min_text_parity_cos": float(meta_stats["min_parity_cos"]),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    g32 = g_full.astype(np.float32)
    sanity_hits = {
        qt: [[f"day1_Kitchen_{rows_payload[int(r)]['clip_id']}_{rows_payload[int(r)]['keyframe_id']}", round(float((g32 @ sanity_q_np[qi])[int(r)]), 4)]
             for r in np.argsort(-(g32 @ sanity_q_np[qi]), kind="stable")[:3]]
        for qi, qt in enumerate(PILOT_SANITY_QUERIES)
    }
    rels = [
        "manifest.json", "global/keyframe_map.csv", "global/embeddings.npy",
        "regions9_depth/regions.json", "regions9_depth/region_embeddings.npy",
        "windows15_place/windows.json", "windows15_place/window_embeddings.npy",
    ]
    return {
        "manifest": manifest,
        "data_sign_gate": gates,
        "sanity_hits": sanity_hits,
        "file_sha256": {rel: _file_sha256(out_dir / rel) for rel in rels},
        "file_bytes": {rel: int((out_dir / rel).stat().st_size) for rel in rels},
    }


@app.function(
    image=cradio_image,
    gpu="L40S",
    cpu=6.0,
    memory=24576,
    timeout=7200,
    retries=0,
    max_containers=1,
    min_containers=0,
    volumes={"/vol": cradio_volume},
    secrets=_HF_SECRETS,
)
def encode_cradio_bundle_remote(
    rows_payload: list[dict[str, Any]],
    *,
    run_tag: str,
    geom: CropGeometrySpec,
    bench_queries: list[dict[str, str]],
    chunk_size: int = 500,
    global_batch: int = 32,
    crop_batch: int = 192,
) -> dict[str, Any]:
    """Điều phối tải C-RADIOv4-H, kiểm định parity, chunking và ghép bundle trên Modal L40S."""
    import torch

    cradio_volume.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    radio = (
        torch.hub.load("NVlabs/RADIO", "radio_model", version=RADIO_VERSION, progress=True, adaptor_names=[CRADIO_V4_H_ADAPTOR], trust_repo=True)
        .cuda()
        .eval()
    )
    if radio.training:
        raise RuntimeError("STATE_GUARD_FAIL: RADIOModel còn ở chế độ train sau .eval()")

    parity, sanity_q_np, bench_npz_bytes = _verify_text_parity_and_bench(radio, bench_queries)
    out_dir = Path(f"/vol/cradio_v4_out/{run_tag}")
    chunks_dir = out_dir / "_chunks"
    for d in (chunks_dir, out_dir / "global", out_dir / "regions9_depth", out_dir / "windows15_place"):
        d.mkdir(parents=True, exist_ok=True)

    chunks_reused = chunks_computed = 0
    for c_start in range(0, len(rows_payload), chunk_size):
        c_end = min(len(rows_payload), c_start + chunk_size)
        chunk_file = chunks_dir / f"chunk_{c_start:05d}_{c_end:05d}.npz"
        if chunk_file.is_file():
            chunks_reused += 1
            continue
        g_c, r_c, w_c = _encode_chunk_on_gpu(
            rows_payload[c_start:c_end], radio=radio, geom=geom, global_batch=global_batch, crop_batch=crop_batch,
        )
        np.savez(chunk_file, g=g_c, r=r_c, w=w_c)
        cradio_volume.commit()
        chunks_computed += 1

    meta_stats = {
        "gpu_name": str(torch.cuda.get_device_name(0)),
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated()) / (1024 ** 3), 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "min_parity_cos": parity["min_cos"],
    }
    bundled = _assemble_and_write_bundle(
        out_dir, chunks_dir, rows_payload, geom, chunk_size=chunk_size, meta_stats=meta_stats, sanity_q_np=sanity_q_np,
    )
    cradio_volume.commit()

    return {
        "status": "PASS",
        "run_tag": run_tag,
        "volume_out_dir": f"cradio_v4_out/{run_tag}",
        "text_parity": parity,
        "chunks": {"computed": chunks_computed, "reused": chunks_reused},
        "bench_npz_bytes": bench_npz_bytes,
        "telemetry": {
            "gpu_name": meta_stats["gpu_name"],
            "peak_vram_gb": meta_stats["peak_vram_gb"],
            "elapsed_s": meta_stats["elapsed_s"],
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda or ""),
            "images": len(rows_payload),
            "total_crops": len(rows_payload) * (1 + len(geom["reg9_codes"]) + len(geom["win15_ids"])),
        },
        **bundled,
    }


def _download_bundle_from_volume(remote_dir_rel: str, local_dir: Path, expected_sha: Mapping[str, str]) -> dict[str, str]:
    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded_sha: dict[str, str] = {}
    for rel, exp_sha in expected_sha.items():
        dst = local_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
        with tmp.open("wb") as fh:
            for chunk in cradio_volume.read_file(f"{remote_dir_rel}/{rel}"):
                fh.write(chunk)
        os.replace(tmp, dst)
        actual = _file_sha256(dst)
        if actual != exp_sha:
            raise RuntimeError(f"DOWNLOAD_SHA_MISMATCH ở {rel}: {actual} != {exp_sha}")
        downloaded_sha[rel] = actual
    return downloaded_sha


def run_dry_run(image_root: Path, catalog_csv: Path) -> int:
    ffe_src = str(REPO_ROOT / "app" / "src")
    if ffe_src not in sys.path:
        sys.path.insert(0, ffe_src)
    from build_naflex_kaggle import REGION_WINDOWS_V07, discover_image_rows
    from regions import boxes as region_boxes_fn

    rows = discover_image_rows(image_root, catalog_csv=catalog_csv)
    pilot_rows = _select_pilot_rows(REPO_ROOT, rows)
    reg9_b = region_boxes_fn(1280, 720)
    print(json.dumps({
        "mode": "dry-run", "vision_model": CRADIO_V4_H_MODEL_ID, "vision_revision": CRADIO_V4_H_REVISION,
        "adaptor": CRADIO_V4_H_ADAPTOR, "text_model": SIGLIP2_G_TEXT_MODEL_ID, "text_revision": SIGLIP2_G_TEXT_REVISION,
        "dim": EMBED_DIM, "catalog_rows": len(rows), "pilot_rows": len(pilot_rows),
        "reg9_count": len(reg9_b), "win15_count": len(REGION_WINDOWS_V07),
        "total_crops_full": len(rows) * (1 + len(reg9_b) + len(REGION_WINDOWS_V07)), "status": "PASS",
    }, ensure_ascii=False, indent=2))
    return 0


def _build_argument_parser() -> argparse.ArgumentParser:
    """Khai báo tham số dòng lệnh."""
    ap = argparse.ArgumentParser(description="Chạy C-RADIOv4-H siglip2-g embedding trên Modal L40S.")
    ap.add_argument("--mode", choices=("dry-run", "pilot", "full"), default="dry-run")
    ap.add_argument("--image-root", type=Path, default=REPO_ROOT / "data/images")
    ap.add_argument("--catalog", type=Path, default=REPO_ROOT / "data/catalog.csv")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--require-benchmark", action="store_true", help="Yêu cầu đủ truy vấn cục bộ.")
    return ap


def _write_bench_vectors(res, receipt_dir, bench_qs):
    bench_npz, bench_npz_sha = res.pop("bench_npz_bytes", b""), ""
    if bench_npz:
        bench_path = receipt_dir / "local_query_vecs_1536.npz"
        tmp_b = bench_path.with_name(f".{bench_path.name}.tmp.{os.getpid()}")
        tmp_b.write_bytes(bench_npz)
        os.replace(tmp_b, bench_path)
        bench_npz_sha = hashlib.sha256(bench_npz).hexdigest()
        (receipt_dir / "local_query_meta.json").write_text(json.dumps(bench_qs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return bench_npz_sha


def main(argv: list[str] | None = None) -> int:
    args = _build_argument_parser().parse_args(argv)
    bench_qs = _load_local_queries(REPO_ROOT, required=args.require_benchmark)

    if args.mode == "dry-run":
        return run_dry_run(args.image_root, args.catalog)
    if not _HF_TOKEN:
        raise SystemExit("Cần đặt biến môi trường HF_TOKEN.")

    ffe_src = str(REPO_ROOT / "app" / "src")
    if ffe_src not in sys.path:
        sys.path.insert(0, ffe_src)
    from build_naflex_kaggle import REGION_WINDOWS_V07, discover_image_rows
    from kaggle_host import atomic_write_json, verify_embed_dir
    from regions import CODES as REGION_CODES, boxes as region_boxes_fn

    all_rows = discover_image_rows(args.image_root, catalog_csv=args.catalog)
    target_rows = _select_pilot_rows(REPO_ROOT, all_rows) if args.mode == "pilot" else all_rows
    run_tag = "pilot100" if args.mode == "pilot" else "full5000"
    local_out = args.out_dir or (REPO_ROOT / OUT_RECEIPT_DIR_REL / "pilot100_bundle" if args.mode == "pilot" else REPO_ROOT / DEFAULT_BUNDLE_REL)
    receipt_dir = Path(os.environ.get("DS314_DATA_ROOT", "").strip() or REPO_ROOT / "data") / "intermediate/visual_vectors"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    geom: CropGeometrySpec = {
        "reg9_codes": list(REGION_CODES),
        "reg9_boxes_1280": [list(b) for b in region_boxes_fn(1280, 720)],
        "win15_ids": [x[0] for x in REGION_WINDOWS_V07],
        "win15_boxes_1280": [list(x[1]) for x in REGION_WINDOWS_V07],
    }

    started_at, t_wall = datetime.now(timezone.utc).isoformat(), time.perf_counter()
    with modal.enable_output(), app.run():
        res = encode_cradio_bundle_remote.remote(
            target_rows, run_tag=run_tag, geom=geom, bench_queries=bench_qs, chunk_size=args.chunk_size,
        )
    wall_s = round(time.perf_counter() - t_wall, 2)

    bench_npz_sha = _write_bench_vectors(res, receipt_dir, bench_qs)

    downloaded_sha = _download_bundle_from_volume(res["volume_out_dir"], local_out, res["file_sha256"])
    embed_verify = verify_embed_dir(local_out)
    if local_out.is_relative_to(REPO_ROOT):
        embed_verify["embed_dir"] = local_out.relative_to(REPO_ROOT).as_posix()
    receipt = {
        "schema_version": "ds314-cradio-v4-embed-receipt-v1", "mode": args.mode,
        "started_at_utc": started_at, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": wall_s,
        "local_bundle_dir": local_out.relative_to(REPO_ROOT).as_posix() if local_out.is_relative_to(REPO_ROOT) else str(local_out),
        "local_query_npz_sha256": bench_npz_sha, "downloaded_sha256": downloaded_sha,
        "kaggle_host_verify": embed_verify, **res,
    }
    receipt_path = receipt_dir / f"{run_tag}_receipt.json"
    atomic_write_json(receipt_path, receipt)
    print(json.dumps({
        "status": "PASS", "mode": args.mode, "rows": len(target_rows), "wall_s": wall_s,
        "telemetry": res["telemetry"], "min_text_parity_cos": res["text_parity"]["min_cos"],
        "receipt_relpath": receipt_path.relative_to(receipt_dir).as_posix(), "local_bundle_dir": receipt["local_bundle_dir"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
