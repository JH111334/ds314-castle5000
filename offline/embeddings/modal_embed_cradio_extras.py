"""Chạy các nhánh bổ sung Wave 2B cho C-RADIOv4-H siglip2-g và SigLIP2 trên Modal L40S.

Hỗ trợ 4 tác vụ qua `--task`:
- `dry-run` (CPU, 0 USD): kiểm tra pilot100, 5.000 frame, lưới patch `576x1024` (`36x64`) và 12.716 person crop.
- `spatial-pilot` (Modal L40S): chạy 1 forward pass/ảnh trên Pilot-100, đối chứng 4 biến thể pooling
  (`B1_raw_mean`, `B2_unit_mean`, `B3a_map_head_raw`, `B3b_map_head_ln`) với Cách A và text-to-region gate.
- `spatial-full` (Modal L40S): chạy 5.000 frame với biến thể spatial đạt gate + encode `local` bằng SigLIP2-1152D.
- `person-crops` (Modal L40S): encode 12.716 person crop giữ nguyên tỷ lệ khung hình ở chiều 1536D (`img_full.npy`).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import string
import sys
import time
from typing import TYPE_CHECKING, Any, Mapping, TypedDict

import modal
import numpy as np

if TYPE_CHECKING:
    import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
CRADIO_V4_H_MODEL_ID = "nvidia/C-RADIOv4-H"
CRADIO_V4_H_REVISION = "0057b339059c0b9e1b4ba996f975410ebbfdfcc8"
CRADIO_V4_H_ADAPTOR = "siglip2-g"
SIGLIP2_G_TEXT_MODEL_ID = "google/siglip2-giant-opt-patch16-384"
SIGLIP2_G_TEXT_REVISION = "a713301b217d38485fb2204c808367d10bc3cc40"
SIGLIP2_NAFLEX_MODEL_ID = "google/siglip2-so400m-patch16-naflex"
SIGLIP2_NAFLEX_REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"

APP_NAME = "ds314-cradio-v4-extras"
VOLUME_NAME = os.getenv("DS314_HOI_SG_VOLUME", "ds314-hoi-sg-v1")
RADIO_VERSION = "c-radio_v4-h"
EMBED_DIM = 1536
SPATIAL_TARGET_H, SPATIAL_TARGET_W = 576, 1024
PERSON_MAX_SIDE = 384
PILOT_REL = "data/intermediate/hoi_sg/pilot100_manifest.json"
OUT_RECEIPT_DIR_REL = "data/intermediate/visual_vectors"
DEFAULT_BUNDLE_REL = "data/vectors/castle5000_cradiov4h_siglip2g"
DEFAULT_PERSON_1536_REL = "data/vectors/castle5000_person_crops_cradiov4h_1536"
PILOT_SANITY_QUERIES = [
    "a man in a red plaid shirt near the sink",
    "dark blue hoodie wearing apron",
    "opening the refrigerator door",
    "two people standing at the kitchen island",
    "washing dishes at the sink",
    "thay linh dung gan bon rua trong bep",
]
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


class SpatialRunSpec(TypedDict):
    variant: str
    target_h: int
    target_w: int
    reg9_codes: list[str]
    reg9_boxes_1280: list[list[int]]
    win15_ids: list[str]
    win15_boxes_1280: list[list[int]]


class PersonCropRow(TypedDict):
    crop: str
    imageID: str
    relative_path: str
    x0: int
    y0: int
    x1: int
    y1: int
    src: str

_HF_TOKEN = os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGINGFACE_HUB_TOKEN", "").strip()
_HF_SECRETS = [modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN})] if _HF_TOKEN else []

cradio_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
extras_image = (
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


def _canon_text(text: str) -> str:
    return " ".join((text or "").replace("_", " ").translate(_PUNCT_TABLE).lower().split()).strip()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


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


def _box_to_patch_slice(box_1280: list[int] | tuple[int, int, int, int], h_p: int, w_p: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (float(box_1280[0]), float(box_1280[1]), float(box_1280[2]), float(box_1280[3]))
    px0 = max(0, min(w_p - 1, int(math.floor(x0 * w_p / 1280.0))))
    px1 = min(w_p, max(px0 + 1, int(math.ceil(x1 * w_p / 1280.0))))
    py0 = max(0, min(h_p - 1, int(math.floor(y0 * h_p / 720.0))))
    py1 = min(h_p, max(py0 + 1, int(math.ceil(y1 * h_p / 720.0))))
    return py0, py1, px0, px1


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
    p_data = json.loads((repo_root / PILOT_REL).read_text(encoding="utf-8"))
    raw_entries = p_data.get("pilot_frames") or p_data.get("frames") or []
    by_id = {f"day1_Kitchen_{r['clip_id']}_{r['keyframe_id']}": r for r in all_rows}
    return [{**by_id[str(e["imageID"])], "embedding_row": i, "imageID": str(e["imageID"])} for i, e in enumerate(raw_entries)]


def _extract_roster_person_crops(repo_root: Path, all_rows: list[dict[str, Any]]) -> tuple[list[PersonCropRow], str]:
    roster_path = repo_root / "data/index_assets/roster.jsonl"
    by_id = {f"day1_Kitchen_{r['clip_id']}_{r['keyframe_id']}": str(r["relative_path"]).replace("\\", "/").lstrip("./") for r in all_rows}
    seen_crops: set[str] = set()
    rows: list[PersonCropRow] = []
    for line in roster_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        iid = str(rec["imageID"])
        rel_path = by_id[iid]
        for it in rec.get("items") or []:
            cname = str(it.get("crop") or "").strip()
            if not cname:
                continue
            if cname in seen_crops:
                raise ValueError(f"Trùng tên crop trong roster.jsonl: {cname}")
            seen_crops.add(cname)
            bx = [int(v) for v in it["bbox"]]
            if not (0 <= bx[0] < bx[2] <= 1280 and 0 <= bx[1] < bx[3] <= 720):
                raise ValueError(f"Bbox vượt biên 1280x720 cho {cname}: {bx}")
            rows.append({
                "crop": cname, "imageID": iid, "relative_path": rel_path,
                "x0": bx[0], "y0": bx[1], "x1": bx[2], "y1": bx[3], "src": str(it.get("src") or ""),
            })
    return rows, _file_sha256(roster_path)


def _extract_pooler(out: Any) -> Any:
    return out.pooler_output if hasattr(out, "pooler_output") else out


def _pool_patch_tokens(tokens: Any, variant: str, post_ln: Any, vis_head: Any) -> Any:
    import torch
    import torch.nn.functional as F

    if variant == "B1_raw_mean":
        return F.normalize(tokens.float().mean(dim=1), dim=-1)
    if variant == "B2_unit_mean":
        return F.normalize(F.normalize(tokens.float(), dim=-1).mean(dim=1), dim=-1)
    if variant == "B3a_map_head_raw":
        with torch.inference_mode():
            out = vis_head(tokens.to(next(vis_head.parameters()).dtype))
        return F.normalize(out.float(), dim=-1)
    if variant == "B3b_map_head_ln":
        with torch.inference_mode():
            dt = next(vis_head.parameters()).dtype
            out = vis_head(post_ln(tokens.to(dt)))
        return F.normalize(out.float(), dim=-1)
    raise ValueError(f"Biến thể spatial không hợp lệ: {variant}")


def _extract_spatial_tokens(sub, img_root: Path, radio, tw: int, th: int) -> tuple[torch.Tensor, torch.Tensor]:
    from PIL import Image
    import torch
    from torchvision.transforms.functional import to_tensor
    tens: list[torch.Tensor] = []
    for row in sub:
        img_path = img_root / str(row["relative_path"]).replace("\\", "/").lstrip("./")
        with Image.open(img_path) as im:
            tens.append(to_tensor(im.convert("RGB").resize((tw, th), Image.Resampling.BICUBIC)))
    x = torch.stack(tens, dim=0).cuda(non_blocking=True)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res = radio(x)[CRADIO_V4_H_ADAPTOR]
        s_vec = res.summary if hasattr(res, "summary") else res[0]
        f_tok = res.features if hasattr(res, "features") else res[1]
    return s_vec, f_tok


def _store_pooled_features(out_map, start, grid, flat_all, slices, *, post_ln, vis_head):
    size = len(grid)
    batch = slice(start, start + size)
    for variant, result in out_map.items():
        result["g"][batch] = _pool_patch_tokens(flat_all, variant, post_ln, vis_head).cpu().numpy()
        for field, windows in zip(("r", "w"), slices, strict=True):
            for j, (y0, y1, x0, x1) in enumerate(windows):
                tok = grid[:, y0:y1, x0:x1, :].reshape(size, -1, EMBED_DIM)
                vec = _pool_patch_tokens(tok, variant, post_ln, vis_head)
                result[field][batch, j] = vec.cpu().numpy().astype(np.float16)


def _extract_features_batch(
    chunk_rows: list[dict[str, Any]],
    *,
    radio: Any,
    spec: SpatialRunSpec,
    variants: list[str],
    post_ln: Any,
    vis_head: Any,
    batch_size: int = 8,
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray, dict[str, Any]]:
    import torch.nn.functional as F

    th, tw = radio.get_nearest_supported_resolution(spec["target_h"], spec["target_w"])
    ps = int(getattr(radio, "patch_size", 16))
    h_p, w_p = th // ps, tw // ps
    reg9_slices = [_box_to_patch_slice(b, h_p, w_p) for b in spec["reg9_boxes_1280"]]
    win15_slices = [_box_to_patch_slice(b, h_p, w_p) for b in spec["win15_boxes_1280"]]
    n = len(chunk_rows)
    sums = np.zeros((n, EMBED_DIM), dtype=np.float32)
    out_map: dict[str, dict[str, np.ndarray]] = {
        v: {
            "g": np.zeros((n, EMBED_DIM), dtype=np.float32),
            "r": np.zeros((n, len(reg9_slices), EMBED_DIM), dtype=np.float16),
            "w": np.zeros((n, len(win15_slices), EMBED_DIM), dtype=np.float16),
        }
        for v in variants
    }
    img_root = Path("/vol/castle5000/images")
    shape_info: dict[str, Any] = {}

    for start in range(0, n, batch_size):
        sub = chunk_rows[start : start + batch_size]
        s_vec, f_tok = _extract_spatial_tokens(sub, img_root, radio, tw, th)
        if not shape_info:
            ada = radio.adaptors[CRADIO_V4_H_ADAPTOR]
            shape_info = {
                "resolved_hw": [int(th), int(tw)],
                "patch_grid": [int(h_p), int(w_p)],
                "patch_size": ps,
                "min_resolution_step": int(getattr(radio, "min_resolution_step", ps)),
                "summary_shape": list(s_vec.shape),
                "features_shape": list(f_tok.shape),
                "feat_mlp": type(getattr(ada, "feat_mlp", None)).__name__,
                "vision_head": type(vis_head).__name__ if vis_head is not None else None,
            }
        grid = f_tok.view(len(sub), h_p, w_p, EMBED_DIM)
        sums[start : start + len(sub)] = F.normalize(s_vec.float(), dim=-1).cpu().numpy()
        flat_all = f_tok.reshape(len(sub), h_p * w_p, EMBED_DIM)
        _store_pooled_features(out_map, start, grid, flat_all, (reg9_slices, win15_slices), post_ln=post_ln, vis_head=vis_head)
    return out_map, sums, shape_info


def _load_siglip2g_teacher_heads() -> tuple[Any, Any, Any, Any]:
    from transformers import AutoModel, AutoProcessor

    proc = AutoProcessor.from_pretrained(SIGLIP2_G_TEXT_MODEL_ID, revision=SIGLIP2_G_TEXT_REVISION)
    mod = AutoModel.from_pretrained(SIGLIP2_G_TEXT_MODEL_ID, revision=SIGLIP2_G_TEXT_REVISION).cuda().eval()
    vm = mod.vision_model
    post_ln = getattr(vm, "post_layernorm", None)
    head = getattr(vm, "head", None)
    return mod, proc, post_ln, head


def _load_radio_with_cache() -> Any:
    import torch

    hub_dir = Path("/vol/cradio_v4_out/_torch_hub_cache")
    hf_dir = Path("/vol/cradio_v4_out/_hf_cache")
    hub_dir.mkdir(parents=True, exist_ok=True)
    hf_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_dir)
    os.environ["TORCH_HOME"] = str(hub_dir)
    torch.hub.set_dir(str(hub_dir))

    local_repo = hub_dir / "NVlabs_RADIO_main"
    if (local_repo / "hubconf.py").is_file():
        return torch.hub.load(str(local_repo), "radio_model", source="local", version=RADIO_VERSION, adaptor_names=[CRADIO_V4_H_ADAPTOR], trust_repo=True).cuda().eval()

    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            mod = torch.hub.load("NVlabs/RADIO", "radio_model", version=RADIO_VERSION, progress=True, adaptor_names=[CRADIO_V4_H_ADAPTOR], trust_repo=True).cuda().eval()
            cradio_volume.commit()
            return mod
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"RADIO hub load failed after 4 attempts: {last_exc}") from last_exc


def _pilot_queries(t_proc, t_mod, bench_queries, pilot_rows):
    import torch
    import torch.nn.functional as F
    with torch.inference_mode():
        q_s = t_proc(text=[_canon_text(q) for q in PILOT_SANITY_QUERIES], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to("cuda")
        sq_np = F.normalize(_extract_pooler(t_mod.get_text_features(**q_s)).float(), dim=-1).cpu().numpy()
        b_in_en = [q for q in bench_queries if q["target_image_id"] in {r["imageID"] for r in pilot_rows}]
        if not b_in_en:
            return sq_np, np.empty((0, sq_np.shape[1]), dtype=np.float32), []
        q_b = t_proc(text=[_canon_text(q["query_en"]) for q in b_in_en], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to("cuda")
        bq_np = F.normalize(_extract_pooler(t_mod.get_text_features(**q_b)).float(), dim=-1).cpu().numpy()
    return sq_np, bq_np, b_in_en


def _pilot_ranks(w_mat, r_mat, bq_np, b_in_en, id_to_row):
    pos_ranks = {}
    for qi, q in enumerate(b_in_en):
        sc_w = np.sort(w_mat @ bq_np[qi], axis=1)[:, -2:].mean(axis=1)
        sc_r = (r_mat @ bq_np[qi]).max(axis=1)
        reg_sc = 0.5 * (sc_w + sc_r)
        order = np.argsort(-reg_sc, kind="stable").tolist()
        pos_ranks[q["query_id"]] = {
            "reg_rank": order.index(id_to_row[q["target_image_id"]]) + 1,
            "reg_score_std": round(float(reg_sc.std()), 6),
            "reg_score_max": round(float(reg_sc.max()), 5),
            "reg_score_mean": round(float(reg_sc.mean()), 5),
        }
    return pos_ranks


def _evaluate_pooling(pilot_rows, out_map, sums, ma_r, ma_w, *, sq_np, bq_np, b_in_en) -> dict[str, dict]:
    id_to_row = {r["imageID"]: i for i, r in enumerate(pilot_rows)}
    eval_table: dict[str, Any] = {}
    cand_pool = {"MethodA_crop": {"r": ma_r, "w": ma_w, "g": sums}}
    for v in out_map:
        cand_pool[v] = {"r": out_map[v]["r"].astype(np.float32), "w": out_map[v]["w"].astype(np.float32), "g": out_map[v]["g"]}

    for name, dat in cand_pool.items():
        r_mat, w_mat = dat["r"], dat["w"]
        cos_g = float((dat["g"] * sums).sum(axis=1).mean())
        cos_r = float((r_mat * ma_r).sum(axis=-1).mean())
        cos_w = float((w_mat * ma_w).sum(axis=-1).mean())
        w_scores = np.sort(w_mat @ sq_np.T, axis=1)[:, -2:].mean(axis=1)
        r_scores = (r_mat @ sq_np.T).max(axis=1)
        both_sanity = 0.5 * (w_scores + r_scores)
        pos_ranks = _pilot_ranks(w_mat, r_mat, bq_np, b_in_en, id_to_row)
        eval_table[name] = {
            "cos_global_vs_summary": round(cos_g, 5),
            "cos_reg9_vs_methodA": round(cos_r, 5),
            "cos_win15_vs_methodA": round(cos_w, 5),
            "sanity_reg_std_mean": round(float(both_sanity.std(axis=0).mean()), 6),
            "sanity_top1_hits": {PILOT_SANITY_QUERIES[i]: pilot_rows[int(np.argmax(both_sanity[:, i]))]["imageID"] for i in range(len(PILOT_SANITY_QUERIES))},
            "bench_pilot_ranks": pos_ranks,
            "mrr_reg_only_pilot3": round(sum(1.0 / v["reg_rank"] for v in pos_ranks.values()) / len(pos_ranks), 4) if pos_ranks else None,
        }
    return eval_table


@app.function(
    image=extras_image, gpu=["L4", "A10G", "L40S"], cpu=6.0, memory=24576, timeout=3600,
    retries=0, max_containers=1, min_containers=0, volumes={"/vol": cradio_volume}, secrets=_HF_SECRETS,
)
def run_spatial_pilot_remote(
    pilot_rows: list[dict[str, Any]],
    spec: SpatialRunSpec,
    bench_queries: list[dict[str, str]],
) -> dict[str, Any]:
    import torch

    cradio_volume.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    radio = _load_radio_with_cache()
    t_mod, t_proc, post_ln, vis_head = _load_siglip2g_teacher_heads()
    cradio_volume.commit()
    variants = ["B1_raw_mean", "B2_unit_mean", "B3a_map_head_raw", "B3b_map_head_ln"]
    out_map, sums, shape_info = _extract_features_batch(
        pilot_rows, radio=radio, spec=spec, variants=variants, post_ln=post_ln, vis_head=vis_head, batch_size=8,
    )

    p_dir = Path("/vol/cradio_v4_out/pilot100")
    ma_r = np.load(p_dir / "regions9_depth/region_embeddings.npy").astype(np.float32)
    ma_w = np.load(p_dir / "windows15_place/window_embeddings.npy").astype(np.float32)
    sq_np, bq_np, b_in_en = _pilot_queries(t_proc, t_mod, bench_queries, pilot_rows)

    eval_table = _evaluate_pooling(
        pilot_rows, out_map, sums, ma_r, ma_w, sq_np=sq_np, bq_np=bq_np, b_in_en=b_in_en,
    )

    return {
        "status": "PASS",
        "shape_info": shape_info,
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated()) / (1024 ** 3), 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "variants": eval_table,
    }


def _encode_siglip2_local(bench_queries: list[dict[str, str]]) -> bytes:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor

    proc = AutoProcessor.from_pretrained(SIGLIP2_NAFLEX_MODEL_ID, revision=SIGLIP2_NAFLEX_REVISION)
    mod = AutoModel.from_pretrained(SIGLIP2_NAFLEX_MODEL_ID, revision=SIGLIP2_NAFLEX_REVISION).cuda().eval()
    with torch.inference_mode():
        in_vi = proc(text=[q["query_vi"].lower() for q in bench_queries], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to("cuda")
        in_en = proc(text=[q["query_en"].lower() for q in bench_queries], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to("cuda")
        v_vi = F.normalize(_extract_pooler(mod.get_text_features(**in_vi)).float(), dim=-1).cpu().numpy().astype(np.float32)
        v_en = F.normalize(_extract_pooler(mod.get_text_features(**in_en)).float(), dim=-1).cpu().numpy().astype(np.float32)
    buf = io.BytesIO()
    np.savez_compressed(buf, vec_vi=v_vi, vec_en=v_en)
    return buf.getvalue()


def _assemble_spatial_chunks(n_total, spec, chunk_size, chunks_dir):
    r_full = np.empty((n_total, len(spec["reg9_codes"]), EMBED_DIM), dtype=np.float16)
    w_full = np.empty((n_total, len(spec["win15_ids"]), EMBED_DIM), dtype=np.float16)
    for c_start in range(0, n_total, chunk_size):
        c_end = min(n_total, c_start + chunk_size)
        with np.load(chunks_dir / f"chunk_{c_start:05d}_{c_end:05d}.npz") as npz:
            r_full[c_start:c_end], w_full[c_start:c_end] = npz["r"], npz["w"]
    return r_full, w_full


@app.function(
    image=extras_image, gpu=["L4", "A10G", "L40S"], cpu=6.0, memory=24576, timeout=7200,
    retries=0, max_containers=1, min_containers=0, volumes={"/vol": cradio_volume}, secrets=_HF_SECRETS,
)
def run_spatial_full_remote(
    rows_payload: list[dict[str, Any]],
    spec: SpatialRunSpec,
    bench_queries: list[dict[str, str]],
    *,
    chunk_size: int = 500,
) -> dict[str, Any]:
    import torch

    cradio_volume.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    variant = spec["variant"]
    radio = _load_radio_with_cache()
    t_mod, _, post_ln, vis_head = _load_siglip2g_teacher_heads() if variant.startswith("B3") else (None, None, None, None)

    out_dir = Path(f"/vol/cradio_v4_out/spatial_full5000_{variant}")
    chunks_dir = out_dir / "_chunks"
    for d in (chunks_dir, out_dir / "regions9_spatial", out_dir / "windows15_spatial"):
        d.mkdir(parents=True, exist_ok=True)

    reused = computed = 0
    for c_start in range(0, len(rows_payload), chunk_size):
        c_end = min(len(rows_payload), c_start + chunk_size)
        cf = chunks_dir / f"chunk_{c_start:05d}_{c_end:05d}.npz"
        if cf.is_file():
            reused += 1
            continue
        omap, _, _ = _extract_features_batch(
            rows_payload[c_start:c_end], radio=radio, spec=spec, variants=[variant], post_ln=post_ln, vis_head=vis_head, batch_size=8,
        )
        np.savez(cf, r=omap[variant]["r"], w=omap[variant]["w"])
        cradio_volume.commit()
        computed += 1

    r_full, w_full = _assemble_spatial_chunks(len(rows_payload), spec, chunk_size, chunks_dir)

    gates = {
        "reg9_spatial": _assert_finite_unit(r_full, "regions9_spatial/region_embeddings.npy"),
        "win15_spatial": _assert_finite_unit(w_full, "windows15_spatial/window_embeddings.npy"),
    }
    np.save(out_dir / "regions9_spatial/region_embeddings.npy", r_full)
    np.save(out_dir / "windows15_spatial/window_embeddings.npy", w_full)
    common = {"model": CRADIO_V4_H_MODEL_ID, "revision": CRADIO_V4_H_REVISION, "adaptor": CRADIO_V4_H_ADAPTOR, "dim": EMBED_DIM, "region_method": "spatial", "spatial_variant": variant, "grid_hw": [spec["target_h"] // 16, spec["target_w"] // 16]}
    (out_dir / "regions9_spatial/regions.json").write_text(json.dumps({**common, "codes": spec["reg9_codes"], "boxes": spec["reg9_boxes_1280"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "windows15_spatial/windows.json").write_text(json.dumps({**common, "ids": spec["win15_ids"], "boxes": spec["win15_boxes_1280"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cradio_volume.commit()

    del radio, t_mod, post_ln, vis_head
    torch.cuda.empty_cache()
    bench_sig2_bytes = _encode_siglip2_local(bench_queries) if bench_queries else b""

    rels = [
        "regions9_spatial/regions.json", "regions9_spatial/region_embeddings.npy",
        "windows15_spatial/windows.json", "windows15_spatial/window_embeddings.npy",
    ]
    return {
        "status": "PASS",
        "volume_out_dir": f"cradio_v4_out/spatial_full5000_{variant}",
        "variant": variant,
        "chunks": {"computed": computed, "reused": reused},
        "data_sign_gate": gates,
        "file_sha256": {rel: _file_sha256(out_dir / rel) for rel in rels},
        "file_bytes": {rel: int((out_dir / rel).stat().st_size) for rel in rels},
        "bench_sig2_1152_npz_bytes": bench_sig2_bytes,
        "telemetry": {
            "gpu_name": str(torch.cuda.get_device_name(0)),
            "peak_vram_gb": round(float(torch.cuda.max_memory_allocated()) / (1024 ** 3), 3),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
    }


def _group_person_crops(sub: list[PersonCropRow], radio, img_root: Path) -> dict[tuple[int, int], list[tuple[int, torch.Tensor]]]:
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    by_frame: dict[str, list[tuple[int, PersonCropRow]]] = {}
    for local_i, r in enumerate(sub):
        by_frame.setdefault(r["relative_path"], []).append((local_i, r))
    groups: dict[tuple[int, int], list[tuple[int, torch.Tensor]]] = {}
    for rel_path, items in by_frame.items():
        with Image.open(img_root / rel_path) as im:
            rgb = im.convert("RGB")
            for local_i, r in items:
                crop_im = rgb.crop((r["x0"], r["y0"], r["x1"], r["y1"]))
                cw, ch = crop_im.size
                sc = min(float(PERSON_MAX_SIDE) / float(max(cw, ch)), 1.0)
                th, tw = radio.get_nearest_supported_resolution(max(16, int(round(ch * sc))), max(16, int(round(cw * sc))))
                groups.setdefault((th, tw), []).append((local_i, to_tensor(crop_im.resize((tw, th), Image.Resampling.BICUBIC))))
    return groups


def _encode_crop_group(sub, radio, img_root, batch_size):
    import torch
    import torch.nn.functional as F
    groups = _group_person_crops(sub, radio, img_root)
    arr = np.zeros((len(sub), EMBED_DIM), dtype=np.float16)
    for g_items in groups.values():
        for pos in range(0, len(g_items), batch_size):
            b = g_items[pos : pos + batch_size]
            x = torch.stack([t for _, t in b], dim=0).cuda(non_blocking=True)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s = radio(x)[CRADIO_V4_H_ADAPTOR]
                vec = s.summary if hasattr(s, "summary") else s[0]
                vec_np = F.normalize(vec.float(), dim=-1).cpu().numpy().astype(np.float16)
            for (li, _), v in zip(b, vec_np):
                arr[li] = v
    return arr


def _write_person_manifest(out_dir, crop_rows, roster_sha256):
    with (out_dir / "emb/people_manifest_used.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["crop", "imageID", "x0", "y0", "x1", "y1", "src"])
        w.writeheader()
        for r in crop_rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    manifest = {
        "backend_id": "c_radio_v4_h_siglip2g", "model": CRADIO_V4_H_MODEL_ID, "revision": CRADIO_V4_H_REVISION,
        "adaptor": CRADIO_V4_H_ADAPTOR, "dim": EMBED_DIM, "rows": len(crop_rows),
        "crop_policy": f"tight_bbox_aspect_preserving_max_side_{PERSON_MAX_SIDE}", "roster_sha256": roster_sha256,
    }
    (out_dir / "emb/manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@app.function(
    image=extras_image, gpu=["L4", "A10G", "L40S"], cpu=6.0, memory=24576, timeout=3600,
    retries=0, max_containers=1, min_containers=0, volumes={"/vol": cradio_volume}, secrets=_HF_SECRETS,
)
def encode_person_crops_remote(
    crop_rows: list[PersonCropRow],
    *,
    roster_sha256: str,
    chunk_size: int = 2000,
    batch_size: int = 64,
) -> dict[str, Any]:
    import torch

    cradio_volume.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    radio = _load_radio_with_cache()

    out_dir = Path("/vol/cradio_v4_out/person_crops_1536")
    chunks_dir = out_dir / "_chunks"
    (out_dir / "emb").mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    img_root = Path("/vol/castle5000/images")

    reused = computed = 0
    for c_start in range(0, len(crop_rows), chunk_size):
        c_end = min(len(crop_rows), c_start + chunk_size)
        cf = chunks_dir / f"chunk_{c_start:05d}_{c_end:05d}.npy"
        if cf.is_file():
            reused += 1
            continue
        sub = crop_rows[c_start:c_end]
        arr = _encode_crop_group(sub, radio, img_root, batch_size)
        np.save(cf, arr)
        cradio_volume.commit()
        computed += 1

    full_arr = np.concatenate([np.load(chunks_dir / f"chunk_{s:05d}_{min(len(crop_rows), s + chunk_size):05d}.npy") for s in range(0, len(crop_rows), chunk_size)], axis=0)
    gate = _assert_finite_unit(full_arr, "emb/img_full.npy")
    np.save(out_dir / "emb/img_full.npy", full_arr)
    _write_person_manifest(out_dir, crop_rows, roster_sha256)
    cradio_volume.commit()

    rels = ["emb/manifest.json", "emb/people_manifest_used.csv", "emb/img_full.npy"]
    return {
        "status": "PASS",
        "volume_out_dir": "cradio_v4_out/person_crops_1536",
        "chunks": {"computed": computed, "reused": reused},
        "data_sign_gate": gate,
        "file_sha256": {rel: _file_sha256(out_dir / rel) for rel in rels},
        "file_bytes": {rel: int((out_dir / rel).stat().st_size) for rel in rels},
        "telemetry": {
            "gpu_name": str(torch.cuda.get_device_name(0)),
            "peak_vram_gb": round(float(torch.cuda.max_memory_allocated()) / (1024 ** 3), 3),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "crops": len(crop_rows),
        },
    }


def _download_rel_files(remote_dir_rel: str, local_dir: Path, expected_sha: Mapping[str, str]) -> dict[str, str]:
    local_dir.mkdir(parents=True, exist_ok=True)
    out_sha: dict[str, str] = {}
    for rel, exp in expected_sha.items():
        dst = local_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
        with tmp.open("wb") as fh:
            for blk in cradio_volume.read_file(f"{remote_dir_rel}/{rel}"):
                fh.write(blk)
        os.replace(tmp, dst)
        got = _file_sha256(dst)
        if got != exp:
            raise RuntimeError(f"DOWNLOAD_SHA_MISMATCH {rel}: {got} != {exp}")
        out_sha[rel] = got
    return out_sha


def _pick_spatial_winner(pilot_res: Mapping[str, Any]) -> tuple[bool, str | None, str]:
    variants = pilot_res["variants"]
    ma = variants["MethodA_crop"]
    best_name, best_score = None, -1.0
    for name in ("B3b_map_head_ln", "B3a_map_head_raw", "B2_unit_mean", "B1_raw_mean"):
        v = variants[name]
        spread_ok = float(v["sanity_reg_std_mean"]) > 0.005
        align_ok = float(v["cos_global_vs_summary"]) >= 0.45 or float(v["cos_reg9_vs_methodA"]) >= 0.45 or float(v["cos_win15_vs_methodA"]) >= 0.45
        if spread_ok and align_ok:
            score = float(v["mrr_reg_only_pilot3"] or 0.0) + 0.5 * float(v["cos_win15_vs_methodA"])
            if score > best_score:
                best_score, best_name = score, name
    if best_name is None:
        return False, None, f"REJECT: Mọi biến thể spatial không đạt ngưỡng alignment so với MethodA ({ma['mrr_reg_only_pilot3']})."
    return True, best_name, f"PASS: Chọn {best_name} (MethodA MRR={ma['mrr_reg_only_pilot3']})."


def _build_argument_parser() -> argparse.ArgumentParser:
    """Khai báo tham số dòng lệnh."""
    ap = argparse.ArgumentParser(description="Wave 2B Modal extras: Spatial Pooling + Person Crops 1536D.")
    ap.add_argument("--task", choices=("dry-run", "spatial-pilot", "spatial-full", "person-crops"), default="dry-run")
    ap.add_argument("--variant", default="")
    ap.add_argument("--require-benchmark", action="store_true", help="Yêu cầu đủ truy vấn cục bộ.")
    return ap


def _run_spatial_full(args, receipt_dir, spec, all_rows, bench_qs) -> int:
    variant = args.variant
    if not variant:
        pilot_rec = json.loads((receipt_dir / "spatial_pilot100_receipt.json").read_text(encoding="utf-8"))
        if not pilot_rec.get("gate_passed") or not pilot_rec.get("recommended_variant"):
            raise SystemExit("Pilot-100 spatial gate chưa PASS.")
        variant = str(pilot_rec["recommended_variant"])
    spec["variant"] = variant
    t_wall = time.perf_counter()
    with modal.enable_output(), app.run():
        res = run_spatial_full_remote.remote(all_rows, spec, bench_qs)
    sig2_bytes = res.pop("bench_sig2_1152_npz_bytes", b"")
    sig2_sha = ""
    if sig2_bytes:
        npz_path = receipt_dir / "local_query_vecs_siglip2_1152.npz"
        tmp_n = npz_path.with_name(f".{npz_path.name}.tmp.{os.getpid()}")
        tmp_n.write_bytes(sig2_bytes)
        os.replace(tmp_n, npz_path)
        sig2_sha = hashlib.sha256(sig2_bytes).hexdigest()
    dl_sha = _download_rel_files(res["volume_out_dir"], REPO_ROOT / DEFAULT_BUNDLE_REL, res["file_sha256"])
    receipt = {
        "schema_version": "ds314-spatial-full5000-receipt-v1", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.perf_counter() - t_wall, 2), "local_bundle_dir": DEFAULT_BUNDLE_REL,
        "local_siglip2_1152_npz_sha256": sig2_sha, "downloaded_sha256": dl_sha, **res,
    }
    _atomic_write_json(receipt_dir / "spatial_full5000_receipt.json", receipt)
    print(json.dumps({"status": "PASS", "variant": variant, "wall_s": receipt["wall_s"], "telemetry": res["telemetry"], "data_sign_gate": res["data_sign_gate"]}, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_argument_parser().parse_args(argv)
    bench_qs = _load_local_queries(REPO_ROOT, required=args.require_benchmark) if args.task != "person-crops" else []

    ffe_src = str(REPO_ROOT / "app" / "src")
    if ffe_src not in sys.path:
        sys.path.insert(0, ffe_src)
    from build_naflex_kaggle import REGION_WINDOWS_V07, discover_image_rows
    from regions import CODES as REG9_CODES, boxes as reg9_boxes_fn

    all_rows = discover_image_rows(REPO_ROOT / "data/images", catalog_csv=REPO_ROOT / "data/catalog.csv")
    pilot_rows = _select_pilot_rows(REPO_ROOT, all_rows) if args.task in ("dry-run", "spatial-pilot") else []
    crop_rows, roster_sha = _extract_roster_person_crops(REPO_ROOT, all_rows) if args.task in ("dry-run", "person-crops") else ([], "")
    spec: SpatialRunSpec = {
        "variant": args.variant,
        "target_h": SPATIAL_TARGET_H,
        "target_w": SPATIAL_TARGET_W,
        "reg9_codes": list(REG9_CODES),
        "reg9_boxes_1280": [list(b) for b in reg9_boxes_fn(1280, 720)],
        "win15_ids": [x[0] for x in REGION_WINDOWS_V07],
        "win15_boxes_1280": [list(x[1]) for x in REGION_WINDOWS_V07],
    }

    if args.task == "dry-run":
        print(json.dumps({
            "status": "PASS", "task": "dry-run", "catalog_rows": len(all_rows), "pilot_rows": len(pilot_rows),
            "patch_grid": [SPATIAL_TARGET_H // 16, SPATIAL_TARGET_W // 16], "person_crops": len(crop_rows), "roster_sha256": roster_sha,
        }, ensure_ascii=False, indent=2))
        return 0

    if not _HF_TOKEN:
        raise SystemExit("Cần đặt biến môi trường HF_TOKEN.")
    receipt_dir = Path(os.environ.get("DS314_DATA_ROOT", "").strip() or REPO_ROOT / "data") / "intermediate/visual_vectors"

    receipt_dir.mkdir(parents=True, exist_ok=True)
    if args.task == "spatial-pilot":
        t_wall = time.perf_counter()
        with modal.enable_output(), app.run():
            res = run_spatial_pilot_remote.remote(pilot_rows, spec, bench_qs)
        ok, winner, msg = _pick_spatial_winner(res)
        receipt = {
            "schema_version": "ds314-spatial-pilot100-receipt-v1", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_s": round(time.perf_counter() - t_wall, 2), "gate_passed": ok, "recommended_variant": winner, "gate_message": msg, **res,
        }
        _atomic_write_json(receipt_dir / "spatial_pilot100_receipt.json", receipt)
        print(json.dumps({"gate_passed": ok, "recommended_variant": winner, "gate_message": msg, "variants": res["variants"]}, ensure_ascii=False, indent=2))
        return 0 if ok else 2

    if args.task == "spatial-full":
        return _run_spatial_full(args, receipt_dir, spec, all_rows, bench_qs)

    t_wall = time.perf_counter()
    with modal.enable_output(), app.run():
        res = encode_person_crops_remote.remote(crop_rows, roster_sha256=roster_sha)
    dl_sha = _download_rel_files(res["volume_out_dir"], REPO_ROOT / DEFAULT_PERSON_1536_REL, res["file_sha256"])
    receipt = {
        "schema_version": "ds314-person-crops-1536-receipt-v1", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.perf_counter() - t_wall, 2), "local_bundle_dir": DEFAULT_PERSON_1536_REL, "downloaded_sha256": dl_sha, **res,
    }
    _atomic_write_json(receipt_dir / "person_crops_1536_receipt.json", receipt)
    print(json.dumps({"status": "PASS", "wall_s": receipt["wall_s"], "telemetry": res["telemetry"], "data_sign_gate": res["data_sign_gate"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
