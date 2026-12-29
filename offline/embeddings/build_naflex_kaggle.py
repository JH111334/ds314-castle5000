"""Dựng dự phòng bộ embedding SigLIP2 naflex (toàn khung + 9 vùng + 15 cửa sổ) trực tiếp trên GPU Kaggle Tesla T4."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NotRequired, TypedDict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app" / "src"))
from regions import CODES as REGION_CODES  # noqa: E402
from regions import boxes as region_boxes_fn  # noqa: E402

MODEL_ID = "google/siglip2-so400m-patch16-naflex"
REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"
DEFAULT_OUT_NAME = "castle5000_siglip2_naflex_cc24074"
IMG_FILE_RE = re.compile(r"^(\d+)_(\d+)\.(?:jpg|jpeg|png)$", re.IGNORECASE)
BATCH_DIR_RE = re.compile(r"batch\s*(\d+)", re.IGNORECASE)

# Tọa độ 15 cửa sổ theo place (pixel xyxy trên ảnh 1280x720, đồng bộ region_windows_v0.7.json)
REGION_WINDOWS_V07: tuple[tuple[str, tuple[int, int, int, int]], ...] = (
    ("living_room", (128, 84, 375, 288)),
    ("doorway", (117, 105, 371, 437)),
    ("island_far_left", (309, 59, 535, 240)),
    ("island_far_center", (465, 56, 675, 268)),
    ("sink_side", (590, 54, 843, 315)),
    ("stove_front", (617, 70, 888, 432)),
    ("right_counter", (747, 72, 1058, 488)),
    ("fridge_bins", (634, 105, 1025, 625)),
    ("stools_side", (142, 122, 485, 563)),
    ("foreground_left", (12, 166, 523, 719)),
    ("foreground_center", (301, 134, 739, 719)),
    ("foreground_right", (502, 133, 941, 719)),
    ("surf_island", (300, 128, 760, 473)),
    ("surf_stove_back", (600, 110, 1040, 440)),
    ("surf_left_counter", (40, 300, 300, 560)),
)


def _scale_box(box: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    if w == 1280 and h == 720:
        return box
    sx, sy = w / 1280.0, h / 720.0
    return (
        max(0, round(box[0] * sx)),
        max(0, round(box[1] * sy)),
        min(w, round(box[2] * sx)),
        min(h, round(box[3] * sy)),
    )


def _infer_batch_label(path: Path, root: Path) -> str:
    rel_parts = path.relative_to(root).parts
    for part in rel_parts:
        m = BATCH_DIR_RE.search(part)
        if m:
            return f"Batch{m.group(1)}"
    return "Batch1"


def _index_image_tree(image_root: Path) -> tuple[dict[str, Path], dict[str, Path], dict[str, Path]]:
    found: dict[str, Path] = {}
    found_stem: dict[str, Path] = {}
    by_rel: dict[str, Path] = {}
    for fp in sorted(image_root.rglob("*")):
        if not fp.is_file() or not IMG_FILE_RE.match(fp.name):
            continue
        if any(bad in fp.parts for bad in ("thumbs", "linked_images", "_checkpoints", "__pycache__")):
            continue
        by_rel.setdefault(fp.relative_to(image_root).as_posix(), fp)
        found.setdefault(fp.name, fp)
        found_stem.setdefault(fp.stem, fp)
    return found, found_stem, by_rel


def _make_image_row(fp: Path, image_root: Path, clip_id: str, frame_id: str) -> NaflexRow:
    return {
        "batch": _infer_batch_label(fp, image_root),
        "clip_id": clip_id,
        "keyframe_id": frame_id,
        "filename": fp.name,
        "relative_path": fp.relative_to(image_root).as_posix(),
        "_abs_path": str(fp),
    }


class NaflexRow(TypedDict):
    batch: str
    embedding_row: NotRequired[int]
    clip_id: str
    keyframe_id: str
    filename: str
    relative_path: str
    _abs_path: str


class NaflexManifest(TypedDict, total=False):
    model: str
    revision: str
    rows: int
    gpu: str
    created_utc: str
    crop: str
    processor: str
    dtype: str
    normalize: str
    frame: list[int]
    row_order: str
    files: dict[str, dict[str, Any]]
    peak_vram_gb: float
    seconds_total: float


def discover_image_rows(
    image_root: Path,
    *,
    catalog_csv: Path | None = None,
    limit: int = 0,
) -> list[NaflexRow]:
    """Thu thập danh sách ảnh theo thứ tự catalog/CSV hoặc theo (clip_id, keyframe_id), giữ nguyên zero-pad clip_id."""
    found, found_stem, by_rel = _index_image_tree(image_root)
    rows: list[NaflexRow] = []
    if catalog_csv is not None and catalog_csv.is_file():
        with open(catalog_csv, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                parts = str(r.get("imageID") or "").strip().split("_")
                if len(parts) < 4:
                    continue
                raw_clip, raw_frame = parts[2].strip(), parts[3].strip()
                clip_id = raw_clip.zfill(2) if raw_clip.isdigit() and len(raw_clip) < 2 else raw_clip
                frame_id = str(int(raw_frame)) if raw_frame.isdigit() else raw_frame
                stem = f"{clip_id}_{frame_id}"
                rel_cand = str(r.get("relative_path") or "").replace("\\", "/").lstrip("./")
                src_fp = by_rel.get(rel_cand) or found.get(f"{stem}.jpg") or found_stem.get(stem)
                if src_fp is None:
                    raise FileNotFoundError(f"Thiếu ảnh theo catalog: {rel_cand or stem}")
                rows.append(_make_image_row(src_fp, image_root, clip_id, frame_id))
    else:
        parsed: list[tuple[int, int, str, str, str, Path]] = []
        for fp in by_rel.values():
            m = IMG_FILE_RE.match(fp.name)
            assert m is not None
            raw_clip, raw_frame = m.group(1), m.group(2)
            parsed.append((int(raw_clip), int(raw_frame), raw_clip.zfill(2) if len(raw_clip) < 2 else raw_clip, str(int(raw_frame)), fp.name, fp))
        for _, _, clip_id, frame_id, _, fp in sorted(parsed, key=lambda item: (item[0], item[1], item[4])):
            rows.append(_make_image_row(fp, image_root, clip_id, frame_id))

    if limit > 0:
        rows = rows[:limit]
    for idx, row in enumerate(rows):
        row["embedding_row"] = idx
    return rows


def _atomic_npy_save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npy")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _array_stats(arr: np.ndarray) -> dict[str, Any]:
    flat = np.asarray(arr, dtype=np.float32).reshape(-1, arr.shape[-1])
    norms = np.linalg.norm(flat, axis=1)
    return {
        "shape": list(arr.shape),
        "zero_vectors": int((norms <= 1e-8).sum()),
        "nan": int(np.isnan(flat).sum()),
        "inf": int(np.isinf(flat).sum()),
        "norm_min": float(norms[norms > 0].min()) if (norms > 0).any() else 0.0,
        "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
    }


def _init_embedding_buffers(ckpt_dir: Path, n: int, nr: int, nw: int, resume: bool) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    progress_file = ckpt_dir / "progress.json"
    g_path, r_path, w_path = ckpt_dir / "global_fp16.npy", ckpt_dir / "reg9_fp16.npy", ckpt_dir / "win15_fp16.npy"
    if resume and progress_file.is_file() and g_path.is_file() and r_path.is_file() and w_path.is_file():
        prog = json.loads(progress_file.read_text(encoding="utf-8"))
        if int(prog.get("rows", -1)) == n:
            return int(prog.get("done", 0)), np.load(g_path), np.load(r_path), np.load(w_path)
    return 0, np.zeros((n, 1152), dtype=np.float16), np.zeros((n, nr, 1152), dtype=np.float16), np.zeros((n, nw, 1152), dtype=np.float16)


def _finalize_naflex_bundle(
    out_dir: Path,
    rows: list[NaflexRow],
    *,
    mats: tuple[np.ndarray, np.ndarray, np.ndarray],
    reg_boxes_base: Any,
    win_ids: list[str],
    win_boxes_base: list[Any],
    gpu_name: str,
    peak_vram_gb: float,
    seconds_total: float,
) -> NaflexManifest:
    g_arr, r_arr, w_arr = mats
    for sub in ("global", "regions9_depth", "windows15_place"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    _atomic_npy_save(out_dir / "global" / "embeddings.npy", g_arr)
    _atomic_npy_save(out_dir / "regions9_depth" / "region_embeddings.npy", r_arr)
    _atomic_npy_save(out_dir / "windows15_place" / "window_embeddings.npy", w_arr)

    fieldnames = ["embedding_row", "batch", "clip_id", "keyframe_id", "filename", "relative_path"]
    with open(out_dir / "global" / "keyframe_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            values = dict(r)
            w.writerow({k: values[k] for k in fieldnames})

    common = {"model": MODEL_ID, "revision": REVISION}
    (out_dir / "regions9_depth" / "regions.json").write_text(
        json.dumps({**common, "version": "depth9-v1", "codes": list(REGION_CODES), "boxes": [list(b) for b in reg_boxes_base]}, indent=1),
        encoding="utf-8",
    )
    (out_dir / "windows15_place" / "windows.json").write_text(
        json.dumps({**common, "version": "lexicon-v0.7-windows15", "ids": win_ids, "boxes": [list(b) for b in win_boxes_base]}, indent=1),
        encoding="utf-8",
    )
    stats = {"G": _array_stats(g_arr), "R": _array_stats(r_arr), "W": _array_stats(w_arr)}
    for name, st in stats.items():
        if st["nan"] or st["inf"] or st["zero_vectors"]:
            raise RuntimeError(f"DATA_SIGN_GATE_FAIL: {name} stats={st}")

    manifest: NaflexManifest = {
        "model": MODEL_ID, "revision": REVISION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "crop": "đúng hộp, không đệm, không resize trước (naflex giữ tỉ lệ)",
        "processor": "mặc định (max_num_patches=256)", "dtype": "float16", "normalize": "L2",
        "frame": [1280, 720], "rows": len(rows), "row_order": "global/keyframe_map.csv (embedding_row)",
        "files": {
            "global/embeddings.npy": stats["G"],
            "regions9_depth/region_embeddings.npy": stats["R"],
            "windows15_place/window_embeddings.npy": stats["W"],
        },
        "gpu": gpu_name, "peak_vram_gb": round(peak_vram_gb, 3), "seconds_total": round(seconds_total, 1),
    }
    tmp_man = (out_dir / "manifest.json").with_suffix(".tmp")
    tmp_man.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_man, out_dir / "manifest.json")
    return manifest


def _encode_naflex_batch(
    rows: list[NaflexRow],
    batch_range: range,
    *,
    win_boxes_base: list[tuple[int, int, int, int]],
    nr: int,
    nw: int,
    processor: Any,
    model: Any,
) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from PIL import Image

    crops = []
    for idx in batch_range:
        with Image.open(rows[idx]["_abs_path"]) as im_raw:
            im = im_raw.convert("RGB")
            crops.append(im)
            crops.extend(im.crop(b) for b in region_boxes_fn(*im.size))
            crops.extend(im.crop(_scale_box(b, *im.size)) for b in win_boxes_base)
    inp = {k: v.to("cuda", non_blocking=True) for k, v in processor(images=crops, return_tensors="pt").items()}
    if "pixel_values" in inp:
        inp["pixel_values"] = inp["pixel_values"].half()
    with torch.inference_mode():
        out = model.get_image_features(**inp)
    feat = out.pooler_output if hasattr(out, "pooler_output") else out
    return F.normalize(feat.float(), dim=-1).cpu().numpy().astype(np.float16).reshape(len(batch_range), 1 + nr + nw, -1)


def build_embeddings_on_gpu(
    *,
    image_root: Path,
    out_dir: Path,
    catalog_csv: Path | None = None,
    batch_images: int = 4,
    checkpoint_every: int = 250,
    limit: int = 0,
    resume: bool = True,
) -> NaflexManifest:
    """Mã hóa 25 crop/ảnh bằng SigLIP2 naflex FP16 trên GPU (Tesla T4)."""
    import torch
    from transformers import AutoModel, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("NO_CUDA_GPU: Cần bật GPU Tesla T4 trên Kaggle để dựng bộ embed.")
    rows = discover_image_rows(image_root, catalog_csv=catalog_csv, limit=limit)
    if not rows:
        raise RuntimeError(f"Không tìm thấy ảnh hợp lệ trong {image_root}")

    reg_boxes_base = region_boxes_fn(1280, 720)
    win_ids, win_boxes_base = [w[0] for w in REGION_WINDOWS_V07], [w[1] for w in REGION_WINDOWS_V07]
    nr, nw = len(reg_boxes_base), len(win_boxes_base)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start_row, g_arr, r_arr, w_arr = _init_embedding_buffers(ckpt_dir, len(rows), nr, nw, resume)

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.float16).to("cuda").eval()
    for s in range(start_row, len(rows), batch_images):
        e = min(s + batch_images, len(rows))
        vec = _encode_naflex_batch(
            rows, range(s, e), win_boxes_base=win_boxes_base, nr=nr, nw=nw, processor=processor, model=model
        )
        g_arr[s:e], r_arr[s:e], w_arr[s:e] = vec[:, 0], vec[:, 1 : 1 + nr], vec[:, 1 + nr :]
        if (e % checkpoint_every) < batch_images or e == len(rows):
            for fname, arr in (("global_fp16.npy", g_arr), ("reg9_fp16.npy", r_arr), ("win15_fp16.npy", w_arr)):
                _atomic_npy_save(ckpt_dir / fname, arr)
            tmp_prog = (ckpt_dir / "progress.json").with_suffix(".tmp")
            tmp_prog.write_text(json.dumps({"rows": len(rows), "done": e}), encoding="utf-8")
            os.replace(tmp_prog, ckpt_dir / "progress.json")
            print(f"[BUILD_NAFLEX_T4] {e}/{len(rows)} ảnh ({time.perf_counter() - t0:.1f}s)", flush=True)

    manifest = _finalize_naflex_bundle(
        out_dir, rows, mats=(g_arr, r_arr, w_arr), reg_boxes_base=reg_boxes_base,
        win_ids=win_ids, win_boxes_base=win_boxes_base, gpu_name=torch.cuda.get_device_name(0),
        peak_vram_gb=float(torch.cuda.max_memory_allocated()) / (1024 ** 3), seconds_total=time.perf_counter() - t0,
    )
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dựng bộ embed SigLIP2 naflex (25 crop/ảnh) trên Kaggle Tesla T4.")
    ap.add_argument("--image-root", required=True, type=Path, help="Thư mục ảnh CASTLE5000")
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working") / DEFAULT_OUT_NAME)
    ap.add_argument("--catalog-csv", type=Path, default=None, help="METADATA-ALL-LEXICON.csv tùy chọn để khóa thứ tự dòng")
    ap.add_argument("--batch-images", type=int, default=4)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    manifest = build_embeddings_on_gpu(
        image_root=args.image_root,
        out_dir=args.out_dir,
        catalog_csv=args.catalog_csv,
        batch_images=args.batch_images,
        checkpoint_every=args.checkpoint_every,
        limit=args.limit,
        resume=not args.no_resume,
    )
    print(json.dumps({"status": "PASS", "out_dir": str(args.out_dir), "rows": manifest["rows"], "gpu": manifest["gpu"], "seconds_total": manifest["seconds_total"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
