"""Nạp chỉ mục, đồng bộ thứ tự ảnh và tạo ảnh thu nhỏ."""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from keyframe_index import KeyframeIndex
from search_runtime import (
    _coerce_visual_slot,
    _VisualBackendSlot,
)

THUMB_WIDTH = 400


def build_thumbnails(index: KeyframeIndex, image_root: Path, thumb_dir: Path) -> int:
    """Tạo ảnh nhỏ một lần qua tệp tạm nguyên tử (bỏ qua ảnh đã có); trả số ảnh vừa tạo."""
    thumb_dir.mkdir(parents=True, exist_ok=True)
    todo = [
        k for k in index.frames
        if getattr(k, "has_image", True) and not (thumb_dir / f"{k.image_id}.jpg").exists()
    ]
    pid = os.getpid()

    def one(k):
        dst = thumb_dir / f"{k.image_id}.jpg"
        tmp = thumb_dir / f".{k.image_id}.tmp.{pid}.{threading.get_ident()}.jpg"
        with Image.open(image_root / k.path) as im:
            im = im.convert("RGB")
            im.thumbnail((THUMB_WIDTH, THUMB_WIDTH))
            im.save(tmp, "JPEG", quality=82)
        os.replace(tmp, dst)

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        list(pool.map(one, todo))
    return len(todo)


REGION_SETS = (
    ("win15", "15 cửa sổ", "windows15_place", "window_embeddings.npy", "windows.json", "ids"),
    ("reg9", "9 vùng", "regions9_depth", "region_embeddings.npy", "regions.json", "codes"),
    ("win15_spatial", "15 cửa sổ (Spatial)", "windows15_spatial", "window_embeddings.npy", "windows.json", "ids"),
    ("reg9_spatial", "9 vùng (Spatial)", "regions9_spatial", "region_embeddings.npy", "regions.json", "codes"),
)


def _valid_box(box):
    if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) for v in box):
        return False
    x0, y0, x1, y1 = box
    return 0 <= x0 < x1 <= 1280 and 0 <= y0 < y1 <= 720


def _load_region_bundle(
    embed_dir: Path, layout: tuple[str, str, str, str, str, str],
    frame_count: int, embedding_dim: int, names: dict[str, str],
) -> tuple[np.ndarray, dict[str, Any]] | None:
    key, label, subdir, embedding_file, metadata_file, id_key = layout
    path = embed_dir / subdir / embedding_file
    if not path.exists():
        if not key.endswith("_spatial"):
            print(f"Không thấy {path}: bỏ bộ {label}.", flush=True)
        return None
    metadata = json.loads((path.parent / metadata_file).read_text(encoding="utf8"))
    if not isinstance(metadata, dict):
        raise SystemExit(f"{path.parent / metadata_file}: REGION_METADATA_ALIGNMENT_MISMATCH")
    codes, boxes = metadata.get(id_key), metadata.get("boxes")
    if (not isinstance(codes, list) or not isinstance(boxes, list) or not codes
            or any(not isinstance(code, str) or not code.strip() or code != code.strip() for code in codes)
            or not all(_valid_box(box) for box in boxes)
            or len(set(codes)) != len(codes) or len(codes) != len(boxes)):
        raise SystemExit(f"{path.parent / metadata_file}: REGION_METADATA_ALIGNMENT_MISMATCH")
    vectors = np.load(path)
    expected = (frame_count, len(codes), embedding_dim)
    if vectors.shape != expected:
        raise SystemExit(f"{path} có shape {vectors.shape}, cần {expected}.")
    descriptors = [
        {"code": code, "name": names.get(code, code), "box": box}
        for code, box in zip(codes, boxes, strict=True)
    ]
    print(f"Nạp bộ {label}: {frame_count} x {len(codes)} vector ({embedding_dim}D).", flush=True)
    return vectors, {"label": label, "regions": descriptors}


def load_embeddings(embed_dir: Path, model_id: str | None = None, revision: str | None = None):
    """Đọc bộ embed thị giác (C-RADIOv4-H siglip2-g hoặc SigLIP2 NaFlex): toàn khung + vùng (crop & spatial)."""
    import regions
    from siglip_search import resolve_visual_backend

    manifest = json.loads((embed_dir / "manifest.json").read_text(encoding="utf8"))
    if model_id is None and revision is None:
        spec = resolve_visual_backend(manifest)
    else:
        spec = None
        if (manifest.get("model"), manifest.get("revision")) != (model_id, revision):
            raise SystemExit(
                f"{embed_dir} được tạo bằng {manifest.get('model')}@{manifest.get('revision')}, "
                f"khác model mã hoá câu {model_id}@{revision}."
            )
    index = KeyframeIndex.load(embed_dir / "global")
    emb_dim = int(index.vectors.shape[1])
    if spec is not None and emb_dim != spec["dim"]:
        raise SystemExit(f"{embed_dir} có dim={emb_dim}, khác chuẩn {spec['dim']}.")
    names = {**regions.WINDOW_NAMES, **regions.REGION_NAMES}
    vectors, info = {}, {}
    for layout in REGION_SETS:
        bundle = _load_region_bundle(embed_dir, layout, len(index.frames), emb_dim, names)
        if bundle is not None:
            vectors[layout[0]], info[layout[0]] = bundle
    return index, vectors, info


def _resolve_bge_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return "cpu" if total_gb <= 5.5 else "cuda"


def _load_text_assets(
    text_index_dir: Path | None, bge_device: str, no_splade: bool
) -> dict[str, Any]:
    assets: dict[str, Any] = {
        "bm25": None, "splade": None, "bge": None, "bge_encoder": None,
        "roster": None, "profiles": None,
    }
    if not text_index_dir:
        return assets
    from text_index import (
        BgeEncoder,
        BgeTextIndex,
        BM25CaptionIndex,
        SpladeTextIndex,
        check_manifest,
    )

    manifest = check_manifest(text_index_dir)
    print(f"Nạp {text_index_dir}: manifest hợp lệ (sha256 khớp).", flush=True)
    if (text_index_dir / "roster.jsonl").is_file():
        assets["roster"] = text_index_dir / "roster.jsonl"
    if (text_index_dir / "person_profiles.json").is_file():
        assets["profiles"] = text_index_dir / "person_profiles.json"

    bm25_path = text_index_dir / "bm25_index_5000.json"
    if bm25_path.exists():
        assets["bm25"] = BM25CaptionIndex.load(bm25_path)
        print(f"  BM25 caption: {len(assets['bm25'].image_ids)} ảnh, {len(assets['bm25']._postings)} từ.", flush=True)

    bge_path = text_index_dir / "bge_m3_vectors_5000.json"
    if bge_path.exists():
        bge_idx = BgeTextIndex.load(bge_path)
        bge_dev = _resolve_bge_device(bge_device)
        print(f"  Nạp model BGE-M3 ({bge_dev})...", flush=True)
        bge_enc = BgeEncoder(manifest.get("bge_dense", {}).get("revision"), device=bge_dev)
        print(f"  BGE-M3 sẵn sàng: {bge_idx.matrix.shape[0]} ảnh, thiết bị {bge_enc.device}.", flush=True)
        assets["bge"], assets["bge_encoder"] = bge_idx, bge_enc

    splade_path = text_index_dir / "splade_postings_5000.json"
    if splade_path.exists() and not no_splade:
        spl = SpladeTextIndex.load(splade_path)
        rev = manifest.get("splade", {}).get("revision", "")
        if spl.try_load_model(rev):
            note = f"dùng offline_vocab_fallback ({spl.unavailable_reason})" if spl.model == "offline_vocab_fallback" else f"sẵn sàng: {len(spl.image_ids)} ảnh"
            print(f"  SPLADE-v3 {note}.", flush=True)
        else:
            print(f"  SPLADE-v3: KHÔNG tải được model (kênh SPLADE tắt) - {spl.unavailable_reason}", flush=True)
        assets["splade"] = spl
    return assets


def _align_visual_bundle_to_primary(
    primary: KeyframeIndex,
    sec_index: KeyframeIndex,
    sec_region_vectors: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if len(sec_index.frames) != len(primary.frames):
        raise SystemExit(
            f"Số frame backend phụ ({len(sec_index.frames)}) khác backend chính ({len(primary.frames)})."
        )
    pri_ids = [f.image_id for f in primary.frames]
    sec_ids = [f.image_id for f in sec_index.frames]
    if sec_ids == pri_ids:
        return sec_index.vectors, sec_region_vectors
    missing = [iid for iid in pri_ids if iid not in sec_index.by_id]
    if missing:
        raise SystemExit(f"Backend phụ thiếu frame của backend chính, ví dụ: {missing[0]}")
    perm = np.array([sec_index.by_id[iid].row for iid in pri_ids], dtype=np.int64)
    aligned_vecs = np.ascontiguousarray(sec_index.vectors[perm])
    aligned_regs = {k: np.ascontiguousarray(v[perm]) for k, v in sec_region_vectors.items()}
    return aligned_vecs, aligned_regs


def _load_extra_visual_backends(
    primary_spec: dict[str, Any],
    primary_index: KeyframeIndex,
    explicit_dirs: list[Path],
    primary_dir: Path,
    searcher_cls: Any,
) -> dict[str, _VisualBackendSlot]:
    out: dict[str, _VisualBackendSlot] = {}
    cand_dirs: list[tuple[Path, bool]] = [(d, True) for d in explicit_dirs]
    embed_parent = primary_dir.parent
    if not explicit_dirs and embed_parent.is_dir():
        for name in ("castle5000_siglip2_naflex_cc24074", "castle5000_cradiov4h_siglip2g"):
            cand = embed_parent / name
            if (cand / "manifest.json").is_file() and (cand / "global").is_dir():
                cand_dirs.append((cand, False))
    seen_bids = {str(primary_spec["backend_id"])}
    pri_resolved = primary_dir.resolve()
    for cand, strict in cand_dirs:
        if cand.resolve() == pri_resolved:
            continue
        try:
            sec_spec, sec_idx, sec_rvecs, sec_rsets = _resolve_and_load_visual(cand)
        except Exception as exc:
            if strict:
                raise
            print(f"Bỏ qua backend bổ sung tự động ({cand}): {exc}", flush=True)
            continue
        sec_bid = str(sec_spec["backend_id"])
        if sec_bid in seen_bids:
            continue
        aligned_vecs, aligned_regs = _align_visual_bundle_to_primary(primary_index, sec_idx, sec_rvecs)
        sec_searcher = searcher_cls(
            aligned_vecs,
            aligned_regs,
            model_id=sec_spec["text_model"],
            revision=sec_spec["text_revision"],
            backend_id=sec_bid,
            canonicalize_punct=sec_spec["canonicalize_punct"],
        )
        out[sec_bid] = _coerce_visual_slot(
            sec_bid,
            {"searcher": sec_searcher, "region_sets": sec_rsets, "dim": int(sec_spec["dim"])},
            int(sec_spec["dim"]),
            sec_rsets,
        )
        seen_bids.add(sec_bid)
        print(f"  Nạp backend phụ {sec_bid} ({sec_spec['dim']}D): {len(primary_index.frames)} frame đã khớp thứ tự.", flush=True)
    return out


def _resolve_extra_person_dirs(
    person_dir: Path | None,
    explicit_dirs: list[Path],
    *,
    embed_dir: Path | None = None,
) -> list[Path]:
    out = list(explicit_dirs)
    seen = {d.resolve() for d in out}
    if person_dir is not None:
        seen.add(person_dir.resolve())
    search_parents: list[Path] = []
    for anchor in (person_dir, embed_dir):
        if anchor is not None and anchor.parent.is_dir():
            search_parents.append(anchor.parent)
    for parent in search_parents:
        for name in ("castle5000_person_crops_cradiov4h_1536", "castle5000_person_crops_siglip2_1152"):
            cand = parent / name
            if (cand / "emb" / "img_full.npy").is_file() and cand.resolve() not in seen:
                out.append(cand)
                seen.add(cand.resolve())
    return out


def _resolve_and_load_visual(embed_dir: Path):
    from siglip_search import resolve_visual_backend

    man_path = embed_dir / "manifest.json"
    if not man_path.is_file():
        raise SystemExit(f"Thiếu manifest.json tại {embed_dir}")
    spec = resolve_visual_backend(json.loads(man_path.read_text(encoding="utf8")))
    index, region_vectors, region_sets = load_embeddings(embed_dir, spec["embed_model"], spec["embed_revision"])
    return spec, index, region_vectors, region_sets
