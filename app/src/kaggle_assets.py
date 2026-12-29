"""Tìm tệp dữ liệu và kiểm tra các chỉ mục trên Kaggle."""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping, NotRequired, TypedDict

import numpy as np

from siglip_search import resolve_visual_backend

SIGLIP2_MODEL_ID = "google/siglip2-so400m-patch16-naflex"
SIGLIP2_REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
DEFAULT_PROBE_BATCH = 64


class KagglePreflightError(RuntimeError):
    """Lỗi tiền điều kiện fail-closed trước khi host trên Kaggle."""


class GpuInfo(TypedDict):
    cuda_available: bool
    device_count: int
    device_name: str
    compute_capability: str | None
    vram_gb: float
    fp16_finite_ok: bool
    recommended_bge_device: str
    torch_version: str
    cuda_version: str


class VectorReport(TypedDict):
    shape: list[int]
    dtype: str
    nan: int
    inf: int
    zero_vectors: int
    norm_min: float
    norm_max: float
    stratified_probe_ok: bool
    tail_probe_ok: bool


_GLOBAL_FIELD = TypedDict("_GLOBAL_FIELD", {"global": VectorReport})


class EmbedReport(_GLOBAL_FIELD):
    embed_dir: str
    rows: int
    visual_backend: str
    model: str
    revision: str
    dim: int
    region_sets: dict[str, VectorReport]


class ImageRootReport(TypedDict):
    mode: str
    image_root: str
    total: int
    missing: int
    link_methods: NotRequired[dict[str, int]]


class PreflightReport(TypedDict):
    schema_version: str
    status: str
    gpu: GpuInfo
    secrets_present: dict[str, bool]
    embed: EmbedReport
    extra_embeds: list[EmbedReport]
    images: ImageRootReport
    text_index: dict[str, Any]
    struct: dict[str, Any]
    hoi_sg: dict[str, Any]
    resolved_paths: dict[str, Any]


def _check_npy_finite_and_norm(
    arr: np.ndarray,
    label: str,
    *,
    expected_rows: int,
    expected_dim: int | None = None,
) -> VectorReport:
    """Data Sign Gate trên toàn mảng theo chunk + lát cắt stratified và 100% đuôi cuối."""
    if arr.shape[0] != expected_rows:
        raise KagglePreflightError(
            f"DATA_SIGN_GATE_FAIL: {label} có {arr.shape[0]} dòng, khác keyframe_map.csv ({expected_rows})."
        )
    if expected_dim is not None and arr.shape[-1] != expected_dim:
        raise KagglePreflightError(
            f"DATA_SIGN_GATE_FAIL: {label} có dim={arr.shape[-1]}, cần {expected_dim}."
        )
    n = int(arr.shape[0])
    flat = arr.reshape(n, -1) if arr.ndim == 2 else arr.reshape(-1, arr.shape[-1])
    total_vecs = int(flat.shape[0])
    nan_count = 0
    inf_count = 0
    zero_count = 0
    min_norm = float("inf")
    max_norm = 0.0
    for start in range(0, total_vecs, 1024):
        blk = np.asarray(flat[start : start + 1024], dtype=np.float32)
        nan_count += int(np.isnan(blk).sum())
        inf_count += int(np.isinf(blk).sum())
        norms = np.linalg.norm(blk, axis=1)
        zero_count += int((norms <= 1e-8).sum())
        if len(norms):
            min_norm = min(min_norm, float(norms.min()))
            max_norm = max(max_norm, float(norms.max()))

    strat_idx = np.linspace(0, max(0, total_vecs - 1), num=min(DEFAULT_PROBE_BATCH, total_vecs), dtype=np.int64)
    tail_start = max(0, total_vecs - min(DEFAULT_PROBE_BATCH, total_vecs))
    strat_finite = bool(np.isfinite(np.asarray(flat[strat_idx], dtype=np.float32)).all()) if total_vecs else True
    tail_finite = bool(np.isfinite(np.asarray(flat[tail_start:], dtype=np.float32)).all()) if total_vecs else True

    if nan_count > 0 or inf_count > 0 or not strat_finite or not tail_finite:
        raise KagglePreflightError(
            f"DATA_SIGN_GATE_FAIL: {label} chứa giá trị không hữu hạn (nan={nan_count}, inf={inf_count})."
        )
    if zero_count > 0:
        raise KagglePreflightError(
            f"DATA_SIGN_GATE_FAIL: {label} có {zero_count} vector chuẩn L2 bằng 0."
        )
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "nan": nan_count,
        "inf": inf_count,
        "zero_vectors": zero_count,
        "norm_min": round(0.0 if min_norm == float("inf") else min_norm, 6),
        "norm_max": round(max_norm, 6),
        "stratified_probe_ok": strat_finite,
        "tail_probe_ok": tail_finite,
    }


def _read_keyframe_rows(embed_dir: Path) -> list[dict[str, str]]:
    kf_path = embed_dir / "global" / "keyframe_map.csv"
    if not kf_path.is_file():
        raise KagglePreflightError(f"MISSING_KEYFRAME_MAP: Không thấy {kf_path}")
    with open(kf_path, encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["embedding_row"]))
    if not rows:
        raise KagglePreflightError(f"EMPTY_KEYFRAME_MAP: {kf_path} không có dòng nào.")
    if [int(r["embedding_row"]) for r in rows] != list(range(len(rows))):
        raise KagglePreflightError("INVALID_KEYFRAME_MAP: cột embedding_row phải liên tục 0..N-1.")
    return rows


def _resolve_manifest_spec(manifest: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return dict(resolve_visual_backend(manifest))
    except ValueError as exc:
        raise KagglePreflightError(f"REVISION_MISMATCH: {exc}") from exc


def verify_embed_dir(embed_dir: Path) -> EmbedReport:
    """Xác thực manifest thị giác (C-RADIOv4-H siglip2-g hoặc SigLIP2 NaFlex) và Data Sign Gate."""
    man_path = embed_dir / "manifest.json"
    if not man_path.is_file():
        raise KagglePreflightError(f"MISSING_MANIFEST: Không thấy {man_path}")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    spec = _resolve_manifest_spec(manifest)

    rows = _read_keyframe_rows(embed_dir)
    emb_path = embed_dir / "global" / "embeddings.npy"
    if not emb_path.is_file():
        raise KagglePreflightError(f"MISSING_EMBEDDINGS: Không thấy {emb_path}")
    g_arr = np.load(emb_path, mmap_mode="r")
    emb_dim = int(spec["dim"])
    report: EmbedReport = {
        "embed_dir": str(embed_dir),
        "rows": len(rows),
        "visual_backend": spec["backend_id"],
        "model": spec["embed_model"],
        "revision": spec["embed_revision"],
        "dim": emb_dim,
        "global": _check_npy_finite_and_norm(g_arr, "global/embeddings.npy", expected_rows=len(rows), expected_dim=emb_dim),
        "region_sets": {},
    }

    optional_sets = (
        ("reg9", "regions9_depth", "region_embeddings.npy", "regions.json"),
        ("win15", "windows15_place", "window_embeddings.npy", "windows.json"),
        ("reg9_spatial", "regions9_spatial", "region_embeddings.npy", "regions.json"),
        ("win15_spatial", "windows15_spatial", "window_embeddings.npy", "windows.json"),
    )
    for key, sub, arr_name, meta_name in optional_sets:
        sub_dir = embed_dir / sub
        arr_p, meta_p = sub_dir / arr_name, sub_dir / meta_name
        if not arr_p.is_file() or not meta_p.is_file():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("revision") and meta.get("revision") != spec["embed_revision"]:
            raise KagglePreflightError(
                f"REVISION_MISMATCH: {sub}/{meta_name} có revision={meta.get('revision')} != {spec['embed_revision']}."
            )
        r_arr = np.load(arr_p, mmap_mode="r")
        report["region_sets"][key] = _check_npy_finite_and_norm(
            r_arr, f"{sub}/{arr_name}", expected_rows=len(rows), expected_dim=emb_dim
        )
    return report


def _link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        try:
            same_file = dst.resolve() == src.resolve()
        except (OSError, RuntimeError):
            same_file = False
        if same_file:
            return "existing"
        dst.unlink()
    try:
        os.symlink(src, dst)
        return "symlink"
    except OSError:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            shutil.copy2(src, dst)
            return "copy"


def _index_available_images(search_roots: list[Path]) -> tuple[dict[str, Path], dict[str, Path]]:
    by_suffix_path: dict[str, Path] = {}
    by_basename: dict[str, Path] = {}
    for root in search_roots:
        if not root.is_dir():
            continue
        for fp in root.rglob("*"):
            if not fp.is_file() or fp.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if "thumbs" in fp.parts:
                continue
            rel_posix = fp.relative_to(root).as_posix().lstrip("./")
            by_suffix_path.setdefault(rel_posix, fp)
            by_basename.setdefault(fp.name, fp)
    return by_suffix_path, by_basename


def resolve_or_link_image_root(
    embed_dir: Path,
    image_roots: list[Path],
    link_dir: Path,
) -> ImageRootReport:
    """Khớp trực tiếp hoặc tạo cây liên kết ảnh sao cho mọi relative_path trong keyframe_map.csv đều đọc được."""
    rows = _read_keyframe_rows(embed_dir)
    needed = [str(r["relative_path"]).replace("\\", "/").lstrip("./") for r in rows]

    for root in image_roots:
        if root.is_dir() and all((root / rel).is_file() for rel in needed):
            return {"mode": "direct", "image_root": str(root), "total": len(needed), "missing": 0}

    by_rel, by_name = _index_available_images(image_roots)
    matched: list[tuple[Path, str]] = []
    missing_samples: list[str] = []
    for r, rel in zip(rows, needed):
        cand = by_rel.get(rel)
        if cand is None:
            fname = Path(rel).name
            alt_name = f"{r['clip_id']}_{r['keyframe_id']}{Path(fname).suffix or '.jpg'}"
            cand = by_name.get(fname) or by_name.get(alt_name)
        if cand is None:
            if len(missing_samples) < 5:
                missing_samples.append(rel)
        else:
            matched.append((cand, rel))

    if missing_samples:
        raise KagglePreflightError(
            f"MISSING_IMAGES: Thiếu {len(needed) - len(matched)}/{len(needed)} ảnh (ví dụ: {missing_samples[0]}). "
            "Kiểm tra dataset CASTLE5000 đã gắn vào /kaggle/input."
        )

    methods: dict[str, int] = {}
    for src, rel in matched:
        kind = _link_or_copy(src, link_dir / rel)
        methods[kind] = methods.get(kind, 0) + 1

    return {
        "mode": "linked",
        "image_root": str(link_dir),
        "total": len(needed),
        "missing": 0,
        "link_methods": methods,
    }


def _has_struct_jsonl(d: Path) -> bool:
    return d.is_dir() and bool(list(d.glob("STRUCT-BATCH*.jsonl")))


def _has_text_index(d: Path) -> bool:
    return d.is_dir() and (d / "index_manifest_5000.json").is_file()


def _has_person_crop_dir(d: Path) -> bool:
    return d.is_dir() and (d / "emb" / "img_full.npy").is_file() and (d / "emb" / "people_manifest_used.csv").is_file()


def _has_hoi_sg_jsonl(d: Path) -> bool:
    return d.is_dir() and bool(list(d.glob("HOI-SG-*.jsonl")))


def _inspect_embed_backend(d: Path) -> tuple[str, int] | None:
    man = d / "manifest.json"
    if not (d.is_dir() and man.is_file() and (d / "global" / "keyframe_map.csv").is_file() and (d / "global" / "embeddings.npy").is_file()):
        return None
    try:
        spec = resolve_visual_backend(json.loads(man.read_text(encoding="utf-8")))
        return str(spec["backend_id"]), int(spec["priority"])
    except Exception:
        return None


def _embed_dir_priority(d: Path) -> int:
    info = _inspect_embed_backend(d)
    return info[1] if info is not None else 0


def _is_embed_dir(d: Path) -> bool:
    return _embed_dir_priority(d) > 0


def _pick_higher_priority_embed(current: Path | None, candidate: Path) -> Path | None:
    prio = _embed_dir_priority(candidate)
    if prio <= 0:
        return current
    return candidate if current is None or prio > _embed_dir_priority(current) else current


def _discover_repo_assets(repo_root: Path | None) -> tuple[Path | None, Path | None]:
    if repo_root is None or not repo_root.is_dir():
        return None, None
    assets = repo_root / "data" / "index_assets"
    struct_dir = assets / "struct_v2"
    return (
        assets if _has_text_index(assets) else None,
        struct_dir if _has_struct_jsonl(struct_dir) else None,
    )


class AssetPaths(TypedDict):
    embed_dir: Path | None
    text_index_dir: Path | None
    struct_dir: Path | None
    hoi_sg_dir: Path | None
    person_dir: Path | None
    embed_dirs: dict[str, Path]
    person_dirs: list[Path]
    image_candidate: Path | None
    image_roots: list[Path]


def auto_discover_assets(
    search_roots: list[Path],
    repo_root: Path | None = None,
) -> AssetPaths:
    """Tự động phát hiện embed_dir, image_roots, text_index_dir, struct_dir, hoi_sg_dir và person_dir trong Kaggle/repo."""
    text_index_dir, struct_dir = _discover_repo_assets(repo_root)
    hoi_sg_dir: Path | None = None
    if repo_root is not None and _has_hoi_sg_jsonl(repo_root / "data" / "index_assets" / "hoi_sg"):
        hoi_sg_dir = repo_root / "data" / "index_assets" / "hoi_sg"
    found: AssetPaths = {
        "embed_dir": None, "text_index_dir": text_index_dir,
        "struct_dir": struct_dir, "hoi_sg_dir": hoi_sg_dir, "person_dir": None,
        "embed_dirs": {}, "person_dirs": [], "image_candidate": None, "image_roots": [],
    }
    specific_imgs: list[Path] = []
    fallback_imgs: list[Path] = []
    seen_img: set[Path] = set()
    seen_person: set[Path] = set()
    prune_names = {"__pycache__", "thumbs", ".git", "linked_images", "_checkpoints"}

    def _scan_dir(node: Path, *, allow_fallback: bool) -> None:
        eb = _inspect_embed_backend(node)
        if eb is not None:
            bid, _ = eb
            found["embed_dirs"].setdefault(bid, node)
            found["embed_dir"] = _pick_higher_priority_embed(found["embed_dir"], node)
        if found["text_index_dir"] is None and _has_text_index(node):
            found["text_index_dir"] = node
        if found["struct_dir"] is None and _has_struct_jsonl(node):
            found["struct_dir"] = node
        if found["hoi_sg_dir"] is None and _has_hoi_sg_jsonl(node):
            found["hoi_sg_dir"] = node
        if _has_person_crop_dir(node):
            rp_p = node.resolve()
            if rp_p not in seen_person:
                seen_person.add(rp_p)
                found["person_dirs"].append(node)
            if found["person_dir"] is None or "1536" in node.name:
                found["person_dir"] = node
        img_target, is_spec = ((node, True) if (node / "Batch1").is_dir() else ((node / "images", True) if (node / "images" / "Batch1").is_dir() else (node, False)))
        if is_spec or allow_fallback:
            rp = img_target.resolve()
            if rp not in seen_img:
                seen_img.add(rp)
                (specific_imgs if is_spec else fallback_imgs).append(img_target)

    for root in (r for r in search_roots if r.is_dir()):
        _scan_dir(root, allow_fallback=True)
        for cur_str, dirnames, _ in os.walk(root):
            cur = Path(cur_str)
            depth = len(cur.relative_to(root).parts)
            dirnames[:] = sorted(d for d in dirnames if d not in prune_names and depth < 7)
            if cur != root:
                _scan_dir(cur, allow_fallback=False)

    ordered_imgs = specific_imgs + fallback_imgs
    found["image_candidate"] = ordered_imgs[0] if ordered_imgs else None
    found["image_roots"] = ordered_imgs
    return found


def _check_text_index_dir(text_index_dir: Path | None) -> dict[str, Any]:
    if text_index_dir is None:
        return {"present": False, "status": "MISSING"}
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from text_index import check_manifest  # noqa: E402

    try:
        manifest = check_manifest(text_index_dir)
    except SystemExit as exc:
        raise KagglePreflightError(f"TEXT_INDEX_SHA_MISMATCH: {exc}") from exc
    return {
        "present": True,
        "path": str(text_index_dir),
        "status": manifest.get("people_v1_index_status", {}),
        "bm25_present": (text_index_dir / "bm25_index_5000.json").is_file(),
        "splade_present": (text_index_dir / "splade_postings_5000.json").is_file(),
        "bge_present": (text_index_dir / "bge_m3_vectors_5000.json").is_file(),
        "roster_present": (text_index_dir / "roster.jsonl").is_file(),
    }
