"""Khai báo dữ liệu truy vấn, cấu hình kênh và trạng thái của máy chủ."""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from dres_client import BASE_URL as DRES_BASE
from keyframe_index import KeyframeIndex
from paths import APP_ROOT, INDEX_ASSETS
from person_channel import (
    abs_sec_of,
    load_roster_events,
)
from reranker import Stage2Reranker
from text_meta import DEFAULT_PERSON_QUERY_WEIGHT



class Searcher(Protocol):
    def search(
        self,
        text: str,
        k: int,
        *,
        mode: str = "fusion",
        lam: float = 0.2,
        agg: str = "top2",
        subset: list[int] | None = None,
        region_set: str | None = "both",
        combine: str = "geo",
    ) -> tuple[list[int], float, list[list[int]], list[list[int]]]: ...


class TextMeta(Protocol):
    def struct_part(self, vi: str, allowed: set[str] | None = None, **kwargs) -> dict: ...

    def search_scored(
        self,
        vi: str,
        en: str,
        allowed: set[str] | None = None,
        text_weight: float = 0.5,
        extra_text_lists: list[list[str]] | None = None,
        top_k: int | None = None,
        **kwargs,
    ) -> list[tuple[str, float]]: ...


class WordChannel(Protocol):
    def score_dense(self, query_en: str) -> np.ndarray: ...

    def rank_from_dense(
        self,
        scores: np.ndarray,
        allowed: set[str] | None = None,
        top: int | None = None,
    ) -> list[tuple[str, float]]: ...


class VectorChannel(Protocol):
    def score_dense(self, qvec) -> np.ndarray: ...

    def rank_from_dense(
        self,
        scores: np.ndarray,
        allowed: set[str] | None = None,
        top: int | None = None,
    ) -> list[tuple[str, float]]: ...


class QueryEncoder(Protocol):
    def encode(self, text: str): ...


class ChannelWeights(BaseModel):
    """Trọng số nguồn chữ, ưu tiên người từ query và họ Hình SigLIP2."""

    bm25: float = Field(default=0.30, ge=0, le=2)
    splade: float = Field(default=0.15, ge=0, le=2)
    bge: float = Field(default=0.50, ge=0, le=2)
    struct: float = Field(default=0.65, ge=0, le=2)
    siglip2: float = Field(default=1.0, ge=0, le=2)
    person_query: float = Field(default=DEFAULT_PERSON_QUERY_WEIGHT, ge=0.0, le=4.0)


class VisualWeights(BaseModel):
    """Trọng số 3 thanh trượt nhánh Hình: Người + Vùng + Khung."""

    model_config = ConfigDict(populate_by_name=True)

    person: float = Field(default=1.2, ge=0, le=2)
    region: float = Field(default=0.8, ge=0, le=2)
    global_: float = Field(default=0.3, ge=0, le=2, alias="global")


class SubQuery(BaseModel):
    """Một ô gợi ý trên giao diện: tối đa 5 ô, ngôn ngữ, bật/tắt và trọng số."""

    text: str = Field(default="", max_length=1000)
    lang: Literal["vi", "en"] = "vi"
    text_en: str = Field(default="", max_length=1000)
    weight: float = Field(default=1.0, ge=1.0, le=1.5)
    enabled: bool = True
    slot_index: int | None = Field(default=None, ge=0, le=4)


class SearchBody(BaseModel):
    subs: list[SubQuery] = Field(default_factory=list, max_length=5)
    k: int = Field(default=120, ge=1, le=500)
    visual_backend: str | None = Field(default=None, max_length=64)
    region_method: Literal["crop", "spatial"] = "crop"
    mode: Literal["global", "regional", "fusion", "nguoi", "hybrid"] = "hybrid"
    lam: float = Field(default=0.2, ge=0, le=1)
    agg: Literal["max", "top2"] = "top2"
    candidates: list[str] | None = Field(default=None, max_length=5000)
    region_set: Literal["both", "win15", "reg9"] = "both"
    combine: Literal["sum", "geo", "geometric_mean"] = "geo"
    channel: Literal["img", "txt", "both"] | None = None
    fusion_mode: Literal["two_family_per_hint", "multi_channel"] = "two_family_per_hint"
    text_meta_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    soft_place_filter: bool = True
    hard_struct_filter: bool = False
    hard_hour_filter: bool = False
    rerank: bool = True
    rerank_top_n: int = Field(default=50, ge=5, le=200)
    rerank_alpha: float = Field(default=0.35, ge=0.0, le=1.0)
    temporal_link: bool = False
    temporal_min_gap_s: int = Field(default=1, ge=1, le=3600)
    temporal_max_gap_s: int = Field(default=120, ge=1, le=3600)
    temporal_anchor: Literal["first", "last"] = "first"
    translate_mode: Literal["auto", "llm_api", "google_api", "lexicon_glossary", "manual"] = "auto"
    weights: ChannelWeights = Field(default_factory=ChannelWeights)
    vis_weights: VisualWeights = Field(default_factory=VisualWeights)


class ExpandBody(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    min_count: int = Field(default=3, ge=1, le=5)
    max_count: int = Field(default=5, ge=1, le=5)
    translate_mode: Literal["auto", "llm_api", "google_api", "lexicon_glossary", "manual"] = "auto"


class LoginBody(BaseModel):
    username: str
    password: str


class SubmitBody(BaseModel):
    evaluation: str
    task: str
    image_id: str


class AnswerBody(BaseModel):
    evaluation: str
    task: str
    text: str


_BACKEND_LABELS = {
    "c_radio_v4_h_siglip2g": "C-RADIOv4-H (siglip2-g | 1536D)",
    "siglip2_naflex": "SigLIP2 NaFlex (SO400M | 1152D)",
}


def _filter_region_sets(region_sets: dict[str, Any], region_method: str = "crop") -> dict[str, Any]:
    if region_method == "spatial":
        return {k[: -len("_spatial")]: v for k, v in region_sets.items() if k.endswith("_spatial")}
    return {k: v for k, v in region_sets.items() if not k.endswith("_spatial")}


def _resolve_region_set(requested: str, region_sets: dict) -> str | None:
    if not region_sets:
        return None
    if requested == "both":
        if "win15" in region_sets and "reg9" in region_sets:
            return "both"
        return "win15" if "win15" in region_sets else next(iter(region_sets))
    if requested in region_sets:
        return requested
    return "win15" if "win15" in region_sets else next(iter(region_sets))


_SECRET_KEY_NAMES = frozenset({
    "password", "passwd", "secret", "token", "api_key", "apikey",
    "authorization", "cookie", "session_id", "sessionid",
})
_SECRET_VALUE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE), r"\1***"),
    (re.compile(r"([?&](?:key|session|token)=)[^&\s\"']+", re.IGNORECASE), r"\1***"),
    (re.compile(r"\b(?:(?:h[f]|gh[p])_|sk-)[A-Za-z0-9_-]{12,}"), "***"),
)


def redact_value(val: Any) -> Any:
    """Ẩn bí mật, token và mật khẩu đệ quy trước khi ghi xuống log JSONL."""
    if isinstance(val, dict):
        return {
            str(k): ("***" if str(k).strip().lower() in _SECRET_KEY_NAMES else redact_value(v))
            for k, v in val.items()
        }
    if isinstance(val, (list, tuple)):
        return [redact_value(v) for v in val]
    if isinstance(val, str):
        cleaned = val
        for pat, rep in _SECRET_VALUE_PATTERNS:
            cleaned = pat.sub(rep, cleaned)
        return cleaned
    return val


class JsonlEventLogger:
    """Bộ ghi sự kiện JSONL an toàn đa luồng, tự ẩn thông tin nhạy cảm."""

    def __init__(self, log_dir: Path | None) -> None:
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self._lock = threading.Lock()
        if self.log_dir is not None:
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                self.log_dir = None

    def log(self, event: str, payload: dict[str, Any], *, fsync: bool = False) -> None:
        if self.log_dir is None:
            return
        now = datetime.now(timezone.utc)
        record = {
            "ts_utc": now.isoformat(),
            "event": event,
            **redact_value(payload),
        }
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        target = self.log_dir / f"events_{now.strftime('%Y-%m-%d')}.jsonl"
        with self._lock:
            try:
                with open(target, "a", encoding="utf-8") as fh:
                    fh.write(line)
                    fh.flush()
                    if fsync:
                        os.fsync(fh.fileno())
            except OSError:
                return


@dataclass
class _VisualBackendSlot:
    backend_id: str
    searcher: Any
    region_sets: dict[str, Any]
    dim: int
    region_methods: list[str]
    label: str = ""


@dataclass
class _AppRuntime:
    index: KeyframeIndex
    searcher: Searcher
    image_root: Path
    thumb_dir: Path
    region_sets: dict[str, Any]
    visual_backends: dict[str, _VisualBackendSlot]
    default_visual_backend: str
    text_meta: TextMeta | None
    bm25_index: WordChannel | None
    splade_index: WordChannel | None
    bge_index: VectorChannel | None
    bge_encoder: QueryEncoder | None
    person_index: Any | None
    eff_person_reader: Any | None
    reranker: Stage2Reranker | None
    splade_mode: str
    splade_warning: str
    text_available: dict[str, bool]
    any_text: bool
    default_channel: str
    person_available: bool
    person_mode: str
    reranker_available: bool
    reranker_mode: str
    default_vis_mode: str
    dres_hints_enabled: bool = False
    pure_visual_captions: bool = False
    event_logger: JsonlEventLogger | None = None
    events_by_pid: dict[int, list[tuple[int, str]]] = field(default_factory=dict)
    frame_abs_sec: dict[str, int] = field(default_factory=dict)
    frame_pids: dict[str, frozenset[int]] = field(default_factory=dict)
    last_dres_state: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    dres: dict[str, Any] = field(default_factory=dict)
    dres_lock: threading.Lock = field(default_factory=threading.Lock)
    task_cache: dict[tuple[str, str], dict | None] = field(default_factory=dict)


@dataclass
class _SearchCtx:
    body: SearchBody
    eff_channel: str
    use_img: bool
    use_txt: bool
    mode: str
    rset: str | None
    subset: list[int] | None
    corpus_rows: list[int]
    corpus_ids: list[str]
    allowed: set[str] | None
    prepared: list[dict[str, Any]]
    readable: list[str]
    any_degraded: bool
    warnings: list[str]
    soft_place_applied: bool
    want_person: bool
    want_reg: bool
    want_glob: bool
    t0: float
    active_backend_id: str = "siglip2_naflex"
    active_searcher: Any = None
    active_dim: int = 1152
    active_region_sets: dict[str, Any] = field(default_factory=dict)
    region_method: str = "crop"
    slot_person_vecs: list[np.ndarray | None] = field(default_factory=list)
    slot_person_boxes: list[list[Any] | None] = field(default_factory=list)
    person_scores_by_id: dict[str, float] = field(default_factory=dict)
    visual_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    per_slot_visual_ranks: list[list[int]] = field(default_factory=list)
    per_hint_tm: list[dict[str, int]] = field(default_factory=list)
    window_traces: list[dict[str, Any]] = field(default_factory=list)
    vis_order_ids: list[str] = field(default_factory=list)
    vis_scores_by_id: dict[str, float] = field(default_factory=dict)
    text_info: dict[str, Any] | None = None
    ranks_badge: dict[str, dict[str, int | float]] = field(default_factory=dict)
    final_sub_ranks: dict[str, list[int]] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    stage1_scores_map: dict[str, float] = field(default_factory=dict)
    bge_scores_by_id: dict[str, float] = field(default_factory=dict)
    hard_struct_kept: int | None = None
    hard_hour_applied: bool = False
    rerank_info_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    rerank_summary: dict[str, Any] = field(default_factory=dict)
    temporal_pairs: dict[str, dict[str, Any]] = field(default_factory=dict)
    temporal_summary: dict[str, Any] = field(default_factory=dict)


def _format_item(k: Any, **extra: Any) -> dict[str, Any]:
    if hasattr(k, "has_image"):
        extra.update(caption=k.caption, has_image=k.has_image)
    return {"id": k.image_id, "hour": k.hour, "frame": k.frame, **extra}


def _backend_region_methods(searcher: Any, region_sets: dict[str, Any]) -> list[str]:
    if hasattr(searcher, "available_region_methods") and callable(searcher.available_region_methods):
        methods = list(searcher.available_region_methods())
        if methods:
            return methods
    return ["crop", "spatial"] if any(k.endswith("_spatial") for k in region_sets) else ["crop"]


def _coerce_visual_slot(
    bid: str,
    raw_slot: Any,
    fallback_dim: int,
    fallback_rsets: dict[str, Any],
) -> _VisualBackendSlot:
    if isinstance(raw_slot, _VisualBackendSlot):
        return raw_slot
    if isinstance(raw_slot, dict):
        sr = raw_slot["searcher"]
        rsets = dict(raw_slot.get("region_sets") or fallback_rsets or {})
        inferred_dim = getattr(sr, "dim", getattr(getattr(sr, "matrix", None), "shape", (0, fallback_dim))[-1])
        dim = int(raw_slot.get("dim") or inferred_dim)
        methods = list(raw_slot.get("region_methods") or _backend_region_methods(sr, rsets))
        lbl = str(raw_slot.get("label") or _BACKEND_LABELS.get(bid, f"{bid} ({dim}D)"))
        return _VisualBackendSlot(bid, sr, rsets, dim, methods, lbl)
    rsets = dict(fallback_rsets or {})
    dim = int(getattr(raw_slot, "dim", getattr(getattr(raw_slot, "matrix", None), "shape", (0, fallback_dim))[-1]))
    return _VisualBackendSlot(bid, raw_slot, rsets, dim, _backend_region_methods(raw_slot, rsets), _BACKEND_LABELS.get(bid, f"{bid} ({dim}D)"))


def _resolve_pure_visual_captions(override: bool | None, text_index_dir: Path | None = None) -> bool:
    if override is not None:
        return bool(override)
    man_path = (text_index_dir or INDEX_ASSETS) / "index_manifest_5000.json"
    if man_path.is_file():
        try:
            manifest = json.loads(man_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            manifest = {}
        if isinstance(manifest, dict):
            mode = manifest.get("caption_mode")
            if isinstance(mode, str) and mode.strip():
                return mode.strip() == "pure_visual_captions"
            if manifest.get("pure_visual_captions") is not None:
                return bool(manifest["pure_visual_captions"])
    return bool((_load_finalizing_fe_config().get("text_family") or {}).get("pure_visual_captions", False))


def _frame_people(person_index: Any, reranker: Stage2Reranker | None) -> dict[str, frozenset[int]]:
    if person_index is not None and hasattr(person_index, "frame_pid_map"):
        return person_index.frame_pid_map()
    return {
        iid: frozenset(ev.person_ids)
        for iid, ev in getattr(reranker, "evidence", {}).items()
        if getattr(ev, "person_ids", None)
    }


def _text_status(channels: dict[str, Any]) -> tuple[str, str, dict[str, bool]]:
    splade_index = channels["splade_index"]
    splade_model = getattr(splade_index, "model", None) if splade_index is not None else None
    if splade_model is None:
        splade_mode = "disabled"
    elif splade_model == "offline_vocab_fallback":
        splade_mode = "offline_vocab_fallback"
    else:
        splade_mode = "model"
    splade_warning = str(getattr(splade_index, "unavailable_reason", "") or "") if splade_index is not None else ""
    text_available = {
        "bm25": channels["bm25_index"] is not None,
        "splade": splade_index is not None and splade_model is not None,
        "bge": channels["bge_index"] is not None and channels["bge_encoder"] is not None,
        "struct": channels["text_meta"] is not None,
    }
    return splade_mode, splade_warning, text_available


def _build_runtime(
    index: KeyframeIndex,
    searcher: Searcher,
    image_root: Path,
    thumb_dir: Path,
    region_sets: dict[str, Any],
    channels: dict[str, Any],
) -> _AppRuntime:
    text_meta = channels["text_meta"]
    person_index = channels["person_index"]
    reranker = channels["reranker"]
    pri_dim = int(index.vectors.shape[1])
    pri_bid = str(getattr(searcher, "backend_id", "siglip2_naflex"))
    visual_backends: dict[str, _VisualBackendSlot] = {
        pri_bid: _coerce_visual_slot(
            pri_bid,
            {"searcher": searcher, "region_sets": region_sets, "dim": pri_dim},
            pri_dim,
            region_sets,
        )
    }
    for ex_bid, ex_raw in (channels.get("extra_visual_backends") or {}).items():
        if ex_raw is not None:
            visual_backends[str(ex_bid)] = _coerce_visual_slot(str(ex_bid), ex_raw, pri_dim, {})
    crop_region_sets = _filter_region_sets(region_sets, "crop")
    frame_abs_sec = {k.image_id: abs_sec_of(k.hour, k.frame) for k in index.frames}
    frame_pids = _frame_people(person_index, reranker)
    events_by_pid = load_roster_events(channels.get("events_path"))

    splade_mode, splade_warning, text_available = _text_status(channels)
    any_text = any(text_available.values())
    eff_reader = channels["person_reader"] or (getattr(text_meta, "reader", None) if text_meta is not None else None)
    if person_index is not None and eff_reader is None:
        from query_vi import QueryReader  # type: ignore[import-not-found]

        eff_reader = QueryReader()
    person_available = person_index is not None and eff_reader is not None
    if person_index is not None and text_meta is not None and hasattr(text_meta, "attach_roster"):
        text_meta.attach_roster(person_index)
    p_mode_fn = getattr(person_index, "mode_for_dim", None)
    person_mode = (
        str(p_mode_fn(pri_dim))
        if (person_available and callable(p_mode_fn))
        else (str(getattr(person_index, "mode", "roster_identity_only")) if person_available else "disabled")
    )
    return _AppRuntime(
        index=index,
        searcher=searcher,
        image_root=image_root,
        thumb_dir=thumb_dir,
        region_sets=crop_region_sets,
        visual_backends=visual_backends,
        default_visual_backend=pri_bid,
        text_meta=text_meta,
        bm25_index=channels["bm25_index"],
        splade_index=channels["splade_index"],
        bge_index=channels["bge_index"],
        bge_encoder=channels["bge_encoder"],
        person_index=person_index,
        eff_person_reader=eff_reader,
        reranker=reranker,
        splade_mode=splade_mode,
        splade_warning=splade_warning,
        text_available=text_available,
        any_text=any_text,
        default_channel="txt" if pri_bid == "text_only" else ("both" if any_text else "img"),
        person_available=person_available,
        person_mode=person_mode,
        reranker_available=reranker is not None and getattr(reranker, "enabled", False),
        reranker_mode=str(getattr(reranker, "active_mode", "off")) if reranker is not None else "disabled",
        default_vis_mode=("hybrid" if person_available else "fusion") if crop_region_sets else "global",
        dres_hints_enabled=bool(channels.get("dres_hints_enabled", False)),
        pure_visual_captions=_resolve_pure_visual_captions(channels.get("pure_visual_captions")),
        event_logger=channels.get("event_logger"),
        events_by_pid=events_by_pid,
        frame_abs_sec=frame_abs_sec,
        frame_pids=frame_pids,
    )


def _health_payload(rt: _AppRuntime) -> dict[str, Any]:
    hoi_cnt = int(getattr(getattr(rt.reranker, "hoi_store", None), "frame_count", 0)) if rt.reranker is not None else 0
    crop_dims = (
        list(rt.person_index.available_crop_dims())
        if (rt.person_index is not None and hasattr(rt.person_index, "available_crop_dims"))
        else []
    )
    backends_meta = {}
    for bid, slot in rt.visual_backends.items():
        pm_fn = getattr(rt.person_index, "mode_for_dim", None)
        b_pmode = str(pm_fn(slot.dim)) if (rt.person_available and callable(pm_fn)) else rt.person_mode
        backends_meta[bid] = {
            "label": slot.label,
            "dim": slot.dim,
            "region_methods": slot.region_methods,
            "region_sets": _filter_region_sets(slot.region_sets, "crop") or _filter_region_sets(slot.region_sets, "spatial") or None,
            "person_mode": b_pmode,
        }
    cfg = _load_finalizing_fe_config()
    defaults = _health_defaults(rt, cfg)
    return {
        "variant": "FinalizingFE",
        "frames": len(rt.index.frames),
        "visual_device": str(getattr(rt.searcher, "device", "")),
        "visual_backend": rt.default_visual_backend,
        "visual_dim": int(rt.index.vectors.shape[1]),
        "region_method": defaults["region_method"],
        "visual_backends": backends_meta,
        "dres": "client" in rt.dres,
        "dres_user": rt.dres.get("user"),
        "dres_base": DRES_BASE,
        "dres_hints_enabled": rt.dres_hints_enabled,
        "region_sets": rt.region_sets or None,
        "text": rt.any_text,
        "text_channels": rt.text_available,
        "splade_mode": rt.splade_mode,
        "splade_warning": rt.splade_warning,
        "person": rt.person_available,
        "person_mode": rt.person_mode,
        "person_crop_dims": crop_dims,
        "person_dim_mismatch_warning": str(getattr(rt.person_index, "dim_mismatch_warning", "") or "") if rt.person_index is not None else "",
        "reranker": rt.reranker_available,
        "reranker_mode": rt.reranker_mode,
        "reranker_warning": str(getattr(rt.reranker, "warning", "") or getattr(rt.reranker, "unavailable_reason", "") or "") if rt.reranker is not None else "",
        "refined_captions_loaded": int(getattr(rt.reranker, "refined_captions_loaded", 0)) if rt.reranker is not None else 0,
        "pure_visual_captions": rt.pure_visual_captions,
        "hoi_sg": hoi_cnt > 0,
        "hoi_sg_frames": hoi_cnt,
        "logging": {"enabled": rt.event_logger is not None and rt.event_logger.log_dir is not None},
        "defaults": defaults,
    }


def _health_defaults(rt: _AppRuntime, cfg: dict[str, Any]) -> dict[str, Any]:
    cfg_vis = cfg.get("visual") or {}
    cfg_txt = cfg.get("text_family") or {}
    cfg_rerank = cfg.get("reranker") or {}
    cfg_tmp = cfg.get("temporal_linking") or {}
    cfg_cw = cfg_txt.get("channel_weights") or {}
    cfg_vw = cfg_vis.get("vis_weights") or {}
    methods = rt.visual_backends[rt.default_visual_backend].region_methods or ["crop"]
    preferred = cfg_vis.get("region_method", "crop")
    auto_disable = bool(cfg_txt.get("splade_auto_disable_on_fallback", False))
    use_fallback = rt.splade_mode == "offline_vocab_fallback"
    alternative = any(rt.text_available.get(ch) for ch in ("bm25", "bge", "struct"))
    disable_sparse = auto_disable and use_fallback and alternative
    return {
        "visual_backend": rt.default_visual_backend,
        "region_method": preferred if preferred in methods else methods[0],
        "channel": rt.default_channel,
        "lang": "vi",
        "mode": rt.default_vis_mode,
        "lam": float(cfg_vis.get("fusion_lam", 0.2)),
        "agg": str(cfg_vis.get("agg", "top2")),
        "region_set": str(cfg_vis.get("region_set", "both")),
        "combine": "sum" if (cfg.get("subquery") or {}).get("combine") == "sum" else "geo",
        "fusion_mode": "two_family_per_hint",
        "text_meta_weight": float(cfg_txt.get("text_meta_weight", 0.25)),
        "text_meta_weight_max": 1.0,
        "siglip2_weight": float(cfg_cw.get("siglip2", 1.0)),
        "person_query_weight": float(cfg_txt.get("person_query_weight", DEFAULT_PERSON_QUERY_WEIGHT)),
        "channel_weight_max": 2.0,
        "sub_weight_range": [1.0, 1.5],
        "hard_struct_filter": False,
        "hard_hour_filter": bool(cfg_txt.get("hard_hour_filter", False)),
        "splade_auto_disable_on_fallback": auto_disable,
        "temporal_link": bool(cfg_tmp.get("enabled_default", False)),
        "temporal_min_gap_s": int(cfg_tmp.get("min_gap_s", 1)),
        "temporal_max_gap_s": int(cfg_tmp.get("max_gap_s", 120)),
        "temporal_anchor": str(cfg_tmp.get("anchor", "first")),
        "lexicon_version": str(cfg_txt.get("lexicon_version", "v0.11")),
        "vis_weights": {"person": float(cfg_vw.get("person", 1.2)), "region": float(cfg_vw.get("region", 0.8)), "global": float(cfg_vw.get("global", 0.3))},
        "reranker": {"enabled": bool(cfg_rerank.get("enabled", True)), "top_n": int(cfg_rerank.get("top_n", 50)), "alpha": float(cfg_rerank.get("alpha", 0.35))},
        "text_channel_weights": {
            "struct": float(cfg_cw.get("struct", 0.65)),
            "bge": float(cfg_cw.get("bge", 0.50)),
            "splade": 0.0 if disable_sparse else float(cfg_cw.get("splade", 0.15)),
            "bm25": float(cfg_cw.get("bm25", 0.30)),
        },
    }


def _select_visual_mode(rt: _AppRuntime, body: SearchBody, use_img: bool):
    """Xác nhận backend và chọn chế độ phù hợp với chỉ mục đã nạp."""
    req_bid = body.visual_backend or rt.default_visual_backend
    vslot = rt.visual_backends.get(req_bid)
    if vslot is None:
        raise HTTPException(400, f"Backend thị giác '{req_bid}' chưa được nạp trên server.")
    if body.region_method not in vslot.region_methods:
        raise HTTPException(400, f"Backend '{req_bid}' chưa hỗ trợ chế độ vùng '{body.region_method}'.")
    active_rsets = _filter_region_sets(vslot.region_sets, body.region_method)
    rset = _resolve_region_set(body.region_set, active_rsets)
    if body.mode == "nguoi" and use_img and not rt.person_available:
        raise HTTPException(400, "Server chưa nạp kênh Người (thiếu roster.jsonl hoặc --person-dir).")
    if body.mode == "nguoi":
        mode = "nguoi"
    elif body.mode == "hybrid":
        mode = "hybrid" if rt.person_available else ("fusion" if rset else "global")
    else:
        mode = body.mode if rset else "global"
    return req_bid, vslot, active_rsets, rset, mode


def _candidate_rows(index: KeyframeIndex, candidates: list[str] | None) -> list[int] | None:
    if candidates is None:
        return None
    unknown = [image_id for image_id in candidates if image_id not in index.by_id]
    if unknown:
        raise HTTPException(400, f"imageID không có trong dữ liệu: {', '.join(unknown[:3])}")
    return list(dict.fromkeys(index.by_id[image_id].row for image_id in candidates))


def _active_window_codes(body, use_img, rset, mode, vslot, active_rsets):
    use_windows = (
        use_img and rset in ("win15", "both")
        and (mode in ("regional", "fusion") or (mode == "hybrid" and body.vis_weights.region > 0))
        and hasattr(vslot.searcher, "score_slots_full")
    )
    windows = (active_rsets.get("win15") or {}).get("regions", []) if use_windows else []
    return [window["code"] for window in windows]


def _request_defaults(rt: _AppRuntime, body: SearchBody, defaults: dict) -> SearchBody:
    """Giữ giá trị người dùng truyền, điền phần còn thiếu theo backend đang chạy."""
    fields = body.model_fields_set
    backend = rt.visual_backends.get(body.visual_backend or rt.default_visual_backend)
    values = {}
    if backend and "region_method" not in fields and defaults["region_method"] in backend.region_methods:
        values["region_method"] = defaults["region_method"]
    for key in (
        "hard_hour_filter", "text_meta_weight", "lam", "agg", "region_set", "combine",
        "temporal_link", "temporal_min_gap_s", "temporal_max_gap_s", "temporal_anchor",
    ):
        if key not in fields:
            values[key] = defaults[key]
    for key, option in (("rerank", "enabled"), ("rerank_top_n", "top_n"), ("rerank_alpha", "alpha")):
        if key not in fields:
            values[key] = defaults["reranker"][option]
    weights = {**defaults["text_channel_weights"], "person_query": defaults["person_query_weight"],
               "siglip2": defaults["siglip2_weight"]}
    weights.update(body.weights.model_dump(exclude_unset=True))
    values["weights"] = ChannelWeights(**weights)
    visual = body.vis_weights.model_dump(by_alias=True, exclude_unset=True)
    values["vis_weights"] = VisualWeights(**{**defaults["vis_weights"], **visual})
    return SearchBody.model_validate({**body.model_dump(), **values})


class AppChannels(TypedDict, total=False):
    text_meta: TextMeta | None
    bm25_index: WordChannel | None
    splade_index: WordChannel | None
    bge_index: VectorChannel | None
    bge_encoder: QueryEncoder | None
    person_index: Any | None
    person_reader: Any | None
    reranker: Stage2Reranker | None
    extra_visual_backends: dict[str, Any] | None
    dres_hints_enabled: bool
    pure_visual_captions: bool | None
    event_logger: JsonlEventLogger | None
    events_path: Path | None


_ALLOWED_CHANNEL_KEYS = frozenset(AppChannels.__annotations__)


def _load_finalizing_fe_config() -> dict[str, Any]:
    cfg_path = APP_ROOT / "configs" / "finalizing_fe.json"
    if not cfg_path.is_file():
        return {}
    try:
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
