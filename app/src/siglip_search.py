"""Tìm kiếm theo văn bản trên vector SigLIP2 (cả toàn khung lẫn từng vùng).

Đồng bộ theo System Design v10 + FinalizingFE:
- Mặc định kênh hình: hỗ trợ `hybrid` (Ng+Cảnh: Người + Vùng + Khung), `fusion` (lam=0.2),
  `global`, `regional`, `nguoi`.
- Hỗ trợ lọc mềm theo vùng đứng (soft_place_indices trên win15: 0.65 * max_place + 0.35 * top2).
- Hỗ trợ song ngữ VI + EN trực tiếp trên SigLIP2 và xuất `encode()` cho kênh Người.
- Sliding Window + Overlap (48/16 token) cho câu vượt trần 64 token của SigLIP2,
  hợp nhất các cửa sổ bằng trung bình nhân để giữ đúng 1 phiếu mỗi ô gợi ý.
"""

from __future__ import annotations

import re
import string
import threading
import time
from collections import OrderedDict
from functools import reduce
from operator import add
from typing import Any, Mapping, Sequence, TypedDict

import numpy as np
import torch
import torch.nn.functional as F

MODEL_ID = "google/siglip2-so400m-patch16-naflex"   # cùng model đã tạo bộ embed castle5000_siglip2_naflex_cc24074
REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"
CRADIO_V4_H_MODEL_ID = "nvidia/C-RADIOv4-H"
CRADIO_V4_H_REVISION = "0057b339059c0b9e1b4ba996f975410ebbfdfcc8"
CRADIO_V4_H_ADAPTOR = "siglip2-g"
SIGLIP2_G_TEXT_MODEL_ID = "google/siglip2-giant-opt-patch16-384"
SIGLIP2_G_TEXT_REVISION = "a713301b217d38485fb2204c808367d10bc3cc40"
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


class VisualBackendSpec(TypedDict):
    backend_id: str
    embed_model: str
    embed_revision: str
    adaptor: str
    text_model: str
    text_revision: str
    dim: int
    canonicalize_punct: bool
    priority: int


VISUAL_BACKENDS: dict[str, VisualBackendSpec] = {
    "siglip2_naflex": {
        "backend_id": "siglip2_naflex",
        "embed_model": MODEL_ID,
        "embed_revision": REVISION,
        "adaptor": "",
        "text_model": MODEL_ID,
        "text_revision": REVISION,
        "dim": 1152,
        "canonicalize_punct": False,
        "priority": 1,
    },
    "c_radio_v4_h_siglip2g": {
        "backend_id": "c_radio_v4_h_siglip2g",
        "embed_model": CRADIO_V4_H_MODEL_ID,
        "embed_revision": CRADIO_V4_H_REVISION,
        "adaptor": CRADIO_V4_H_ADAPTOR,
        "text_model": SIGLIP2_G_TEXT_MODEL_ID,
        "text_revision": SIGLIP2_G_TEXT_REVISION,
        "dim": 1536,
        "canonicalize_punct": True,
        "priority": 2,
    },
}


def canonicalize_siglip2_text(text: str) -> str:
    """Chuẩn hóa chữ thường và bỏ dấu câu ASCII khớp NVlabs/RADIO SigLIP2Adaptor."""
    clean = (text or "").replace("_", " ").translate(_PUNCT_TABLE).lower()
    return " ".join(clean.split()).strip()


class VisualManifest(TypedDict, total=False):
    model: str
    revision: str
    adaptor: str | None
    dim: int


def resolve_visual_backend(manifest: VisualManifest) -> VisualBackendSpec:
    """Xác thực manifest của bộ embedding thị giác (C-RADIOv4-H siglip2-g hoặc SigLIP2 NaFlex)."""
    m_id, m_rev = manifest.get("model"), manifest.get("revision")
    for spec in VISUAL_BACKENDS.values():
        if (m_id, m_rev) != (spec["embed_model"], spec["embed_revision"]):
            continue
        if spec["adaptor"] and manifest.get("adaptor") not in (None, "", spec["adaptor"]):
            raise ValueError(f"Adaptor lệch: {manifest.get('adaptor')} != {spec['adaptor']}")
        if manifest.get("dim") is not None and int(manifest["dim"]) != spec["dim"]:
            raise ValueError(f"Số chiều embedding lệch: {manifest.get('dim')} != {spec['dim']}")
        return spec
    raise ValueError(f"Model/revision embedding không thuộc allowlist: {m_id}@{m_rev}")
MODES = ("global", "regional", "fusion")
AGGS = ("max", "top2")
COMBINES = ("sum", "geo", "geometric_mean")
REGION_SET_CHOICES = ("both", "win15", "reg9")
REGION_METHODS = ("crop", "spatial")
MAX_SUBQUERIES = 5
TEXT_MAX_TOKENS = 64
DEFAULT_WINDOW_TOKENS = 48
DEFAULT_OVERLAP_TOKENS = 16
DEFAULT_MAX_WINDOWS = 4
DEFAULT_UNIT_EPS = 1e-3
_PUNCT_BOUNDARY_RE = re.compile(r"[,;.:?!\-]$")
_CLAUSE_CONJUNCTIONS = frozenset({"and", "while", "with", "whereas", "then", "và", "còn"})


def split_query(text: str) -> list[str]:
    """Các câu con cách nhau bởi ';' (chỉ tách khi có dấu ';', không tự bẻ câu đơn)."""
    parts = [p.strip() for p in (text or "").split(";") if p.strip()]
    return parts[:MAX_SUBQUERIES] or [text.strip()]


def _extract_tokenizer(processor: Any) -> Any:
    tok = getattr(processor, "tokenizer", None)
    return tok if tok is not None else processor


def _snap_token_window_end(
    tok: Any,
    token_ids: list[int],
    start: int,
    raw_end: int,
    overlap_tokens: int,
) -> int:
    """Lùi nhẹ điểm cắt về dấu câu hoặc liên từ gần nhất nhưng vẫn bảo toàn phần chồng lấn."""
    if raw_end >= len(token_ids):
        return raw_end
    floor_end = start + overlap_tokens + 8
    min_end = max(floor_end, raw_end - 12)
    if raw_end <= min_end or not hasattr(tok, "decode"):
        return raw_end
    for cand_end in range(raw_end, min_end - 1, -1):
        tail_piece = tok.decode(token_ids[cand_end - 1 : cand_end], skip_special_tokens=True).strip()
        if _PUNCT_BOUNDARY_RE.search(tail_piece):
            return cand_end
        if cand_end < len(token_ids):
            next_piece = tok.decode(token_ids[cand_end : cand_end + 1], skip_special_tokens=True).strip().lower()
            if next_piece in _CLAUSE_CONJUNCTIONS:
                return cand_end
    return raw_end


def _split_hf_windows(
    clean: str,
    tok: Any,
    *,
    max_length: int,
    window_content_tokens: int,
    overlap_content_tokens: int,
    max_windows: int,
    model_revision: str = REVISION,
) -> tuple[list[str], WindowTrace]:
    """Tách câu theo tokenizer HuggingFace thực tế."""
    empty_ids = tok.encode("", add_special_tokens=True) if hasattr(tok, "encode") else []
    special_budget = len(empty_ids) if empty_ids else 1
    budget = max(8, max_length - special_budget)
    token_ids = tok.encode(clean.lower(), add_special_tokens=False)
    n_tokens = len(token_ids)
    if n_tokens <= budget:
        return [clean], {
            "siglip_strategy": "single_native",
            "window_count": 1,
            "token_count": n_tokens,
            "special_tokens": special_budget,
            "content_budget": budget,
            "token_spans": [[0, n_tokens]],
            "tail_covered": True,
            "over_budget_warning": None,
            "tokenizer_mode": "hf_exact",
            "used_model_revision": model_revision,
        }
    win_len = min(window_content_tokens, budget)
    ov_len = max(0, min(overlap_content_tokens, win_len - 1))
    stride = max(1, win_len - ov_len)
    max_cap = win_len + (max(1, max_windows) - 1) * stride
    spans: list[list[int]] = []
    windows: list[str] = []
    start = 0
    while start < n_tokens and len(windows) < max_windows:
        raw_end = min(n_tokens, start + win_len)
        end = _snap_token_window_end(tok, token_ids, start, raw_end, ov_len)
        if end == n_tokens and windows:
            start = min(start, max(0, n_tokens - win_len))
        decoded = tok.decode(token_ids[start:end], skip_special_tokens=True).strip()
        if decoded:
            windows.append(decoded)
            spans.append([start, end])
        if end >= n_tokens:
            break
        start = max(start + 1, end - ov_len)
    tail_covered = bool(spans and spans[-1][1] >= n_tokens)
    over_warn = f"QUERY_OVER_WINDOW_BUDGET: token_count={n_tokens} > max_covered={max_cap}" if not tail_covered else None
    return windows or [clean], {
        "siglip_strategy": "sliding_window_geometric_mean",
        "window_count": len(windows),
        "token_count": n_tokens,
        "special_tokens": special_budget,
        "content_budget": budget,
        "token_spans": spans,
        "tail_covered": tail_covered,
        "over_budget_warning": over_warn,
        "tokenizer_mode": "hf_exact",
        "used_model_revision": model_revision,
    }


def _split_word_windows(
    clean: str,
    *,
    max_length: int,
    window_content_tokens: int,
    overlap_content_tokens: int,
    max_windows: int,
) -> tuple[list[str], WindowTrace]:
    """Tách câu theo ước lượng từ khi chưa có tokenizer."""
    words = clean.split()
    est_budget = int(max(8, (max_length - 1) * 0.75))
    win_words = max(8, int(round(window_content_tokens * 0.75)))
    ov_words = max(0, min(win_words - 1, int(round(overlap_content_tokens * 0.75))))
    if len(words) <= est_budget:
        return [clean], {
            "siglip_strategy": "single_native",
            "window_count": 1,
            "token_count": len(words),
            "token_spans": [[0, len(words)]],
            "tail_covered": True,
            "over_budget_warning": None,
            "tokenizer_mode": "word_fallback",
            "used_model_revision": REVISION,
        }
    stride_w = max(1, win_words - ov_words)
    windows_w: list[str] = []
    spans_w: list[list[int]] = []
    start_w = 0
    while start_w < len(words) and len(windows_w) < max_windows:
        end_w = min(len(words), start_w + win_words)
        if end_w == len(words) and windows_w:
            start_w = min(start_w, max(0, len(words) - win_words))
        windows_w.append(" ".join(words[start_w:end_w]))
        spans_w.append([start_w, end_w])
        if end_w >= len(words):
            break
        start_w += stride_w
    tail_covered_w = bool(spans_w and spans_w[-1][1] >= len(words))
    max_w_cap = win_words + (max(1, max_windows) - 1) * stride_w
    over_warn = f"QUERY_OVER_WINDOW_BUDGET: unit_count={len(words)} > max_covered={max_w_cap}" if not tail_covered_w else None
    return windows_w, {
        "siglip_strategy": "sliding_window_geometric_mean",
        "window_count": len(windows_w),
        "token_count": len(words),
        "token_spans": spans_w,
        "tail_covered": tail_covered_w,
        "over_budget_warning": over_warn,
        "tokenizer_mode": "word_fallback",
        "used_model_revision": REVISION,
    }


class WindowTrace(TypedDict, total=False):
    siglip_strategy: str
    window_count: int
    token_count: int
    special_tokens: int
    content_budget: int
    token_spans: list[list[int]]
    tail_covered: bool
    over_budget_warning: str | None
    tokenizer_mode: str
    used_model_revision: str
    bilingual: bool
    vi_strategy: str | None


class SlotOptions(TypedDict):
    mode: str
    lam: float
    agg: str
    region_set: str
    place_indices: list[int] | None


class SlotSearchResult(TypedDict):
    ms: float
    row_indices: list[int]
    order: list[int]
    combined_scores: np.ndarray
    per_sub_scores: list[np.ndarray]
    per_sub_global_scores: list[np.ndarray]
    per_sub_region_scores: list[np.ndarray | None]
    slot_ranks: np.ndarray
    best_regions: list[list[int]]
    window_traces: list[WindowTrace]
    region_set: str | None


def split_sliding_windows_tokens(
    text: str,
    *,
    tokenizer: Any | None = None,
    max_length: int = TEXT_MAX_TOKENS,
    window_content_tokens: int = DEFAULT_WINDOW_TOKENS,
    overlap_content_tokens: int = DEFAULT_OVERLAP_TOKENS,
    max_windows: int = DEFAULT_MAX_WINDOWS,
    model_revision: str = REVISION,
) -> tuple[list[str], WindowTrace]:
    """Tách câu vượt ngưỡng 64 token thành các cửa sổ trượt 48/16 (stride 32)."""
    clean = " ".join((text or "").strip().split())
    if not clean:
        return [], {
            "siglip_strategy": "empty",
            "window_count": 0,
            "token_count": 0,
            "token_spans": [],
            "tail_covered": True,
            "over_budget_warning": None,
            "tokenizer_mode": "none",
            "used_model_revision": model_revision,
        }
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        return _split_hf_windows(
            clean,
            _extract_tokenizer(tokenizer),
            max_length=max_length,
            window_content_tokens=window_content_tokens,
            overlap_content_tokens=overlap_content_tokens,
            max_windows=max_windows,
            model_revision=model_revision,
        )
    return _split_word_windows(
        clean,
        max_length=max_length,
        window_content_tokens=window_content_tokens,
        overlap_content_tokens=overlap_content_tokens,
        max_windows=max_windows,
    )


def _z(x: torch.Tensor) -> torch.Tensor:
    if x.numel() < 2:
        return torch.zeros_like(x)
    return (x - x.mean()) / x.std().clamp_min(1e-6)


def _unit(x: torch.Tensor, eps: float = DEFAULT_UNIT_EPS) -> torch.Tensor:
    if x.numel() == 0:
        return x
    lo = x.min()
    span = (x.max() - lo).clamp_min(1e-6)
    return ((x - lo) / span).clamp_min(eps)


def _combine(
    scores: list[torch.Tensor],
    combine: str = "geo",
    weights: list[float] | None = None,
) -> torch.Tensor:
    """Gộp danh sách điểm cùng kích thước: 'geo'/'geometric_mean' hoặc 'sum'."""
    if combine not in COMBINES:
        raise ValueError(f"combine không hợp lệ: {combine}")
    eff = "geo" if combine in ("geo", "geometric_mean") else "sum"
    if not scores:
        raise ValueError("Danh sách điểm câu con không được rỗng")
    if len(scores) == 1:
        return scores[0].float()

    w_vals = [1.0] * len(scores) if weights is None else [max(0.0, float(w)) for w in weights]
    if len(w_vals) != len(scores):
        raise ValueError("Số lượng trọng số phải khớp số câu con")
    total_w = sum(w_vals)
    if total_w <= 0.0:
        w_vals = [1.0] * len(scores)
        total_w = float(len(scores))

    if eff == "geo":
        return reduce(add, ((w / total_w) * _unit(s.float()).log() for w, s in zip(w_vals, scores)))
    return reduce(add, ((w / total_w) * _z(s.float()) for w, s in zip(w_vals, scores)))


def fuse_window_scores(window_scores: list[torch.Tensor]) -> torch.Tensor:
    if len(window_scores) == 1:
        return window_scores[0].float()
    return torch.exp(_combine(window_scores, combine="geo"))


def _rank_of(score: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(score.float(), descending=True, stable=True)
    r = torch.empty_like(order)
    r[order] = torch.arange(1, len(order) + 1, device=score.device)
    return r


def _score_region_tensor(
    sim: torch.Tensor,
    *,
    agg: str = "top2",
    place_indices: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    k_top = min(2, sim.shape[1]) if sim.ndim == 2 and sim.shape[1] > 0 else 1
    top = torch.topk(sim, k_top, dim=1)
    base = top.values[:, 0] if agg == "max" else top.values.mean(dim=1)
    best_idx = top.indices[:, 0]
    if place_indices:
        valid_idx = [i for i in place_indices if 0 <= i < sim.shape[1]]
        if valid_idx:
            place_scores = sim[:, valid_idx]
            place_max, rel_idx = place_scores.max(dim=1)
            base = 0.65 * place_max + 0.35 * base
            idx_tensor = torch.as_tensor(valid_idx, device=sim.device, dtype=torch.long)
            best_idx = idx_tensor[rel_idx]
    return base, best_idx


def _score_single_vector_branches(
    G: torch.Tensor,
    R_reg9: torch.Tensor | None,
    R_win15: torch.Tensor | None,
    R_single: torch.Tensor | None,
    qvec: torch.Tensor,
    *,
    mode: str,
    lam: float,
    agg: str,
    region_set: str,
    place_indices: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Chấm điểm (tổng hợp, nhánh global, nhánh region, chỉ số vùng khớp nhất)."""
    g = (G @ qvec).float()
    if mode == "global":
        return g, g, None, None

    if region_set == "both" and R_reg9 is not None and R_win15 is not None:
        r9, _ = _score_region_tensor((R_reg9 @ qvec).float(), agg="max", place_indices=None)
        r15, idx15 = _score_region_tensor((R_win15 @ qvec).float(), agg="top2", place_indices=place_indices)
        r = 0.5 * _z(r9) + 0.5 * _z(r15)
        best = idx15
    else:
        target_reg = R_single
        apply_place = region_set == "win15"
        if target_reg is None:
            if R_win15 is not None and (region_set in ("both", "win15") or R_reg9 is None):
                target_reg = R_win15
                apply_place = True
            elif R_reg9 is not None:
                target_reg = R_reg9
        if target_reg is None:
            return g, g, None, None
        r, best = _score_region_tensor(
            (target_reg @ qvec).float(),
            agg=agg,
            place_indices=place_indices if apply_place else None,
        )

    if mode == "regional":
        return r, g, r, best
    return lam * _z(g) + (1.0 - lam) * _z(r), g, r, best


def _score_single_vector(
    G: torch.Tensor,
    r_reg9: torch.Tensor | None,
    r_win15: torch.Tensor | None,
    r_single: torch.Tensor | None,
    qvec: torch.Tensor,
    *,
    mode: str,
    lam: float,
    agg: str,
    region_set: str,
    place_indices: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    sc, _, _, best = _score_single_vector_branches(
        G, r_reg9, r_win15, r_single, qvec,
        mode=mode, lam=lam, agg=agg, region_set=region_set, place_indices=place_indices,
    )
    return sc, best


def rank(
    G: torch.Tensor,
    R: torch.Tensor | None,
    qvecs: list[torch.Tensor],
    k: int,
    mode: str = "fusion",
    *,
    lam: float = 0.2,
    agg: str = "top2",
    subset: list[int] | None = None,
    combine: str = "geo",
    weights: list[float] | None = None,
) -> tuple[list[int], list[list[int]], list[list[int]]]:
    """Xếp hạng ảnh từ ma trận G (N, D) và R (N, V, D) hoặc None."""
    if mode not in MODES or agg not in AGGS or combine not in COMBINES:
        raise ValueError("mode, agg hoặc combine không hợp lệ")
    keep = None
    if subset is not None:
        keep = torch.as_tensor(subset, dtype=torch.long, device=G.device)
        G = G[keep]
        R = R[keep] if R is not None else None
    k = min(k, G.shape[0])
    if k == 0 or not qvecs:
        return [], [], []

    per_sub: list[torch.Tensor] = []
    best: list[torch.Tensor | None] = []
    for q in qvecs:
        sc, b = _score_single_vector(
            G, None, None, R, q,
            mode=mode, lam=lam, agg=agg, region_set="win15", place_indices=None,
        )
        per_sub.append(sc)
        best.append(b)

    score = _combine(per_sub, combine=combine, weights=weights)
    local = torch.topk(score, k).indices.tolist()
    regions = [[int(b[i]) if b is not None else -1 for b in best] for i in local]
    sub_ranks: list[list[int]] = []
    if len(per_sub) > 1:
        ranks = torch.stack([_rank_of(s) for s in per_sub], dim=1)[local]
        sub_ranks = ranks.tolist()
    rows = keep[local].tolist() if keep is not None else local
    return rows, regions, sub_ranks


class TextSearcher:
    """Nạp encoder văn bản thị giác (C-RADIOv4-H siglip2-g hoặc SigLIP2 NaFlex) một lần."""

    @staticmethod
    def _load_text_encoder(model_id: str, revision: str, dtype: torch.dtype) -> tuple[Any, Any]:
        from transformers import AutoModel, AutoProcessor

        proc = AutoProcessor.from_pretrained(model_id, revision=revision)
        if model_id == SIGLIP2_G_TEXT_MODEL_ID:
            try:
                from transformers import SiglipTextModel

                return proc, SiglipTextModel.from_pretrained(model_id, revision=revision, dtype=dtype)
            except Exception:
                full = AutoModel.from_pretrained(model_id, revision=revision, dtype=dtype)
                return proc, getattr(full, "text_model", full)
        return proc, AutoModel.from_pretrained(model_id, revision=revision, dtype=dtype)

    def __init__(
        self,
        vectors: np.ndarray,
        region_sets: dict[str, np.ndarray] | None = None,
        model_id: str = MODEL_ID,
        revision: str = REVISION,
        cache_size: int = 512,
        *,
        backend_id: str | None = None,
        canonicalize_punct: bool | None = None,
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model_id = model_id
        self.revision = revision
        self.backend_id = backend_id or ("c_radio_v4_h_siglip2g" if model_id == SIGLIP2_G_TEXT_MODEL_ID else "siglip2_naflex")
        self.canonicalize_punct = (model_id == SIGLIP2_G_TEXT_MODEL_ID) if canonicalize_punct is None else bool(canonicalize_punct)

        self.processor, mod = self._load_text_encoder(model_id, revision, dtype)
        self.model = mod.to(self.device).eval()
        self.matrix = torch.from_numpy(np.asarray(vectors, dtype=np.float32)).to(self.device, dtype)
        self.dim = int(self.matrix.shape[1])
        self.region_sets: dict[str, torch.Tensor] = {}
        for name, vecs in (region_sets or {}).items():
            if vecs.shape[0] != self.matrix.shape[0] or vecs.shape[-1] != self.dim:
                raise ValueError(f"Kích thước bộ vùng {name} ({vecs.shape}) khác toàn khung ({self.matrix.shape})")
            self.region_sets[name] = torch.from_numpy(np.asarray(vecs, dtype=np.float32)).to(self.device, dtype)
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._cache_size = cache_size
        warm_regions: Sequence[str | None] = list(self.region_sets) or [None]
        for region in warm_regions:
            for text in ("warm up", "a person standing in a kitchen", "an empty room at night; a sofa"):
                self.search(text, 10, mode="fusion" if region else "global", lam=0.2, agg="top2",
                            region_set=region, combine="geo")
        self._cache.clear()

    def keep_warm(self, interval: float = 0.25) -> None:
        """Giữ xung GPU định kỳ khi rảnh để truy vấn kế tiếp ổn định độ trễ."""
        def loop():
            while True:
                time.sleep(interval)
                if self._lock.acquire(blocking=False):
                    try:
                        self._encode("keep warm")
                    finally:
                        self._lock.release()

        threading.Thread(target=loop, daemon=True, name="keep-warm").start()

    def _encode(self, text: str) -> torch.Tensor:
        prepared = canonicalize_siglip2_text(text) if self.canonicalize_punct else text.lower()
        raw_inputs = self.processor(
            text=[prepared],
            padding="max_length",
            max_length=TEXT_MAX_TOKENS,
            truncation=True,
            return_tensors="pt",
        )
        inputs = raw_inputs.to(self.device) if hasattr(raw_inputs, "to") else {k: v.to(self.device) for k, v in raw_inputs.items()}
        with torch.inference_mode():
            out = self.model.get_text_features(**inputs) if hasattr(self.model, "get_text_features") else self.model(**inputs, return_dict=True)
        vec = out.pooler_output if hasattr(out, "pooler_output") else out
        normed = F.normalize(vec.float(), dim=-1)[0]
        if int(normed.shape[-1]) != self.dim:
            raise ValueError(f"Vector text encoder dim={normed.shape[-1]} != ma trận ảnh dim={self.dim}")
        return normed.to(self.matrix.dtype)

    def _vector(self, text: str) -> torch.Tensor:
        vec = self._cache.get(text)
        if vec is None:
            vec = self._encode(text)
            self._cache[text] = vec
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(text)
        return vec

    def encode(self, text: str) -> np.ndarray:
        """Vector câu hỏi chuẩn hoá đơn vị (dùng cho kênh Người crop SigLIP2)."""
        with self._lock:
            vecs, _ = self.encode_windows(text)
            if len(vecs) == 1:
                return vecs[0].float().cpu().numpy()
            mean_v = F.normalize(torch.stack([v.float() for v in vecs], dim=0).mean(dim=0), dim=-1)
            return mean_v.cpu().numpy()

    def encode_windows(self, text: str) -> tuple[list[torch.Tensor], WindowTrace]:
        """Tách Sliding Window 48/16 nếu vượt 64 token và mã hoá các cửa sổ qua cache."""
        windows, trace = split_sliding_windows_tokens(
            text,
            tokenizer=self.processor,
            max_length=TEXT_MAX_TOKENS,
            window_content_tokens=DEFAULT_WINDOW_TOKENS,
            overlap_content_tokens=DEFAULT_OVERLAP_TOKENS,
            max_windows=DEFAULT_MAX_WINDOWS,
            model_revision=self.revision,
        )
        vecs = [self._vector(w) for w in windows]
        return vecs, trace

    def _score_slot_text(
        self,
        text: str,
        G: torch.Tensor,
        R_reg9: torch.Tensor | None,
        R_win15: torch.Tensor | None,
        R_single: torch.Tensor | None,
        *,
        mode: str,
        lam: float,
        agg: str,
        region_set: str,
        place_indices: list[int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, WindowTrace]:
        qvecs, win_trace = self.encode_windows(text)
        win_scores: list[torch.Tensor] = []
        win_globals: list[torch.Tensor] = []
        win_regions: list[torch.Tensor] = []
        win_regs: list[torch.Tensor | None] = []
        for qv in qvecs:
            sc, g_sc, r_sc, rg = _score_single_vector_branches(
                G, R_reg9, R_win15, R_single, qv,
                mode=mode, lam=lam, agg=agg, region_set=region_set, place_indices=place_indices,
            )
            win_scores.append(sc)
            win_globals.append(g_sc)
            if r_sc is not None:
                win_regions.append(r_sc)
            win_regs.append(rg)
        sc_out = win_scores[0] if len(win_scores) == 1 else fuse_window_scores(win_scores)
        g_out = win_globals[0] if len(win_globals) == 1 else fuse_window_scores(win_globals)
        r_out = None
        if win_regions:
            r_out = win_regions[0] if len(win_regions) == 1 else fuse_window_scores(win_regions)
        return sc_out, g_out, r_out, win_regs[0], win_trace

    def available_region_methods(self) -> list[str]:
        return ["crop", "spatial"] if ("reg9_spatial" in self.region_sets or "win15_spatial" in self.region_sets) else ["crop"]

    def _resolve_region_matrices(
        self,
        keep: torch.Tensor | None,
        region_set: str | None,
        region_method: str = "crop",
    ) -> tuple[torch.Tensor, str, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if region_method not in REGION_METHODS:
            raise ValueError(f"region_method không hợp lệ: {region_method}")
        sfx = "_spatial" if region_method == "spatial" else ""
        if region_method == "spatial" and "spatial" not in self.available_region_methods():
            raise ValueError(f"Backend {self.backend_id} chưa nạp vector spatial pooling.")
        g_mat = self.matrix[keep] if keep is not None else self.matrix
        reg9_k, win15_k = f"reg9{sfx}", f"win15{sfx}"
        eff_rset = region_set or (
            "both"
            if (reg9_k in self.region_sets and win15_k in self.region_sets)
            else ("win15" if win15_k in self.region_sets else ("reg9" if reg9_k in self.region_sets else "global"))
        )
        reg9_mat = self.region_sets.get(reg9_k)
        win15_mat = self.region_sets.get(win15_k)
        single_reg = self.region_sets.get(f"{eff_rset}{sfx}" if eff_rset in ("reg9", "win15") else eff_rset) if eff_rset != "both" else None
        if keep is not None:
            reg9_mat = reg9_mat[keep] if reg9_mat is not None else None
            win15_mat = win15_mat[keep] if win15_mat is not None else None
            single_reg = single_reg[keep] if single_reg is not None else None
        return g_mat, eff_rset, reg9_mat, win15_mat, single_reg

    def _score_one_slot(
        self,
        sl: Mapping[str, Any],
        mats: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
        *,
        mode: str,
        lam: float,
        agg: str,
        eff_rset: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, WindowTrace]:
        g_mat, reg9_mat, win15_mat, single_reg = mats
        t_en = (sl.get("text_en") or "").strip()
        t_vi = (sl.get("text_vi") or "").strip()
        opts: SlotOptions = {
            "mode": mode, "lam": lam, "agg": agg, "region_set": eff_rset,
            "place_indices": sl.get("place_indices") or None,
        }
        if not (t_en and t_vi and t_en.casefold() != t_vi.casefold()):
            sc, g_sc, r_sc, rg, tr_item = self._score_slot_text(t_en or t_vi, g_mat, reg9_mat, win15_mat, single_reg, **opts)
            tr_item["bilingual"] = False
            return sc, g_sc, r_sc, rg, tr_item

        en_res = self._score_slot_text(t_en, g_mat, reg9_mat, win15_mat, single_reg, **opts)
        vi_res = self._score_slot_text(t_vi, g_mat, reg9_mat, win15_mat, single_reg, **opts)
        w_en, w_vi = (0.35, 0.65) if bool(sl.get("translation_degraded", False)) else (0.6, 0.4)
        sc = w_en * _z(en_res[0]) + w_vi * _z(vi_res[0])
        g_sc = w_en * _z(en_res[1]) + w_vi * _z(vi_res[1])
        if en_res[2] is not None and vi_res[2] is not None:
            r_sc = w_en * _z(en_res[2]) + w_vi * _z(vi_res[2])
        else:
            r_sc = en_res[2] if en_res[2] is not None else vi_res[2]
        tr_item = {**en_res[4], "bilingual": True, "vi_strategy": vi_res[4].get("siglip_strategy")}
        return sc, g_sc, r_sc, (en_res[3] if en_res[3] is not None else vi_res[3]), tr_item

    def score_slots_full(
        self,
        slots: Sequence[Mapping[str, Any]],
        *,
        mode: str = "fusion",
        lam: float = 0.2,
        agg: str = "top2",
        subset: list[int] | None = None,
        region_set: str | None = "both",
        combine: str = "geo",
        region_method: str = "crop",
    ) -> SlotSearchResult:
        """Chấm điểm ĐẦY ĐỦ toàn tập ảnh (hoặc subset) cho từng ô gợi ý, trả kèm nhánh global + region."""
        if mode not in MODES or agg not in AGGS or combine not in COMBINES:
            raise ValueError("mode, agg hoặc combine không hợp lệ")
        t0 = time.perf_counter()
        keep = torch.as_tensor(subset, dtype=torch.long, device=self.matrix.device) if subset is not None else None
        g_mat, eff_rset, reg9_mat, win15_mat, single_reg = self._resolve_region_matrices(keep, region_set, region_method=region_method)
        mats = (g_mat, reg9_mat, win15_mat, single_reg)

        with self._lock, torch.inference_mode():
            scored = [self._score_one_slot(sl, mats, mode=mode, lam=lam, agg=agg, eff_rset=eff_rset) for sl in slots]
            per_sub_tensors = [s[0] for s in scored]
            combined = _combine(
                per_sub_tensors, combine=combine, weights=[max(0.0, float(sl.get("weight", 1.0))) for sl in slots]
            ) if per_sub_tensors else torch.empty(0)
            per_sub_np = [s.detach().float().cpu().numpy() for s in per_sub_tensors]
            combined_np = combined.detach().float().cpu().numpy()
            slot_ranks = np.empty((g_mat.shape[0], len(per_sub_np)), dtype=np.int32) if per_sub_np else np.empty((0, 0), dtype=np.int32)
            for j, arr in enumerate(per_sub_np):
                slot_ranks[np.argsort(-arr, kind="stable"), j] = np.arange(1, len(arr) + 1, dtype=np.int32)

        return {
            "ms": (time.perf_counter() - t0) * 1000.0,
            "row_indices": keep.tolist() if keep is not None else list(range(g_mat.shape[0])),
            "order": np.argsort(-combined_np, kind="stable").tolist() if len(combined_np) else [],
            "combined_scores": combined_np,
            "per_sub_scores": per_sub_np,
            "per_sub_global_scores": [s[1].detach().float().cpu().numpy() for s in scored],
            "per_sub_region_scores": [s[2].detach().float().cpu().numpy() if s[2] is not None else None for s in scored],
            "slot_ranks": slot_ranks,
            "best_regions": [[int(s[3][i].item()) if s[3] is not None else -1 for s in scored] for i in range(g_mat.shape[0])],
            "window_traces": [s[4] for s in scored],
            "region_set": eff_rset if mode != "global" else None,
        }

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
        region_method: str = "crop",
    ) -> tuple[list[int], float, list[list[int]], list[list[int]]]:
        """Trả (embedding_row theo thứ hạng, số ms, vùng khớp nhất theo từng câu con, hạng theo từng câu con)."""
        slots = [{"text_en": t} for t in split_query(text)]
        res = self.score_slots_full(
            slots, mode=mode, lam=lam, agg=agg, subset=subset, region_set=region_set, combine=combine, region_method=region_method,
        )
        top_local = res["order"][: min(k, len(res["order"]))]
        rows = [res["row_indices"][i] for i in top_local]
        regs = [res["best_regions"][i] for i in top_local]
        sub_ranks: list[list[int]] = []
        if len(slots) > 1:
            sr = res["slot_ranks"]
            sub_ranks = [sr[i].tolist() for i in top_local]
        return rows, res["ms"], regs, sub_ranks
