"""Chỉ mục chữ xây sẵn cho 5000 ảnh: BM25 trên caption đầy đủ, BGE-M3, SPLADE-v3.

Ba file .json này được xây trên Modal GPU từ caption (METADATA-ALL-LEXICON.csv) ghép
meta_sentence + labels_text (STRUCT) + định danh 12 người (people_v1).
Server nạp qua --text-index-dir, kiểm sha256 theo index_manifest_5000.json trước khi dùng.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

TOKEN_EN = re.compile(r"[0-9a-z\u00c0-\u024f\u1e00-\u1eff_]+")
_BM25_CLAUSE_RE = re.compile(r"[.,;:!?|\r\n\u2014\u2013\-()\"\u201c\u201d\[\]]+")
INDEX_FILES = ("bm25_index_5000.json", "splade_postings_5000.json", "bge_m3_vectors_5000.json")
_TEXT_ASSET_SUFFIXES = frozenset({".json", ".jsonl", ".csv"})


def tokenize_en(text: str) -> list[str]:
    """Tách từ chữ thường chuẩn NFC, giữ từ >= 2 ký tự hoặc chữ số."""
    norm = unicodedata.normalize("NFC", (text or "").lower())
    return [t for t in TOKEN_EN.findall(norm) if len(t) >= 2 or t.isdigit()]


def tokenize_bm25(text: str, *, include_bigrams: bool = False) -> list[str]:
    """Tách token BM25 chuẩn NFC Unicode, tùy chọn ghép bigram trong từng mệnh đề."""
    if not include_bigrams:
        return tokenize_en(text)
    out: list[str] = []
    for clause in _BM25_CLAUSE_RE.split(text or ""):
        toks = tokenize_en(clause)
        out.extend(toks)
        for a, b in zip(toks, toks[1:]):
            if "_" not in a and "_" not in b:
                out.append(f"{a}_{b}")
    return out


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256_lf(path: Path) -> str:
    """Tính SHA-256 trên byte đã chuẩn hóa LF để đồng nhất với Git blob trên Windows/Linux."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_manifest(index_dir: Path) -> dict:
    """Đọc index_manifest_5000.json; kiểm sha256 các file index đang có mặt trong thư mục."""
    manifest_path = index_dir / "index_manifest_5000.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Không thấy index_manifest_5000.json trong {index_dir}.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks = [
        ("bm25_index_5000.json", manifest.get("bm25_sha256")),
        ("splade_postings_5000.json", (manifest.get("splade") or {}).get("sha256")),
        ("bge_m3_vectors_5000.json", (manifest.get("bge_dense") or {}).get("sha256")),
    ]
    roster_meta = manifest.get("roster_assets") or {}
    for k_f, k_s in (
        ("roster_file", "roster_sha256"),
        ("events_file", "events_sha256"),
        ("timeline_file", "timeline_sha256"),
        ("person_profiles_file", "person_profiles_sha256"),
    ):
        if roster_meta.get(k_f) and roster_meta.get(k_s):
            checks.append((str(roster_meta[k_f]), str(roster_meta[k_s])))
    for entry in (manifest.get("hoi_sg_enrichment") or {}).get("hoi_sg_files") or []:
        if isinstance(entry, dict) and entry.get("name") and entry.get("sha256"):
            checks.append((f"hoi_sg/{entry['name']}", str(entry["sha256"])))
    for entry in manifest.get("struct_v2_files") or []:
        if isinstance(entry, dict) and entry.get("name") and entry.get("sha256"):
            checks.append((f"struct_v2/{entry['name']}", str(entry["sha256"])))
    cap_src = manifest.get("caption_source") or {}
    if cap_src.get("file") and cap_src.get("sha256"):
        checks.append((str(cap_src["file"]), str(cap_src["sha256"])))
    hoi_meta = manifest.get("hoi_sg_enrichment") or {}
    if hoi_meta.get("refined_csv_file") and hoi_meta.get("refined_csv_sha256"):
        checks.append((str(hoi_meta["refined_csv_file"]), str(hoi_meta["refined_csv_sha256"])))

    for fname, want in checks:
        path = index_dir / fname
        if path.is_file() and want:
            got = file_sha256(path)
            if got != want and (path.suffix.lower() not in _TEXT_ASSET_SUFFIXES or file_sha256_lf(path) != want):
                raise SystemExit(
                    f"{fname} sai sha256 (có {got[:12]}..., cần {want[:12]}...): tải lại hoặc xây lại index."
                )
    return manifest


class BM25CaptionIndex:
    """BM25 Okapi (k1=1.2, b=0.75) trên caption đầy đủ, đọc postings đã xây sẵn."""

    K1, B = 1.2, 0.75

    def __init__(self, data: dict) -> None:
        self.image_ids: list[str] = list(data["image_ids"])
        self.lengths = np.asarray(data["lengths"], dtype=np.float32)
        self.avg_len = max(1.0, float(data.get("avg_len", 1.0)))
        self.test_cards = set(data.get("test_card_ids", []))
        self.use_bigrams = str(data.get("tokenizer") or "") == "unicode_uni_bi_v1"
        self._id_to_row = {iid: i for i, iid in enumerate(self.image_ids)}
        n_active = max(1, int(data.get("active_doc_count", len(self.image_ids))))
        self._postings: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for term, pl in data.get("postings", {}).items():
            if not pl:
                continue
            arr = np.asarray(pl, dtype=np.int32)
            rows, tfs = arr[:, 0], arr[:, 1].astype(np.float32)
            idf = math.log1p((n_active - len(rows) + 0.5) / (len(rows) + 0.5))
            self._postings[term] = (rows, tfs, idf)

    @classmethod
    def load(cls, path: Path) -> BM25CaptionIndex:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def score_dense(self, query_en: str) -> np.ndarray:
        """Điểm BM25 thô cho mọi ảnh (0 nếu không khớp từ nào)."""
        scores = np.zeros(len(self.image_ids), dtype=np.float32)
        terms = set(tokenize_bm25(query_en, include_bigrams=self.use_bigrams))
        if not terms or not self.image_ids:
            return scores
        for t in terms:
            entry = self._postings.get(t)
            if entry is None:
                continue
            rows, tfs, idf = entry
            norm = self.K1 * ((1.0 - self.B) + self.B * self.lengths[rows] / self.avg_len)
            scores[rows] += idf * tfs * (self.K1 + 1.0) / (tfs + norm)
        return scores

    def rank_from_dense(
        self,
        scores: np.ndarray,
        allowed: set[str] | None = None,
        top: int | None = None,
    ) -> list[tuple[str, float]]:
        """(imageID, điểm) theo thứ hạng, chỉ giữ ảnh có điểm > 0. top=None trả đầy đủ."""
        if allowed is not None:
            mask = np.zeros(len(self.image_ids), dtype=bool)
            for iid in allowed:
                r = self._id_to_row.get(iid)
                if r is not None:
                    mask[r] = True
            scores = np.where(mask, scores, 0.0)
        pos = np.nonzero(scores > 0)[0]
        if len(pos) == 0:
            return []
        order = pos[np.argsort(-scores[pos], kind="stable")]
        if top is not None:
            order = order[:top]
        return [(self.image_ids[int(r)], float(scores[r])) for r in order]

    def search_scored(
        self,
        query_en: str,
        allowed: set[str] | None = None,
        top: int | None = None,
    ) -> list[tuple[str, float]]:
        return self.rank_from_dense(self.score_dense(query_en), allowed, top)

    def search(self, query_en: str, allowed: set[str] | None = None, top: int | None = None) -> list[str]:
        return [img for img, _ in self.search_scored(query_en, allowed, top)]


class BgeTextIndex:
    """Vector BGE-M3 của 5000 ảnh, giải nén từ int8 hex theo chuẩn 'symm_int8_hex_v1'."""

    def __init__(self, data: dict) -> None:
        self.image_ids: list[str] = list(data["image_ids"])
        self.test_cards = set(data.get("test_card_ids", []))
        self._id_to_row = {iid: i for i, iid in enumerate(self.image_ids)}
        dim = int(data["dimension"])
        n = len(self.image_ids)
        mat = np.zeros((n, dim), dtype=np.float32)
        for i, (scale, hexstr) in enumerate(zip(data["scales"], data["q_hex"])):
            if not hexstr or scale <= 0:
                continue
            q = np.frombuffer(bytes.fromhex(hexstr), dtype=np.int8).astype(np.float32)
            row = (q / 127.0) * scale
            norm = float(np.linalg.norm(row))
            if norm > 1e-8:
                mat[i] = row / norm
        self.matrix = mat

    @classmethod
    def load(cls, path: Path) -> BgeTextIndex:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def score_dense(self, qvec: np.ndarray) -> np.ndarray:
        """Cosine của mọi ảnh với vector câu hỏi đã chuẩn hoá đơn vị."""
        return self.matrix @ qvec

    def rank_from_dense(
        self,
        scores: np.ndarray,
        allowed: set[str] | None = None,
        top: int | None = None,
    ) -> list[tuple[str, float]]:
        """Thứ hạng toàn tập từ mảng điểm đã tính (loại ảnh thẻ test). top=None trả đầy đủ."""
        if allowed is not None:
            mask = np.zeros(len(self.image_ids), dtype=bool)
            for iid in allowed:
                r = self._id_to_row.get(iid)
                if r is not None:
                    mask[r] = True
            scores = np.where(mask, scores, -1e9)
        order = np.argsort(-scores, kind="stable")
        if top is not None:
            order = order[: top + len(self.test_cards)]
        out = [
            (self.image_ids[int(r)], float(scores[r]))
            for r in order
            if (allowed is None or self.image_ids[int(r)] in allowed)
            and self.image_ids[int(r)] not in self.test_cards
        ]
        return out[:top] if top is not None else out

    def search_scored(
        self,
        qvec: np.ndarray,
        allowed: set[str] | None = None,
        top: int | None = None,
    ) -> list[tuple[str, float]]:
        return self.rank_from_dense(self.score_dense(qvec), allowed, top)

    def search(self, qvec: np.ndarray, allowed: set[str] | None = None, top: int | None = None) -> list[str]:
        return [img for img, _ in self.search_scored(qvec, allowed, top)]


class BgeEncoder:
    """Mã hoá câu bằng BGE-M3: CLS token của last_hidden_state, chuẩn hoá đơn vị."""

    MODEL_ID = "BAAI/bge-m3"
    MAX_TOKENS = 512

    def __init__(self, revision: str, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID, revision=revision)
        self.model = AutoModel.from_pretrained(self.MODEL_ID, revision=revision, dtype=dtype).to(self.device).eval()
        self._torch = torch
        self._lock = threading.Lock()

    def encode(self, text: str) -> np.ndarray:
        torch = self._torch
        with self._lock:
            enc = self.tokenizer(
                [text],
                truncation=True,
                max_length=self.MAX_TOKENS,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                out = self.model(**enc).last_hidden_state[:, 0].float()
                out = torch.nn.functional.normalize(out, dim=-1)
        return out[0].cpu().numpy().astype(np.float32)


class SpladeTextIndex:
    """SPLADE-v3: hỗ trợ model HuggingFace và dự phòng WordPiece offline từ vocab_token_to_id."""

    def __init__(self, data: dict) -> None:
        self.image_ids: list[str] = list(data["image_ids"])
        self.test_cards = set(data.get("test_card_ids", []))
        self._id_to_row = {iid: i for i, iid in enumerate(self.image_ids)}
        self._postings: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for tid_str, pl in data.get("postings", {}).items():
            if not pl:
                continue
            arr = np.asarray(pl, dtype=np.float32)
            self._postings[int(tid_str)] = (arr[:, 0].astype(np.int32), arr[:, 1])
        self.vocab_token_to_id: dict[str, int] = {
            str(k): int(v) for k, v in (data.get("vocab_token_to_id") or {}).items()
        }
        self.model: Any = None
        self.query_max_tokens = 256
        self.unavailable_reason = ""
        self._lock = threading.Lock()

    @classmethod
    def load(cls, path: Path) -> SpladeTextIndex:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def try_load_model(self, revision: str) -> bool:
        """Thử tải naver/splade-v3; fallback WordPiece từ vocab_token_to_id nếu offline."""
        try:
            from sentence_transformers import SparseEncoder

            self.model = SparseEncoder("naver/splade-v3", revision=revision)
            return True
        except Exception as e_st:
            try:
                import torch
                from transformers import AutoModelForMaskedLM, AutoTokenizer

                device = "cuda" if torch.cuda.is_available() else "cpu"
                tok = AutoTokenizer.from_pretrained("naver/splade-v3", revision=revision)
                mod = AutoModelForMaskedLM.from_pretrained("naver/splade-v3", revision=revision).to(device).eval()
                self.model = (tok, mod)
                return True
            except Exception as e_hf:
                self.unavailable_reason = str(e_hf or e_st).splitlines()[0][:200]
                if self.vocab_token_to_id:
                    self.model = "offline_vocab_fallback"
                    return True
                self.model = None
                return False

    def _encode_query(self, query_en: str) -> np.ndarray | dict[int, float]:
        if self.model == "offline_vocab_fallback":
            return _splade_offline_wordpiece(query_en, self.vocab_token_to_id, self._postings)
        if hasattr(self.model, "encode_queries"):
            vec = self.model.encode_queries([query_en])[0]
            vec = vec.to_dense() if hasattr(vec, "to_dense") else vec
            return vec.detach().cpu().numpy() if hasattr(vec, "detach") else np.asarray(vec)
        if hasattr(self.model, "encode_query"):
            vec = self.model.encode_query([query_en])[0]
            vec = vec.to_dense() if hasattr(vec, "to_dense") else vec
            return vec.detach().cpu().numpy() if hasattr(vec, "detach") else np.asarray(vec)
        import torch

        tok, mod = self.model
        device = next(mod.parameters()).device
        inputs = tok(query_en, return_tensors="pt", truncation=True, max_length=self.query_max_tokens).to(device)
        with torch.inference_mode():
            logits = mod(**inputs).logits[0]
            weights = torch.log1p(torch.relu(logits))
            val, _ = torch.max(weights, dim=0)
        return val.detach().cpu().numpy()

    def score_dense(self, query_en: str) -> np.ndarray:
        scores = np.zeros(len(self.image_ids), dtype=np.float32)
        if self.model is None or not (query_en or "").strip() or not self.image_ids:
            return scores
        with self._lock:
            qw = self._encode_query(query_en)
        if isinstance(qw, dict):
            for tid, w in qw.items():
                entry = self._postings.get(tid)
                if entry is not None and w > 0:
                    rows, weights = entry
                    scores[rows] += w * weights
            return scores
        for tid, (rows, weights) in self._postings.items():
            w = float(qw[tid]) if tid < len(qw) else 0.0
            if w > 0:
                scores[rows] += w * weights
        return scores

    def rank_from_dense(
        self,
        scores: np.ndarray,
        allowed: set[str] | None = None,
        top: int | None = None,
    ) -> list[tuple[str, float]]:
        if allowed is not None:
            mask = np.zeros(len(self.image_ids), dtype=bool)
            for iid in allowed:
                r = self._id_to_row.get(iid)
                if r is not None:
                    mask[r] = True
            scores = np.where(mask, scores, 0.0)
        pos = np.nonzero(scores > 0)[0]
        if len(pos) == 0:
            return []
        order = pos[np.argsort(-scores[pos], kind="stable")]
        if top is not None:
            order = order[:top]
        return [(self.image_ids[int(r)], float(scores[r])) for r in order]

    def search_scored(
        self,
        query_en: str,
        allowed: set[str] | None = None,
        top: int | None = None,
    ) -> list[tuple[str, float]]:
        return self.rank_from_dense(self.score_dense(query_en), allowed, top)

    def search(self, query_en: str, allowed: set[str] | None = None, top: int | None = None) -> list[str]:
        return [img for img, _ in self.search_scored(query_en, allowed, top)]


def _unit_np(s: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    lo = float(s.min())
    span = max(float(s.max()) - lo, 1e-6)
    return np.clip((s - lo) / span, eps, 1.0)


_OFFLINE_SPLADE_STOP = frozenset(
    "a an the in on at of to with is are be by for from this that it its near and or".split()
)


def _unit_pos_np(s: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(s, dtype=np.float64)
    if len(arr) == 0:
        return arr
    arr_min = float(arr.min())
    arr_max = float(arr.max())
    if arr_min >= 0.0:
        if arr_max <= 0.0:
            return np.full_like(arr, eps, dtype=np.float64)
        return np.where(arr > 0.0, np.clip(arr / arr_max, eps, 1.0), eps)
    span = max(arr_max - arr_min, 1e-6)
    return np.clip((arr - arr_min) / span, eps, 1.0)


def _add_wordpieces(part: str, vocab_token_to_id, postings, weights):
    start = 0
    while start < len(part):
        end = len(part)
        matched_tid: int | None = None
        while end > start:
            sub = part[start:end] if start == 0 else f"##{part[start:end]}"
            cand = vocab_token_to_id.get(sub)
            if cand is not None and cand in postings:
                matched_tid = cand
                break
            end -= 1
        if matched_tid is None:
            break
        weights[matched_tid] = max(weights.get(matched_tid, 0.0), 0.8)
        start = end


def _splade_offline_wordpiece(query_en: str, vocab_token_to_id: dict[str, int], postings: dict[int, Any]) -> dict[int, float]:
    weights: dict[int, float] = {}
    for word in re.findall(r"[a-z0-9_]+", (query_en or "").lower()):
        if not word or word in _OFFLINE_SPLADE_STOP:
            continue
        for part in word.split("_"):
            if not part or part in _OFFLINE_SPLADE_STOP:
                continue
            tid = vocab_token_to_id.get(part)
            if tid is not None and tid in postings:
                weights[tid] = max(weights.get(tid, 0.0), 1.0)
                continue
            _add_wordpieces(part, vocab_token_to_id, postings, weights)
    return weights


def combine_subquery_scores(
    scores: list[np.ndarray],
    combine: str = "geo",
    weights: list[float] | None = None,
) -> np.ndarray:
    """Gộp điểm nhiều ô câu con trên CÙNG một kênh chữ ('geo' mặc định hoặc 'sum')."""
    eff_combine = "geo" if combine in ("geo", "geometric_mean") else "sum"
    if len(scores) == 1:
        return scores[0]
    w_vals = [1.0] * len(scores) if weights is None else [max(0.0, float(w)) for w in weights]
    if len(w_vals) != len(scores):
        raise ValueError("Số trọng số phải khớp số lượng câu con")
    total_w = sum(w_vals)
    if total_w <= 0.0:
        w_vals = [1.0] * len(scores)
        total_w = float(len(scores))

    active_mask = np.zeros_like(scores[0], dtype=bool)
    for s in scores:
        active_mask |= np.asarray(s) > 0.0

    if eff_combine == "geo":
        log_out = np.zeros_like(scores[0], dtype=np.float64)
        for w, s in zip(w_vals, scores):
            log_out = log_out + (w / total_w) * np.log(_unit_pos_np(s, eps=1e-6))
        return np.where(active_mask, np.exp(log_out), 0.0)
    out = np.zeros_like(scores[0], dtype=np.float64)
    for w, s in zip(w_vals, scores):
        out = out + (w / total_w) * _unit_pos_np(s, eps=1e-6)
    return np.where(active_mask, out, 0.0)


RRF_K = 60
DEFAULT_TEXT_FAMILY_WEIGHTS: dict[str, float] = {
    "struct": 0.65,
    "bge": 0.50,
    "splade": 0.15,
    "bm25": 0.30,
}
DEFAULT_BASE_WEIGHTS: dict[str, float] = {
    "bm25": 0.30,
    "splade": 0.15,
    "bge": 0.50,
    "struct": 0.65,
    "text_meta": 0.25,
    "siglip2": 1.0,
}
DEFAULT_ALPHA = 0.0
DEFAULT_BEST_CHANNEL_BIAS = 0.0


def dynamic_weighted_rrf(
    parts: Mapping[str, Sequence[tuple[str, float | None]]],
    base_weights: dict[str, float] | None = None,
    k: int = RRF_K,
    alpha: float = DEFAULT_ALPHA,
    best_channel_bias: float = DEFAULT_BEST_CHANNEL_BIAS,
) -> list[str]:
    """Dung hợp các kênh theo trọng số RRF tĩnh mặc định (alpha=0, bias=0)."""
    from statistics import median

    bw = {**DEFAULT_BASE_WEIGHTS, **(base_weights or {})}
    raw_weights: dict[str, float] = {}
    for ch, hits in parts.items():
        if not hits:
            raw_weights[ch] = 0.0
            continue
        if alpha <= 0.0 or any(s is None for _, s in hits):
            raw_weights[ch] = round(bw.get(ch, 1.0), 6)
            continue
        scores = [float(s) for _, s in hits if s is not None]
        top1, med = max(scores), float(median(scores))
        denom = max(abs(top1), 1e-6)
        signal = min(1.0, max(0.0, (top1 - med) / denom)) if top1 > 0 else 0.0
        raw_weights[ch] = round(bw.get(ch, 1.0) * (1.0 + alpha * signal), 6)
    active = [(ch, w) for ch, w in raw_weights.items() if w > 0.0]
    if active and best_channel_bias > 0.0:
        best_ch = max(active, key=lambda item: (item[1], item[0]))[0]
        raw_weights[best_ch] = round(raw_weights[best_ch] + best_channel_bias, 6)

    score: dict[str, float] = {}
    for ch, hits in parts.items():
        w = raw_weights.get(ch, 0.0)
        if w <= 0.0:
            continue
        for rank, (img, _) in enumerate(hits, start=1):
            score[img] = score.get(img, 0.0) + w / (k + rank)
    return [img for img, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))]


def _build_hint_family_vector(
    corpus_ids: list[str],
    h_data: dict[str, Any],
    *,
    vis_weight: float,
    tm_weight: float,
    k: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    n = len(corpus_ids)
    w_h = max(0.0, float(h_data.get("weight", 1.0)))
    vis_ranks: list[int] | None = h_data.get("visual_ranks")
    tm_ranks: dict[str, int] | None = h_data.get("tm_ranks")
    arr = np.zeros(n, dtype=np.float64)
    if vis_ranks is not None and vis_weight > 0.0:
        arr = arr + vis_weight / (float(k) + np.asarray(vis_ranks, dtype=np.float64))
    if tm_ranks is not None and tm_weight > 0.0:
        for idx, iid in enumerate(corpus_ids):
            r_tm = tm_ranks.get(iid)
            if r_tm is not None:
                arr[idx] += tm_weight / (float(k) + float(r_tm))
    ord_h = np.argsort(-arr, kind="stable")
    rk_h = np.empty(n, dtype=np.int32)
    rk_h[ord_h] = np.arange(1, n + 1, dtype=np.int32)
    return w_h, arr, rk_h


def _combine_hint_vectors(
    hint_vecs: list[np.ndarray],
    weights: list[float],
    eff_combine: str,
    n: int,
) -> np.ndarray:
    if len(hint_vecs) == 1:
        return hint_vecs[0]
    total_w = sum(weights)
    if total_w <= 0.0:
        weights = [1.0] * len(hint_vecs)
        total_w = float(len(hint_vecs))
    total = np.zeros(n, dtype=np.float64)
    for w_h, vec in zip(weights, hint_vecs):
        term = np.log(_unit_np(vec, eps=1e-3)) if eff_combine == "geo" else vec
        total = total + (w_h / total_w) * term
    return total


def fuse_two_family_per_hint(
    corpus_ids: list[str],
    per_hint_data: list[dict[str, Any]],
    *,
    vis_weight: float = 1.0,
    tm_weight: float = 0.25,
    k: int = RRF_K,
    combine: str = "geo",
) -> dict[str, Any]:
    """Chấm điểm từng ô gợi ý trên CẢ HAI HỌ (Hình + Chữ/Metadata) trên TOÀN BỘ tập ứng viên."""
    eff_combine = "geo" if combine in ("geo", "geometric_mean") else "sum"
    n = len(corpus_ids)
    if n == 0 or not per_hint_data:
        return {"order_ids": [], "sub_ranks": {}, "scores": {}}

    hint_vecs: list[np.ndarray] = []
    weights: list[float] = []
    sub_rank_arrays: list[np.ndarray] = []
    for h_data in per_hint_data:
        w_h, arr, rk_h = _build_hint_family_vector(
            corpus_ids, h_data, vis_weight=vis_weight, tm_weight=tm_weight, k=k,
        )
        hint_vecs.append(arr)
        weights.append(w_h)
        sub_rank_arrays.append(rk_h)

    total = _combine_hint_vectors(hint_vecs, weights, eff_combine, n)
    sorted_indices = sorted(range(n), key=lambda idx: (-float(total[idx]), corpus_ids[idx]))
    has_vis = any(h.get("visual_ranks") is not None and vis_weight > 0.0 for h in per_hint_data)
    if not has_vis:
        sorted_indices = [
            idx for idx in sorted_indices
            if float(hint_vecs[0][idx]) > 0 or (len(hint_vecs) > 1 and max(float(v[idx]) for v in hint_vecs) > 0)
        ]

    order_ids = [corpus_ids[idx] for idx in sorted_indices]
    scores_map = {corpus_ids[idx]: float(total[idx]) for idx in sorted_indices}
    sub_ranks = (
        {corpus_ids[idx]: [int(rk[idx]) for rk in sub_rank_arrays] for idx in sorted_indices}
        if len(sub_rank_arrays) > 1
        else {}
    )
    return {"order_ids": order_ids, "sub_ranks": sub_ranks, "scores": scores_map}
