"""Đối chiếu thứ hạng trước và sau khi dựng chỉ mục văn bản."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np


def _rank_splade_scores(
    image_ids: list[str],
    postings: dict[str, list[list[Any]]],
    q_sparse: dict[str, float],
) -> list[str]:
    scores = np.zeros(len(image_ids), dtype=np.float32)
    for tid, qw in q_sparse.items():
        for doc_idx, dw in postings.get(tid, ()):
            scores[int(doc_idx)] += float(qw) * float(dw)
    order = np.argsort(-scores, kind="stable")
    return [image_ids[int(i)] for i in order if float(scores[int(i)]) > 0.0]


def _rank_bge_scores(
    image_ids: list[str],
    mat: np.ndarray,
    q_vec: np.ndarray,
    active_mask: np.ndarray,
) -> list[str]:
    scores = mat @ q_vec.astype(np.float32)
    scores = np.where(active_mask, scores, -1e9)
    order = np.argsort(-scores, kind="stable")
    return [image_ids[int(i)] for i in order if active_mask[int(i)]]


def _rrf_merge(ranked_lists: dict[str, list[str]], weights: dict[str, float], k: int = 60) -> list[str]:
    acc: dict[str, float] = {}
    for ch, lst in ranked_lists.items():
        w = float(weights.get(ch, 0.0))
        if w <= 0.0:
            continue
        for rk, iid in enumerate(lst, start=1):
            acc[iid] = acc.get(iid, 0.0) + w / (float(k) + float(rk))
    return [iid for iid, _ in sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))]


def _compute_metrics(ranks: list[int | None]) -> dict[str, Any]:
    n = len(ranks)
    if n == 0:
        return {"count": 0}
    mrr = sum((1.0 / r) for r in ranks if r is not None) / n
    out: dict[str, Any] = {"count": n, "mrr": round(mrr, 4)}
    for cutoff in (1, 5, 10, 50, 100):
        out[f"r@{cutoff}"] = round(sum(1 for r in ranks if r is not None and r <= cutoff) / n, 4)
    return out


_UNI_RE = re.compile(r"[0-9a-z\u00c0-\u024f\u1e00-\u1eff_]+")
_CLAUSE_SPLIT_RE = re.compile(r"[.,;:!?|\r\n\u2014\u2013\-()\"\u201c\u201d\[\]]+")


def _bm25_query_terms(text: str, use_bigrams: bool) -> set[str]:
    if not use_bigrams:
        return {t for t in re.findall(r"[a-z0-9_]+", (text or "").lower()) if len(t) >= 2 or t.isdigit()}
    terms: set[str] = set()
    for cl in _CLAUSE_SPLIT_RE.split(unicodedata.normalize("NFC", (text or "").lower())):
        toks = [t for t in _UNI_RE.findall(cl) if len(t) >= 2 or t.isdigit()]
        terms.update(toks)
        terms.update(f"{a}_{b}" for a, b in zip(toks, toks[1:]) if "_" not in a and "_" not in b)
    return terms


def _rank_bm25_query(q_text: str, bm25_ids: list[str], bm25_data: dict[str, Any]) -> list[str]:
    bm25_post, bm25_lengths = bm25_data.get("postings", {}), bm25_data.get("lengths", [])
    bm25_avg_len = max(1.0, float(bm25_data.get("avg_len", 1.0)))
    bm25_n = max(1, int(bm25_data.get("active_doc_count", len(bm25_ids))))
    bm_sc = np.zeros(len(bm25_ids), dtype=np.float32)
    for term in _bm25_query_terms(q_text, str(bm25_data.get("tokenizer") or "") == "unicode_uni_bi_v1"):
        pl = bm25_post.get(term)
        if not pl:
            continue
        idf = np.log1p((bm25_n - len(pl) + 0.5) / (len(pl) + 0.5))
        for doc_idx, tf in pl:
            dl = float(bm25_lengths[doc_idx]) if doc_idx < len(bm25_lengths) else bm25_avg_len
            bm_sc[int(doc_idx)] += float(idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dl / bm25_avg_len)))
    return [bm25_ids[int(i)] for i in np.argsort(-bm_sc, kind="stable") if float(bm_sc[int(i)]) > 0.0]


def _paired_delta(rows: list[dict[str, Any]], old_k: str, new_k: str) -> dict[str, Any]:
    improved = sum(1 for r in rows if r[old_k] != r[new_k] and r[new_k] is not None and (r[old_k] is None or r[new_k] < r[old_k]))
    degraded = sum(1 for r in rows if r[old_k] != r[new_k] and r[old_k] is not None and (r[new_k] is None or r[new_k] > r[old_k]))
    return {
        "before": _compute_metrics([r[old_k] for r in rows]),
        "after": _compute_metrics([r[new_k] for r in rows]),
        "paired_counts": {"improved": improved, "degraded": degraded, "tied": len(rows) - improved - degraded},
    }


def _score_one_paired_query(
    rec: dict[str, Any], *, image_ids: list[str], old_state: dict[str, Any],
    new_idx: dict[str, Any], sp_q: dict[str, float], bge_q: np.ndarray, active_mask: np.ndarray,
) -> dict[str, Any]:
    target_id = str(rec["target_image_id"])
    q_en_kw = ", ".join(rec.get("lexical_keywords_en") or []) or str(rec.get("query_vi", ""))
    q_vi = str(rec.get("query_vi") or q_en_kw)
    old_sp_obj, new_sp_obj = old_state.get("splade"), new_idx["splade"]
    old_bm_obj, new_bm_obj = old_state.get("bm25"), new_idx["bm25"]
    old_sp = _rank_splade_scores(list(old_sp_obj.get("image_ids", image_ids)), old_sp_obj.get("postings", {}), sp_q) if old_sp_obj else []
    new_sp = _rank_splade_scores(image_ids, new_sp_obj.get("postings", {}), sp_q)
    old_bg = _rank_bge_scores(image_ids, old_state["bge_mat"], bge_q, active_mask) if old_state.get("bge_mat") is not None else []
    new_bg = _rank_bge_scores(image_ids, new_idx["bge_mat"], bge_q, active_mask)
    old_bm = _rank_bm25_query(q_en_kw, list(old_bm_obj.get("image_ids", image_ids)), old_bm_obj) if old_bm_obj else []
    new_bm_q = f"{q_vi} | {q_en_kw}" if str(new_bm_obj.get("tokenizer") or "") == "unicode_uni_bi_v1" else q_en_kw
    new_bm = _rank_bm25_query(new_bm_q, list(new_bm_obj.get("image_ids", image_ids)), new_bm_obj)
    old_rrf3 = _rrf_merge({"bge": old_bg, "splade": old_sp, "bm25": old_bm}, {"bge": 0.35, "splade": 0.15, "bm25": 0.10})
    new_rrf3_oldw = _rrf_merge({"bge": new_bg, "splade": new_sp, "bm25": new_bm}, {"bge": 0.35, "splade": 0.15, "bm25": 0.10})
    new_rrf3_neww = _rrf_merge({"bge": new_bg, "splade": new_sp, "bm25": new_bm}, {"bge": 0.50, "splade": 0.15, "bm25": 0.30})
    rk = lambda ord_ids: (ord_ids.index(target_id) + 1) if target_id in ord_ids else None
    return {
        "query_id": rec.get("query_id"), "task_type": str(rec.get("task_type", "")).upper(),
        "old_bm25_rank": rk(old_bm), "new_bm25_rank": rk(new_bm),
        "old_splade_rank": rk(old_sp), "new_splade_rank": rk(new_sp),
        "old_bge_rank": rk(old_bg), "new_bge_rank": rk(new_bg),
        "old_rrf3_oldw_rank": rk(old_rrf3), "new_rrf3_oldw_rank": rk(new_rrf3_oldw), "new_rrf3_neww_rank": rk(new_rrf3_neww),
    }


def evaluate_paired_before_after(
    *, bench_records: list[dict[str, Any]], image_ids: list[str], is_test_card: list[bool],
    old_state: dict[str, Any], new_idx: dict[str, Any], bench_splade_q: list[dict[str, float]], bench_bge_q: np.ndarray,
) -> dict[str, Any]:
    """So sánh hai chỉ mục trên cùng bộ vector truy vấn."""
    if not bench_records:
        return {"status": "NO_QUERIES"}
    active_mask = ~np.asarray(is_test_card, dtype=bool)
    per_query = [
        _score_one_paired_query(
            rec, image_ids=image_ids, old_state=old_state, new_idx=new_idx,
            sp_q=bench_splade_q[qi] if qi < len(bench_splade_q) else {},
            bge_q=bench_bge_q[qi] if qi < len(bench_bge_q) else np.zeros(1024, dtype=np.float32),
            active_mask=active_mask,
        )
        for qi, rec in enumerate(bench_records)
    ]
    splits = {"ALL": per_query, "KIS": [r for r in per_query if r["task_type"] == "KIS"], "QA": [r for r in per_query if r["task_type"] == "QA"]}
    summary = {
        name: {
            "bm25": _paired_delta(rows, "old_bm25_rank", "new_bm25_rank"),
            "splade_v3": _paired_delta(rows, "old_splade_rank", "new_splade_rank"),
            "bge_m3": _paired_delta(rows, "old_bge_rank", "new_bge_rank"),
            "rrf3_oldw_035_015_010": _paired_delta(rows, "old_rrf3_oldw_rank", "new_rrf3_oldw_rank"),
            "rrf3_neww_050_015_030_vs_old": _paired_delta(rows, "old_rrf3_oldw_rank", "new_rrf3_neww_rank"),
            "rrf3_weight_delta_on_new": _paired_delta(rows, "new_rrf3_oldw_rank", "new_rrf3_neww_rank"),
        }
        for name, rows in splits.items() if rows
    }
    return {"queries_total": len(per_query), "summary": summary, "per_query_sample": per_query[:10]}
