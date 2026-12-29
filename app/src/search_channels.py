"""Chấm điểm từng ô truy vấn và hợp nhất các kênh ảnh, chữ, người."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np

from search_runtime import (
    SearchBody,
    _AppRuntime,
    _SearchCtx,
)
from text_index import (
    combine_subquery_scores,
    dynamic_weighted_rrf,
    fuse_two_family_per_hint,
)


def _store_visual_order(ctx: _SearchCtx, scores: np.ndarray) -> list[int]:
    """Giữ thứ tự tập ứng viên khi các ảnh bằng điểm."""
    order = np.argsort(-scores, kind="stable").tolist()
    ctx.vis_order_ids = [ctx.corpus_ids[i] for i in order]
    ctx.vis_scores_by_id = {img_id: float(scores[i]) for i, img_id in enumerate(ctx.corpus_ids)}
    return order


def _dense_to_rank_list(ids: list[str], scores: np.ndarray) -> list[int]:
    ord_idx = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(ids), dtype=np.int32)
    ranks[ord_idx] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return ranks.tolist()


def _z_np(arr: np.ndarray) -> np.ndarray:
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return np.zeros_like(arr, dtype=np.float32)
    mean = float(finite.mean())
    std = max(float(finite.std()), 1e-6)
    return ((arr - mean) / std).astype(np.float32)


def _combine_np(arrays: list[np.ndarray], combine: str, weights: list[float]) -> np.ndarray:
    if len(arrays) == 1:
        return arrays[0].astype(np.float32)
    eff_w = [max(0.0, float(w)) for w in weights]
    tot = sum(eff_w)
    if tot <= 0.0:
        eff_w = [1.0] * len(arrays)
        tot = float(len(arrays))
    if combine in ("geo", "geometric_mean"):
        acc = np.zeros_like(arrays[0], dtype=np.float64)
        for w, arr in zip(eff_w, arrays):
            lo = float(arr.min())
            span = max(float(arr.max()) - lo, 1e-6)
            unit = np.clip((arr.astype(np.float64) - lo) / span, 1e-3, 1.0)
            acc = acc + (w / tot) * np.log(unit)
        return np.exp(acc).astype(np.float32)
    acc = np.zeros_like(arrays[0], dtype=np.float64)
    for w, arr in zip(eff_w, arrays):
        acc = acc + (w / tot) * _z_np(arr)
    return acc.astype(np.float32)


def _aggregate_badge_ranks(
    union_ids: list[str],
    items_list: list[tuple[float, dict[str, Any]]],
    combine: str,
) -> dict[str, int | float]:
    if not items_list:
        return {}
    if len(items_list) == 1:
        rmap = items_list[0][1]
        return {
            iid: (int(rk) if float(rk).is_integer() else round(float(rk), 1))
            for iid, rk in rmap.items()
        }
    if not union_ids:
        return {}
    payload = [{"weight": w, "visual_ranks": None, "tm_ranks": rmap} for w, rmap in items_list]
    fused = fuse_two_family_per_hint(union_ids, payload, vis_weight=0.0, tm_weight=1.0, combine=combine)
    return {iid: idx + 1 for idx, iid in enumerate(fused["order_ids"])}


def _build_tm_family_for_hint(
    rt: _AppRuntime,
    slot: dict[str, Any],
    src_hits: dict[str, list[tuple[str, float]]],
    allowed: set[str] | None,
    body: SearchBody,
) -> list[tuple[str, float]]:
    named_text = {k: [iid for iid, _ in hits] for k, hits in src_hits.items() if hits}
    text_lists = list(named_text.values())
    eff_w = {
        "struct": float(body.weights.struct),
        "bge": float(body.weights.bge),
        "splade": float(body.weights.splade),
        "bm25": float(body.weights.bm25),
    }
    raw_or_vi = slot.get("raw_vi") or slot["vi_text"]
    fb_en = slot["bm25_text"] or slot["splade_text"] or slot["en_text"]
    if rt.text_meta is not None and rt.text_available["struct"] and body.weights.struct > 0 and (raw_or_vi or not src_hits):
        sig = inspect.signature(rt.text_meta.search_scored)
        extra_kw: dict[str, Any] = {}
        if "person_query_weight" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            extra_kw["person_query_weight"] = body.weights.person_query
        if "precomputed_struct_rank" in sig.parameters and raw_or_vi == slot.get("raw_vi") and "struct_rank" in slot:
            extra_kw["precomputed_struct_rank"] = slot["struct_rank"]
        if "named_text_lists" in sig.parameters:
            return rt.text_meta.search_scored(
                raw_or_vi, fb_en, allowed, named_text_lists=named_text or None,
                channel_weights=eff_w, top_k=None, **extra_kw,
            )
        if "extra_text_lists" in sig.parameters:
            return rt.text_meta.search_scored(
                raw_or_vi, fb_en, allowed, text_weight=0.5,
                extra_text_lists=text_lists or None, top_k=None, **extra_kw,
            )
        if not text_lists:
            return rt.text_meta.search_scored(raw_or_vi, fb_en, allowed, text_weight=0.5)
        st_hits = rt.text_meta.search_scored(raw_or_vi, "", allowed, text_weight=0.0)
        merged = dynamic_weighted_rrf(
            {"struct": st_hits, **{k: v for k, v in src_hits.items() if v}}, eff_w, alpha=0.0, best_channel_bias=0.0
        )
        return [(iid, 1.0 / (60.0 + r)) for r, iid in enumerate(merged, start=1)]
    if not src_hits:
        return []
    merged = dynamic_weighted_rrf(
        src_hits, {k: eff_w[k] for k in ("bm25", "splade", "bge")}, alpha=0.0, best_channel_bias=0.0
    )
    return [(iid, 1.0 / (60.0 + r)) for r, iid in enumerate(merged, start=1)]


def _compute_person_signals(rt: _AppRuntime, ctx: _SearchCtx) -> None:
    need_person = rt.person_available and (
        ctx.want_person or (rt.reranker_available and ctx.body.rerank)
    )
    if not need_person or rt.person_index is None:
        ctx.slot_person_vecs = [None] * len(ctx.prepared)
        ctx.slot_person_boxes = [None] * len(ctx.prepared)
        return
    prev_persons: list[dict[str, Any]] = []
    has_crop_fn = getattr(rt.person_index, "has_crop_for_dim", None)
    has_crop = (
        bool(has_crop_fn(ctx.active_dim))
        if callable(has_crop_fn)
        else (getattr(rt.person_index, "crop_matrix", None) is not None)
    )
    active_searcher = ctx.active_searcher or rt.searcher
    for sl in ctx.prepared:
        vi_q = sl["raw_vi"] or sl["vi_text"]
        p_list = list((sl.get("struct_slots") or {}).get("persons") or [])
        if not p_list and vi_q and rt.eff_person_reader is not None:
            p_list = list(rt.eff_person_reader.slots(vi_q).get("persons") or [])
        q_crop = sl["en_text"] or vi_q
        qvec = active_searcher.encode(q_crop) if (has_crop and q_crop and hasattr(active_searcher, "encode")) else None
        p_dense, p_boxes = rt.person_index.score_and_boxes(
            p_list, qvec, text_vi=vi_q, prev_persons=prev_persons, id_weight=float(ctx.body.weights.person_query)
        )
        dim_warn = str(getattr(rt.person_index, "dim_mismatch_warning", "") or "")
        if dim_warn and dim_warn not in ctx.warnings:
            ctx.warnings.append(dim_warn)
        prev_persons = p_list or prev_persons
        if bool(p_list) or has_crop or bool(np.any(p_dense != 0)):
            aligned = np.array([float(p_dense[rt.person_index.row_of(iid)]) for iid in ctx.corpus_ids], dtype=np.float32)
            ctx.slot_person_vecs.append(aligned)
        else:
            ctx.slot_person_vecs.append(None)
        ctx.slot_person_boxes.append(p_boxes)
    valid_p = [(sl["weight"], arr) for sl, arr in zip(ctx.prepared, ctx.slot_person_vecs) if arr is not None]
    if valid_p:
        agg_p = _combine_np([a for _, a in valid_p], ctx.body.combine, [w for w, _ in valid_p])
        ctx.person_scores_by_id = {iid: float(agg_p[i]) for i, iid in enumerate(ctx.corpus_ids)}


def _attach_person_boxes(extra: dict[str, Any], rt: _AppRuntime, img_id: str, slot_person_boxes: list[Any]) -> None:
    if rt.person_index is None:
        return
    prow = rt.person_index.row_of(img_id)
    per_sub = [bx[prow] if bx is not None else None for bx in slot_person_boxes]
    if any(per_sub):
        extra["person_boxes"] = per_sub


def _run_nguoi_visual(rt: _AppRuntime, ctx: _SearchCtx) -> None:
    neutral = list(range(1, len(ctx.corpus_ids) + 1))
    valid_arrays: list[tuple[float, np.ndarray]] = []
    ctx.per_slot_visual_ranks = []
    for sl, arr in zip(ctx.prepared, ctx.slot_person_vecs):
        if arr is not None:
            ctx.per_slot_visual_ranks.append(_dense_to_rank_list(ctx.corpus_ids, arr))
            valid_arrays.append((sl["weight"], arr))
        else:
            ctx.per_slot_visual_ranks.append(list(neutral))
    if not valid_arrays:
        base_scores = np.zeros(len(ctx.corpus_ids), dtype=np.float32)
    else:
        base_scores = _combine_np([a for _, a in valid_arrays], ctx.body.combine, [w for w, _ in valid_arrays])
    vis_order = _store_visual_order(ctx, base_scores)
    for pos, ci in enumerate(vis_order, start=1):
        img_id = ctx.corpus_ids[ci]
        extra: dict[str, Any] = {}
        _attach_person_boxes(extra, rt, img_id, ctx.slot_person_boxes)
        ctx.visual_meta[img_id] = {"v_rank": pos, "extra": extra}


def _run_full_visual_hybrid(rt: _AppRuntime, ctx: _SearchCtx, vis_res: dict[str, Any], codes: list[str]) -> None:
    g_subs = vis_res.get("per_sub_global_scores") or vis_res["per_sub_scores"]
    r_subs = vis_res.get("per_sub_region_scores") or [None] * len(ctx.prepared)
    vw = ctx.body.vis_weights
    hybrid_scores: list[np.ndarray] = []
    for j in range(len(ctx.prepared)):
        acc: np.ndarray = np.zeros(len(ctx.corpus_ids), dtype=np.float32)
        used = False
        if ctx.want_person and (person_scores := ctx.slot_person_vecs[j]) is not None:
            acc = acc + float(vw.person) * _z_np(person_scores)
            used = True
        if ctx.want_reg and r_subs[j] is not None:
            acc = acc + float(vw.region) * _z_np(r_subs[j])
            used = True
        if ctx.want_glob and j < len(g_subs):
            acc = acc + float(vw.global_) * _z_np(g_subs[j])
            used = True
        if not used and j < len(g_subs):
            acc = g_subs[j].astype(np.float32)
        hybrid_scores.append(acc)
    ctx.per_slot_visual_ranks = [_dense_to_rank_list(ctx.corpus_ids, sc) for sc in hybrid_scores]
    comb = _combine_np(hybrid_scores, ctx.body.combine, [sl["weight"] for sl in ctx.prepared])
    vis_order = _store_visual_order(ctx, comb)
    slot_mat = (
        np.column_stack(ctx.per_slot_visual_ranks)
        if (ctx.per_slot_visual_ranks and ctx.corpus_ids)
        else np.empty((0, 0), dtype=np.int32)
    )
    for pos, ci in enumerate(vis_order, start=1):
        img_id = ctx.corpus_ids[ci]
        extra: dict[str, Any] = {}
        if ctx.want_reg and codes and ci < len(vis_res["best_regions"]):
            rg = vis_res["best_regions"][ci]
            if rg and rg[0] >= 0:
                extra["regions"] = [codes[j] for j in rg if 0 <= j < len(codes)]
        if ctx.want_person:
            _attach_person_boxes(extra, rt, img_id, ctx.slot_person_boxes)
        if len(ctx.prepared) > 1 and ci < slot_mat.shape[0]:
            extra["sub_ranks"] = slot_mat[ci].tolist()
        ctx.visual_meta[img_id] = {"v_rank": pos, "extra": extra}


def _run_fallback_visual_branches(rt: _AppRuntime, ctx: _SearchCtx, codes: list[str]) -> None:
    vis_q = ";".join(sl["text_en"] or sl["text_vi"] for sl in ctx.prepared)
    active_searcher = ctx.active_searcher or rt.searcher
    if not hasattr(active_searcher, "score_branches"):
        raise TypeError("Backend thiếu score_branches.")
    g_arr, r_arr, b_regs = active_searcher.score_branches(
        vis_q, ctx.body.agg, ctx.subset, ("win15" if ctx.rset == "both" else ctx.rset) if ctx.want_reg else None, ctx.body.combine
    )
    g_sub = np.array([float(g_arr[rt.index.by_id[iid].row]) for iid in ctx.corpus_ids], dtype=np.float32)
    r_sub = np.array([float(r_arr[rt.index.by_id[iid].row]) for iid in ctx.corpus_ids], dtype=np.float32) if r_arr is not None else None
    valid_p = [a for a in ctx.slot_person_vecs if a is not None]
    p_comb = _combine_np(valid_p, ctx.body.combine, [1.0] * len(valid_p)) if (ctx.want_person and valid_p) else None
    total: np.ndarray = np.zeros(len(ctx.corpus_ids), dtype=np.float32)
    if p_comb is not None:
        total = total + float(ctx.body.vis_weights.person) * _z_np(p_comb)
    if ctx.want_reg and r_sub is not None:
        total = total + float(ctx.body.vis_weights.region) * _z_np(r_sub)
    if ctx.want_glob:
        total = total + float(ctx.body.vis_weights.global_) * _z_np(g_sub)
    vis_order = _store_visual_order(ctx, total)
    ctx.per_slot_visual_ranks = [_dense_to_rank_list(ctx.corpus_ids, total) for _ in ctx.prepared]
    for pos, ci in enumerate(vis_order, start=1):
        img_id = ctx.corpus_ids[ci]
        real_row = rt.index.by_id[img_id].row
        extra: dict[str, Any] = {}
        if ctx.want_reg and r_sub is not None and real_row < len(b_regs) and codes:
            rg = b_regs[real_row]
            if rg and rg[0] >= 0:
                extra["regions"] = [codes[j] for j in rg if 0 <= j < len(codes)]
        if ctx.want_person:
            _attach_person_boxes(extra, rt, img_id, ctx.slot_person_boxes)
        ctx.visual_meta[img_id] = {"v_rank": pos, "extra": extra}


def _accepts_kwarg(fn: Any, kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kw in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _fallback_pool_size(rt: _AppRuntime, ctx: _SearchCtx) -> int:
    needs_all = ctx.use_txt or ctx.body.hard_struct_filter or ctx.body.hard_hour_filter or ctx.body.temporal_link
    pool_size = ctx.body.rerank_top_n if ctx.body.rerank and rt.reranker_available else 0
    return len(ctx.corpus_rows) if needs_all else min(len(ctx.corpus_rows), max(ctx.body.k, pool_size))


def _run_fallback_visual_search(rt: _AppRuntime, ctx: _SearchCtx, codes: list[str]) -> None:
    eff_m = "fusion" if ctx.mode == "hybrid" else ctx.mode
    sr_rset = "win15" if ctx.rset == "both" and "win15" in (ctx.active_region_sets or rt.region_sets) else ctx.rset
    vis_q = ";".join(sl["text_en"] or sl["text_vi"] for sl in ctx.prepared)
    full_k = _fallback_pool_size(rt, ctx)
    active_searcher = ctx.active_searcher or rt.searcher
    extra_kw: dict[str, Any] = {"region_method": ctx.region_method} if _accepts_kwarg(active_searcher.search, "region_method") else {}
    rows, _, regs, sub_ranks = active_searcher.search(
        vis_q,
        full_k,
        mode=eff_m,
        lam=ctx.body.lam,
        agg=ctx.body.agg,
        subset=ctx.subset,
        region_set=sr_rset if eff_m != "global" else None,
        combine="geo" if ctx.body.combine == "geometric_mean" else ctx.body.combine,
        **extra_kw,
    )
    id_rank = {rt.index.frames[r].image_id: ri + 1 for ri, r in enumerate(rows)}
    fb = len(rows) + 1
    for si in range(len(ctx.prepared)):
        if sub_ranks and len(sub_ranks) == len(rows):
            smap = {rt.index.frames[rows[ri]].image_id: sub_ranks[ri][si] for ri in range(len(rows))}
            ctx.per_slot_visual_ranks.append([smap.get(cid, fb) for cid in ctx.corpus_ids])
        else:
            ctx.per_slot_visual_ranks.append([id_rank.get(cid, fb) for cid in ctx.corpus_ids])
    for i, r in enumerate(rows):
        img_id = rt.index.frames[r].image_id
        ctx.vis_order_ids.append(img_id)
        ctx.vis_scores_by_id[img_id] = float(len(rows) - i)
        rg = regs[i] if i < len(regs) else None
        extra: dict[str, Any] = {"regions": [codes[j] for j in rg]} if (rg and rg[0] >= 0 and codes) else {}
        if i < len(sub_ranks):
            extra["sub_ranks"] = sub_ranks[i]
        ctx.visual_meta[img_id] = {"v_rank": i + 1, "extra": extra}


def _run_slot_visual_scores(rt: _AppRuntime, ctx: _SearchCtx, codes: list[str]) -> None:
    scene_mode = "fusion" if ctx.mode == "hybrid" else ctx.mode
    active_searcher = ctx.active_searcher or rt.searcher
    if not hasattr(active_searcher, "score_slots_full"):
        raise TypeError("Backend thiếu score_slots_full.")
    extra_kw: dict[str, Any] = (
        {"region_method": ctx.region_method} if _accepts_kwarg(active_searcher.score_slots_full, "region_method") else {}
    )
    vis_res = active_searcher.score_slots_full(
        ctx.prepared,
        mode=scene_mode,
        lam=ctx.body.lam,
        agg=ctx.body.agg,
        subset=ctx.subset,
        region_set=ctx.rset if (ctx.want_reg or scene_mode != "global") else "global",
        combine=ctx.body.combine,
        **extra_kw,
    )
    ctx.window_traces = vis_res["window_traces"]
    if ctx.mode == "hybrid":
        _run_full_visual_hybrid(rt, ctx, vis_res, codes)
        return
    ctx.per_slot_visual_ranks = [_dense_to_rank_list(ctx.corpus_ids, sc) for sc in vis_res["per_sub_scores"]]
    ctx.vis_order_ids = [ctx.corpus_ids[idx] for idx in vis_res["order"]]
    comb_sc = vis_res["combined_scores"]
    ctx.vis_scores_by_id = {ctx.corpus_ids[i]: float(comb_sc[i]) for i in range(len(ctx.corpus_ids))}
    for pos, ci in enumerate(vis_res["order"], start=1):
        img_id = ctx.corpus_ids[ci]
        rg = vis_res["best_regions"][ci]
        extra = {"regions": [codes[j] for j in rg if 0 <= j < len(codes)]} if (rg and rg[0] >= 0 and codes) else {}
        if len(ctx.prepared) > 1:
            extra["sub_ranks"] = vis_res["slot_ranks"][ci].tolist()
        ctx.visual_meta[img_id] = {"v_rank": pos, "extra": extra}


def _run_visual_stage(rt: _AppRuntime, ctx: _SearchCtx) -> None:
    if not ctx.use_img:
        return
    rsets = ctx.active_region_sets or rt.region_sets
    reg_lookup = "win15" if (ctx.rset == "both" and "win15" in rsets) else ctx.rset
    codes = [r["code"] for r in rsets[reg_lookup]["regions"]] if reg_lookup else []
    active_searcher = ctx.active_searcher or rt.searcher
    if ctx.mode == "nguoi":
        _run_nguoi_visual(rt, ctx)
    elif hasattr(active_searcher, "score_slots_full"):
        _run_slot_visual_scores(rt, ctx, codes)
    elif ctx.mode == "hybrid" and hasattr(active_searcher, "score_branches"):
        _run_fallback_visual_branches(rt, ctx, codes)
    else:
        _run_fallback_visual_search(rt, ctx, codes)


def _score_text_channels(rt: _AppRuntime, ctx: _SearchCtx) -> tuple[dict[str, list[np.ndarray | None]], list[dict[str, int]]]:
    w = ctx.body.weights
    slot_dense: dict[str, list[np.ndarray | None]] = {
        "bm25": [
            rt.bm25_index.score_dense(" | ".join(dict.fromkeys(p for p in (sl["raw_vi"], sl["vi_text"], sl["bm25_text"]) if p)))
            if (rt.bm25_index is not None and rt.text_available["bm25"] and w.bm25 > 0 and (sl["raw_vi"] or sl["vi_text"] or sl["bm25_text"]))
            else None
            for sl in ctx.prepared
        ],
        "splade": [
            rt.splade_index.score_dense(sl["splade_text"]) if (rt.splade_index is not None and rt.text_available["splade"] and w.splade > 0 and sl["splade_text"]) else None
            for sl in ctx.prepared
        ],
        "bge": [
            rt.bge_index.score_dense(rt.bge_encoder.encode(sl["vi_text"] or sl["en_text"] or sl["splade_text"]))
            if (rt.bge_index is not None and rt.bge_encoder is not None and rt.text_available["bge"] and w.bge > 0 and (sl["vi_text"] or sl["en_text"] or sl["splade_text"]))
            else None
            for sl in ctx.prepared
        ],
    }
    ch_map = {"bm25": rt.bm25_index, "splade": rt.splade_index, "bge": rt.bge_index}
    for name, idx_obj in ch_map.items():
        pairs = [(sl["weight"], arr) for sl, arr in zip(ctx.prepared, slot_dense[name]) if arr is not None]
        if pairs and idx_obj is not None:
            merged = combine_subquery_scores([sc for _, sc in pairs], ctx.body.combine, [wt for wt, _ in pairs])
            ranked = idx_obj.rank_from_dense(merged, ctx.allowed, top=None)
            ctx.ranks_badge[name] = {img: i + 1 for i, (img, _) in enumerate(ranked)}
            if name == "bge":
                ctx.bge_scores_by_id = {img: float(sc) for img, sc in ranked}
    per_hint_tm: list[dict[str, int]] = []
    for idx_sl, sl in enumerate(ctx.prepared):
        src_hits = {}
        for name, channel in ch_map.items():
            dense = slot_dense[name][idx_sl]
            if channel is not None and dense is not None:
                src_hits[name] = channel.rank_from_dense(dense, ctx.allowed, top=None)
        tm_hits = _build_tm_family_for_hint(rt, sl, src_hits, ctx.allowed, ctx.body)
        per_hint_tm.append({img: i + 1 for i, (img, _) in enumerate(tm_hits)})
    return slot_dense, per_hint_tm


def _fuse_text_order(ctx: _SearchCtx, per_hint_tm: list[dict[str, int]]) -> None:
    w = ctx.body.weights
    if ctx.body.fusion_mode == "multi_channel" and any(k in ctx.ranks_badge for k in ("bm25", "splade", "bge", "struct")):
        parts_mc: dict[str, list[tuple[str, float | None]]] = {
            k: [(iid, 1.0 / (60.0 + float(r))) for iid, r in sorted(ctx.ranks_badge[k].items(), key=lambda x: x[1])]
            for k in ("struct", "bm25", "splade", "bge")
            if k in ctx.ranks_badge
        }
        if ctx.use_img:
            parts_mc["siglip2"] = [(iid, None) for iid in ctx.vis_order_ids]
        ctx.order = dynamic_weighted_rrf(
            parts_mc,
            {"struct": w.struct, "bm25": w.bm25, "splade": w.splade, "bge": w.bge, "siglip2": w.siglip2},
            alpha=0.0,
            best_channel_bias=0.0,
        )
        ctx.stage1_scores_map = {iid: float(len(ctx.order) - i) for i, iid in enumerate(ctx.order)}
        return
    payload = [
        {
            "weight": sl["weight"],
            "visual_ranks": ctx.per_slot_visual_ranks[i] if (ctx.use_img and i < len(ctx.per_slot_visual_ranks)) else None,
            "tm_ranks": per_hint_tm[i] if i < len(per_hint_tm) else {},
        }
        for i, sl in enumerate(ctx.prepared)
    ]
    fused = fuse_two_family_per_hint(
        ctx.corpus_ids,
        payload,
        vis_weight=w.siglip2 if ctx.use_img else 0.0,
        tm_weight=float(ctx.body.text_meta_weight) if ctx.use_img else 1.0,
        combine=ctx.body.combine,
    )
    ctx.order = fused["order_ids"]
    ctx.final_sub_ranks = fused["sub_ranks"]
    ctx.stage1_scores_map = fused.get("scores") or {iid: float(len(ctx.order) - i) for i, iid in enumerate(ctx.order)}


def _run_text_stage(rt: _AppRuntime, ctx: _SearchCtx) -> None:
    if not ctx.use_txt:
        if ctx.use_img:
            ctx.order = ctx.vis_order_ids
            ctx.stage1_scores_map = dict(ctx.vis_scores_by_id)
        return
    _, per_hint_tm = _score_text_channels(rt, ctx)
    ctx.per_hint_tm = per_hint_tm
    w = ctx.body.weights
    if rt.text_available["struct"] and w.struct > 0:
        struct_items = [(sl["weight"], sl["struct_rank"]) for sl in ctx.prepared if sl.get("struct_rank")]
        if struct_items:
            union_ids = sorted({iid for _, rm in struct_items for iid in rm})
            ctx.ranks_badge["struct"] = _aggregate_badge_ranks(union_ids, struct_items, ctx.body.combine)

    _fuse_text_order(ctx, per_hint_tm)
    tm_items = [(ctx.prepared[j]["weight"], rm) for j, rm in enumerate(per_hint_tm) if rm]
    if tm_items:
        ctx.ranks_badge["text_meta"] = _aggregate_badge_ranks(
            sorted({iid for _, rm in tm_items for iid in rm}), tm_items, ctx.body.combine
        )
    ctx.text_info = {"slots": ctx.readable, "channels": sorted(ctx.ranks_badge)}
    if ctx.order:
        return
    eff_sum = sum(getattr(w, k) for k in ("struct", "bge", "splade", "bm25") if rt.text_available[k])
    if eff_sum <= 0.0 and ((not ctx.use_img) or w.siglip2 <= 0.0):
        msg = "CẢNH BÁO: Tất cả trọng số kênh đang bật đều bằng 0 nên chưa thể xếp hạng ảnh."
        if msg not in ctx.warnings:
            ctx.warnings.append(msg)
    elif ctx.use_img and w.siglip2 <= 0.0 and ctx.body.text_meta_weight <= 0.0:
        msg = "CẢNH BÁO: Cả trọng số kênh Hình và Chữ+Meta đều bằng 0."
        if msg not in ctx.warnings:
            ctx.warnings.append(msg)
