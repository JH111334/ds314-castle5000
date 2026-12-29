"""Lọc ứng viên, xếp hạng lại và ghép các mốc thời gian."""

from __future__ import annotations

import re
import time
from statistics import median
from typing import Any

from person_channel import (
    TemporalLinkConfig,
    detect_slot_continuity_flags,
    link_temporal_sequences,
)
from search_runtime import (
    _AppRuntime,
    _format_item,
    _SearchCtx,
)

_EXPLICIT_HOUR_RE = re.compile(r"(?:lúc|khoảng|tầm|vào|at)\s+(\d{1,2})\s*(?:h|giờ|:00\b)|\b(\d{1,2})h\b", re.IGNORECASE)


def _has_struct_constraints(slots_dict: dict[str, Any] | None) -> bool:
    if not slots_dict:
        return False
    return bool(
        slots_dict.get("count") is not None
        or slots_dict.get("places")
        or slots_dict.get("neg_places")
        or slots_dict.get("objects")
        or slots_dict.get("fridge")
        or slots_dict.get("persons")
    )


def _extract_hours_from_texts(texts: list[str]) -> set[int]:
    hours: set[int] = set()
    for t in texts:
        for m in _EXPLICIT_HOUR_RE.finditer(t or ""):
            g = m.group(1) or m.group(2)
            if g and g.isdigit():
                val = int(g)
                if 0 <= val <= 23:
                    hours.add(val)
    return hours


def _compute_slot_diagnostics(
    prepared: list[dict[str, Any]],
    order: list[str],
    top_sub_ranks: dict[str, list[int]],
    corpus_size: int,
    combine: str,
) -> list[dict[str, Any]]:
    if len(prepared) < 2 or not order or corpus_size < 2:
        return []
    top_ids = [
        iid for iid in order[:20]
        if iid in top_sub_ranks and len(top_sub_ranks[iid]) == len(prepared)
    ]
    if not top_ids:
        return []
    medians = [float(median(top_sub_ranks[iid][j] for iid in top_ids)) for j in range(len(prepared))]
    out: list[dict[str, Any]] = []
    for j, sl in enumerate(prepared):
        med = medians[j]
        others = [medians[m] for m in range(len(prepared)) if m != j]
        best_other = min(others) if others else med
        ratio = med / max(1, corpus_size)
        if corpus_size >= 50:
            is_out = med >= max(50.0, 0.15 * corpus_size) and med >= 4.0 * max(1.0, best_other)
        else:
            is_out = ratio >= 0.5 and med >= 2.5 * max(1.0, best_other)
        dom_idx = int(sl.get("slot_index", j))
        reason = ""
        if is_out:
            action = "đang bật Nhân (geo), cân nhắc tắt" if combine in ("geo", "geometric_mean") else "xếp rất thấp so với ô khác, cân nhắc tắt"
            reason = (
                f"Ô {dom_idx + 1} {action} "
                f"(trung vị hạng top {len(top_ids)}: {int(round(med))}/{corpus_size}, ô khác ~{int(round(best_other))})."
            )
        out.append({
            "slot_index": dom_idx,
            "active_index": j,
            "text": sl["text_vi"] or sl["display_en"] or sl["text_en"],
            "top_median_rank": round(med, 1),
            "best_other_median_rank": round(best_other, 1),
            "corpus_size": corpus_size,
            "outlier": bool(is_out),
            "reason": reason,
        })
    return out


_CH_LETTER = {"struct": "s", "bm25": "b", "splade": "p", "bge": "e", "text_meta": "t"}


def _apply_hard_filters(rt: _AppRuntime, ctx: _SearchCtx) -> None:
    if ctx.body.hard_struct_filter:
        if not rt.text_available["struct"]:
            msg = "Không thể lọc cứng STRUCT vì server chưa nạp --struct-dir."
        else:
            csets = [
                set(sl["struct_ids"])
                for sl in ctx.prepared
                if (sl["vi_text"] or sl["raw_vi"]) and _has_struct_constraints(sl.get("struct_slots"))
            ]
            if not csets:
                msg = "Đã bật lọc cứng STRUCT nhưng chưa có ô tiếng Việt nào chứa slot STRUCT (số người/vị trí/vật/tủ lạnh)."
            else:
                keep = set.intersection(*csets)
                before = len(ctx.order)
                ctx.order = [iid for iid in ctx.order if iid in keep]
                ctx.hard_struct_kept = len(ctx.order)
                if ctx.hard_struct_kept == 0:
                    msg = f"CẢNH BÁO LỌC CỨNG STRUCT: 0/{before} ảnh thỏa đủ slot STRUCT - dễ rớt ảnh đích, nên tắt lọc cứng STRUCT."
                else:
                    msg = f"Đang bật lọc cứng STRUCT (giữ {ctx.hard_struct_kept}/{before} ảnh) - lưu ý STRUCT hay thiếu slot ở frame đích."
        if msg not in ctx.warnings:
            ctx.warnings.append(msg)

    if ctx.body.hard_hour_filter and ctx.order:
        req_hours = _extract_hours_from_texts([sl["raw_vi"] or sl["text_en"] for sl in ctx.prepared])
        if req_hours:
            before_h = len(ctx.order)
            filtered = [iid for iid in ctx.order if rt.index.by_id[iid].hour in req_hours]
            hr_lbl = ", ".join(f"{h:02d}h" for h in sorted(req_hours))
            if filtered:
                ctx.order = filtered
                ctx.hard_hour_applied = True
                ctx.warnings.append(f"Đã lọc giờ cứng ({hr_lbl}): còn {len(ctx.order)} ảnh.")
            else:
                ctx.warnings.append(f"CẢNH BÁO LỌC GIỜ CỨNG: 0/{before_h} ảnh khớp giờ ({hr_lbl}) - giữ danh sách gốc.")


def _run_reranker_stage(rt: _AppRuntime, ctx: _SearchCtx) -> None:
    ctx.rerank_summary = {
        "enabled": False,
        "mode": rt.reranker_mode,
        "top_n": 0,
        "alpha": float(ctx.body.rerank_alpha),
        "moved_count": 0,
    }
    if rt.reranker is None or not ctx.body.rerank or not ctx.order or ctx.body.rerank_alpha <= 0.0:
        return
    pool_slice = ctx.order[: ctx.body.rerank_top_n]
    slot_rank_map: dict[str, list[int]] = {}
    if ctx.use_txt and ctx.final_sub_ranks:
        slot_rank_map = {iid: ctx.final_sub_ranks[iid] for iid in pool_slice if iid in ctx.final_sub_ranks}
    elif ctx.use_img and len(ctx.per_slot_visual_ranks) > 1:
        id_to_cpos = {cid: ci for ci, cid in enumerate(ctx.corpus_ids)}
        for iid in pool_slice:
            ci = id_to_cpos.get(iid)
            if ci is not None:
                slot_rank_map[iid] = [rks[ci] for rks in ctx.per_slot_visual_ranks]
    ctx.order, ctx.rerank_info_by_id, ctx.rerank_summary = rt.reranker.rerank(
        candidate_ids=ctx.order,
        stage1_scores=ctx.stage1_scores_map,
        prepared_slots=ctx.prepared,
        per_slot_ranks=slot_rank_map,
        person_scores_by_id=ctx.person_scores_by_id,
        vis_scores_by_id=ctx.vis_scores_by_id,
        bge_scores_by_id=ctx.bge_scores_by_id,
        top_n=ctx.body.rerank_top_n,
        alpha=ctx.body.rerank_alpha,
    )


def _slot_base_scores_for_temporal(rt: _AppRuntime, ctx: _SearchCtx, slot_idx: int, req_hours_global: set[int]) -> dict[str, float]:
    sl = ctx.prepared[slot_idx]
    scores: dict[str, float] = {}
    vis_w = float(ctx.body.weights.siglip2) if ctx.use_img else 0.0
    tm_w = float(ctx.body.text_meta_weight) if ctx.use_img else 1.0
    v_ranks = ctx.per_slot_visual_ranks[slot_idx] if (ctx.use_img and slot_idx < len(ctx.per_slot_visual_ranks)) else None
    tm_map = ctx.per_hint_tm[slot_idx] if (ctx.use_txt and slot_idx < len(ctx.per_hint_tm)) else {}
    for pos, iid in enumerate(ctx.corpus_ids):
        sc = (vis_w / (60.0 + float(v_ranks[pos]))) if (v_ranks is not None and vis_w > 0.0) else 0.0
        if iid in tm_map and tm_w > 0.0:
            sc += tm_w / (60.0 + float(tm_map[iid]))
        if sc > 0.0:
            scores[iid] = sc
    if ctx.body.hard_struct_filter and rt.text_available["struct"] and (sl["vi_text"] or sl["raw_vi"]) and _has_struct_constraints(sl.get("struct_slots")):
        keep = set(sl["struct_ids"])
        scores = {iid: sc for iid, sc in scores.items() if iid in keep}
    if ctx.body.hard_hour_filter:
        slot_h = _extract_hours_from_texts([sl["raw_vi"] or sl["text_en"]]) or req_hours_global
        if slot_h:
            scores = {iid: sc for iid, sc in scores.items() if rt.index.by_id[iid].hour in slot_h}
    return scores


def _apply_per_slot_rerank(rt: _AppRuntime, ctx: _SearchCtx, slot_scores: list[dict[str, float]]) -> None:
    if rt.reranker is None or not ctx.body.rerank or ctx.body.rerank_alpha <= 0.0:
        ctx.rerank_summary = {"enabled": False, "mode": rt.reranker_mode, "top_n": 0, "alpha": float(ctx.body.rerank_alpha), "moved_count": 0}
        return
    eff_alpha = min(1.0, max(0.0, float(ctx.body.rerank_alpha)))
    top_n = min(len(ctx.corpus_ids), max(2, int(ctx.body.rerank_top_n)))
    moved_count = 0
    scored_slots = 0
    for sl, smap in zip(ctx.prepared, slot_scores):
        pool = [iid for iid, _ in sorted(smap.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]]
        s2_map = rt.reranker.score_single_slot(pool, sl)
        if not s2_map:
            continue
        scored_slots += 1
        s1_vals = [smap[iid] for iid in pool]
        s2_vals = [s2_map.get(iid, 0.0) for iid in pool]
        s1_lo, s1_sp = min(s1_vals), max(max(s1_vals) - min(s1_vals), 1e-9)
        s2_lo, s2_sp = min(s2_vals), max(max(s2_vals) - min(s2_vals), 1e-9)
        for iid in pool:
            u1 = (smap[iid] - s1_lo) / s1_sp
            u2 = (s2_map.get(iid, 0.0) - s2_lo) / s2_sp
            smap[iid] = max(1e-6, s1_lo + ((1.0 - eff_alpha) * u1 + eff_alpha * u2) * s1_sp)
        post_pool = [iid for iid, _ in sorted(((i, smap[i]) for i in pool), key=lambda kv: (-kv[1], kv[0]))]
        moved_count += sum(1 for a, b in zip(pool, post_pool) if a != b)
    if scored_slots == 0:
        ctx.rerank_summary = {"enabled": False, "mode": "temporal_skipped", "top_n": top_n, "alpha": round(eff_alpha, 2), "moved_count": 0}
        return
    ctx.rerank_summary = {
        "enabled": True, "mode": "temporal_per_slot",
        "top_n": top_n, "alpha": round(eff_alpha, 2), "moved_count": moved_count,
    }


def _execute_temporal_stage(rt: _AppRuntime, ctx: _SearchCtx) -> bool:
    if not ctx.body.temporal_link:
        return False
    if len(ctx.prepared) < 2:
        ctx.warnings.append("Liên kết thời gian (E1->E2) cần ít nhất 2 ô câu con đang bật; đang xếp hạng frame đơn.")
        ctx.temporal_summary = {"enabled": False, "reason": "need_at_least_2_slots"}
        return False
    req_hours = _extract_hours_from_texts([sl["raw_vi"] or sl["text_en"] for sl in ctx.prepared])
    slot_scores = [_slot_base_scores_for_temporal(rt, ctx, idx, req_hours) for idx in range(len(ctx.prepared))]
    _apply_per_slot_rerank(rt, ctx, slot_scores)
    cfg = TemporalLinkConfig(
        min_gap_s=ctx.body.temporal_min_gap_s,
        max_gap_s=max(ctx.body.temporal_min_gap_s, ctx.body.temporal_max_gap_s),
        anchor=ctx.body.temporal_anchor,
        pool_per_slot=max(120, min(500, ctx.body.k * 2)),
    )
    linked_ids, pairs_meta, summary = link_temporal_sequences(
        slot_scores,
        frame_abs_sec=rt.frame_abs_sec,
        frame_pids=rt.frame_pids,
        slot_requires_same_id=detect_slot_continuity_flags(ctx.prepared),
        config=cfg,
        events_by_pid=rt.events_by_pid,
    )
    ctx.temporal_summary = summary
    if linked_ids:
        ctx.order = linked_ids
        ctx.temporal_pairs = pairs_meta
        return True
    ctx.warnings.append(
        f"Không tìm thấy cặp E1->E2 trong cửa sổ {cfg.min_gap_s}-{cfg.max_gap_s}s; hiển thị xếp hạng frame đơn dự phòng."
    )
    return False


def _build_hit_item(rt: _AppRuntime, ctx: _SearchCtx, rank_idx: int, img_id: str) -> dict[str, Any]:
    vis_entry = ctx.visual_meta.get(img_id, {})
    extra = dict(vis_entry.get("extra", {}))
    if img_id in ctx.final_sub_ranks:
        extra["sub_ranks"] = ctx.final_sub_ranks[img_id]
    if img_id in ctx.rerank_info_by_id:
        extra["stage1_rank"] = ctx.rerank_info_by_id[img_id]["stage1_rank"]
        extra["rank_delta"] = ctx.rerank_info_by_id[img_id]["rank_delta"]
    if img_id in ctx.temporal_pairs:
        extra["temporal_pair"] = ctx.temporal_pairs[img_id]
    if ctx.use_txt:
        ch = {"v": vis_entry.get("v_rank")} if ctx.use_img else {}
        for key, letter in _CH_LETTER.items():
            if key in ctx.ranks_badge:
                ch[letter] = ctx.ranks_badge[key].get(img_id)
        extra["ch"] = ch
    return _format_item(rt.index.by_id[img_id], rank=rank_idx, **extra)


def _build_applied_weights(rt: _AppRuntime, ctx: _SearchCtx) -> tuple[float, dict[str, float], dict[str, float] | None]:
    w = ctx.body.weights
    txt_w_sum = sum(getattr(w, k) for k in ("struct", "bge", "splade", "bm25") if rt.text_available[k])
    tm_applied = float(ctx.body.text_meta_weight) if (ctx.use_img and ctx.use_txt) else (1.0 if (ctx.use_txt and txt_w_sum > 0.0) else 0.0)
    applied_w = {
        "struct": float(w.struct) if (ctx.use_txt and rt.text_available["struct"]) else 0.0,
        "bge": float(w.bge) if (ctx.use_txt and rt.text_available["bge"]) else 0.0,
        "splade": float(w.splade) if (ctx.use_txt and rt.text_available["splade"]) else 0.0,
        "bm25": float(w.bm25) if (ctx.use_txt and rt.text_available["bm25"]) else 0.0,
        "person_query": float(w.person_query),
        "text_meta": tm_applied,
        "siglip2": 1.0 if ctx.eff_channel == "img" else (float(w.siglip2) if ctx.use_img else 0.0),
    }
    vis_w = (
        {
            "person": float(ctx.body.vis_weights.person) if ctx.want_person else 0.0,
            "region": float(ctx.body.vis_weights.region) if ctx.want_reg else 0.0,
            "global": float(ctx.body.vis_weights.global_) if ctx.want_glob else 0.0,
        }
        if (ctx.use_img and ctx.mode == "hybrid")
        else None
    )
    return tm_applied, applied_w, vis_w


def _build_search_response(rt: _AppRuntime, ctx: _SearchCtx) -> dict[str, Any]:
    top_sub_map: dict[str, list[int]] = (
        ctx.final_sub_ranks
        if (ctx.use_txt and ctx.final_sub_ranks)
        else {
            iid: ctx.visual_meta[iid]["extra"]["sub_ranks"]
            for iid in ctx.order[:20]
            if "sub_ranks" in ctx.visual_meta.get(iid, {}).get("extra", {})
        }
    )
    skip_diag = bool(ctx.temporal_summary.get("matched_chains", 0) > 0)
    slot_diag = [] if skip_diag else _compute_slot_diagnostics(ctx.prepared, ctx.order, top_sub_map, len(ctx.corpus_ids), ctx.body.combine)
    results = [_build_hit_item(rt, ctx, i + 1, img_id) for i, img_id in enumerate(ctx.order[: ctx.body.k])]
    _, applied_w, vis_w = _build_applied_weights(rt, ctx)
    resp_rset = ctx.rset if ctx.use_img and (ctx.mode in ("regional", "fusion") or (ctx.mode == "hybrid" and ctx.want_reg)) else None
    rr_warn = str(getattr(rt.reranker, "warning", "") or getattr(rt.reranker, "unavailable_reason", "") or "") if rt.reranker is not None else ""
    if rr_warn and ctx.body.rerank and rr_warn not in ctx.warnings:
        ctx.warnings.append(rr_warn)
    return {
        "ms": round((time.perf_counter() - ctx.t0) * 1000, 1),
        "visual_backend": ctx.active_backend_id,
        "visual_dim": ctx.active_dim,
        "region_method": ctx.region_method,
        "channel": ctx.eff_channel,
        "mode": ctx.mode if ctx.use_img else None,
        "region_set": resp_rset,
        "combine": ctx.body.combine,
        "fusion_mode": ctx.body.fusion_mode,
        "text_meta_weight": float(ctx.body.text_meta_weight) if ctx.use_img else (1.0 if ctx.use_txt else 0.0),
        "applied_weights": applied_w,
        "applied_vis_weights": vis_w,
        "reranker": ctx.rerank_summary,
        "reranker_warning": rr_warn,
        "temporal": ctx.temporal_summary or {"enabled": bool(ctx.body.temporal_link), "anchor": ctx.body.temporal_anchor, "matched_chains": 0},
        "hard_struct_filter": ctx.body.hard_struct_filter,
        "hard_struct_kept": ctx.hard_struct_kept,
        "hard_hour_applied": ctx.hard_hour_applied,
        "soft_place_applied": ctx.soft_place_applied,
        "translation_degraded": ctx.any_degraded,
        "warnings": ctx.warnings,
        "slot_diagnostics": slot_diag,
        "window_traces": ctx.window_traces,
        "translated_subs": [
            {
                "slot_index": sl["slot_index"], "text": sl["text_vi"] or sl["display_en"],
                "lang": sl["lang"], "text_en": sl["display_en"] or sl["text_en"],
                "siglip_en": sl["text_en"] or None, "splade_en": sl["splade_text"],
                "bm25_en": sl["bm25_text"], "provider_used": sl["provider_used"], "weight": sl["weight"],
            }
            for sl in ctx.prepared
        ],
        "text": ctx.text_info,
        "results": results,
    }
