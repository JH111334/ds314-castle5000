"""Điều phối truy vấn, phục vụ ảnh và gửi kết quả DRES."""

from __future__ import annotations

import argparse
import inspect
import os
import re
import time
from pathlib import Path
from typing import Any, NamedTuple

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from dres_answer import submit_text
from dres_client import DresClient, DresError
from keyframe_index import KeyframeIndex
from paths import APP_ROOT, DATA_ROOT, INDEX_ASSETS
from reranker import Stage2Reranker
from search_assets import (
    REGION_SETS as REGION_SETS,
    THUMB_WIDTH as THUMB_WIDTH,
    _align_visual_bundle_to_primary as _align_visual_bundle_to_primary,
    _load_extra_visual_backends,
    _load_text_assets,
    _resolve_and_load_visual,
    _resolve_extra_person_dirs,
    build_thumbnails,
    load_embeddings as load_embeddings,
)
from search_channels import (
    _compute_person_signals,
    _run_text_stage,
    _run_visual_stage,
)
from search_ranking import (
    _apply_hard_filters,
    _apply_per_slot_rerank as _apply_per_slot_rerank,
    _build_search_response,
    _execute_temporal_stage,
    _run_reranker_stage,
)
from search_runtime import (
    _ALLOWED_CHANNEL_KEYS,
    AnswerBody,
    AppChannels,
    ChannelWeights as ChannelWeights,
    ExpandBody,
    JsonlEventLogger,
    LoginBody,
    QueryEncoder as QueryEncoder,
    SearchBody,
    Searcher,
    SubmitBody,
    SubQuery,
    TextMeta as TextMeta,
    VectorChannel as VectorChannel,
    VisualWeights as VisualWeights,
    WordChannel as WordChannel,
    _AppRuntime,
    _build_runtime,
    _select_visual_mode,
    _candidate_rows,
    _format_item,
    _health_payload,
    _health_defaults,
    _request_defaults,
    _load_finalizing_fe_config as _load_finalizing_fe_config,
    _resolve_pure_visual_captions,
    _active_window_codes,
    _SearchCtx,
    redact_value as redact_value,
)
from text_meta import expand_subqueries, translate_hint

WEB_DIR = APP_ROOT / "web"


CACHE_HEADERS = {"Cache-Control": "public, max-age=604800, immutable"}
VI_DIACRITIC_RE = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹáàãéèíìóòõúùý]", re.IGNORECASE)


class WebFiles(StaticFiles):
    """Giao diện: trình duyệt phải hỏi lại server mỗi lần (ETag), để sửa web là thấy ngay."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _translate_slot_input(
    sub: SubQuery,
    dom_idx: int,
    body: SearchBody,
    reader: Any,
    warnings: list[str],
    *,
    pure_visual_captions: bool = False,
) -> tuple[dict[str, Any], bool]:
    raw = sub.text.strip()
    has_vi = bool(VI_DIACRITIC_RE.search(raw))
    if sub.lang == "en" and has_vi:
        msg = (
            f"Ô {dom_idx + 1} đang chọn EN nhưng chứa dấu tiếng Việt - "
            "hệ thống tự tách định danh người/STRUCT và dịch sang EN."
        )
        if msg not in warnings:
            warnings.append(msg)
    if sub.lang == "vi" or has_vi:
        tr = translate_hint(
            raw, mode=body.translate_mode, manual_en=sub.text_en.strip(), reader=reader,
            pure_visual_captions=pure_visual_captions,
        )
        degraded = bool(tr["translation_degraded"])
        if degraded:
            for w in tr["warnings"]:
                if w not in warnings:
                    warnings.append(w)
        splade_en = (tr.get("splade_text") or "").strip()
        return {
            "raw_vi": raw,
            "vi_text": tr.get("rewritten_vi") or raw,
            "siglip_en": (tr.get("siglip_text") or "").strip(),
            "splade_en": splade_en,
            "bm25_en": (tr.get("bm25_text") or "").strip(),
            "display_en": (tr.get("query_en") or splade_en or "").strip(),
            "provider": tr["provider_used"],
            "degraded": degraded,
        }, degraded
    return {
        "raw_vi": "",
        "vi_text": "",
        "siglip_en": raw,
        "splade_en": raw,
        "bm25_en": raw.lower(),
        "display_en": raw,
        "provider": "english_input",
        "degraded": False,
    }, False


def _extract_slot_struct_meta(
    raw_vi: str,
    body: SearchBody,
    rt: _AppRuntime,
    allowed: set[str] | None,
    readable_slots: list[str],
    win15_codes: list[str],
) -> tuple[list[int], dict[str, Any], list[str], dict[str, Any], bool]:
    if not raw_vi:
        return [], {}, [], {}, False
    if rt.text_meta is None:
        slots = dict(rt.eff_person_reader.slots(raw_vi) or {}) if rt.eff_person_reader is not None else {}
        return [], {}, [], slots, False
    place_idx: list[int] = []
    soft_applied = False
    if body.soft_place_filter and win15_codes and hasattr(rt.text_meta, "extract_soft_place_indices"):
        place_idx, _ = rt.text_meta.extract_soft_place_indices(raw_vi, win15_codes)
        soft_applied = bool(place_idx)
    part_fn = rt.text_meta.struct_part
    sig_p = inspect.signature(part_fn)
    accepts_pqw = "person_query_weight" in sig_p.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_p.parameters.values()
    )
    info = part_fn(raw_vi, allowed, person_query_weight=body.weights.person_query) if accepts_pqw else part_fn(raw_vi, allowed)
    for lbl in info.get("readable", []):
        if lbl not in readable_slots:
            readable_slots.append(lbl)
    return (
        place_idx,
        dict(info.get("rank") or {}),
        list(info.get("ids") or []),
        dict(info.get("slots") or {}),
        soft_applied,
    )


def _prepare_slots(
    rt: _AppRuntime,
    subs: list[SubQuery],
    body: SearchBody,
    allowed: set[str] | None,
    win15_codes: list[str],
) -> tuple[list[dict[str, Any]], list[str], bool, list[str], bool]:
    reader = getattr(rt.text_meta, "reader", None) if rt.text_meta is not None else rt.eff_person_reader
    prepared: list[dict[str, Any]] = []
    readable_slots: list[str] = []
    warnings: list[str] = []
    any_degraded = False
    soft_place_applied = False
    for idx, sub in enumerate(subs):
        dom_idx = sub.slot_index if sub.slot_index is not None else idx
        tr_meta, deg = _translate_slot_input(
            sub, dom_idx, body, reader, warnings, pure_visual_captions=rt.pure_visual_captions,
        )
        any_degraded = any_degraded or deg
        place_idx, s_rank, s_ids, s_slots, soft_hit = _extract_slot_struct_meta(
            tr_meta["raw_vi"], body, rt, allowed, readable_slots, win15_codes
        )
        soft_place_applied = soft_place_applied or soft_hit
        prepared.append({
            "slot_index": dom_idx,
            "raw_vi": tr_meta["raw_vi"],
            "vi_text": tr_meta["vi_text"],
            "en_text": tr_meta["siglip_en"],
            "text_en": tr_meta["siglip_en"],
            "text_vi": tr_meta["vi_text"],
            "splade_text": tr_meta["splade_en"],
            "bm25_text": tr_meta["bm25_en"],
            "display_en": tr_meta["display_en"],
            "weight": float(sub.weight),
            "lang": sub.lang,
            "provider_used": tr_meta["provider"],
            "translation_degraded": tr_meta["degraded"],
            "place_indices": place_idx,
            "struct_rank": s_rank,
            "struct_ids": s_ids,
            "struct_slots": s_slots,
        })
    return prepared, readable_slots, any_degraded, warnings, soft_place_applied


def _prepare_search(rt: _AppRuntime, body: SearchBody) -> _SearchCtx | dict[str, Any]:
    subs = [s for s in body.subs if s.enabled and s.text.strip()][:5]
    eff_channel = body.channel or rt.default_channel
    use_img, use_txt = eff_channel in ("img", "both"), eff_channel in ("txt", "both")
    if use_txt and not rt.any_text:
        raise HTTPException(400, "Server chưa nạp kênh Chữ nào (--struct-dir hoặc --text-index-dir).")
    if not subs:
        raise HTTPException(422, "Nhập ít nhất một ô câu tìm đang bật.")

    req_bid, vslot, active_rsets, rset, mode = _select_visual_mode(rt, body, use_img)
    subset = _candidate_rows(rt.index, body.candidates)
    if subset == []:
        return {
            "ms": 0.0, "visual_backend": req_bid, "visual_dim": vslot.dim, "region_method": body.region_method,
            "channel": eff_channel, "mode": mode,
            "region_set": rset if mode not in ("global", "nguoi") else None,
            "text": None, "results": [], "translation_degraded": False, "warnings": [],
            "hard_struct_filter": body.hard_struct_filter, "slot_diagnostics": [],
            "reranker": {"enabled": False, "mode": rt.reranker_mode, "top_n": 0, "moved_count": 0},
        }

    t0 = time.perf_counter()
    corpus_rows = subset if subset is not None else list(range(len(rt.index.frames)))
    allowed = set(body.candidates) if body.candidates is not None else None
    prepared, readable, any_degraded, warnings, soft_place = _prepare_slots(
        rt, subs, body, allowed, _active_window_codes(body, use_img, rset, mode, vslot, active_rsets)
    )
    if mode == "nguoi" and use_img and not any(sl["raw_vi"] or sl["vi_text"] for sl in prepared):
        raise HTTPException(422, "Mode Người cần ít nhất một ô tiếng Việt để tách thuộc tính người.")

    return _SearchCtx(
        body=body, eff_channel=eff_channel, use_img=use_img, use_txt=use_txt, mode=mode, rset=rset,
        subset=subset, corpus_rows=corpus_rows, corpus_ids=[rt.index.frames[r].image_id for r in corpus_rows], allowed=allowed,
        prepared=prepared, readable=readable, any_degraded=any_degraded, warnings=warnings,
        soft_place_applied=soft_place,
        want_person=use_img and rt.person_available and (mode == "nguoi" or (mode == "hybrid" and body.vis_weights.person > 0)),
        want_reg=use_img and (mode in ("regional", "fusion") or (mode == "hybrid" and rset is not None and body.vis_weights.region > 0)),
        want_glob=use_img and (mode in ("global", "fusion") or (mode == "hybrid" and body.vis_weights.global_ > 0)),
        t0=t0,
        active_backend_id=req_bid,
        active_searcher=vslot.searcher,
        active_dim=vslot.dim,
        active_region_sets=active_rsets,
        region_method=body.region_method,
    )


def _execute_search(rt: _AppRuntime, body: SearchBody) -> dict[str, Any]:
    """Chấm điểm từng kênh rồi xử lý truy vấn đơn hoặc theo thời gian."""
    ctx = _prepare_search(rt, body)
    if isinstance(ctx, dict):
        return ctx
    _compute_person_signals(rt, ctx)
    _run_visual_stage(rt, ctx)
    _run_text_stage(rt, ctx)
    if not _execute_temporal_stage(rt, ctx):
        _apply_hard_filters(rt, ctx)
        _run_reranker_stage(rt, ctx)
    resp = _build_search_response(rt, ctx)
    if rt.event_logger is not None:
        rt.event_logger.log(
            "search",
            {
                "visual_backend": ctx.active_backend_id, "visual_dim": ctx.active_dim, "region_method": ctx.region_method,
                "channel": ctx.eff_channel, "mode": ctx.mode if ctx.use_img else None,
                "combine": ctx.body.combine, "k": ctx.body.k,
                "candidates_count": len(body.candidates) if body.candidates is not None else None,
                "subs": [{"text": sl["raw_vi"] or sl["text_en"], "lang": sl["lang"], "weight": sl["weight"]} for sl in ctx.prepared],
                "temporal": resp["temporal"], "reranker": resp["reranker"],
                "top10_ids": [r["id"] for r in resp["results"][:10]],
                "result_count": len(resp["results"]), "warnings": resp["warnings"], "ms": resp["ms"],
            },
        )
    return resp


def _require_dres_client(rt: _AppRuntime) -> DresClient:
    c = rt.dres.get("client")
    if c is None:
        raise HTTPException(401, "Chưa đăng nhập DRES.")
    return c


def _dres_task_info(rt: _AppRuntime, c: DresClient, evaluation: str, task_id: str | None) -> dict | None:
    if not task_id:
        return None
    key = (evaluation, task_id)
    with rt.dres_lock:
        if key in rt.task_cache:
            return rt.task_cache[key]
    try:
        info = c.current_task(evaluation)
    except DresError:
        return None
    if info is not None:
        with rt.dres_lock:
            rt.task_cache[key] = info
    return info


def _guard_dres_kind(rt: _AppRuntime, evaluation: str, task_id: str, want: str) -> None:
    info = _dres_task_info(rt, _require_dres_client(rt), evaluation, task_id)
    if info and info["kind"] and info["kind"] != want:
        what = "câu trả lời chữ ở ô QA" if info["kind"] == "QA" else "ảnh (nút nộp dưới ảnh)"
        raise HTTPException(409, f"Task đang chạy ({info['name'] or info['kind']}) là {info['kind']}: cần nộp {what}.")


def _log_dres_state_transition(rt: _AppRuntime, evaluation: str, payload: dict[str, Any]) -> None:
    if rt.event_logger is None:
        return
    sig = (payload.get("status"), payload.get("task"), payload.get("kind"), payload.get("name"))
    with rt.dres_lock:
        if rt.last_dres_state.get(evaluation) == sig:
            return
        rt.last_dres_state[evaluation] = sig
    rt.event_logger.log("dres_state_change", {"evaluation": evaluation, **payload})


def _register_dres_routes(app: FastAPI, rt: _AppRuntime) -> None:
    @app.post("/api/dres/login")
    def dres_login(body: LoginBody):
        user = body.username.strip()
        c = DresClient()
        c.login(user, body.password)
        with rt.dres_lock:
            rt.dres["client"] = c
            rt.dres["user"] = user
            rt.task_cache.clear()
            rt.last_dres_state.clear()
        if rt.event_logger is not None:
            rt.event_logger.log("dres_login", {"username": user, "ok": True})
        return {"ok": True}

    @app.post("/api/dres/logout")
    def dres_logout():
        with rt.dres_lock:
            prev_user = rt.dres.pop("user", None)
            rt.dres.pop("client", None)
            rt.task_cache.clear()
            rt.last_dres_state.clear()
        if rt.event_logger is not None:
            rt.event_logger.log("dres_logout", {"username": prev_user})
        return {"ok": True}

    @app.get("/api/dres/evaluations")
    def dres_evaluations():
        return [{"id": e["id"], "name": e["name"]} for e in _require_dres_client(rt).evaluations() if e.get("status") == "ACTIVE"]

    @app.get("/api/dres/state")
    def dres_state(evaluation: str):
        c = _require_dres_client(rt)
        state = c.state(evaluation)
        hints: list[str] = []
        if rt.dres_hints_enabled:
            try:
                hints = c.visible_hints(evaluation, state)
            except DresError:
                hints = []
        info = _dres_task_info(rt, c, evaluation, state.get("taskId")) if state.get("taskStatus") == "RUNNING" else None
        out = {
            "status": state.get("taskStatus"), "task": state.get("taskId"),
            "template": state.get("taskTemplateId"), "timeLeft": state.get("timeLeft"),
            "hints": hints, "hints_enabled": rt.dres_hints_enabled,
            "kind": info and info["kind"], "name": info and info["name"],
        }
        _log_dres_state_transition(rt, evaluation, out)
        return out

    @app.post("/api/dres/submit")
    def dres_submit(body: SubmitBody):
        if body.image_id not in rt.index.by_id:
            raise HTTPException(400, "imageID không có trong dữ liệu.")
        _guard_dres_kind(rt, body.evaluation, body.task, "KIS")
        res = _require_dres_client(rt).submit(body.evaluation, body.task, body.image_id)
        if rt.event_logger is not None:
            rt.event_logger.log("dres_submit", {"evaluation": body.evaluation, "task": body.task, "image_id": body.image_id, "result": res}, fsync=True)
        return res

    @app.post("/api/dres/answer")
    def dres_answer(body: AnswerBody):
        _guard_dres_kind(rt, body.evaluation, body.task, "QA")
        res = submit_text(_require_dres_client(rt), body.evaluation, body.task, body.text)
        if rt.event_logger is not None:
            rt.event_logger.log("dres_answer", {"evaluation": body.evaluation, "task": body.task, "text": body.text, "result": res}, fsync=True)
        return res


def create_app(
    index: KeyframeIndex,
    searcher: Searcher,
    image_root: Path,
    thumb_dir: Path,
    region_sets: dict | None = None,
    *,
    channels: AppChannels | None = None,
    **channel_kwargs: Any,
) -> FastAPI:
    """Tạo FastAPI app FinalizingFE hợp nhất toàn bộ kênh, thanh trượt và Reranker 2 tầng."""
    unknown = set(channel_kwargs) - _ALLOWED_CHANNEL_KEYS
    if unknown:
        raise TypeError(f"Tham số kênh không hợp lệ: {sorted(unknown)}")
    merged: dict[str, Any] = {k: None for k in _ALLOWED_CHANNEL_KEYS}
    if channels:
        merged.update(channels)
    merged.update(channel_kwargs)
    rt = _build_runtime(index, searcher, image_root, thumb_dir, region_sets or {}, merged)
    defaults = _health_defaults(rt, _load_finalizing_fe_config())
    app = FastAPI(title="Keyframe search (FinalizingFE)", docs_url=None, redoc_url=None)

    @app.exception_handler(DresError)
    async def dres_error(_, exc: DresError):
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @app.get("/api/health")
    def health():
        return _health_payload(rt)

    @app.post("/api/expand")
    def api_expand(body: ExpandBody):
        out: dict[str, Any] = dict(expand_subqueries(
            body.query.strip(), min_count=body.min_count, max_count=body.max_count,
            translate_mode="lexicon_glossary" if rt.default_visual_backend == "text_only" else body.translate_mode,
            pure_visual_captions=rt.pure_visual_captions,
        ))
        out["variant"] = "FinalizingFE"
        if rt.event_logger is not None:
            rt.event_logger.log("expand", {"query": body.query.strip(), "subquery_count": len(out.get("subqueries") or [])})
        return out

    @app.post("/api/search")
    def search(body: SearchBody):
        if getattr(searcher, "backend_id", "") == "text_only":
            body = body.model_copy(update={"channel": "txt", "translate_mode": "lexicon_glossary"})
        return _execute_search(rt, _request_defaults(rt, body, defaults))

    @app.get("/api/neighbors")
    def neighbors(id: str, n: int = Query(default=4, ge=1, le=20)):
        if id not in rt.index.by_id:
            raise HTTPException(404, "Không có imageID này.")
        center = rt.index.by_id[id]
        return {"center": id, "items": [_format_item(k, offset=k.frame - center.frame) for k in rt.index.neighbors(id, n)]}

    @app.get("/api/hour/{hour}")
    def hour_frames(hour: int):
        if hour not in rt.index.by_hour:
            raise HTTPException(404, "Không có giờ này.")
        return {"hour": hour, "items": [_format_item(k) for k in rt.index.by_hour[hour]]}

    @app.get("/thumb/{image_id}.jpg")
    def thumb(image_id: str):
        path = rt.thumb_dir / f"{image_id}.jpg"
        k = rt.index.by_id.get(image_id)
        if k is None or not getattr(k, "has_image", True) or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg", headers=CACHE_HEADERS)

    @app.get("/image/{image_id}.jpg")
    def image(image_id: str):
        k = rt.index.by_id.get(image_id)
        if k is None or not getattr(k, "has_image", True) or not (rt.image_root / k.path).is_file():
            raise HTTPException(404)
        return FileResponse(rt.image_root / k.path, media_type="image/jpeg", headers=CACHE_HEADERS)

    _register_dres_routes(app, rt)
    app.mount("/", WebFiles(directory=WEB_DIR, html=True), name="web")
    return app


def _auto_discover_paths() -> tuple[Path | None, Path | None, Path | None]:
    struct_dir = INDEX_ASSETS / "struct_v2"
    csv_path = DATA_ROOT / "metadata" / "METADATA-ALL-LEXICON.csv"
    return (
        struct_dir if any(struct_dir.glob("STRUCT-BATCH*.jsonl")) else None,
        INDEX_ASSETS if (INDEX_ASSETS / "index_manifest_5000.json").is_file() else None,
        csv_path if csv_path.is_file() else None,
    )


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    return Path(raw) if raw else None


def _parse_server_args() -> argparse.Namespace:
    env_port_raw = os.environ.get("FINALIZING_FE_PORT", "").strip()
    default_port = int(env_port_raw) if env_port_raw.isdigit() else 8000
    default_log_dir = (
        Path("/kaggle/working/logs/finalizing_fe") if Path("/kaggle/working").is_dir() else APP_ROOT / "logs"
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-dir", default=_env_path("DS314_INDEX_DIR"), type=Path,
                    help="thư mục bộ embed chính (C-RADIOv4-H 1536D hoặc SigLIP2 1152D)")
    ap.add_argument("--explicit-vectors", action="store_true",
                    help="Nạp đúng các bộ vector đã khai báo")
    ap.add_argument("--extra-embed-dir", action="append", default=[], type=Path,
                    help="thư mục bộ embed bổ sung để chuyển backend trực tiếp trên FE (lặp lại nhiều lần nếu cần)")
    ap.add_argument("--image-root", default=_env_path("DS314_IMAGE_ROOT"), type=Path,
                    help="thư mục chứa Batch1, Batch2, Batch3 (mặc định DS314_IMAGE_ROOT)")
    ap.add_argument("--thumb-dir", type=Path, default=APP_ROOT / "cache" / "thumbs")
    ap.add_argument("--struct-dir", type=Path, default=_env_path("DS314_STRUCT_DIR"),
                    help="thư mục STRUCT-BATCH1..3.jsonl; bỏ trống sẽ tự dò DS314_STRUCT_DIR hoặc trong repo")
    ap.add_argument("--text-index-dir", type=Path, default=None,
                    help="thư mục index_assets (bm25, splade, bge, roster, manifest); mặc định data/index_assets")
    ap.add_argument("--person-dir", type=Path, default=_env_path("DS314_PERSON_DIR"),
                    help="thư mục dữ liệu nhánh người (emb/img_full.npy + people_v1/roster/); bỏ trống vẫn dùng roster.jsonl trong index_assets")
    ap.add_argument("--extra-person-dir", action="append", default=[], type=Path,
                    help="thư mục emb crop người bổ sung (ví dụ 1152D khi --person-dir chính là 1536D)")
    ap.add_argument("--hoi-sg-dir", type=Path, default=_env_path("DS314_HOI_SG_DIR"),
                    help="thư mục HOI-SG-*.jsonl; bỏ trống sẽ tự dò hoặc chạy không cần HOI-SG")
    ap.add_argument("--refined-captions", type=Path, default=_env_path("DS314_REFINED_CAPTIONS"),
                    help="tệp JSONL/CSV refined_description cho Stage2Reranker; bỏ trống sẽ tự dò refined_all_5000")
    ap.add_argument("--pure-visual-captions", action="store_true", default=None,
                    help="bật chế độ pure_visual_captions cho dịch thuật ngữ người (mặc định tự đọc manifest/config)")
    ap.add_argument("--reranker", choices=("auto", "fine_grained", "neural", "off"), default="auto",
                    help="chế độ Reranker tầng 2 (mặc định auto: dùng BGE-Reranker-v2-m3 nếu sẵn sàng hoặc fine_grained_v2)")
    ap.add_argument("--no-splade", action="store_true", help="bỏ qua SPLADE dù có file")
    ap.add_argument(
        "--bge-device",
        choices=("auto", "cpu", "cuda"),
        default=os.environ.get("BGE_DEVICE", "auto"),
        help="thiết bị cho BGE-M3; auto tự dùng CPU nếu GPU <= 5.5 GB VRAM",
    )
    ap.add_argument(
        "--enable-dres-hints",
        action="store_true",
        default=os.environ.get("DS314_DRES_PULL_HINTS", "").strip() == "1",
        help="bật lại tự kéo gợi ý DRES (mặc định tắt để tránh lệch flow nhập đề tay)",
    )
    ap.add_argument("--log-dir", type=Path, default=_env_path("DS314_LOG_DIR") or default_log_dir,
                    help="thư mục lưu event log JSONL (mặc định /kaggle/working/logs/finalizing_fe hoặc app/logs)")
    ap.add_argument("--no-log", action="store_true", help="tắt ghi log JSONL")
    ap.add_argument("--host", type=str, default="127.0.0.1", help="địa chỉ bind TCP (mặc định 127.0.0.1)")
    ap.add_argument("--port", type=int, default=default_port)
    ap.add_argument("--no-keep-warm", action="store_true", help="tắt luồng giữ GPU luôn sẵn sàng (tiết kiệm pin)")
    args = ap.parse_args()
    if args.embed_dir is None:
        ap.error("Thiếu --embed-dir (hoặc đặt biến môi trường DS314_INDEX_DIR).")
    if args.image_root is None:
        ap.error("Thiếu --image-root (hoặc đặt biến môi trường DS314_IMAGE_ROOT).")
    return args


class _MetadataPaths(NamedTuple):
    struct: Path | None
    text_index: Path | None
    csv: Path | None
    hoi_sg: Path | None


def _resolve_metadata_paths(args: argparse.Namespace) -> _MetadataPaths:
    auto_struct, auto_text, auto_csv = _auto_discover_paths()
    struct_dir = args.struct_dir or auto_struct
    text_index_dir = args.text_index_dir or auto_text
    csv_path = auto_csv
    if csv_path is None and struct_dir is not None:
        cand_csv = Path(struct_dir) / "METADATA-ALL-LEXICON.csv"
        if cand_csv.is_file():
            csv_path = cand_csv
    hoi_sg_dir = args.hoi_sg_dir
    if hoi_sg_dir is None and any((INDEX_ASSETS / "hoi_sg").glob("HOI-SG-*.jsonl")):
        hoi_sg_dir = INDEX_ASSETS / "hoi_sg"
    return _MetadataPaths(struct_dir, text_index_dir, csv_path, hoi_sg_dir)


def _find_refined_captions(override: Path | None, text_index_dir: Path | None) -> Path | None:
    if override is not None:
        return override
    filenames = (
        "captions_all_batches_ban_moi.csv", "refined_all_5000.jsonl",
        "refined_captions_5000.jsonl", "refined_all_5000.csv",
    )
    for base in (text_index_dir, INDEX_ASSETS):
        if base is not None:
            for name in filenames:
                if (base / name).is_file():
                    return base / name
    return None


def _load_query_channels(args: argparse.Namespace, index: KeyframeIndex, paths: _MetadataPaths):
    struct_dir, text_index_dir, csv_path, hoi_sg_dir = paths
    text_meta = None
    if struct_dir:
        import regions
        from text_meta import TextMetaChannel

        text_meta = TextMetaChannel(struct_dir, regions.WINDOW_NAMES)
        lost = [k.image_id for k in index.frames if k.image_id not in text_meta.ids]
        suffix = f", {len(lost)} keyframe không có dòng STRUCT (ví dụ {lost[0]})" if lost else ""
        print(f"Nạp STRUCT v0.11: {len(text_meta.ids)} ảnh{suffix}.", flush=True)
    else:
        print("Không có --struct-dir: tắt nguồn STRUCT.", flush=True)

    ta = _load_text_assets(text_index_dir, args.bge_device, args.no_splade)
    extra_person_dirs = args.extra_person_dir
    if not args.explicit_vectors:
        extra_person_dirs = _resolve_extra_person_dirs(args.person_dir, extra_person_dirs, embed_dir=args.embed_dir)
    person_index = person_reader = None
    if args.person_dir or extra_person_dirs or ta["roster"] is not None:
        from query_vi import QueryReader  # type: ignore[import-not-found]

        from person_channel import PersonChannel

        try:
            person_index = PersonChannel(
                args.person_dir, index.frames, roster_path=ta["roster"], profiles_path=ta["profiles"],
                extra_person_dirs=extra_person_dirs,
            )
            person_reader = text_meta.reader if text_meta is not None else QueryReader()
            dims_s = ", ".join(f"{d}D" for d in person_index.available_crop_dims()) or "roster"
            print(f"  Kênh Người sẵn sàng ({person_index.mode} [{dims_s}]): {len(person_index.roster.items)} frame.", flush=True)
        except Exception as exc:
            print(f"  Kênh Người chưa nạp được ({exc}); chạy chế độ Toàn khung/Vùng/Gộp.", flush=True)

    refined_captions_path = _find_refined_captions(args.refined_captions, text_index_dir)
    reranker = Stage2Reranker(
        struct_dir=struct_dir,
        roster_path=ta["roster"],
        profiles_path=ta["profiles"],
        csv_path=csv_path,
        hoi_sg_dir=hoi_sg_dir,
        refined_captions_path=refined_captions_path,
        mode=args.reranker,
        device=args.bge_device,
    )
    print(f"  Reranker 2-Stage ({reranker.active_mode}): {len(reranker.evidence)} frame chứng cứ, HOI-SG={reranker.hoi_store.frame_count}.", flush=True)
    return text_meta, ta, person_index, person_reader, reranker


def main() -> None:
    args = _parse_server_args()
    import socket

    import uvicorn

    from siglip_search import TextSearcher

    if args.host in ("127.0.0.1", "0.0.0.0", "localhost"):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", args.port)) == 0:
                raise SystemExit(
                    f"Cổng {args.port} đang có chương trình khác dùng (có thể là server cũ chưa tắt). "
                    f"Tắt nó hoặc chạy thêm --port {args.port + 1}."
                )

    paths = _resolve_metadata_paths(args)
    text_index_dir = paths.text_index
    vis_spec, index, region_vectors, region_sets = _resolve_and_load_visual(args.embed_dir)
    missing = [k.path for k in index.frames if not (args.image_root / k.path).exists()]
    if missing:
        raise SystemExit(f"Thiếu {len(missing)} ảnh, ví dụ {missing[0]}. Kiểm tra --image-root.")

    text_meta, ta, person_index, person_reader, reranker = _load_query_channels(args, index, paths)
    print(f"{len(index.frames)} keyframe ({vis_spec['backend_id']} {vis_spec['dim']}D). Tạo thumbnail...", flush=True)
    print(f"Tạo mới {build_thumbnails(index, args.image_root, args.thumb_dir)} thumbnail. Nạp text encoder {vis_spec['text_model']}...", flush=True)
    searcher = TextSearcher(
        index.vectors,
        region_vectors,
        model_id=vis_spec["text_model"],
        revision=vis_spec["text_revision"],
        backend_id=vis_spec["backend_id"],
        canonicalize_punct=vis_spec["canonicalize_punct"],
    )
    extra_visual = {}
    if args.extra_embed_dir or not args.explicit_vectors:
        extra_visual = _load_extra_visual_backends(
            vis_spec, index, args.extra_embed_dir, args.embed_dir, TextSearcher
        )
    if not args.no_keep_warm:
        searcher.keep_warm()
    event_logger = None if args.no_log else JsonlEventLogger(args.log_dir)
    events_path = (text_index_dir / "events.jsonl") if (text_index_dir and (text_index_dir / "events.jsonl").is_file()) else None
    eff_pure_visual = _resolve_pure_visual_captions(args.pure_visual_captions, text_index_dir)
    if event_logger is not None:
        event_logger.log(
            "server_start",
            {
                "host": args.host, "port": args.port, "frames": len(index.frames),
                "visual_backend": vis_spec["backend_id"], "visual_dim": int(vis_spec["dim"]),
                "visual_backends": [vis_spec["backend_id"], *extra_visual.keys()],
                "person_crop_dims": person_index.available_crop_dims() if person_index is not None else [],
                "reranker_mode": reranker.active_mode, "hoi_sg_frames": reranker.hoi_store.frame_count,
                "refined_captions_loaded": int(reranker.refined_captions_loaded),
                "pure_visual_captions": eff_pure_visual,
                "dres_hints_enabled": bool(args.enable_dres_hints), "log_dir": str(args.log_dir),
            },
        )
    print(f"Sẵn sàng: http://{args.host}:{args.port}", flush=True)
    app = create_app(
        index,
        searcher,
        args.image_root,
        args.thumb_dir,
        region_sets,
        text_meta=text_meta,
        bm25_index=ta["bm25"],
        splade_index=ta["splade"],
        bge_index=ta["bge"],
        bge_encoder=ta["bge_encoder"],
        person_index=person_index,
        person_reader=person_reader,
        reranker=reranker,
        extra_visual_backends=extra_visual or None,
        dres_hints_enabled=bool(args.enable_dres_hints),
        pure_visual_captions=eff_pure_visual,
        event_logger=event_logger,
        events_path=events_path,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
