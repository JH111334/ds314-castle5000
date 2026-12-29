"""Xếp hạng lại theo bằng chứng của từng khung hình và truy vấn."""

from __future__ import annotations

import csv
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from query_types import PreparedSlot
from hoi_graph import (
    _PA_NEAR,
    FrameHoiSg as FrameHoiSg,
    HoiEdge as HoiEdge,
    HoiPersonNode as HoiPersonNode,
    HoiSgStore,
    QueryHoiSpec,
    QueryPersonConstraint as QueryPersonConstraint,
    _en_tokens,
    _extract_cues_from_text as _extract_cues_from_text,
    _flatten_outfit_tokens,
    _load_profile_maps,
    _match_person_attrs,
    _minmax,
    _normalize_outfit_dict,
    extract_query_hoi,
)

RERANKER_MODEL_ID = "BAAI/bge-reranker-v2-m3"
RERANKER_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


@dataclass(frozen=True)
class FrameEvidence:
    """Chứng cứ văn bản, thuộc tính 12 người và HOI-SG phục vụ Stage-2 Reranker."""

    image_id: str
    doc_text: str
    tokens_en: frozenset[str]
    bigrams_en: frozenset[tuple[str, str]]
    person_count: int
    places: frozenset[str]
    objects_by_zone: frozenset[tuple[str, str]]
    object_ids: frozenset[str]
    fridge_open: bool
    fridge_notes: int
    person_ids: frozenset[int]
    person_outfits: tuple[dict[str, Any], ...] = ()


def _load_refined_caption_map(refined_path: Path | None) -> dict[str, str]:
    """Nạp bảng ánh xạ caption theo imageID từ tệp .jsonl hoặc .csv (ưu tiên captioning_vi/refined_description)."""
    if refined_path is None or not Path(refined_path).is_file():
        return {}
    path = Path(refined_path)
    out: dict[str, str] = {}
    if path.suffix.lower() == ".csv":
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                iid = str(row.get("imageID") or row.get("image_id") or "").strip()
                cap = str(row.get("captioning_vi") or row.get("refined_description") or row.get("description") or "").strip()
                if iid and cap:
                    out[iid] = cap
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        iid = str(row.get("imageID") or row.get("image_id") or "").strip()
        cap = str(row.get("captioning_vi") or row.get("refined_description") or row.get("description") or "").strip()
        if iid and cap:
            out[iid] = cap
    return out


class Stage2Reranker:
    """Bộ tái xếp hạng tầng 2 an toàn VRAM, hỗ trợ Cross-Encoder BGE-v2-m3, Fine-Grained v2 và HOI-SG."""

    def __init__(
        self,
        *,
        struct_dir: Path | None = None,
        roster_path: Path | None = None,
        profiles_path: Path | None = None,
        csv_path: Path | None = None,
        hoi_sg_dir: Path | None = None,
        refined_captions_path: Path | None = None,
        mode: str = "auto",
        device: str = "auto",
        max_length: int = 384,
        batch_size: int = 8,
    ) -> None:
        self.requested_mode = mode
        self.max_length = max_length
        self.batch_size = batch_size
        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self.evidence: dict[str, FrameEvidence] = {}
        self.hoi_store: HoiSgStore = HoiSgStore.load(hoi_sg_dir)
        self.refined_captions_loaded: int = 0
        self.warning: str = ""

        self._load_evidence(
            struct_dir=struct_dir,
            roster_path=roster_path,
            profiles_path=profiles_path,
            csv_path=csv_path,
            refined_captions_path=refined_captions_path,
        )

        if mode == "off":
            self.active_mode = "off"
            self.neural_available = False
        elif mode == "neural":
            self.neural_available = self._try_load_neural(device=device, allow_download=True)
            self.active_mode = self._resolve_active_mode()
        elif mode == "auto":
            want_neural = os.environ.get("ENABLE_NEURAL_RERANKER", "0").strip() == "1"
            self.neural_available = self._try_load_neural(device=device, allow_download=want_neural)
            self.active_mode = self._resolve_active_mode()
        else:
            self.neural_available = False
            self.active_mode = self._resolve_active_mode()

    def _resolve_active_mode(self) -> str:
        suffix = "+hoi_sg" if self.hoi_store.frame_count > 0 else ""
        base = "neural_bge_v2_m3+fine_grained" if self.neural_available else "fine_grained_v2"
        return f"{base}{suffix}"

    @property
    def enabled(self) -> bool:
        return self.active_mode != "off" and (bool(self.evidence) or self.hoi_store.frame_count > 0)

    def _try_load_neural(self, *, device: str = "auto", allow_download: bool = False) -> bool:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            eff_dev = device
            if eff_dev == "auto":
                if torch.cuda.is_available():
                    gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                    eff_dev = "cuda" if gb > 6.5 else "cpu"
                else:
                    eff_dev = "cpu"
            dtype = torch.float16 if eff_dev == "cuda" else torch.float32
            tok = AutoTokenizer.from_pretrained(
                RERANKER_MODEL_ID, revision=RERANKER_REVISION, local_files_only=not allow_download
            )
            mod = AutoModelForSequenceClassification.from_pretrained(
                RERANKER_MODEL_ID, revision=RERANKER_REVISION, local_files_only=not allow_download, dtype=dtype,
            ).to(eff_dev).eval()
            self._tokenizer, self._model, self._device = tok, mod, eff_dev
            return True
        except Exception as exc:
            self.warning = f"BGE-Reranker-v2-m3 chưa nạp local ({str(exc).splitlines()[0][:120]}); dùng Stage-2 fine_grained_v2."
            return False

    def _collect_csv_texts(
        self,
        csv_path: Path | None,
        caption_texts: dict[str, str],
        test_card_ids: set[str] | None = None,
    ) -> None:
        if csv_path is None or not Path(csv_path).is_file():
            return
        with open(csv_path, encoding="utf-8-sig", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                iid = str(row.get("imageID") or row.get("image_id") or "").strip()
                if test_card_ids is not None and iid in test_card_ids:
                    continue
                cap = str(
                    row.get("captioning_vi")
                    or row.get("refined_description")
                    or row.get("description")
                    or row.get("captions")
                    or row.get("caption")
                    or ""
                ).strip()
                if iid and cap:
                    if "smpte color bar test card" in cap.lower() and test_card_ids is not None:
                        test_card_ids.add(iid)
                        continue
                    caption_texts[iid] = cap

    def _collect_struct_record(
        self,
        rec: dict[str, Any],
        raw_texts: dict[str, list[str]],
        raw_meta: dict[str, dict[str, Any]],
        test_card_ids: set[str] | None = None,
    ) -> None:
        scene = rec.get("scene") or {}
        iid = str(rec.get("imageID") or "").strip()
        if bool(scene.get("test_card")):
            if test_card_ids is not None and iid:
                test_card_ids.add(iid)
            return
        if not iid:
            return
        parts: list[str] = [str(rec[k]) for k in ("meta_sentence", "labels_text") if rec.get(k)]
        ppl = rec.get("people") or {}
        pids: set[int] = set()
        outfits: list[dict[str, Any]] = []
        for it in ppl.get("items") or []:
            if not isinstance(it, dict) or it.get("duplicate"):
                continue
            pid, pp = it.get("person"), float(it.get("person_p") or 0.0)
            if pid is not None and pp >= 0.70:
                pids.add(int(pid))
                parts.append(f"person_{int(pid)}")
                if int(pid) == 1 and pp >= 0.75:
                    parts.append("teacher linh")
            norm_o = _normalize_outfit_dict(it.get("outfit") or {})
            if norm_o:
                parts.extend(_flatten_outfit_tokens(norm_o))
                outfits.append(norm_o)
        raw_texts.setdefault(iid, []).extend(parts)
        objs = rec.get("objects") or []
        obj_ids = {str(o.get("id") or "") for o in objs if o.get("id")}
        obj_zones = {
            (str(o.get("id") or ""), str(o.get("zone") or ""))
            for o in objs
            if o.get("id") and o.get("zone") and not (bool(o.get("in_person_bbox")) and o.get("zone") == "living_room")
        }
        raw_meta[iid] = {
            "count": int(ppl.get("count") or 0),
            "places": frozenset((ppl.get("by_place") or {}).keys()),
            "obj_zones": frozenset(obj_zones),
            "obj_ids": frozenset(obj_ids),
            "fridge_open": bool(scene.get("fridge_open")),
            "fridge_notes": int((scene.get("fridge_notes") or {}).get("count") or 0),
            "pids": pids,
            "outfits": outfits,
        }

    @staticmethod
    def _add_roster_people(items, meta, texts, cls_map, pid_map):
        had_outfits = bool(meta["outfits"])
        for it in items:
            pid, cls_id, pc = it.get("person"), it.get("cls"), float(it.get("p_cal") or 0.0)
            if pid and pc > 0:
                meta["pids"].add(int(pid))
                texts.append(f"person_{int(pid)}")
            if not had_outfits:
                prof = cls_map.get(int(cls_id)) if cls_id else None
                if prof is None and pid and pc >= 0.70:
                    prof = pid_map.get(int(pid))
                if prof:
                    meta["outfits"].append(prof)
                    texts.extend(_flatten_outfit_tokens(prof))

    def _collect_roster_evidence(
        self,
        roster_path: Path | None,
        raw_texts: dict[str, list[str]],
        raw_meta: dict[str, dict[str, Any]],
        profile_maps: tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]],
        test_card_ids: set[str] | None = None,
    ) -> None:
        if roster_path is None or not Path(roster_path).is_file():
            return
        cls_map, pid_map = profile_maps
        with open(roster_path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                iid = str(r.get("imageID") or "").strip()
                if not iid or (test_card_ids is not None and iid in test_card_ids):
                    continue
                meta = raw_meta.setdefault(
                    iid,
                    {"count": len(r.get("items") or []), "places": frozenset(), "obj_zones": frozenset(), "obj_ids": frozenset(), "fridge_open": False, "fridge_notes": 0, "pids": set(), "outfits": []},
                )
                self._add_roster_people(r.get("items") or [], meta, raw_texts.setdefault(iid, []), cls_map, pid_map)

    def _merge_evidence_doc(
        self,
        iid: str,
        caption_texts: dict[str, str],
        raw_texts: dict[str, list[str]],
        meta: dict[str, Any],
        *,
        is_refined: bool = False,
    ) -> None:
        ordered_parts: list[str] = []
        if cap := caption_texts.get(iid):
            ordered_parts.append(cap)
        hoi = self.hoi_store.frames.get(iid)
        if hoi is not None and hoi.summary_en:
            ordered_parts.append(hoi.summary_en[:600] if is_refined else hoi.summary_en)
        ordered_parts.extend(raw_texts.get(iid, ()))
        doc = " ".join(ordered_parts).strip()
        if is_refined and len(doc) > 1450:
            doc = doc[:1450].rsplit(" ", 1)[0].strip()
        toks = _en_tokens(doc)
        self.evidence[iid] = FrameEvidence(
            image_id=iid, doc_text=doc, tokens_en=frozenset(toks),
            bigrams_en=frozenset((toks[i], toks[i + 1]) for i in range(len(toks) - 1)),
            person_count=int(meta.get("count", 0)), places=frozenset(meta.get("places", ())),
            objects_by_zone=frozenset(meta.get("obj_zones", ())), object_ids=frozenset(meta.get("obj_ids", ())),
            fridge_open=bool(meta.get("fridge_open", False)), fridge_notes=int(meta.get("fridge_notes", 0)),
            person_ids=frozenset(meta.get("pids", ())), person_outfits=tuple(meta.get("outfits", ())),
        )

    def _load_evidence(
        self,
        *,
        struct_dir: Path | None,
        roster_path: Path | None,
        profiles_path: Path | None,
        csv_path: Path | None,
        refined_captions_path: Path | None = None,
    ) -> None:
        profile_maps = _load_profile_maps(profiles_path)
        caption_texts: dict[str, str] = {}
        raw_texts: dict[str, list[str]] = {}
        raw_meta: dict[str, dict[str, Any]] = {}
        struct_test_cards: set[str] = set()
        files = sorted(Path(struct_dir).glob("STRUCT-BATCH*.jsonl")) if (struct_dir is not None and Path(struct_dir).is_dir()) else []
        for fp in files:
            with open(fp, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        self._collect_struct_record(json.loads(line), raw_texts, raw_meta, struct_test_cards)
        self._collect_csv_texts(csv_path, caption_texts, struct_test_cards)
        self._collect_roster_evidence(roster_path, raw_texts, raw_meta, profile_maps, struct_test_cards)
        refined_map = _load_refined_caption_map(refined_captions_path)
        refined_ids: set[str] = set()
        for iid, cap in refined_map.items():
            if iid not in struct_test_cards:
                caption_texts[iid] = cap
                refined_ids.add(iid)
        self.refined_captions_loaded = len(refined_ids)
        for tc_id in struct_test_cards:
            caption_texts.pop(tc_id, None)
            raw_texts.pop(tc_id, None)
            raw_meta.pop(tc_id, None)
        for iid in (set(caption_texts) | set(raw_texts) | set(raw_meta) | set(self.hoi_store.frames)) - struct_test_cards:
            self._merge_evidence_doc(iid, caption_texts, raw_texts, raw_meta.get(iid, {}), is_refined=(iid in refined_ids))

    def _neural_scores(self, query: str, docs: list[str]) -> np.ndarray | None:
        if not self.neural_available or self._model is None or self._tokenizer is None:
            return None
        import torch

        scores: list[float] = []
        with self._lock, torch.inference_mode():
            for i in range(0, len(docs), self.batch_size):
                batch_docs = [d[:1500] or "empty frame" for d in docs[i : i + self.batch_size]]
                enc = self._tokenizer(
                    [[query, d] for d in batch_docs],
                    padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
                ).to(self._device)
                logits = self._model(**enc).logits.view(-1).float()
                scores.extend(logits.detach().cpu().tolist())
        return np.asarray(scores, dtype=np.float64)

    def _extract_query_signals(self, prepared_slots: list[PreparedSlot]) -> dict[str, Any]:
        q_tok_set: set[str] = set()
        q_bigrams: set[tuple[str, str]] = set()
        req_persons: list[dict[str, Any]] = []
        req_places: set[str] = set()
        req_objects: list[tuple[str, str | None, int | None]] = []
        req_fridge, req_notes, req_count = False, None, None
        for sl in prepared_slots:
            vi_toks = _en_tokens(str(sl.get("raw_vi") or sl.get("text_vi") or ""))
            en_toks = _en_tokens(str(sl.get("display_en") or sl.get("splade_text") or sl.get("text_en") or ""))
            q_tok_set.update(vi_toks)
            q_tok_set.update(en_toks)
            q_bigrams.update((vi_toks[idx], vi_toks[idx + 1]) for idx in range(len(vi_toks) - 1))
            q_bigrams.update((en_toks[idx], en_toks[idx + 1]) for idx in range(len(en_toks) - 1))
            ss = sl.get("struct_slots") or {}
            req_persons.extend(p for p in ss.get("persons") or [] if isinstance(p, dict) and any(p.values()))
            req_places.update(ss.get("places") or ss.get("places_any") or [])
            req_objects.extend(ss.get("objects") or [])
            req_fridge = req_fridge or bool(ss.get("fridge"))
            if ss.get("notes") is not None:
                req_notes = int(ss["notes"])
            if ss.get("count") is not None:
                req_count = int(ss["count"])
        return {
            "toks": q_tok_set, "bigrams": q_bigrams, "persons": req_persons,
            "places": req_places, "objects": req_objects,
            "fridge": req_fridge, "notes": req_notes, "count": req_count,
            "hoi": extract_query_hoi(prepared_slots),
        }

    def _score_lex_struct(self, ev: FrameEvidence | None, q: dict[str, Any]) -> float:
        if ev is None:
            return 0.0
        ls = 0.0
        if q["toks"]:
            ls += len(q["toks"] & ev.tokens_en) / max(1, len(q["toks"]))
        if q["bigrams"]:
            ls += 1.5 * (len(q["bigrams"] & ev.bigrams_en) / max(1, len(q["bigrams"])))
        if q["places"]:
            ls += 0.8 * (len(q["places"] & ev.places) / len(q["places"]))
        for oid, zone, _ in q["objects"]:
            ls += 1.0 if (zone and (oid, zone) in ev.objects_by_zone) else (0.5 if oid in ev.object_ids else 0.0)
        if q["fridge"] and ev.fridge_open:
            ls += 0.8 + (0.6 if q["notes"] is not None and ev.fridge_notes == q["notes"] else 0.0)
        if q["count"] is not None:
            gap = abs(ev.person_count - q["count"])
            ls += 0.7 if gap == 0 else (0.2 if gap == 1 else -0.3)
        return ls

    def _score_person_align(self, ev: FrameEvidence | None, base: float, req_persons: list[dict[str, Any]]) -> float:
        if ev is None or not req_persons:
            return base
        for rp in req_persons:
            want_pid = rp.get("person")
            if want_pid:
                base += 2.0 if int(want_pid) in ev.person_ids else (-0.75 if ev.person_ids else 0.0)
        if ev.person_outfits:
            mat = np.asarray(
                [[_match_person_attrs(rp, o, _PA_NEAR) for o in ev.person_outfits] for rp in req_persons],
                dtype=np.float64,
            )
            for _ in range(min(len(req_persons), len(ev.person_outfits))):
                qi, pi = np.unravel_index(np.argmax(mat), mat.shape)
                val = float(mat[qi, pi])
                if val <= 0.0:
                    break
                base += 1.2 * val
                mat[qi, :] = -np.inf
                mat[:, pi] = -np.inf
        return base

    def _compute_fine_grained_components(
        self,
        pool: list[str],
        q: dict[str, Any],
        per_slot_ranks: dict[str, list[int]] | None,
        person_scores_by_id: dict[str, float] | None,
        vis_scores_by_id: dict[str, float] | None,
        bge_scores_by_id: dict[str, float] | None,
    ) -> tuple[np.ndarray, list[str]]:
        slot_cons_raw, person_align_raw, hoi_raw, lex_struct_raw, metric_raw, docs = [], [], [], [], [], []
        q_hoi: QueryHoiSpec = q["hoi"]
        use_hoi = self.hoi_store.frame_count > 0 and q_hoi.has_signal
        for iid in pool:
            ev = self.evidence.get(iid)
            docs.append(ev.doc_text if ev is not None else iid)
            sr = (per_slot_ranks or {}).get(iid)
            mrrs = [1.0 / (10.0 + max(1, int(r))) for r in sr] if (sr and len(sr) > 1) else []
            slot_cons_raw.append(float(np.mean(mrrs) + 0.6 * min(mrrs)) if mrrs else 0.0)
            person_align_raw.append(self._score_person_align(ev, float((person_scores_by_id or {}).get(iid, 0.0)), q["persons"]))
            hoi_raw.append(self.hoi_store.score_frame(iid, q_hoi) if use_hoi else 0.0)
            lex_struct_raw.append(self._score_lex_struct(ev, q))
            metric_raw.append(float((vis_scores_by_id or {}).get(iid, 0.0)) + 0.5 * float((bge_scores_by_id or {}).get(iid, 0.0)))
        has_rich_hoi = use_hoi and any(v != 0.0 for v in hoi_raw) and bool(
            q_hoi.activities or q_hoi.held_objects or q_hoi.human_relations
            or q_hoi.facings or (q_hoi.postures - {"standing"})
        )
        if has_rich_hoi:
            fg = (
                0.25 * _minmax(slot_cons_raw) + 0.25 * _minmax(person_align_raw)
                + 0.25 * _minmax(hoi_raw) + 0.15 * _minmax(lex_struct_raw) + 0.10 * _minmax(metric_raw)
            )
        elif use_hoi and any(v != 0.0 for v in hoi_raw):
            fg = (
                0.28 * _minmax(slot_cons_raw) + 0.30 * _minmax(person_align_raw)
                + 0.10 * _minmax(hoi_raw) + 0.18 * _minmax(lex_struct_raw) + 0.14 * _minmax(metric_raw)
            )
        else:
            fg = 0.30 * _minmax(slot_cons_raw) + 0.35 * _minmax(person_align_raw) + 0.20 * _minmax(lex_struct_raw) + 0.15 * _minmax(metric_raw)
        return fg, docs

    def score_single_slot(self, pool: list[str], slot: PreparedSlot) -> dict[str, float]:
        """Chấm điểm HOI-SG + person + lex cho một ô sự kiện trước khi ghép cặp thời gian."""
        if not pool or not self.enabled:
            return {}
        q = self._extract_query_signals([slot])
        q_hoi: QueryHoiSpec = q["hoi"]
        use_hoi = self.hoi_store.frame_count > 0 and q_hoi.has_signal
        out: dict[str, float] = {}
        for iid in pool:
            ev = self.evidence.get(iid)
            sc = 0.45 * self._score_person_align(ev, 0.0, q["persons"]) + 0.35 * self._score_lex_struct(ev, q)
            if use_hoi:
                sc += 0.90 * self.hoi_store.score_frame(iid, q_hoi)
            out[iid] = float(sc)
        return out

    def rerank(
        self,
        *,
        candidate_ids: list[str],
        stage1_scores: dict[str, float] | None,
        prepared_slots: list[PreparedSlot],
        per_slot_ranks: dict[str, list[int]] | None = None,
        person_scores_by_id: dict[str, float] | None = None,
        vis_scores_by_id: dict[str, float] | None = None,
        bge_scores_by_id: dict[str, float] | None = None,
        top_n: int = 50,
        alpha: float = 0.35,
    ) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, Any]]:
        """Tái xếp hạng Top-N ứng viên từ Stage 1 và giữ nguyên phần đuôi > Top-N."""
        if not candidate_ids or self.active_mode == "off" or alpha <= 0.0:
            return candidate_ids, {}, {"enabled": False, "mode": self.active_mode, "top_n": 0, "moved_count": 0}
        if not self.evidence and self.hoi_store.frame_count == 0 and not person_scores_by_id and not per_slot_ranks:
            return candidate_ids, {}, {"enabled": False, "mode": "no_evidence", "top_n": 0, "moved_count": 0}

        n_pool = min(max(2, int(top_n)), len(candidate_ids))
        pool = list(candidate_ids[:n_pool])
        s1_norm = _minmax([float(stage1_scores.get(iid, n_pool - i)) if stage1_scores else float(n_pool - i) for i, iid in enumerate(pool)])
        fg_score, docs_for_neural = self._compute_fine_grained_components(
            pool, self._extract_query_signals(prepared_slots), per_slot_ranks, person_scores_by_id, vis_scores_by_id, bge_scores_by_id,
        )
        if float(fg_score.max() - fg_score.min()) <= 1e-9 and not self.neural_available:
            return candidate_ids, {}, {"enabled": False, "mode": "no_signal", "top_n": n_pool, "moved_count": 0}
        if self.neural_available:
            joined_q = " ; ".join(str(sl.get("text_vi") or sl.get("display_en") or sl.get("text_en") or "") for sl in prepared_slots)
            ce = self._neural_scores(joined_q, docs_for_neural)
            if ce is not None and len(ce) == len(pool):
                fg_score = 0.65 * _minmax(ce.tolist()) + 0.35 * _minmax(fg_score.tolist())

        eff_alpha = min(1.0, max(0.0, float(alpha)))
        blended = (1.0 - eff_alpha) * s1_norm + eff_alpha * _minmax(fg_score.tolist())
        indexed = sorted(enumerate(pool), key=lambda item: (-float(blended[item[0]]), item[0]))
        info_by_id = {
            iid: {"stage1_rank": old_idx + 1, "stage2_rank": new_idx, "rank_delta": (old_idx + 1) - new_idx, "stage2_score": round(float(blended[old_idx]), 4)}
            for new_idx, (old_idx, iid) in enumerate(indexed, start=1)
        }
        moved = sum(1 for v in info_by_id.values() if v["rank_delta"] != 0)
        return [iid for _, iid in indexed] + list(candidate_ids[n_pool:]), info_by_id, {
            "enabled": True, "mode": self.active_mode, "top_n": n_pool, "alpha": round(eff_alpha, 2),
            "moved_count": moved, "hoi_sg_frames": self.hoi_store.frame_count,
        }
