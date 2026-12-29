"""Kết hợp tín hiệu BM25, thuộc tính người và dữ liệu có cấu trúc."""

from __future__ import annotations

import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, TypedDict

from query_types import StructSlots

import numpy as np

from hint_translation import (
    _CLAUSE_SPLIT_RE,
    _TRANSLATE_CACHE as _TRANSLATE_CACHE,
    _VI_PERSON_ATTR,
    TRANSLATION_MODES as TRANSLATION_MODES,
    ExpandSubqueriesResult as ExpandSubqueriesResult,
    TranslationResult as TranslationResult,
    _get_default_reader,
    looks_english,
    translate_hint,
)

VENDOR = Path(__file__).resolve().parent / "vendor_hao"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from query_vi import LEXICON, QueryReader  # noqa: E402
from struct_channel import StructChannel, fuse_text_meta  # noqa: E402

RRF_K = 60
DEFAULT_TEXT_FAMILY_WEIGHTS: dict[str, float] = {
    "struct": 0.65,
    "bge": 0.50,
    "splade": 0.15,
    "bm25": 0.30,
}
DEFAULT_PERSON_QUERY_WEIGHT = 2.2
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of in on at to and or with is are be by for from this that it its".split())


def expand_subqueries(
    query_vi: str, *, min_count: int = 3, max_count: int = 5, translate_mode: str = "auto",
    pure_visual_captions: bool = False,
) -> ExpandSubqueriesResult:
    """Tách câu phức tiếng Việt thành các mệnh đề câu con tự nhiên (không chẻ nửa từ, không bịa slot)."""
    reader = _get_default_reader()
    clean = unicodedata.normalize("NFC", " ".join((query_vi or "").strip().split()))
    raw_clauses = [c.strip(" ,.;") for c in _CLAUSE_SPLIT_RE.split(clean) if c and c.strip(" ,.;")]
    if not raw_clauses and clean:
        raw_clauses = [clean]
    if len(raw_clauses) == 1 and len(raw_clauses[0].split()) >= 12 and "," in raw_clauses[0]:
        raw_clauses = [p.strip() for p in raw_clauses[0].split(",") if p.strip()]
    dedup: list[str] = []
    seen: set[str] = set()
    for cl in raw_clauses:
        k = cl.casefold()
        if k not in seen:
            seen.add(k)
            dedup.append(cl)
    if len(dedup) < min_count and clean:
        for extra in [s.strip() for s in clean.split(";") if s.strip()]:
            if extra.casefold() not in seen:
                seen.add(extra.casefold())
                dedup.append(extra)
    dedup = dedup[:max_count]
    items = []
    for idx, cl in enumerate(dedup):
        tr = translate_hint(cl, mode=translate_mode, reader=reader, pure_visual_captions=pure_visual_captions)
        items.append({
            "slot_index": idx,
            "text_vi": cl,
            "rewritten_vi": tr["rewritten_vi"],
            "text_en": tr["query_en"],
            "lang": "en" if looks_english(cl) else "vi",
            "weight": 1.0,
        })
    return {"query_vi": clean, "subqueries": items}


def tokens(text: str) -> list[str]:
    """Tách từ tiếng Anh; nhãn kiểu `person_living_room` cũng tách thành từng từ."""
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, ids: list[str], docs: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.ids, self.k1, self.b = ids, k1, b
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = max(1.0, sum(self.len) / max(1, len(self.len)))
        df = Counter(t for c in self.tf for t in c)
        n = len(self.tf)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, allowed: set[str] | None = None, top: int | None = None) -> list[str]:
        q = set(tokens(query))
        if not q:
            return []
        out = []
        for img, tf, dl in zip(self.ids, self.tf, self.len):
            if allowed is not None and img not in allowed:
                continue
            norm = self.k1 * (1 - self.b + self.b * dl / self.avg)
            s = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
            if s > 0:
                out.append((s, img))
        out.sort(key=lambda x: (-x[0], x[1]))
        if top is not None:
            out = out[:top]
        return [img for _, img in out]


def struct_files(struct_dir: Path) -> list[Path]:
    files = sorted(struct_dir.glob("STRUCT-BATCH*.jsonl"))
    if not files:
        raise SystemExit(f"Không thấy STRUCT-BATCH*.jsonl trong {struct_dir}.")
    return files


def _fallback_people_identity_text(rec: dict[str, Any], *, min_person_p: float = 0.70, teacher_min_p: float = 0.75) -> str:
    """Rút gọn mô tả định danh 12 người (people_v1) để bổ sung BM25 cục bộ."""
    if bool((rec.get("scene") or {}).get("test_card", False)):
        return ""
    out: list[str] = []
    seen: set[tuple[int, int]] = set()
    for it in (rec.get("people") or {}).get("items") or []:
        if not isinstance(it, dict) or it.get("duplicate"):
            continue
        pid = it.get("person")
        pp = float(it.get("person_p") or 0.0)
        outfit = it.get("outfit")
        if pid is None or pp < min_person_p or not isinstance(outfit, dict):
            continue
        outfit_class = it.get("outfit_class")
        key = (int(pid), int(outfit_class) if outfit_class is not None else int(pid))
        if key in seen:
            continue
        seen.add(key)
        toks = [f"person_{int(pid)}"]
        if int(pid) == 1 and pp >= teacher_min_p:
            toks.append("teacher linh thay linh")
        sex = str(outfit.get("sex") or "").lower()
        if sex in ("male", "female"):
            toks.append("man" if sex == "male" else "woman")
        for g in ("top_color", "top_pattern", "top_type", "bottom", "accessory", "beard"):
            for v in outfit.get(g) or []:
                vs = str(v).strip()
                if vs and not (g == "top_pattern" and vs == "plain"):
                    toks.append(vs.replace("_", " "))
        out.append(" ".join(toks))
    return "; ".join(out)


def _tie_mid_rank(
    ids: list[str],
    scores: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    tie_eps: float = 0.05,
) -> list[tuple[str, float, float]]:
    arr = np.where(valid_mask, scores, 0.0) if valid_mask is not None else scores
    keep = np.where(arr > 0)[0]
    if len(keep) == 0:
        return []
    order = keep[np.argsort(-arr[keep], kind="stable")]
    vals = arr[order]
    out: list[tuple[str, float, float]] = []
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and float(vals[start] - vals[end + 1]) <= tie_eps:
            end += 1
        mid = (start + end) / 2.0 + 1.0
        out.extend((ids[int(i)], float(arr[int(i)]), mid) for i in order[start : end + 1])
        start = end + 1
    return out


def _extract_frame_person_meta(r: dict[str, Any]) -> tuple[str, set[int], set[str]]:
    p_id = _fallback_people_identity_text(r)
    doc = f"{r.get('meta_sentence', '')} {r.get('labels_text', '')} {p_id}".strip()
    pids: set[int] = set()
    sexes: set[str] = set()
    for it in (r.get("people") or {}).get("items") or []:
        if not isinstance(it, dict):
            continue
        pid = it.get("person")
        if pid is not None and float(it.get("person_p") or 0.0) >= 0.5:
            pids.add(int(pid))
        sx = str((it.get("outfit") or {}).get("sex") or "")
        if sx in ("male", "female"):
            sexes.add(sx)
    return doc, pids, sexes


_ACCESSORY_BLACK_RE = re.compile(r"tạp dề đen|quần đen|váy đen|mũ đen|túi đen", re.I)
_TOP_BLACK_RE = re.compile(r"áo[^.;,]*đen|khoác đen|hoodie đen|len đen|thun đen|sơ mi đen", re.I)
_PRINT_WHITE_RE = re.compile(r"hình[^.;,]*trắng|chữ trắng|logo trắng|gấu trắng", re.I)
_TOP_WHITE_RE = re.compile(r"áo[^.;,]*trắng|khoác trắng|len trắng|thun trắng|sơ mi trắng", re.I)


def _sanitize_query_slots(slots: Mapping[str, Any], vi_raw: str) -> dict[str, Any]:
    """Loại bỏ nhiễu màu phụ kiện / họa tiết in tràn sang top_color của câu truy vấn."""
    clean_slots = dict(slots)
    raw_persons = slots.get("persons") or []
    if not raw_persons:
        return clean_slots
    t_low = unicodedata.normalize("NFC", (vi_raw or "").strip().lower())
    drop_black = bool(t_low and _ACCESSORY_BLACK_RE.search(t_low) and not _TOP_BLACK_RE.search(t_low))
    drop_white = bool(t_low and _PRINT_WHITE_RE.search(t_low) and not _TOP_WHITE_RE.search(t_low))
    if not drop_black and not drop_white:
        return clean_slots
    new_persons: list[dict[str, Any]] = []
    for p in raw_persons:
        if not isinstance(p, dict):
            continue
        np_d = dict(p)
        tc = [str(c) for c in (np_d.get("top_color") or [])]
        if tc:
            if drop_black and "black" in tc:
                tc = [c for c in tc if c != "black"]
            if drop_white and "white" in tc:
                tc = [c for c in tc if c != "white"]
            if tc:
                np_d["top_color"] = tc
            else:
                np_d.pop("top_color", None)
        new_persons.append(np_d)
    clean_slots["persons"] = new_persons
    return clean_slots


class TextSearchResult(TypedDict):
    ids: list[str]
    struct_rank: dict[str, float]
    bm25_rank: dict[str, int]
    slots: StructSlots
    readable: list[str]


class StructPart(TypedDict):
    ids: list[str]
    rank: dict[str, float]
    slots: StructSlots
    readable: list[str]


class TextMetaChannel:
    """Nạp một lần (~1.5 s cho 5000 ảnh); ưu tiên trọng số người trích trực tiếp từ câu hỏi."""

    def __init__(self, struct_dir: Path, place_names: dict[str, str] | None = None) -> None:
        files = struct_files(struct_dir)
        self.reader = QueryReader(LEXICON)
        self.struct = StructChannel([str(f) for f in files], LEXICON)
        self._struct_has_roster_ids = bool(self.struct.items and any(it[1] is not None for it in self.struct.items))
        self.person_channel: Any = None
        ids, docs = [], []
        self._frame_pids: list[set[int]] = []
        self._frame_sexes: list[set[str]] = []
        row_idx = 0
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    self._remove_person_objects(r, row_idx)
                    doc, pids, sexes = _extract_frame_person_meta(r)
                    ids.append(r["imageID"])
                    docs.append(doc)
                    self._frame_pids.append(pids)
                    self._frame_sexes.append(sexes)
                    row_idx += 1
        self.bm25 = BM25(ids, docs)
        self.ids = set(ids)
        self.place_names = place_names or {}

    def _remove_person_objects(self, r, row_idx):
        for o in r.get("objects") or []:
            if bool(o.get("in_person_bbox")) and o.get("zone") == "living_room":
                key = (o.get("id"), "living_room")
                arr = self.struct.obj_zone.get(key)
                if arr is not None and row_idx < len(arr):
                    arr[row_idx] = max(0.0, float(arr[row_idx]) - float(o.get("count") or 1))

    def attach_roster(self, person_channel: Any) -> None:
        """Gắn Roster đã hiệu chuẩn p_cal vào TextMetaChannel để cộng điểm người cho STRUCT."""
        self.person_channel = person_channel

    def score_struct_with_person_priority(
        self,
        slots: StructSlots,
        *,
        vi_raw: str = "",
        person_query_weight: float = DEFAULT_PERSON_QUERY_WEIGHT,
    ) -> np.ndarray:
        """Tính điểm STRUCT có đánh trọng số người cao hơn từ query + phạt nhẹ khung mâu thuẫn giới/danh tính."""
        eff_slots = _sanitize_query_slots(slots, vi_raw)
        pw = max(0.0, float(person_query_weight))
        raw_persons = [p for p in (eff_slots.get("persons") or []) if isinstance(p, dict) and any(p.values())]
        if not raw_persons or pw <= 0.0:
            base = np.asarray(self.struct.score(eff_slots), dtype=np.float64)
            return np.where(self.struct.valid, np.maximum(base, 0.0), 0.0)

        # Tránh gọi struct.person_score 3 lần: tách base phi-người và cộng thẳng pw * person_score(active_all)
        slots_no_p = {**eff_slots, "persons": []}
        base = np.asarray(self.struct.score(slots_no_p), dtype=np.float64)
        active_all = [p for p in raw_persons if set(p) - {"sex"} or p.get("sex")]
        extra = (
            np.maximum(0.0, pw * np.asarray(self.struct.person_score(active_all), dtype=np.float64))
            if (active_all and self.struct.items)
            else np.zeros_like(base)
        )

        # Chỉ cộng roster_bonus dự phòng khi STRUCT chưa gắn danh tính roster_v2 (tránh đếm trùng 2x)
        roster_bonus = np.zeros_like(base)
        if not self._struct_has_roster_ids and self.person_channel is not None:
            r_scores = self.person_channel.score_dense(active_all, None)
            if len(r_scores) == len(self.struct.image_ids) or hasattr(self.person_channel, "image_ids"):
                r_map = {iid: float(sc) for iid, sc in zip(self.person_channel.image_ids, r_scores)}
                aligned = np.array([r_map.get(iid, 0.0) for iid in self.struct.image_ids], dtype=np.float64)
                roster_bonus = 0.6 * pw * np.maximum(0.0, aligned)

        combined = base + extra + roster_bonus

        # Giảm điểm khung mâu thuẫn rạch ròi về danh tính / giới tính (vd hỏi nam nhưng khung toàn nữ)
        want_pids = {int(p["person"]) for p in active_all if p.get("person")}
        want_sexes = {str(p["sex"]) for p in active_all if p.get("sex") in ("male", "female")}
        for idx in range(len(self.struct.image_ids)):
            if not self.struct.valid[idx]:
                combined[idx] = 0.0
                continue
            pids_f = self._frame_pids[idx]
            sexes_f = self._frame_sexes[idx]
            if want_pids and pids_f and not (want_pids & pids_f):
                combined[idx] = max(0.0, combined[idx] - 0.65 * pw)
            elif want_sexes and sexes_f and not (want_sexes & sexes_f):
                combined[idx] = max(0.0, combined[idx] - 0.50 * pw)

        return np.where(self.struct.valid, np.maximum(combined, 0.0), 0.0)

    def describe(self, slots: StructSlots) -> list[str]:
        """Các ý máy đọc được từ câu tiếng Việt, ghi ngắn để hiện trên giao diện."""
        name = lambda p: self.place_names.get(p, p)   # noqa: E731
        out = []
        if slots.get("count") is not None:
            out.append(f"{slots['count']} người")
        for p in slots.get("persons", []):
            if not isinstance(p, dict):
                continue
            if p.get("person") == 1:
                out.append("Thầy Linh")
                continue
            parts: list[str] = []
            if p.get("sex"):
                parts.append(_VI_PERSON_ATTR["sex"].get(str(p["sex"]), str(p["sex"])))
            for grp in ("top_type", "top_color", "top_pattern", "bottom", "accessory", "beard"):
                gmap = _VI_PERSON_ATTR.get(grp, {})
                for val in p.get(grp) or []:
                    lbl = gmap.get(str(val), str(val).replace("_", " "))
                    if lbl not in parts:
                        parts.append(lbl)
            if parts:
                out.append(" ".join(parts))
        out += [f"người ở {name(p)}" for p in slots.get("places", [])]
        out += [f"không ai ở {name(p)}" for p in slots.get("neg_places", [])]
        for oid, zone, cnt in slots.get("objects", []):
            out.append(" ".join(str(x) for x in (cnt, oid.replace("_", " "), f"@{zone}" if zone else None) if x))
        if slots.get("fridge"):
            out.append("tủ lạnh mở" + (f", {slots['notes']} tờ giấy" if slots.get("notes") else ""))
        return out

    def extract_soft_place_indices(self, vi_text: str, win15_codes: list[str]) -> tuple[list[int], dict[str, object]]:
        if not (vi_text or "").strip() or not win15_codes:
            return [], {}
        slots = self.reader.slots(vi_text)
        places = slots.get("places") or slots.get("places_any") or []
        place_set = set(places)
        indices = [i for i, code in enumerate(win15_codes) if code in place_set]
        return indices, slots

    def _struct_hits(self, vi: str, allowed: set[str] | None, pw: float) -> tuple[dict[str, Any], list[tuple[str, float, float]]]:
        slots = self.reader.slots(vi) if (vi or "").strip() else {}
        hits = _tie_mid_rank(self.struct.image_ids, self.score_struct_with_person_priority(slots, vi_raw=vi, person_query_weight=pw)) if slots else []
        if allowed is not None:
            hits = [h for h in hits if h[0] in allowed]
        return slots, hits

    def struct_part(
        self, vi: str, allowed: set[str] | None = None, *, person_query_weight: float = DEFAULT_PERSON_QUERY_WEIGHT,
    ) -> StructPart:
        """Tính hạng STRUCT theo ô truy vấn và trọng số người."""
        slots, hits = self._struct_hits(vi, allowed, person_query_weight)
        return {"ids": [img for img, _, _ in hits], "rank": {img: r for img, _, r in hits}, "slots": slots, "readable": self.describe(slots)}

    def search_scored(
        self, vi: str, en: str, allowed: set[str] | None = None, *,
        text_weight: float = 0.5, extra_text_lists: list[list[str]] | None = None,
        named_text_lists: dict[str, list[str]] | None = None, channel_weights: dict[str, float] | None = None,
        top_k: int | None = None, person_query_weight: float = DEFAULT_PERSON_QUERY_WEIGHT,
        precomputed_struct_rank: Mapping[str, float] | None = None,
    ) -> list[tuple[str, float]]:
        """Gộp STRUCT (ưu tiên người từ query) + các danh sách chữ có tên thành đúng một phiếu họ `text_meta`."""
        if precomputed_struct_rank is not None:
            hits = [(str(iid), 1.0, float(rk)) for iid, rk in precomputed_struct_rank.items() if allowed is None or str(iid) in allowed]
        else:
            _, hits = self._struct_hits(vi, allowed, person_query_weight)
        if named_text_lists is not None or channel_weights is not None:
            named = {ch: [str(i) for i in lst] for ch, lst in (named_text_lists or {}).items() if lst}
            eff_w = {**DEFAULT_TEXT_FAMILY_WEIGHTS, **(channel_weights or {})}
            if not named and (en or "").strip() and float(eff_w.get("bm25", 0.0)) > 0.0:
                if (bm25_ids := self.bm25.search(en.replace(";", " "), allowed, top=None)):
                    named["bm25"] = bm25_ids
            if not hits and not named:
                return []
            ids, scores = fuse_text_meta(hits, named, weights=eff_w, k=RRF_K)
        else:
            text_lists = [lst for lst in (extra_text_lists or []) if lst]
            if not text_lists and en.strip():
                if (bm25_ids := self.bm25.search(en.replace(";", " "), allowed, top=None)):
                    text_lists = [bm25_ids]
            if not hits and not text_lists:
                return []
            ids, scores = fuse_text_meta(hits, text_lists, text_weight=text_weight, k=RRF_K)
        pairs = list(zip(ids, scores))
        return pairs[:top_k] if top_k is not None else pairs

    def search(self, vi: str, en: str, allowed: set[str] | None = None, text_weight: float = 0.5) -> TextSearchResult:
        part = self.struct_part(vi, allowed)
        hits = [(iid, 1.0, rk) for iid, rk in part["rank"].items()]
        bm25_ids = self.bm25.search(en.replace(";", " "), allowed, top=None) if en.strip() else []
        ids, _ = fuse_text_meta(hits, {"bm25": bm25_ids} if bm25_ids else {}, weights={"struct": 1.0, "bm25": text_weight}, k=RRF_K)
        return {
            "ids": ids,
            "struct_rank": part["rank"],
            "bm25_rank": {img: i + 1 for i, img in enumerate(bm25_ids)},
            "slots": part["slots"],
            "readable": part["readable"],
        }


def rrf(visual: list[str], text: list[str], text_weight: float, k: int = RRF_K) -> list[str]:
    score: dict[str, float] = {}
    for r, img in enumerate(visual, start=1):
        score[img] = score.get(img, 0.0) + 1.0 / (k + r)
    for r, img in enumerate(text, start=1):
        score[img] = score.get(img, 0.0) + text_weight / (k + r)
    return [img for img, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))]
