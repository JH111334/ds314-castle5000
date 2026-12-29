"""Kênh STRUCT và kênh chữ + metadata (system design bản 10, mục 4.2).

    reader = QueryReader()
    channel = StructChannel(["STRUCT-BATCH1.jsonl", "STRUCT-BATCH2.jsonl", "STRUCT-BATCH3.jsonl"])
    hits = channel.rank(reader.slots("Hai người ở bồn rửa"))
    ids, scores = fuse_text_meta(hits, [bm25_ids, splade_ids, bge_ids])

Ảnh bằng điểm STRUCT nhận chung hạng ở giữa nhóm: nhóm lớn (thông tin phổ biến) được
ít điểm RRF, nhóm nhỏ (thông tin hiếm) được nhiều. Ảnh 0 điểm không vào danh sách
nhưng vẫn còn điểm ở các kênh khác. Hạng được trả kèm vì hàm gộp xếp ảnh bằng điểm
theo id ảnh, làm mất quy tắc này.
"""
import json
from pathlib import Path

import numpy as np

from person_attrs import load as load_person_attrs, match as match_person
from query_vi import LEXICON


class StructChannel:
    def __init__(self, struct_paths, lexicon_path=LEXICON):
        lex = json.loads(Path(lexicon_path).read_text(encoding="utf-8"))
        q = lex["query_vi"]
        self.zone_alias = q["zone_alias"]
        self.counted = set(q["counted_objects"])
        self.adjacent = {p: v.get("adjacent", []) for p, v in lex["places"].items()}
        self.place_ids = list(lex["places"])
        rows = []
        for path in struct_paths:
            with open(path, encoding="utf-8") as f:
                rows += [json.loads(line) for line in f if line.strip()]
        n = len(rows)
        self.image_ids = [r["imageID"] for r in rows]
        self.valid = np.array([not r["scene"].get("test_card") for r in rows])
        self.count = np.array([r["people"]["count"] for r in rows])
        self.by_place = np.zeros((n, len(self.place_ids)))
        for i, r in enumerate(rows):
            for p, c in r["people"].get("by_place", {}).items():
                if p in self.place_ids:
                    self.by_place[i, self.place_ids.index(p)] = c
        self.fridge_open = np.array([bool(r["scene"].get("fridge_open")) for r in rows])
        self.fridge_notes = np.array([r["scene"].get("fridge_notes", {}).get("count", 0) for r in rows])
        # người có danh tính (STRUCT từ build_struct_people.py); STRUCT cũ không có thì slot persons bỏ qua
        self.near = load_person_attrs(lexicon_path).get("near", {})
        self.items = []                                   # (chỉ số ảnh, person, person_p, outfit)
        for i, r in enumerate(rows):
            for it in r["people"].get("items", []):
                if it.get("outfit"):
                    self.items.append((i, it.get("person"), it.get("person_p") or 0.0, it["outfit"]))
        self.item_frame = np.array([x[0] for x in self.items], dtype=int)
        self.obj = {}
        self.obj_zone = {}
        for i, r in enumerate(rows):
            for o in r["objects"]:
                self.obj.setdefault(o["id"], np.zeros(n))[i] += o["count"]
                self.obj_zone.setdefault((o["id"], o["zone"]), np.zeros(n))[i] += o["count"]

    def _place(self, p):
        return self.by_place[:, self.place_ids.index(p)] > 0

    def score(self, slots):
        """Điểm STRUCT mỗi ảnh cho một hint (0 = không có thông tin khớp)."""
        n = len(self.image_ids)
        s = np.zeros(n)
        c = slots.get("count")
        if c is not None:
            gap = np.abs(self.count - c)
            s += np.where(gap == 0, 1.0, np.where(gap == 1, 0.5, 0.0))
        for p in slots.get("places", []):
            near = np.zeros(n, bool)
            for a in self.adjacent.get(p, []):
                if a in self.place_ids:
                    near |= self._place(a)
            s += np.where(self._place(p), 1.0, np.where(near, 0.5, 0.0))
        for p in slots.get("neg_places", []):
            s += np.where(self._place(p), 0.0, 0.5)
        for oid, zone, cnt in slots.get("objects", []):
            total = self.obj.get(oid, np.zeros(n))
            have = total > 0
            part = 0.5 * have
            n_obj = total
            if zone:
                nz = sum((self.obj_zone.get((oid, z), np.zeros(n)) for z in self.zone_alias.get(zone, [zone])),
                         np.zeros(n))
                part = part + have * np.where(nz > 0, 0.5, -0.25)
                n_obj = np.where(nz > 0, nz, total)
            if cnt is not None and oid in self.counted:
                d = np.abs(n_obj - cnt)
                part = part + have * np.where(d == 0, 0.5, np.where(d == 1, 0.25, -0.25))
            s += part
        persons = [p for p in slots.get("persons", []) if set(p) - {"sex"} or p.get("sex") == "female"]
        if persons and self.items:
            s += self.person_score(persons)
        if slots.get("fridge"):
            s += 1.0 * self.fridge_open
            if slots.get("notes"):
                s += 1.0 * (self.fridge_open & (self.fridge_notes == slots["notes"]))
        return np.where(self.valid, s, 0.0)

    def person_score(self, persons):
        """Mỗi người trong câu ghép với một người KHÁC nhau trong ảnh (tham lam theo điểm khớp).

        Điểm khớp từng cặp = match() theo id lexicon x độ tin danh tính; câu gọi tên ("thầy Linh") thì
        đúng người +1, người khác -1. Điểm ảnh = tổng điểm dương của các cặp, trong [0, số người].
        """
        M = np.zeros((len(persons), len(self.items)))
        for q, p in enumerate(persons):
            for j, (_, pid, pp, outfit) in enumerate(self.items):
                v = match_person(p, outfit, self.near)
                if p.get("person"):
                    v = (1.0 if pid == p["person"] else -1.0) if pid is not None else 0.0
                M[q, j] = v * (0.5 + 0.5 * pp)
        n = len(self.image_ids)
        out = np.zeros(n)
        if len(persons) == 1:
            best = np.full(n, 0.0)
            np.maximum.at(best, self.item_frame, M[0])
            return best
        order = np.argsort(self.item_frame, kind="stable")
        bounds = np.searchsorted(self.item_frame[order], np.arange(n + 1))
        for f in range(n):
            idx = order[bounds[f]:bounds[f + 1]]
            if len(idx) == 0:
                continue
            sub = M[:, idx].copy()
            total = 0.0
            for _ in range(min(len(persons), len(idx))):
                q, j = np.unravel_index(np.argmax(sub), sub.shape)
                if sub[q, j] <= 0:
                    break
                total += sub[q, j]
                sub[q, :] = -np.inf
                sub[:, j] = -np.inf
            out[f] = total
        return out

    def rank(self, slots):
        """Danh sách STRUCT: [(image_id, điểm, hạng)] chỉ gồm ảnh điểm > 0, hạng giữa nhóm."""
        s = self.score(slots)
        keep = np.where(s > 0)[0]
        if len(keep) == 0:
            return []
        order = keep[np.argsort(-s[keep], kind="stable")]
        vals = s[order]
        out, start = [], 0
        while start < len(order):
            end = start
            while end + 1 < len(order) and vals[end + 1] == vals[start]:
                end += 1
            mid = (start + end) / 2 + 1
            out += [(self.image_ids[i], float(s[i]), mid) for i in order[start:end + 1]]
            start = end + 1
        return out


DEFAULT_TEXT_META_WEIGHTS = {"struct": 1.0, "bm25": 0.5 / 3, "splade": 0.5 / 3, "bge": 0.5 / 3}
DEFAULT_CHANNEL_WEIGHTS = {"visual": 1.0, "text_meta": 0.25}


def fuse_text_meta(struct_hits, text_lists, text_weight=0.5, k=60, weights=None):
    """Gộp STRUCT với các kênh chữ thành MỘT danh sách cho RRF ngoài.

    struct_hits: kết quả StructChannel.rank. text_lists: các kênh chữ, mỗi kênh là danh sách id ảnh đã xếp
    hạng (chỉ ảnh có điểm > 0); truyền dict {"bm25": [...], "splade": [...], "bge": [...]} để chỉnh trọng
    số từng kênh, hoặc list (cũ: các kênh chia đều text_weight).
    weights: trọng số từng kênh con cho thanh trượt trên frontend, mặc định DEFAULT_TEXT_META_WEIGHTS
    (STRUCT 1, ba kênh chữ chia nhau 0.5). Kênh có trọng số 0 coi như tắt. Đổi trọng số chỉ cần gọi lại
    hàm này với các danh sách đã có, không chạy lại model.
    Trả (image_ids, scores) đã xếp giảm dần.
    """
    if isinstance(text_lists, dict):
        w = {**DEFAULT_TEXT_META_WEIGHTS, **(weights or {})}
        named = text_lists
    else:
        each = text_weight / len(text_lists) if text_lists else 0.0
        w = {"struct": (weights or {}).get("struct", 1.0), **{f"text{i}": each for i in range(len(text_lists))}}
        named = {f"text{i}": ids for i, ids in enumerate(text_lists)}
    score = {}
    if w.get("struct", 0) > 0:
        for img, _, r in struct_hits:
            score[img] = score.get(img, 0.0) + w["struct"] / (k + r)
    for name, ids in named.items():
        if w.get(name, 0) <= 0:
            continue
        for r, img in enumerate(ids, start=1):
            score[img] = score.get(img, 0.0) + w[name] / (k + r)
    items = sorted(score.items(), key=lambda x: -x[1])
    return [i for i, _ in items], [v for _, v in items]


def fuse_channels(visual_ids, text_meta_ids, weights=None, k=60):
    """Gộp kênh hình và kênh chữ + metadata của MỘT hint (system design bản 10, mục 4.3).

    weights: {"visual": ..., "text_meta": ...}, mặc định DEFAULT_CHANNEL_WEIGHTS (1.0 / 0.25), cho thanh
    trượt hình ↔ chữ. Trả dict {image_id: điểm} để cộng qua các hint. Hàm tham chiếu: backend (Khang / Khanh)
    có thể dùng thẳng hoặc viết lại, miễn cùng công thức.
    """
    w = {**DEFAULT_CHANNEL_WEIGHTS, **(weights or {})}
    score = {}
    for name, ids in (("visual", visual_ids), ("text_meta", text_meta_ids)):
        if w.get(name, 0) <= 0:
            continue
        for r, img in enumerate(ids, start=1):
            score[img] = score.get(img, 0.0) + w[name] / (k + r)
    return score
