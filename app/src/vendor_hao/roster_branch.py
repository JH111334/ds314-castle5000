"""Nhánh người v4: chấm frame theo bảng người (people_v1/roster/roster.jsonl).

Mỗi người trong ô (slot persons của query_vi) ghép với một người khác nhau trong frame (ghép tham lam).
Điểm một cặp (người trong câu, người trong frame):
  id_w x khớp x p_cal  +  vis_w x z(cos(câu, crop))
  khớp: câu có tên ("thầy Linh") -> +1 đúng người / -1 người khác; còn lại so bộ đồ (person_attrs.match) với bộ đồ
        của lớp ngoại hình người đó; người "chưa rõ" -> 0 (chỉ còn phần ảnh).
  người "suy ra" (không có crop) -> phần ảnh = 0 (trung bình), chỉ còn phần danh tính.
Người trong câu không ghép được (frame ít người hơn) -> điểm thấp nhất.
Ô không tả người cụ thể -> điểm frame = crop giống câu nhất (như nhánh người cũ).
"""
import itertools
import json
import os
import re

import numpy as np

from person_attrs import load as _pload, match as _pmatch


class RosterBranch:
    def __init__(self, base, pos, n_frames, crop_row, profiles):
        _near = _pload().get("near", {})
        self.near = _near
        self.outfit = {o["class"]: o["attrs"] for v in profiles.values() for o in v["outfits"]}
        self.cls_to_person = {
            int(o["class"]): int(p)
            for p, v in profiles.items()
            if str(p).isdigit()
            for o in v.get("outfits", [])
            if o.get("class") is not None
        }
        self.items = [[] for _ in range(n_frames)]       # (crop row hoặc -1, người hoặc 0, lớp, p_cal)
        self.boxes = [[] for _ in range(n_frames)]
        self.use_unknown = False
        for line in open(os.path.join(base, "people_v1", "roster", "roster.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            f = pos.get(r["imageID"].split("Kitchen_")[-1] + ".jpg")
            if f is None:
                continue
            for it in r["items"]:
                row = crop_row.get(it["crop"], -1) if it["crop"] else -1
                pc = it.get("p_cal") or 0.0
                c_val = it.get("cls") or it.get("cls_guess") or 0
                if it["person"] is None and c_val and it["p"]:
                    pc = -(0.56 if it["p"] >= 0.3 else 0.3)       # "chưa rõ": dùng lớp đoán, độ tin đo khi duyệt (âm = đánh dấu)
                self.items[f].append((row, it["person"] or 0, c_val, pc))
                self.boxes[f].append(it["bbox"])

    def _identity_score(self, p, pid, cls, pc, neg):
        k = 0.0
        if pc < 0:
            if not self.use_unknown:
                pc = 0.0
            else:
                pc = -pc
                pid = self.cls_to_person.get(cls, cls)
        if pid and pc > 0:
            if p.get("person"):
                k = 1.0 if pid == p["person"] else -1.0
            elif cls in self.outfit:
                k = _pmatch(p, self.outfit[cls], self.near)
        if k < 0:
            k *= neg
        return k, pc

    def pair_scores(self, p, vis, id_w, vis_w, neg=1.0, sex_only=1.0):
        """Điểm của một người trong câu với mọi người trong mọi frame (danh sách theo frame)."""
        # chỉ tả giới tính ("2 nữ") -> rất nhiều frame khớp như nhau, phần danh tính lấn phần ảnh
        if not p.get("person") and not (set(k for k, v in p.items() if v) - {"sex"}):
            id_w = id_w * sex_only
        out = []
        for its in self.items:
            row_s = []
            for row, pid, cls, pc in its:
                v = vis[row] if row >= 0 else 0.0
                k, pc = self._identity_score(p, pid, cls, pc, neg)
                row_s.append(id_w * k * pc + vis_w * v)
            out.append(row_s)
        return out

    def score(self, persons, vis, id_w=1.0, vis_w=0.5, neg=1.0, sex_only=1.0):
        n = len(self.items)
        if not persons:
            out = np.full(n, float(vis.min()), np.float32)
            for f, its in enumerate(self.items):
                v = [vis[r] for r, *_ in its if r >= 0]
                if v:
                    out[f] = max(v)
            return out
        per = [self.pair_scores(p, vis, id_w, vis_w, neg, sex_only) for p in persons]
        floor = min(min((min(s) for s in ps if s), default=0.0) for ps in per)
        out = np.full(n, floor * len(persons), np.float32)
        for f in range(n):
            m = len(self.items[f])
            if not m:
                continue
            S = np.array([ps[f] for ps in per], np.float32)
            tot, used = 0.0, 0
            for _ in range(min(len(persons), m)):
                qi, j = np.unravel_index(np.argmax(S), S.shape)
                tot += float(S[qi, j])
                used += 1
                S[qi, :] = -np.inf
                S[:, j] = -np.inf
            out[f] = tot + floor * (len(persons) - used)
        return out


# ---- quan hệ vị trí giữa các người trong ô (theo hộp người, phải / trái tính theo ảnh)
_PRON_F = re.compile(r"\b(cô ấy|chị ấy|bà ấy|cô ta)\b")
_PRON_M = re.compile(r"\b(anh ấy|ông ấy|anh ta|người đó)\b")


def parse_relation(vi, persons, prev_persons):
    """Trả (kiểu, người chính, [người mốc]) hoặc None. Người mốc lấy từ ô trước khi câu dùng đại từ."""
    t = vi.lower()
    if "giữa" in t and len(persons) >= 3:
        return "between", persons[0], persons[1:3]
    side = "right" if "bên phải" in t else ("left" if "bên trái" in t else ("beside" if "bên cạnh" in t else None))
    if side is None or not persons:
        return None
    ref = None
    want = "female" if _PRON_F.search(t) else ("male" if _PRON_M.search(t) or "khác" in t else None)
    if want and prev_persons:
        ref = next((p for p in prev_persons if p.get("sex") == want), prev_persons[0])
    elif len(persons) >= 2:
        ref = persons[1]
    if ref is None:
        return None
    return side, persons[0], [ref]


def _cx(b):
    return (b[0] + b[2]) / 2


def _holds(kind, a, refs, mirror=False):
    if kind == "between":
        lo, hi = sorted((_cx(refs[0]), _cx(refs[1])))
        return lo < _cx(a) < hi
    d = _cx(a) - _cx(refs[0])
    if kind == "beside":
        w = ((a[2] - a[0]) + (refs[0][2] - refs[0][0])) / 2
        return abs(d) <= 1.5 * w
    if mirror:
        d = -d
    return d > 0 if kind == "right" else d < 0


def relation_score(rb, rel, vis, id_w=1.0, vis_w=0.5, neg=1.0, *, sex_only=1.0, bonus=1.0, mirror=False):
    """Điểm frame = cách ghép (người chính, người mốc) vào các người khác nhau trong frame có tổng cao nhất,
    + bonus nếu vị trí đúng quan hệ."""
    kind, main, refs = rel
    group = [main] + refs
    per = [rb.pair_scores(p, vis, id_w, vis_w, neg, sex_only) for p in group]
    floor = min(min((min(x) for x in ps if x), default=0.0) for ps in per)
    out = np.full(len(rb.items), floor * len(group), np.float32)
    for f, boxes in enumerate(rb.boxes):
        m = len(boxes)
        if m < len(group):
            continue
        best = -np.inf
        for tup in itertools.permutations(range(m), len(group)):
            v = sum(per[g][f][j] for g, j in enumerate(tup))
            if _holds(kind, boxes[tup[0]], [boxes[j] for j in tup[1:]], mirror):
                v += bonus
            if v > best:
                best = v
        out[f] = best
    return out
