"""Gán người theo khung, hiệu chỉnh xác suất và nối theo thời gian."""

from __future__ import annotations

import json
from dataclasses import dataclass
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


SAME_K15 = {11: 6, 14: 3, 15: 4}
SAME_K18 = {11: 6, 14: 3, 15: 4, 16: 9, 17: 9, 18: 12}
GAP_S = 20
IOU_LINK, COS_LINK = 0.5, 0.85
IOU_STAY = 0.3
TARGET = 0.95
CROWD = 7
P_FLOOR = 0.5
TEACHER_MIN = 0.75
P_CAL = ((0.5, 0.56), (0.7, 0.87), (1.01, 0.98))
LINKED_CAL, INFERRED_CAL = 0.9, 0.75
BINS = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]


def iou(a: list[float], b: list[float]) -> float:
    """Tính IoU giữa hai hộp người."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / ua if ua > 0 else 0.0


def calibrated(p: float) -> float:
    """Map raw probability p to calibrated confidence."""
    return next(c for hi, c in P_CAL if p < hi)


def unit(arr: np.ndarray) -> np.ndarray:
    """L2-normalize rows safely."""
    arr = arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return arr / norms


def fit_softmax(X: np.ndarray, idx: np.ndarray, ys: np.ndarray, K: int, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized temperature-scaled class-balanced softmax classifier."""
    xs = X[idx]
    W = np.zeros((xs.shape[1], K), np.float32)
    b = np.zeros(K, np.float32)
    Y = np.eye(K, dtype=np.float32)[ys]
    cw = 1.0 / np.maximum(np.bincount(ys, minlength=K), 1)[ys]
    cw = cw / cw.mean() * (1.0 if w is None else w)
    cw = cw.astype(np.float32)[:, None]
    lam, it, lr = 0.3, 300, 2.0
    for _ in range(it):
        z = xs @ W * 6.0 + b
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        g = (p - Y) * cw
        W -= lr * (xs.T @ g * 6.0 / len(ys) + lam * W / len(ys))
        b -= lr * g.mean(0)
    return W, b


def predict_softmax(X: np.ndarray, W: np.ndarray, b: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Predict class probabilities for rows idx."""
    z = X[idx] @ W * 6.0 + b
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def frame_assign_greedy(
    p_of: dict[int, np.ndarray],
    crop_idxs: list[int],
    K: int,
    same_map: dict[int, int],
    min_p: float = 0.05,
) -> dict[int, tuple[int, float]]:
    """Gộp xác suất theo người và gán tối đa một hộp mỗi người."""
    out = {i: (0, 0.0) for i in crop_idxs}
    if not crop_idxs:
        return out
    M = np.stack([p_of[i] for i in crop_idxs])
    cols_of: dict[int, list[int]] = defaultdict(list)
    for c0 in range(K):
        cols_of[same_map.get(c0 + 1, c0 + 1)].append(c0)
    cands: list[tuple[float, int, int, int]] = []
    for r in range(len(crop_idxs)):
        for pid, cols in cols_of.items():
            p_sum = sum(float(M[r, c0]) for c0 in cols)
            if p_sum >= min_p:
                best_c0 = max(cols, key=lambda c0: float(M[r, c0]))
                cands.append((p_sum, r, pid, best_c0 + 1))
    cands.sort(key=lambda item: (-item[0], item[1], item[3]))
    used_r: set[int] = set()
    used_p: set[int] = set()
    for p_sum, r, pid, cls_id in cands:
        if r in used_r or pid in used_p:
            continue
        used_r.add(r)
        used_p.add(pid)
        out[crop_idxs[r]] = (cls_id, float(p_sum))
    return out


def build_runs(seq_idxs, out_map) -> list[list[tuple[int, int, int, int, float]]]:
    runs: list[list[tuple[int, int, int, int, float]]] = []
    for t_f, h_f, i_c in seq_idxs:
        k_c, pr_c = out_map[i_c]
        item = (t_f, h_f, i_c, k_c, pr_c)
        if runs and runs[-1][-1][3] == k_c and (t_f - runs[-1][-1][0]) <= 150:
            runs[-1].append(item)
        else:
            runs.append([item])
    return runs


def apply_flips(out_map, to_flip: list[tuple[list[int], int]]) -> None:
    for idxs, new_cls in to_flip:
        for i_c in idxs:
            out_map[i_c] = (new_cls, out_map[i_c][1])


def _bracketed(seq_idxs, out_map):
    runs = build_runs(seq_idxs, out_map)
    flips_1: list[tuple[list[int], int]] = []
    for ri in range(1, len(runs) - 1):
        r_cur, r_prev, r_next = runs[ri], runs[ri - 1], runs[ri + 1]
        max_p = max(x[4] for x in r_cur)
        c_prev, c_next = r_prev[0][3], r_next[0][3]
        if (
            len(r_cur) <= 2
            and max_p < 0.95
            and c_prev == c_next
            and c_prev != r_cur[0][3]
            and len(r_prev) >= len(r_cur)
            and len(r_next) >= len(r_cur)
            and (r_cur[0][0] - r_prev[-1][0]) <= 150
            and (r_next[0][0] - r_cur[-1][0]) <= 150
        ):
            flips_1.append(([x[2] for x in r_cur], c_prev))
    apply_flips(out_map, flips_1)


def _dominant(seq_idxs, out_map, hr_dom_p2):
    runs = build_runs(seq_idxs, out_map)
    flips_2: list[tuple[list[int], int]] = []
    for ri in range(1, len(runs) - 1):
        r_cur = runs[ri]
        dur = r_cur[-1][0] - r_cur[0][0]
        max_p = max(x[4] for x in r_cur)
        h_cur = r_cur[0][1]
        dom_c = hr_dom_p2.get(h_cur)
        if dur > 110 or max_p >= 0.92 or dom_c is None or r_cur[0][3] == dom_c:
            continue
        t0, t1 = r_cur[0][0], r_cur[-1][0]
        left_cnt = sum(
            1
            for x in seq_idxs
            if x[1] == h_cur and (t0 - 300) <= x[0] < t0 and out_map[x[2]][0] == dom_c and out_map[x[2]][1] >= 0.80
        )
        right_cnt = sum(
            1
            for x in seq_idxs
            if x[1] == h_cur and t1 < x[0] <= (t1 + 300) and out_map[x[2]][0] == dom_c and out_map[x[2]][1] >= 0.80
        )
        if left_cnt >= 3 and right_cnt >= 3:
            flips_2.append(([x[2] for x in r_cur], dom_c))
    apply_flips(out_map, flips_2)


def _isolated(seq_idxs, out_map, base_c, hr_dom_p3):
    flips_3: list[tuple[list[int], int]] = []
    for r_cur in build_runs(seq_idxs, out_map):
        c_cur = r_cur[0][3]
        if c_cur == base_c or len(r_cur) > 2 or max(x[4] for x in r_cur) >= 0.92:
            continue
        dom_c = hr_dom_p3.get(r_cur[0][1])
        if dom_c is not None and dom_c != c_cur:
            flips_3.append(([x[2] for x in r_cur], dom_c))
    apply_flips(out_map, flips_3)


def _dominant_classes(seq_idxs, out_map):
    by_hr: dict[int, list[int]] = defaultdict(list)
    for _, h_f, i_c in seq_idxs:
        by_hr[h_f].append(out_map[i_c][0])
    hr_dom_p2: dict[int, int] = {}
    hr_dom_p3: dict[int, int] = {}
    for h_f, c_list in by_hr.items():
        top_c, top_n = Counter(c_list).most_common(1)[0]
        if top_n >= max(10, 0.80 * len(c_list)):
            hr_dom_p2[h_f] = top_c
        if top_n >= max(10, 0.90 * len(c_list)):
            hr_dom_p3[h_f] = top_c
    return hr_dom_p2, hr_dom_p3


def _fill_gaps(roster, frames_sorted, prev, nxt):
    def sure_people(a: str) -> dict[int, dict[str, Any]]:
        return {it["person"]: it for it in roster[a]["items"] if it["src"] == "seen"}

    for _, _, a in frames_sorted:
        pa, nb = prev.get(a), nxt.get(a)
        if pa is None or nb is None:
            continue
        before, after = sure_people(pa), sure_people(nb)
        here = {it["person"] for it in roster[a]["items"] if it["person"] is not None}
        for pid in sorted(set(before) & set(after) - here):
            bx0, bx1 = before[pid]["bbox"], after[pid]["bbox"]
            if iou(bx0, bx1) < IOU_STAY:
                continue
            mid = [(u + v) / 2.0 for u, v in zip(bx0, bx1)]
            p_ctx = round(min(before[pid]["p"], after[pid]["p"]), 3)
            cand = [it for it in roster[a]["items"] if it["person"] is None and iou(it["bbox"], mid) >= IOU_STAY]
            if cand:
                it = max(cand, key=lambda x: iou(x["bbox"], mid))
                it.update(
                    person=int(pid),
                    src="linked",
                    p_ctx=p_ctx,
                    p_cal=LINKED_CAL,
                    cls=int(before[pid]["cls"]),
                )
                it.pop("cls_guess", None)
            else:
                roster[a]["items"].append(
                    {
                        "row": None,
                        "bbox": [round(v) for v in mid],
                        "cls": int(before[pid]["cls"]),
                        "person": int(pid),
                        "p": None,
                        "p_ctx": p_ctx,
                        "p_cal": INFERRED_CAL,
                        "src": "inferred",
                    }
                )


def _write_roster(roster, frames_sorted, man, out_roster_path):
    src_cnt: Counter[str] = Counter()
    cls_cnt: Counter[int | None] = Counter()
    null_person_with_cls = 0
    for a, r in roster.items():
        ps = [it["person"] for it in r["items"] if it["person"] is not None]
        if len(ps) != len(set(ps)) or len(ps) > 12:
            raise ValueError(f"Trùng người trong {a}")
        for it in r["items"]:
            src_cnt[it["src"]] += 1
            cls_cnt[it.get("cls")] += 1
            if it["person"] is None and it.get("cls") is not None:
                null_person_with_cls += 1

    with out_roster_path.open("w", encoding="utf-8") as fh:
        for h, s, a in frames_sorted:
            r = roster[a]
            out_items = []
            for it in r["items"]:
                row_i = it.pop("row")
                it["crop"] = man[row_i]["crop"] if row_i is not None else None
                out_items.append(it)
            r["items"] = out_items
            fh.write(json.dumps({"imageID": a, "hour": h, "sec": s, "items": out_items}, ensure_ascii=False) + "\n")
    return src_cnt, cls_cnt, null_person_with_cls


@dataclass
class RosterFit:
    variant_name: str
    K: int
    same_map: dict[int, int]
    X: np.ndarray
    e_full: np.ndarray
    man: list[dict[str, str]]
    dup: np.ndarray
    box: np.ndarray
    hour: np.ndarray
    frames_sorted: list[tuple[int, int, str]]
    crops_by_iid: dict[str, list[int]]
    lab_idx: np.ndarray
    lab_y: np.ndarray
    non_person_rows: set[int]
    neg_labels: dict[str, list[int]]
    out_roster_path: Path

    def __post_init__(self):
        self.allc = np.array([i for fr in self.crops_by_iid.values() for i in fr], dtype=int)
        self.n = len(self.man)
        self.row_of = {m["crop"]: i for i, m in enumerate(self.man)}
        self.labels_dict = {int(i): int(y) + 1 for i, y in zip(self.lab_idx, self.lab_y)}
        self.n_in = {i: len(self.crops_by_iid[iid]) for _, _, iid in self.frames_sorted for i in self.crops_by_iid[iid]}

    def person_of(self, c):
        return self.same_map.get(c, c)

    def run_self_train(self, train_hours: list[int]) -> np.ndarray:
        tr_mask = np.isin(self.hour[self.lab_idx], train_hours)
        tr = self.lab_idx[tr_mask]
        ty = self.lab_y[tr_mask]
        idx_cur, ys_cur, ws_cur = tr, ty, np.ones(len(tr), dtype=np.float32)
        known = set(tr.tolist()) | self.non_person_rows
        p_out = np.zeros((self.n, self.K), dtype=np.float32)
        for rnd in range(3):
            W, b = fit_softmax(self.X, idx_cur, ys_cur, self.K, ws_cur)
            p_all = predict_softmax(self.X, W, b, self.allc)
            p_of = {int(c): p_all[pos] for pos, c in enumerate(self.allc)}
            if rnd == 2:
                for pos, c in enumerate(self.allc):
                    p_out[c] = p_all[pos]
                break
            a_tmp: dict[int, tuple[int, float]] = {}
            for _, _, iid in self.frames_sorted:
                a_tmp.update(frame_assign_greedy(p_of, self.crops_by_iid[iid], self.K, self.same_map, min_p=0.15))
            pseudo = [
                (i, cls_id - 1)
                for _, _, iid in self.frames_sorted
                if len(self.crops_by_iid[iid]) >= 5
                for i in self.crops_by_iid[iid]
                for cls_id, pr in [a_tmp[i]]
                if cls_id > 0 and pr >= 0.90 and i not in known and int(self.hour[i]) in train_hours
            ]
            if pseudo:
                idx_cur = np.concatenate([tr, [i for i, _ in pseudo]]).astype(int)
                ys_cur = np.concatenate([ty, [a for _, a in pseudo]]).astype(int)
                ws_cur = np.concatenate([np.ones(len(tr), np.float32), np.full(len(pseudo), 0.5, np.float32)])
        return p_out

    def _links(self):
        self.prev = {}
        self.nxt = {}
        for (h0, s0, a), (h1, s1, b) in zip(self.frames_sorted, self.frames_sorted[1:]):
            if h0 == h1 and s1 - s0 <= GAP_S:
                self.nxt[a], self.prev[b] = b, a

        parent: dict[int, int] = {}

        def find(x: int) -> int:
            while parent.get(x, x) != x:
                x = parent[x]
            return x

        for _, _, a in self.frames_sorted:
            b = self.nxt.get(a)
            if b is None or not self.crops_by_iid[a] or not self.crops_by_iid[b]:
                continue
            ca, cb = self.crops_by_iid[a], self.crops_by_iid[b]
            S = self._similarity(ca, cb)
            for i_pos in range(len(ca)):
                j_pos = int(S[i_pos].argmax())
                if S[i_pos, j_pos] > 0 and int(S[:, j_pos].argmax()) == i_pos:
                    parent[find(cb[j_pos])] = find(ca[i_pos])
        self.tracks_by_root: dict[int, list[int]] = defaultdict(list)
        for _, _, iid in self.frames_sorted:
            for i in self.crops_by_iid[iid]:
                self.tracks_by_root[find(i)].append(i)

    def _similarity(self, ca, cb):
        S = np.full((len(ca), len(cb)), -1.0)
        for i_pos, x in enumerate(ca):
            for j_pos, y_i in enumerate(cb):
                if iou(self.box[x].tolist(), self.box[y_i].tolist()) >= IOU_LINK:
                    cs = float(self.e_full[x] @ self.e_full[y_i])
                    if cs >= COS_LINK:
                        S[i_pos, j_pos] = cs
        return S

    def smooth(self, P: np.ndarray) -> np.ndarray:
        ps = P.copy()
        for members in self.tracks_by_root.values():
            if len(members) > 1:
                m = P[members].mean(0)
                ps[members] = 0.5 * P[members] + 0.5 * m
        return ps

    def assign_all(self, P: np.ndarray) -> dict[int, tuple[int, float]]:
        p_of = {i: P[i] for i in self.allc}
        A: dict[int, tuple[int, float]] = {}
        for _, _, iid in self.frames_sorted:
            A.update(frame_assign_greedy(p_of, self.crops_by_iid[iid], self.K, self.same_map, min_p=0.05))
        return A

    def _predict_hours(self):
        hours = sorted(set(int(h) for h in self.hour[self.lab_idx]))
        p_loho = np.zeros((self.n, self.K), dtype=np.float32)
        for h in hours:
            p_h = self.run_self_train([x for x in hours if x != h])
            mask = (self.hour[self.allc] == h)
            p_loho[self.allc[mask]] = p_h[self.allc[mask]]
        p_full = self.run_self_train(hours)
        all_hr = set(int(h) for h in self.hour[self.allc])
        for mh in all_hr - set(hours):
            mask = (self.hour[self.allc] == mh)
            p_loho[self.allc[mask]] = p_full[self.allc[mask]]

        a_loho_raw = self.assign_all(p_loho)
        ps_loho = self.smooth(p_loho)
        a_loho = self.assign_all(ps_loho)
        return p_full, a_loho_raw, a_loho

    def eval_acc(self, assign_map: dict[int, tuple[int, float]]) -> dict[str, Any]:
        rows_eval = [
            (
                assign_map[i][1],
                self.person_of(assign_map[i][0]) == self.person_of(y_cls),
                assign_map[i][0] == y_cls,
                self.n_in[i] >= CROWD,
            )
            for i, y_cls in self.labels_dict.items()
            if i in assign_map
        ]
        res: dict[str, Any] = {}
        for crowd in (False, True):
            sub = [(p, ok_p, ok_c) for p, ok_p, ok_c, cr in rows_eval if cr == crowd]
            thr = None
            for t in sorted({round(p, 3) for p, _, _ in sub}):
                s = [ok_p for p, ok_p, _ in sub if p >= t]
                if len(s) >= 30 and np.mean(s) >= TARGET:
                    thr = t
                    break
            res["dong" if crowd else "thuong"] = {
                "n": len(sub),
                "person_acc": round(float(np.mean([ok_p for _, ok_p, _ in sub])), 4) if sub else None,
                "class_acc": round(float(np.mean([ok_c for _, _, ok_c in sub])), 4) if sub else None,
                "nguong": thr,
            }
        res["overall_person_acc"] = round(float(np.mean([x[1] for x in rows_eval])), 4)
        res["overall_class_acc"] = round(float(np.mean([x[2] for x in rows_eval])), 4)
        return res

    def _calibrate(self, a_loho):
        cal_edges = ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 1.01))
        cal_raw_bins: list[tuple[float, float, int, int, float]] = []
        for lo_e, hi_e in cal_edges:
            hits = [
                1 if self.person_of(a_loho[i][0]) == self.person_of(y_cls) else 0
                for i, y_cls in self.labels_dict.items()
                if i in a_loho and lo_e <= a_loho[i][1] < hi_e
            ]
            n_b = len(hits)
            k_b = sum(hits)
            raw_p = (k_b / n_b) if n_b else 0.5
            cal_raw_bins.append((lo_e, hi_e, n_b, k_b, raw_p))
        # Weighted Pool-Adjacent-Violators (monotonic non-decreasing), clamped [0.50, 0.99]
        blocks: list[list[float | int]] = [[k_b, n_b, i, i] for i, (_, _, n_b, k_b, _) in enumerate(cal_raw_bins)]
        merged = True
        while merged:
            merged = False
            for bi in range(len(blocks) - 1):
                w0 = max(int(blocks[bi][1]), 1)
                w1 = max(int(blocks[bi + 1][1]), 1)
                if (blocks[bi][0] / w0) > (blocks[bi + 1][0] / w1):
                    blocks[bi : bi + 2] = [[
                        blocks[bi][0] + blocks[bi + 1][0],
                        blocks[bi][1] + blocks[bi + 1][1],
                        blocks[bi][2],
                        blocks[bi + 1][3],
                    ]]
                    merged = True
                    break
        pav_vals = [0.5] * len(cal_raw_bins)
        for k_sum, w_sum, i0, i1 in blocks:
            val = round(min(0.99, max(0.50, float(k_sum) / max(int(w_sum), 1))), 3)
            for bi in range(int(i0), int(i1) + 1):
                pav_vals[bi] = val
        self.cal_table = [
            {
                "lo": lo_e,
                "hi": hi_e,
                "n": n_b,
                "raw_person_precision": round(raw_p, 4) if n_b else None,
                "p_cal": pav_vals[bi],
            }
            for bi, (lo_e, hi_e, n_b, _, raw_p) in enumerate(cal_raw_bins)
        ]

    def cal_fn(self, pr: float) -> float:
        for row_c in self.cal_table:
            if pr < row_c["hi"]:
                return float(row_c["p_cal"])
        return float(self.cal_table[-1]["p_cal"])

    def apply_constraints(self, prob_mat: np.ndarray) -> np.ndarray:
        out = prob_mat.copy()
        for c, pids in self.neg_labels.items():
            if c in self.row_of:
                r_i = self.row_of[c]
                for k in range(1, self.K + 1):
                    if self.person_of(k) in pids:
                        out[r_i, k - 1] = 0.0
                out[r_i] /= max(float(out[r_i].sum()), 1e-9)
        for r_i in self.non_person_rows:
            out[r_i] = 0.0
        return out

    def _sequence(self, pid, out_map):
        seq_idxs: list[tuple[int, int, int]] = []
        for h_f, s_f, iid in self.frames_sorted:
            t_f = h_f * 3600 + s_f
            is_cr = len(self.crops_by_iid[iid]) >= CROWD
            for i_c in self.crops_by_iid[iid]:
                if i_c in self.non_person_rows or i_c not in out_map:
                    continue
                k_c, pr_c = out_map[i_c]
                if k_c > 0 and self.person_of(k_c) == pid and pr_c >= self.threshold[is_cr] and (pid != 1 or pr_c >= TEACHER_MIN):
                    seq_idxs.append((t_f, h_f, i_c))
        return seq_idxs

    def smooth_subclass_blips(self, assign_map: dict[int, tuple[int, float]]) -> dict[int, tuple[int, float]]:
        """Làm mượt thay đổi trang phục ngắn theo cụm thời gian."""
        out_map = dict(assign_map)
        for pid, clss in self.subclasses_by_pid.items():
            if len(clss) <= 1 or pid not in (3, 4, 9):
                continue
            seq_idxs = self._sequence(pid, out_map)
            if len(seq_idxs) < 3:
                continue
            strong, strict = _dominant_classes(seq_idxs, out_map)
            _bracketed(seq_idxs, out_map)
            _dominant(seq_idxs, out_map, strong)
            _isolated(seq_idxs, out_map, self.base_cls_of_pid[pid], strict)
        return out_map

    def sure(self, A, i: int, a: str) -> bool:
        if i in self.non_person_rows:
            return False
        k, pr = A[i]
        return k > 0 and pr >= self.threshold[len(self.crops_by_iid[a]) >= CROWD] and (self.person_of(k) != 1 or pr >= TEACHER_MIN)

    def _roster(self, A):
        roster: dict[str, dict[str, Any]] = {}
        for h, s, a in self.frames_sorted:
            items = []
            for i in self.crops_by_iid[a]:
                k, pr = A[i]
                is_sure = self.sure(A, i, a)
                if is_sure:
                    items.append(
                        {
                            "row": i,
                            "bbox": [round(float(v)) for v in self.box[i]],
                            "cls": int(k),
                            "person": int(self.person_of(k)),
                            "p": round(pr, 3),
                            "p_cal": self.cal_fn(pr),
                            "src": "seen",
                        }
                    )
                else:
                        items.append(
                        {
                            "row": i,
                            "bbox": [round(float(v)) for v in self.box[i]],
                            "cls": None,
                            "cls_guess": int(k) if k > 0 else None,
                            "person": None,
                            "p": round(pr, 3),
                            "p_cal": None,
                            "src": "unknown",
                        }
                    )
            roster[a] = {"hour": h, "sec": s, "items": items}
        return roster

    def fit(self):
        self._links()
        p_full, a_loho_raw, a_loho = self._predict_hours()
        cal_no_link = self.eval_acc(a_loho_raw)
        cal_with_link = self.eval_acc(a_loho)
        thr = {
            c: max(P_FLOOR, (cal_with_link[g]["nguong"] if cal_with_link[g]["nguong"] is not None else 0.9))
            for c, g in ((False, "thuong"), (True, "dong"))
        }
        self.threshold = thr
        self._calibrate(a_loho)
        P = self.apply_constraints(p_full)
        ps = self.apply_constraints(self.smooth(P))
        A = self.assign_all(ps)

        self.subclasses_by_pid: dict[int, set[int]] = defaultdict(set)
        for k_cls in range(1, self.K + 1):
            self.subclasses_by_pid[self.person_of(k_cls)].add(k_cls)
        self.base_cls_of_pid = {pid: min(clss) for pid, clss in self.subclasses_by_pid.items()}
        a_loho_smoothed = self.smooth_subclass_blips(a_loho)
        cal_blip_smoothed = self.eval_acc(a_loho_smoothed)
        A = self.smooth_subclass_blips(A)
        roster = self._roster(A)
        _fill_gaps(roster, self.frames_sorted, self.prev, self.nxt)
        src_cnt, cls_cnt, null_person_with_cls = _write_roster(roster, self.frames_sorted, self.man, self.out_roster_path)
        return {
            "variant": self.variant_name,
            "K": self.K,
            "train_label_count": len(self.lab_idx),
            "non_person_excluded": len(self.non_person_rows),
            "thresholds": {"thuong": thr[False], "dong": thr[True]},
            "loho_no_link": cal_no_link,
            "loho_with_link": cal_with_link,
            "loho_with_link_blip_smoothed": cal_blip_smoothed,
            "calibrated_table": self.cal_table,
            "src_counts": dict(src_cnt),
            "null_person_with_nonnull_cls": null_person_with_cls,
            "subclass_counts": {str(k): int(cls_cnt[k]) for k in sorted(k for k in cls_cnt if k in (9, 11, 12, 14, 15, 16, 17, 18))},
        }
