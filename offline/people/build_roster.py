"""Bảng người theo frame: mỗi frame có danh sách người (hộp, crop, danh tính, độ tin, nguồn).

Nguồn của mỗi người trong frame:
  seen      crop của Florence, danh tính đủ chắc (p >= ngưỡng đã hiệu chỉnh)
  linked    crop có danh tính chưa chắc, được nối với người chắc chắn ở frame trước và sau tại cùng chỗ
  inferred  không có crop (bị che / Florence sót), người đó đứng yên ở cùng chỗ ở frame trước và sau
  unknown   crop chưa rõ là ai (vẫn giữ để đếm người và chấm ngoại hình)

Các bước:
  1. Gán theo frame bằng xác suất 13 lớp ngoại hình (roster_prob.npz, từ roster_calib.py).
  2. Nối crop qua frame liền kề (cách <= 20 giây, hộp trùng IoU >= 0.5, ảnh giống cos >= 0.85, ghép đôi tốt nhất
     hai chiều) thành track; xác suất của crop = 0.5 bản thân + 0.5 trung bình track; gán lại theo frame.
  3. Hiệu chỉnh: chạy y hệt trên P_loho (model không thấy giờ đó), so với nhãn -> độ chính xác theo khoảng p,
     tách frame đông (>= 7 crop); ngưỡng = p nhỏ nhất mà nhóm p >= ngưỡng đúng >= 95%.
  4. Bù người: linked / inferred như trên.

Chạy:  python offline/people/build_roster.py
Ra:    data/people/roster/roster.jsonl (5000 dòng), data/people/roster/roster_report.json
"""
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

from paths import INDEX_ASSETS, PEOPLE

OUT = PEOPLE / "roster"
K = 15
SAME = {11: 6, 14: 3, 15: 4}    # lớp ngoại hình -> người
GAP_S = 20                     # frame liền kề cách tối đa (giây)
IOU_LINK, COS_LINK = 0.5, 0.85
IOU_STAY = 0.3                 # người đứng yên giữa frame trước và sau
TARGET = 0.95                  # độ chính xác mong muốn của danh tính được ghi
CROWD = 7
P_FLOOR = 0.5                  # 23/11-25/11: p < 0.5 chỉ đúng khoảng 60%, p >= 0.5 đúng >= 97%
TEACHER_MIN = 0.75             # duyệt ngẫu nhiên 25/11: 2 crop "thầy Linh" p 0.51 / 0.59 đều sai
# độ tin đã hiệu chỉnh theo duyệt ngẫu nhiên 25/11 (roster_review1.json, 64 crop chưa có nhãn):
# 0.3-0.5 đúng 9/16, 0.5-0.7 đúng 13/15, >= 0.7 đúng 32/32; nối được 8/8; suy ra 6/8
P_CAL = ((0.5, 0.56), (0.7, 0.87), (1.01, 0.98))
LINKED_CAL, INFERRED_CAL = 0.9, 0.75


def calibrated(p):
    return next(c for hi, c in P_CAL if p < hi)
BINS = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]


def person_of(c):
    return SAME.get(c, c)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load():
    man = list(csv.DictReader(open(os.path.join(PEOPLE, "emb/people_manifest_used.csv"), encoding="utf-8")))
    link = list(csv.DictReader(open(os.path.join(PEOPLE, "people_link.csv"), encoding="utf-8")))
    asg = list(csv.DictReader(open(os.path.join(PEOPLE, "person_assign.csv"), encoding="utf-8")))
    assert [m["crop"] for m in man] == [a["crop"] for a in asg] == [r["crop"] for r in link]
    labels = {i: int(a["label"]) for i, a in enumerate(asg) if a["label"]}
    box = np.array([[float(m[k]) for k in ("x0", "y0", "x1", "y1")] for m in man], np.float32)
    dup = np.array([r["duplicate"] == "True" for r in link])
    E = np.load(os.path.join(PEOPLE, "emb/img_full.npy")).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    prob = np.load(os.path.join(PEOPLE, "roster_prob.npz"))
    frames = []                                   # mọi frame (kể cả không có người), theo giờ, giây
    for f in sorted(glob.glob(os.path.join(INDEX_ASSETS, "struct_v2", "STRUCT-BATCH*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            frames.append((int(r["hour"]), int(r["frame"]), r["imageID"]))
    frames.sort()
    crops = defaultdict(list)
    for i, m in enumerate(man):
        if not dup[i]:
            crops[m["imageID"]].append(i)
    return man, labels, box, E, prob, frames, crops


def greedy(P, idx):
    """Mỗi người tối đa một crop mỗi frame; cặp xác suất cao nhất trước. Trả {crop: (lớp, p)}."""
    out = {i: (0, 0.0) for i in idx}
    if not idx:
        return out
    M = P[idx]
    used_c, used_p = set(), set()
    for flat in np.argsort(-M, axis=None):
        r, k = divmod(int(flat), K)
        if M[r, k] < 0.05:
            break
        pid = person_of(k + 1)
        if r in used_c or pid in used_p:
            continue
        used_c.add(r)
        used_p.add(pid)
        out[idx[r]] = (k + 1, float(M[r, k]))
    return out


def neighbours(frames):
    """(frame trước, frame sau) trong cùng giờ, cách <= GAP_S giây."""
    prev, nxt = {}, {}
    for (h0, s0, a), (h1, s1, b) in zip(frames, frames[1:]):
        if h0 == h1 and s1 - s0 <= GAP_S:
            nxt[a], prev[b] = b, a
    return prev, nxt


def tracks(frames, crops, box, E, nxt):
    """Nối crop qua frame liền kề (ghép đôi tốt nhất hai chiều). Trả mảng id track cho mỗi crop."""
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    for _, _, a in frames:
        b = nxt.get(a)
        if b is None or not crops[a] or not crops[b]:
            continue
        ca, cb = crops[a], crops[b]
        S = np.full((len(ca), len(cb)), -1.0)
        for i, x in enumerate(ca):
            for j, y in enumerate(cb):
                if iou(box[x], box[y]) < IOU_LINK:
                    continue
                c = float(E[x] @ E[y])
                if c >= COS_LINK:
                    S[i, j] = c
        for i in range(len(ca)):
            j = int(S[i].argmax())
            if S[i, j] > 0 and int(S[:, j].argmax()) == i:
                parent[find(cb[j])] = find(ca[i])
    return find


def smooth(P, crops, frames, find):
    T = defaultdict(list)
    for _, _, a in frames:
        for i in crops[a]:
            T[find(i)].append(i)
    smoothed = P.copy()
    for members in T.values():
        if len(members) > 1:
            m = P[members].mean(0)
            smoothed[members] = 0.5 * P[members] + 0.5 * m
    return smoothed, sum(len(v) for v in T.values() if len(v) > 1), sum(1 for v in T.values() if len(v) > 1)


def assign_all(P, crops, frames):
    A = {}
    for _, _, a in frames:
        A.update(greedy(P, crops[a]))
    return A


def calibrate(A, labels, crops, frames):
    n_in = {i: len(crops[a]) for _, _, a in frames for i in crops[a]}
    rows = [(A[i][1], person_of(A[i][0]) == person_of(y), n_in[i] >= CROWD) for i, y in labels.items() if i in A]
    table = {}
    for crowd in (False, True):
        sub = [(p, ok) for p, ok, c in rows if c == crowd]
        bins = []
        for lo, hi in zip(BINS, BINS[1:]):
            s = [ok for p, ok in sub if lo <= p < hi]
            bins.append({"p": f"{lo:.2f}-{min(hi, 1):.2f}", "n": len(s), "dung": round(float(np.mean(s)), 3) if s else None})
        thr = None
        for t in sorted({round(p, 3) for p, _ in sub}):
            s = [ok for p, ok in sub if p >= t]
            if len(s) >= 30 and np.mean(s) >= TARGET:
                thr = t
                break
        acc = float(np.mean([ok for _, ok in sub])) if sub else None
        table["dong" if crowd else "thuong"] = {"n": len(sub), "dung_tat_ca": acc, "theo_p": bins, "nguong": thr}
    return table


def initial_roster(A, crops, frames, box, thr):
    def sure(i, a):
        k, p = A[i]
        return k > 0 and p >= thr[len(crops[a]) >= CROWD] and (person_of(k) != 1 or p >= TEACHER_MIN)

    roster = {}
    for h, s, a in frames:
        items = []
        for i in crops[a]:
            k, p = A[i]
            items.append({"row": i, "bbox": [round(float(v)) for v in box[i]], "cls": k or None,
                          "person": person_of(k) if sure(i, a) else None, "p": round(p, 3),
                          "p_cal": calibrated(p) if sure(i, a) else None,
                          "src": "seen" if sure(i, a) else "unknown"})
        roster[a] = {"hour": h, "sec": s, "items": items}
    return roster


def build(A, P, crops, frames, *, prev, nxt, box, thr):
    """Danh sách người mỗi frame + bù linked / inferred."""
    roster = initial_roster(A, crops, frames, box, thr)

    def sure_people(a):
        return {it["person"]: it for it in roster[a]["items"] if it["src"] == "seen"}

    n_link = n_inf = 0
    for _, _, a in frames:
        pa, nb = prev.get(a), nxt.get(a)
        if pa is None or nb is None:
            continue
        before, after = sure_people(pa), sure_people(nb)
        here = {it["person"] for it in roster[a]["items"] if it["person"] is not None}
        for pid in sorted(set(before) & set(after) - here):
            bx0, bx1 = before[pid]["bbox"], after[pid]["bbox"]
            if iou(bx0, bx1) < IOU_STAY:
                continue
            mid = [(u + v) / 2 for u, v in zip(bx0, bx1)]
            p_ctx = round(min(before[pid]["p"], after[pid]["p"]), 3)
            cand = [it for it in roster[a]["items"] if it["person"] is None and iou(it["bbox"], mid) >= IOU_STAY]
            if cand:
                it = max(cand, key=lambda x: iou(x["bbox"], mid))
                it.update(person=pid, src="linked", p_ctx=p_ctx, p_cal=LINKED_CAL, cls=before[pid]["cls"])
                n_link += 1
            else:
                roster[a]["items"].append({"row": None, "bbox": [round(v) for v in mid], "cls": before[pid]["cls"],
                                           "person": pid, "p": None, "p_ctx": p_ctx, "p_cal": INFERRED_CAL,
                                           "src": "inferred"})
                n_inf += 1
    for a, r in roster.items():
        ps = [it["person"] for it in r["items"] if it["person"] is not None]
        assert len(ps) == len(set(ps)) <= 12, a
    return roster, n_link, n_inf


def hidden_test(roster, frames, prev, nxt):
    """Kiểm bù người: giấu một người chắc chắn ở frame giữa (có mặt chắc ở cả ba frame), xem có suy ra lại được không."""
    ok = tot = 0
    for _, _, a in frames:
        pa, nb = prev.get(a), nxt.get(a)
        if pa is None or nb is None:
            continue
        get = lambda f: {it["person"]: it for it in roster[f]["items"] if it["src"] == "seen"}  # noqa: E731
        b0, b1, here = get(pa), get(nb), get(a)
        for pid in set(b0) & set(b1) & set(here):
            tot += 1
            ok += iou(b0[pid]["bbox"], b1[pid]["bbox"]) >= IOU_STAY
    return {"giau_thu": tot, "suy_ra_lai": ok, "ti_le": round(ok / tot, 3) if tot else None}


def save_roster(roster, man, frames, prev, nxt, report):
    src = defaultdict(int)
    for r in roster.values():
        for it in r["items"]:
            src[it["src"]] += 1
    report["nguon"] = dict(src)
    report["kiem_bu_nguoi"] = hidden_test(roster, frames, prev, nxt)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "roster.jsonl"), "w", encoding="utf-8") as fh:
        for _, _, a in frames:
            r = roster[a]
            for it in r["items"]:
                it["crop"] = man[it["row"]]["crop"] if it["row"] is not None else None
                it.pop("row")
            fh.write(json.dumps({"imageID": a, **r}, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "roster_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


def apply_exclusions(prob, man, report):
    P = prob["P_full"].copy()
    neg_f = os.path.join(PEOPLE, "labels", "khong_phai_nguoi.json")       # Hao đánh "sai người" trên trang dòng thời gian
    if os.path.exists(neg_f):
        row = {m["crop"]: i for i, m in enumerate(man)}
        for c, pids in json.load(open(neg_f, encoding="utf-8"))["labels"].items():
            if c not in row:
                continue
            for k in range(1, K + 1):
                if person_of(k) in pids:
                    P[row[c], k - 1] = 0.0
            P[row[c]] /= max(P[row[c]].sum(), 1e-9)
        report["khong_phai_nguoi"] = len(json.load(open(neg_f, encoding="utf-8"))["labels"])
    return P


def calibrate_tracks(prob, labels, crops, frames, find):
    report = {"frame": len(frames), "crop_khong_trung": sum(len(v) for v in crops.values()),
              "nhan_dung_do": len(labels)}
    P = prob["P_loho"]
    A0 = assign_all(P, crops, frames)
    smoothed, n_tr_crop, n_tr = smooth(P, crops, frames, find)
    A1 = assign_all(smoothed, crops, frames)
    report["track"] = {"so_track_dai_hon_1": n_tr, "crop_trong_track": n_tr_crop}
    report["hieu_chinh_khong_noi"] = calibrate(A0, labels, crops, frames)
    report["hieu_chinh_co_noi"] = calibrate(A1, labels, crops, frames)
    cal = report["hieu_chinh_co_noi"]
    # nhãn ít (≈ 20 crop mỗi khoảng p thấp) -> không để ngưỡng dưới P_FLOOR dù số đo cho phép
    thr = {c: max(P_FLOOR, cal[g]["nguong"] if cal[g]["nguong"] is not None else 0.9)
           for c, g in ((False, "thuong"), (True, "dong"))}
    report["nguong_dung"] = {"thuong": thr[False], "dong": thr[True]}
    return report, thr


def main():
    man, labels, box, E, prob, frames, crops = load()
    prev, nxt = neighbours(frames)
    find = tracks(frames, crops, box, E, nxt)
    report, thr = calibrate_tracks(prob, labels, crops, frames, find)
    P = apply_exclusions(prob, man, report)
    smoothed, _, _ = smooth(P, crops, frames, find)
    A = assign_all(smoothed, crops, frames)
    roster, _, _ = build(A, smoothed, crops, frames, prev=prev, nxt=nxt, box=box, thr=thr)
    save_roster(roster, man, frames, prev, nxt, report)


if __name__ == "__main__":
    main()
