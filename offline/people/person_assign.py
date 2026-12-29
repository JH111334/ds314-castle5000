"""Gán người theo frame (mỗi người tối đa một lần mỗi frame) + học lại từ frame đông (loại trừ dần).

Gán: mỗi frame ghép crop ↔ người tham lam theo xác suất (mỗi người tối đa một crop);
crop có xác suất cao nhất < 0.15 để "không rõ" thay vì ép vào 12 người.
Học lại: lấy các gán chắc (p >= 0.9) trong frame có >= 5 người làm nhãn tạm, học lại, lặp.
Đo: bỏ ra một giờ; nhãn tạm chỉ lấy từ các giờ còn lại (giờ đang thử không rò rỉ vào học).
Ra: person_assign.csv (người gán cho mọi crop sau vòng cuối, độ tin), in số đo.
"""
import csv
import json
from collections import Counter, defaultdict

import numpy as np

from paths import PEOPLE

OUT = PEOPLE
LABELS = PEOPLE / "labels"
K = 15          # 15 lớp ngoại hình: 1-10, 12, 13 là người; 11 = người 6 cởi áo len; 14 / 15 = người 3 / 4 khoác áo ngoài
SAME = {11: 6, 14: 3, 15: 4}  # lớp ngoại hình -> người (danh tính)
man = list(csv.DictReader(open(f"{PEOPLE}/emb/people_manifest_used.csv", encoding="utf-8")))
link = list(csv.DictReader(open(f"{OUT}/people_link.csv", encoding="utf-8")))
row = {m["crop"]: i for i, m in enumerate(man)}
hour = np.array([int(m["hour"]) for m in man])
dup = np.array([r["duplicate"] == "True" for r in link])
y_of = {row[c]: int(v) - 1 for c, v in json.load(open(f"{LABELS}/person_labels1.json", encoding="utf-8"))["labels"].items()
        if v.isdigit()}
for c, v in json.load(open(f"{LABELS}/crowd_review1.json", encoding="utf-8"))["labels"].items():
    if v.isdigit():
        y_of[row[c]] = int(v) - 1          # nhãn kiểm chéo frame đông ghi đè
# xác nhận 35 crop (23/11): "11" của Hao ở nhóm sơ mi trắng + quần đen = người 13 (giống 13, không giống áo thun);
# nhóm áo thun trắng Hao gán 6 -> lớp ngoại hình 11 (áo thun) của người 6
_TEE = {"18_3567_p2", "18_2977_p2", "18_2368_p1", "19_488_p2", "18_1662_p2"}
for c, v in json.load(open(f"{LABELS}/xac_nhan35_marks.json", encoding="utf-8"))["labels"].items():
    if not v.isdigit():
        continue
    k = int(v)
    if k == 11:
        k = 13
    if c.split("/")[-1][:-4] in _TEE:
        k = 11
    y_of[row[c]] = k - 1
for c, v in json.load(open(f"{LABELS}/compare_marks1.json", encoding="utf-8"))["labels"].items():
    if v.isdigit():
        y_of[row[c]] = int(v) - 1          # trang so sánh ứng viên (23/11); người 6 áo thun vẫn lớp 6 ở đây
for f in ("review1_marks.json", "review2_marks.json"):
    for c, v in json.load(open(f"{LABELS}/{f}", encoding="utf-8"))["marks"].items():
        if v == "yes":
            y_of.setdefault(row[c], 0)
# kiểm nhãn nghi sai (23/11): ghi đè cuối cùng; "2 người" / "?" -> bỏ nhãn; áo thun trắng (lớp 11) giữ lớp 11 khi Hao chọn 6
for c, v in json.load(open(f"{LABELS}/noise_marks1.json", encoding="utf-8"))["labels"].items():
    if c not in row:
        continue
    if not v.isdigit():
        y_of.pop(row[c], None)
    elif not (int(v) == 6 and y_of.get(row[c]) == 10):
        y_of[row[c]] = int(v) - 1
# Hao duyệt lại người mặc áo khoác xanh đậm là người 9.
reviewed_crop = row.get("people/Batch1/09_1554_p5.jpg")
if reviewed_crop is not None:
    y_of.pop(reviewed_crop, None)
# duyệt ngẫu nhiên bảng người (25/11): lớp ngoại hình cho crop Hao chấm "đúng" / chọn số (roster_review1_labels.json,
# tạo từ roster_review1.json); không ghi đè nhãn đã có
for c, v in json.load(open(f"{LABELS}/roster_review1_labels.json", encoding="utf-8"))["labels"].items():
    if c in row and row[c] not in y_of:
        y_of[row[c]] = int(v) - 1
# duyệt riêng người 3 / 4 (25/11): lớp áo khoác 14 / 15; ghi đè mọi nhãn cũ của các crop này
for c, v in json.load(open(f"{LABELS}/duyet_3_4_labels.json", encoding="utf-8"))["labels"].items():
    if c in row:
        y_of[row[c]] = int(v) - 1
# duyệt lại 219 crop nguy cơ (28-29/11, trang duyet_lai_2811): ghi đè cuối cùng; "?" / "không phải người" -> bỏ nhãn
for c, v in json.load(open(f"{LABELS}/duyet_lai_2811.json", encoding="utf-8"))["labels"].items():
    if c not in row:
        continue
    if v.isdigit():
        y_of[row[c]] = int(v) - 1
    else:
        y_of.pop(row[c], None)
lab_idx = np.array(sorted(y_of))
lab_y = np.array([y_of[i] for i in lab_idx])


def unit(x):
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


X = np.concatenate([unit(np.load(f"{PEOPLE}/emb/img_{k}.npy")) for k in ("full", "upper", "lower")], 1) / np.sqrt(3)
# nén còn 256 chiều (PCA) để học lại nhiều vòng chạy được trên máy 2 CPU
_mu = X.mean(0)
_U, _S, _right_vectors = np.linalg.svd((X - _mu)[np.random.default_rng(0).choice(len(X), 4000, replace=False)], full_matrices=False)
X = unit((X - _mu) @ _right_vectors[:256].T)
print("PCA 256 chiều giữ", f"{(_S[:256] ** 2).sum() / (_S ** 2).sum():.1%}", "phương sai", flush=True)
frames = defaultdict(list)
for i, m in enumerate(man):
    if not dup[i]:
        frames[m["frame"]].append(i)


def fit(idx, ys, w=None, lam=0.3, it=300, lr=2.0):
    xs = X[idx]
    W = np.zeros((xs.shape[1], K), np.float32)
    b = np.zeros(K, np.float32)
    Y = np.eye(K, dtype=np.float32)[ys]
    cw = 1.0 / np.maximum(np.bincount(ys, minlength=K), 1)[ys]
    cw = cw / cw.mean() * (1.0 if w is None else w)
    cw = cw.astype(np.float32)[:, None]
    for _ in range(it):
        z = xs @ W * 6 + b
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        g = (p - Y) * cw
        W -= lr * (xs.T @ g * 6 / len(ys) + lam * W / len(ys))
        b -= lr * g.mean(0)
    return W, b


def predict(W, b, idx):
    z = X[idx] @ W * 6 + b
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def hungarian(cost):
    """Ghép tối thiểu cho ma trận nxm (n <= m). Trả cột được chọn cho mỗi hàng."""
    n, m = cost.shape
    INF = 1e18
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = INF, 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j], way[j] = cur, j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = np.zeros(n, int)
    for j in range(1, m + 1):
        if p[j]:
            ans[p[j] - 1] = j - 1
    return ans


UNK = np.log(0.15)


def assign(p_by_crop, crops):
    """Ghép tham lam: cặp (crop, người) có xác suất cao nhất trước; mỗi người, mỗi crop một lần;
    p < 0.15 thì để "không rõ". p_by_crop: crop -> xác suất 12 người."""
    out = {i: (-1, 0.0) for i in crops}
    if len(crops) == 1:
        i = crops[0]
        k = int(p_by_crop[i].argmax())
        out[i] = (k, float(p_by_crop[i][k])) if p_by_crop[i][k] >= 0.15 else (-1, 0.0)
        return out
    M = np.stack([p_by_crop[i] for i in crops])
    used_c, used_p = set(), set()
    for flat in np.argsort(-M, axis=None):
        r, k = divmod(int(flat), K)
        if M[r, k] < 0.15:
            break
        pid = SAME.get(k + 1, k + 1)
        if r in used_c or pid in used_p:
            continue
        used_c.add(r)
        used_p.add(pid)
        out[crops[r]] = (k, float(M[r, k]))
    return out


def run(train_hours, test_hour=None, rounds=2, min_people=5, conf=0.9):
    """Học trên nhãn của train_hours (+ nhãn tạm), trả xác suất / gán cho mọi crop."""
    tr = lab_idx[np.isin(hour[lab_idx], train_hours)]
    ty = lab_y[np.isin(hour[lab_idx], train_hours)]
    idx, ys, ws = tr, ty, np.ones(len(tr))
    out = []
    for r in range(rounds + 1):
        W, b = fit(idx, ys, ws)
        allc = np.array([i for fr in frames.values() for i in fr])
        P = predict(W, b, allc)
        p_by_crop = {i: P[k] for k, i in enumerate(allc)}
        A = {}
        for _f, crops in frames.items():
            A.update(assign(p_by_crop, crops))
        out.append((p_by_crop, A))
        if r == rounds:
            break
        known = set(tr.tolist())
        pseudo = [(i, a) for f, crops in frames.items() if len(crops) >= min_people
                  for i in crops for a, p in [A[i]] if a >= 0 and p >= conf and i not in known
                  and hour[i] in train_hours]
        idx = np.concatenate([tr, [i for i, _ in pseudo]]).astype(int)
        ys = np.concatenate([ty, [a for _, a in pseudo]]).astype(int)
        ws = np.concatenate([np.ones(len(tr)), np.full(len(pseudo), 0.5)])
    return out


if __name__ == "__main__":
    hours = sorted(set(hour[lab_idx]))
    res: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])  # tên -> [đúng, tổng]
    for h in hours:
        print("giờ", h, flush=True)
        te = lab_idx[hour[lab_idx] == h]
        tey = lab_y[hour[lab_idx] == h]
        out = run([x for x in hours if x != h], rounds=2)
        for r, (p_by_crop, A) in enumerate(out):
            arg = np.array([p_by_crop[i].argmax() if i in p_by_crop else -2 for i in te])
            asg = np.array([A[i][0] if i in A else -2 for i in te])
            for name, pr in ((f"vòng {r}: từng crop (argmax)", arg), (f"vòng {r}: gán theo frame", asg)):
                res[name][0] += int((pr == tey).sum())
                res[name][1] += len(te)
    print("Bỏ ra một giờ (crop trùng hộp không tính):")
    for name, (ok, n) in res.items():
        print(f"  {name:30s} đúng {ok}/{n} = {ok / n:.1%}")

    out = run(hours, rounds=2)
    p_by_crop, A = out[-1]
    with open(f"{OUT}/person_assign.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["crop", "frame", "hour", "label", "person", "outfit_class", "p"])
        for i, m in enumerate(man):
            a, p = A.get(i, (-2, 0.0))
            w.writerow([m["crop"], m["frame"], m["hour"], y_of[i] + 1 if i in y_of else "",
                        SAME.get(a + 1, a + 1) if a >= 0 else "", a + 1 if a >= 0 else "", round(p, 3)])
    cnt = Counter(SAME.get(a + 1, a + 1) for a, p in A.values() if a >= 0 and p >= 0.9)
    print("gán chắc (p >= 0.9) theo người:", dict(sorted(cnt.items())), "| không rõ:",
          sum(1 for a, _ in A.values() if a < 0))
